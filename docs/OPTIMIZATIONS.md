# 从 Linux S842 到 Windows 250

弧光把两个平台在双 A770 上可用的优化分别保存。Windows 的 “250” 是一套经过交叉复测的配置名，速度取决于任务。原始实验的可执行文件叫 `s842capture1`，公开版编译得到的是 `arclume.exe`。Linux 的 S842 是另一条构建链。复验应同时记录平台、源码提交、编译器、驱动、权重 revision 和运行参数。

## 草稿模型和我们拟合的部分

| 层 | 来源 | 复现入口 |
| --- | --- | --- |
| 主模型 | [nxtlvltech 的 B-Line INT4](https://huggingface.co/nxtlvltech/Qwen4-35B-A3B-B-Line-int4/tree/031439bdcdaacf3a9ff8b741cd2f23fef68917bd) | `models/bl-q4`，负责验证和最终取样 |
| Linux 默认草稿 | [DBlaze-FT 模型卡](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B/blob/4f54d2e66098c7875f8a507e6e45e29dc35318e8/README.md) 标注上游对 RadixArk DFlash2 做了微调 | `models/bl-dblaze` |
| Windows 默认草稿 | [Mix DFlash2 模型卡](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-Mix-DFlash2/blob/0ca5ccef413f7f54aa7fd8826435f47b4990c2d1/README.md) 说明合并了 BE 和 Agent 两个草稿，各占一半 | `models/bl-mix` |
| 本项目的 Windows 校准 | 使用 72 条独立合成请求训练小型线性排序器，为贪心和采样分别拟合候选树的分数 | [192 个系数](../calibration/policy.json) 已编译到 [dflash.cpp](../windows/src/src/b-line/src/kernels/drafter/dflash.cpp) 的 `local_policy` |

**没有在本项目里再微调主模型或草稿的神经网络权重。** 已复核本机 Mix 与 DBlaze 的 `model.safetensors` 和配置文件，SHA-256 都与[下载清单](../models.lock.json)一致。部署只需下载固定版本。拟合实验不参与启动。

每个验证步骤安排 7 个草稿节点，加上根节点共 8 行。最长路径深度为 7。对每个位置，排序器比较 16 个候选和一个“都没有命中”的结果。特征包含相对分数、父分支的领先幅度、相邻位置的草稿相容性以及采样噪声。之后的草稿分数来自同一次并行提议。真实后续输出只作为离线标签或评估依据。主模型仍执行验证，固定种子的同平台参考输出用于检查正确性。

排序器按深度 1、2、3 至 7 分桶，贪心与采样各三组，每组 32 个系数。`Q4_TREE_CAL=1.25` 设置草稿树的基础分数尺度，和用户传入的生成温度分别生效。`S842_DF_MATRIX=1` 且满足单段、8 行、7 个节点、rank 256 等形状条件时，才会进入校准矩阵路径。`S842_POLICY=3` 对贪心生效，采样仅在温度 0.5 至 1.0 之间生效。非 Mix 的 Windows 启动路径关闭这层排序。

### 单独验证排序器

使用[纯引擎部署步骤](../DEPLOY.md)准备 Windows Mix，然后独立重启三次。每次选择一种设置，保持同一驱动、窗口、功耗、温度与请求顺序，另开终端跑 `py -3 benchmarks/measure.py --out run-3.jsonl`，每次使用新文件名。`--policy 0` 关闭附加排序，依然保留草稿。若要单独测试采样排序，可用 1。

~~~powershell
py -3 engine.py serve --ctx 32768 --policy 3
py -3 engine.py serve --ctx 32768 --policy 2
py -3 engine.py serve --ctx 32768 --policy 0
~~~

| 历史 s842u1，同一程序 | 额外排序 | B 首遍 | B 热遍 | B 热遍验证步数 | A 混合 |
| --- | --- | ---: | ---: | ---: | ---: |
| win583 | 贪心与采样 | 241.97 | 249.82 | 2,547 | 226.37 |
| win584 | 仅贪心 | 241.14 | 247.89 | 2,563 | 227.10 |
| win585 | 关闭 | 240.87 | 247.23 | 2,572 | 227.20 |

以上是[每种设置各一次启动](../benchmarks/windows-runs.csv)的 token/s。三次共 264 条回复匹配无草稿参考。B 热遍减少了 25 个验证步骤，A 混合题略慢。公开源码版使用更新的执行路径，照上面的命令可以测量排序开关在本机上的影响。详见 [U72 离线拟合](../calibration/README.md)。

## 平台共用的设置

- [arc/base.json](../arc/base.json) 保存完整参数。TP2 分摊模型权重，以主机中转通信，单槽位，INT8-v4 KV，关闭前缀复用。保留通信检查、重试与负载保护。上下文上限与 KV 池长度同步。
- 预填充分块 2,560，MoE 走 W4A8、稠密运算走 W8A8-row，使用 ESIMD 和 BF16 通信。逐步解码的 MoE 走 W4A16。这里的 W 和 A 分别指权重与激活的位宽。
- [arc/hardware.py](../arc/hardware.py) 清理可能影响实验的继承开关，按 PCI 总线筛选再复核两张卡。[arc/native.py](../arc/native.py) 应用平台配置、管理推理子进程和双卡占用。服务只绑定回环，网页与密钥网关不会参与纯引擎测速。

## Windows 的增量改动

| 路径 | 代码与关键开关 | 复查要点 |
| --- | --- | --- |
| 主机读取与预填充 | [row_reader.cpp](../windows/src/src/b-line/src/model/row_reader.cpp)、[panel367.cpp](../windows/src/night322/src/panel367.cpp)，PLE 缓存 192 MiB，6 个读取线程，`S842_QKV_PANEL=23` | 本地历史启动器还有提前读文件的功能。公开版不依赖它，冷启动、预热与模型解码要分开计时 |
| 页表与验证图 | [model.cpp](../windows/src/night282/src/step293/model.cpp)，`S842_KV_FORWARD=1`、`S842_CAND_GRAPH=1` | 单槽预传 KV 页表，`--kv-lend off`，把候选计算录入验证图。不要单独启用预传后改成借页或多槽 |
| 选择和搬运 | [batch_engine.cpp](../windows/src/sprint616/src/step827/batch_engine.cpp)，`S842_HOST_ROWS=2`。另见[草稿传输](../windows/src/sprint616/src/step827/dflash.cpp) | 限制主机端参与排序的行，保留并列项，合并分支状态搬运。检查输出 SHA-256 与验证步数 |
| 驱动和编译 | [构建任务](../windows/targets.json)、[设备映像打包](../windows/tools/bundle.py)、[完整配置](../windows/profiles/verified250.json) | DG2 AOT 使用与驱动匹配的编译后端，记录实际选用的编译器。换驱动时复核构建和输出 |

[win647 至 win650](../benchmarks/windows-runs.csv) 按旧、新、新、旧交错。B 热遍每轮都是 2,547 个验证步骤，平均步时由约 14.58 ms 降至 14.21 ms，合并吞吐 248.13 → 254.71。A 从 225.26 降至 221.41。这个对照同时改变多处执行路径，不能把整组差值归给任意一个开关。

## Linux 的 S842 链路

[overlays.json](../linux/overlays.json) 指定 5 个替换单元和 17 个动态库。[overlays.cmake](../linux/overlays.cmake) 保留精度与链接设置。[设备端注意力](../linux/sprint616/src/qa842.cpp)、[GDN](../linux/sprint616/src/gd842.cpp)、[算子](../linux/sprint616/src/op842.cpp) 是 S842 的主要入口。启动器按清单顺序为推理子进程设置 `LD_PRELOAD`。不要给整个登录环境设置它。

[Linux S720 和 S842 的对照](../benchmarks/linux-metrics.csv)显示，复验 B 提升 2.66%，A 提升 1.77%。这是历史 Linux 主机的测量。当前源码的 Linux 版本仍需要在双卡环境完整编译和运行。Windows 专有参数和 U72 排序表没有移植到该 Linux 路径。
