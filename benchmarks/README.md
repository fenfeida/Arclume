# 双 A770 实测与复验

[测试参数、测量口径与外部参考](METHODS.md) · [全部数值汇总 JSON](summary.json) · [历史 Linux](linux-metrics.csv) · [历史 Windows](windows-requests.csv) · [排序开关与交错复验](windows-runs.csv)

## Windows 纯引擎复测

Windows 11 x64，双 Intel Arc A770 16 GB，32 GB 内存，驱动 32.0.101.9261。Qwen4-35B-A3B B-Line INT4、Mix DFlash2、TP2、单槽、6 个线程、INT8-v4 KV、前缀复用关闭。直接调用 engine.py 启动的原生服务。使用本仓库此前构建的 arclume.exe，SHA-256 与 [windows-from-source.json](windows-from-source.json) 相同。此次更改启动和测量路径，未重新编译推理内核。

### 短提示和混合输入

每次重新装载引擎，窗口 32K，B → B → A。两次共 176 个请求，逐条比对正文 SHA-256 全部通过。前两遍计时均为每次 9,216 个输出词元，A 每次 18,957 个计时词元。两次启动的[内核预热和退出检查](native/receipts.json)与测速分开记录。

| 数据 | B 第一遍 | B 第二遍 | A 混合 |
| --- | ---: | ---: | ---: |
| [重启 1](native/windows-01.jsonl) | 235.24 | 250.53 | 214.59 |
| [重启 2](native/windows-02.jsonl) | 230.52 | 250.33 | 211.05 |
| **合并解码 token/s** | **232.86** | **250.43** | **212.81** |
| 含首字 token/s | 213.44 | 229.27 | 168.81 |
| 单条速度中位数 | 236.00 | 272.93 | 244.36 |
| 首字 P50 / P95，ms | 181 / 302 | 178 / 262 | 169 / 2,412 |
| 草稿词元接受率 | 37.34% | 37.34% | 34.44% |

热遍拆分见[首页](../README.md)与 [summary.json](summary.json)。A 的单条峰值 504.45 是 x36 的表格转写。Windows 历史 x36 最高 516.51，Linux 历史 x38 最高 523.01。

### 两轮 Agent 代码任务

[固定源码、工具及提示](agent.py)模拟读取 inventory.py 后修补文件或另写测试。每个上限各跑五对，先修补后写新测试，使用第二个已热机的 32K 实例。两步平均时间为两个请求的 wall_s 之和，不含真实文件访问、外部工具执行或排队。合并速度按第二步总词元和总时长求得。

| 任务与原始数据 | 完整结束 | 每次输出 | 合并解码 | 单次最高 | 逐次均值 ± 样本标准差 | 每步接受 | 两步平均 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [修补，上限 1,536](native/agent-1536.jsonl) | 5/5 | 439 | 467.86 | **490.59** | 468.68 ± 21.78 | 6.42 | 1.70 s |
| [新写，上限 1,536](native/agent-1536.jsonl) | 0/5 | 1,536 | 393.37 | 398.39 | 393.42 ± 5.37 | 5.12 | 4.53 s |
| [修补，上限 4,096](native/agent-4096.jsonl) | 5/5 | 439 | **478.09** | 482.11 | 478.13 ± 4.36 | 6.42 | 1.67 s |
| [新写，上限 4,096](native/agent-4096.jsonl) | 5/5 | 2,445 | **388.57** | 392.03 | 388.58 ± 2.66 | 5.08 | 6.90 s |

1,536 上限下新写任务全部被截断，保留在表中供追溯。4,096 上限下修补的 5 份语法树都与预期一致，新写的 5 份都能被 Python 解析。未运行生成代码，未测测试覆盖率。真实 DSH 使用数据另见[匿名统计](dsh-aggregate.json)与[计算边界](METHODS.md)。

### 纯引擎长台账

新进程装载 262,144 词元窗口，依次发送四种长度的两份不同台账。输入量已包含模板，输出均为 256。历史最佳分段预填充 3,629 token/s 出现在 历史 Windows 256K 的第 19 个非空记录区间。本轮纯引擎最高 3,420 token/s。详见[非空预填充区间](native/prefill.csv)和[逐轮台账](native/ledgers.json)。

| 目标长度 | 有效读入 token/s | 平均首字 s | 平均总耗时 s | 两轮解码 token/s | 平均 | 核验 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32K | 3,025.66 | 10.745 | 11.808 | 234.07 / 246.13 | 240.10 | 6/6 |
| 64K | 3,208.87 | 20.344 | 21.459 | 225.99 / 231.18 | 228.58 | 6/6 |
| 128K | 3,302.54 | 39.611 | 40.851 | 200.15 / 211.18 | 205.66 | 6/6 |
| 256K | 3,215.85 | 81.437 | 83.040 | 150.37 / 168.71 | 159.54 | 6/6 |

各台账均无缓存命中。用于验证容量与固定位置检索，不能代表任意长文任务质量。每次服务退出都检查了 6 个链路计数，错误均为 0，内存池已清空。

## 历史长上下文

每个窗口按 1K = 1,024 个词元计算。每轮使用固定种子的合成中文台账，约 5%、50%、95% 处分别插入核验码。每个长度使用两份不同输入。输入长度含聊天模板，生成上限 256，温度为 0，关闭思考和前缀缓存。核对首行三个八位数、顺序、输出长度、实际输入数量和缓存命中。表中的时间和生成速度是两轮算术平均值，每轮生成速度为 (输出数 − 1) / (总时间 − 首字时间)。

| 平台与版本 | 窗口 | 每次输入 | 每次输出 | 平均首字 s | 平均总耗时 s | 生成 token/s | 核验码 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux S276 | 32K | 32,512 | 256 | 9.061 | 10.315 | 203.4 | 6/6 |
| Linux S276 | 64K | 65,280 | 256 | 18.836 | 20.276 | 177.1 | 6/6 |
| Linux S276 | 128K | 130,816 | 256 | 40.225 | 41.728 | 169.6 | 6/6 |
| Linux S276 | 256K | 261,888 | 256 | 93.073 | 94.933 | 137.1 | 6/6 |
| Windows 250 | 256K | 261,888 | 256 | 83.207 | 84.722 | 168.57 | 6/6 |
| Arclume Windows 源码版 | 128K | 130,816 | 256 | 37.078 | 38.296 | 209.54 | 6/6 |
| Arclume Windows 源码版 | 256K | 261,888 | 256 | 75.734 | 77.197 | 175.07 | 6/6 |

- [Arclume Windows 源码版明细](windows-from-source.json) 与旧版分列。Windows 11 x64，32 GB 内存，双 A770 16 GB，驱动 32.0.101.9261，Mix DFlash2，6 线程。网页启动后 41.3 s 就绪。整个进程加载 256K 窗口，先跑短题及网页交互，再各跑两份 128K、256K 台账。表中的 128K 指使用 128K 容量的输入和输出。四次均无缓存命中，首行完全匹配。停止时 6 路双卡通信检查全部通过，分配池剩余 0。新旧版复验背景负载不同，不能将差值单独归因于引擎改动。
- [Linux 原始汇总](linux-s276-long.csv) 来自早期 **S276**。此组数据不能用来判断 Linux S842 在 256K 的速度。
- [Windows 两轮明细](windows-256k-ledger.json) 来自 Windows `s842capture1`、250 配置、Mix DFlash2、双 A770 16 GB、32 GB 系统内存。两轮分别为 161.626 和 175.517 token/s，均实际生成 256 个词元，两份首行完全一致性检查均通过，缓存命中为 0。测试期间 CPU 另有编译负载。
- [Windows 128K](windows-128k.json) 和 [Windows 256K](windows-256k.json) 是另一项短答检索检查。两次各输出 21 个词元，核验码均全部正确，首字分别为 36.59 s 和 89.56 s。256K 测得整卡专用显存峰值 15,784.94 / 15,521.06 MiB，共享显存峰值 2,862.95 / 1,892.95 MiB。不同计数器峰值可能出现在不同时间，不能直接相加。数据只说明该机在这些输入下能完成任务。

[ledger.py](ledger.py) 与 [ledger.json](ledger.json) 保存生成算法、补齐文本和原始 SHA-256。已逐字节核对两份台账在四种窗口下的八个输入。无需下载额外分词器。

## 历史短提示和混合任务

| 阶段 | Windows 原版 s842u1 | Windows 250 | Linux S842 历史参考 |
| --- | ---: | ---: | ---: |
| Windows B 第一遍 | 240.58 | 245.85 | — |
| Windows B 第二遍 | 248.13 | **254.71** | — |
| Linux B 单次复验 | — | — | 248.27 |
| A 混合题 | 225.26 | 221.41 | **235.43** |

- Windows 依次运行 B、B、A。旧版为 win647 与 win650，250 配置为 win648 与 win649，每版两次重新启动，每次 18 + 18 + 52 个请求，共 352 条。[逐请求记录](windows-requests.csv) 中 352 个答案的 SHA-256 均与同平台关闭草稿后的参考一致。速度按计时词元总数除以对应生成时间总和计算。
- [B 组](b.jsonl) 为短提示，最长 236 个输入词元，每条生成 512 个词元。保留历史计算方法，分子为完整输出数，分母为首段到末段非空文本的时间差。第二遍在已热机进程内重复，Windows 每个版本每遍合计 18,432 个词元。Linux 的 b842b 仅测了一遍，不能据此推算 Linux 冷热差。
- [A 组](a.jsonl) 为混合任务，按输出数减一与首字到请求结束的时间差计算。排除数学短答、低于 16 个输出词元和无可计时生成段的请求。Linux 引用 a842b，窗口 8K。Windows 窗口为 32K。平台间部分输出不同，同题不保证生成路径一致。
- [Linux 汇总](linux-metrics.csv) 和 [逐请求数值](linux-requests.csv) 保留 S720 与 S842 的历史复验。跨平台还存在草稿、驱动与运行环境差异。短提示表现不能外推到混合任务和长输入。网页即时速度采用 (输出数 − 1) / (总时间 − 首字时间)，不会直接等于 B 组历史口径。

## 在完整仓库里复验

以下命令从仓库根目录执行，Linux 使用 python3，Windows 可用 py -3。仅需离线核对时无需显卡或权重。

~~~console
python benchmarks/report.py --check
python benchmarks/report.py
python benchmarks/replay.py
python benchmarks/replay.py --long
python calibration/reproduce.py
~~~

第一条逐项复算并核对公开汇总。第二条打印详细结果。后两条 replay 命令仅复算旧版对照和历史 Windows 台账。

### 真机短题与代码任务

先按[部署清单](../DEPLOY.md)启动 `python engine.py serve --ctx 32768`，等待 READY。保持单客户端。另开一个终端，在第一个实例只执行第一条。然后停止、重新加载相同配置，再执行后三条。结果文件必须是新路径。正式测速前不要发送 smoke 或其他生成请求。

~~~console
python benchmarks/measure.py --out first.jsonl
python benchmarks/measure.py --out second.jsonl
python benchmarks/agent.py --repeat 5 --max-tokens 1536 --out pilot.jsonl
python benchmarks/agent.py --repeat 5 --max-tokens 4096 --out coding.jsonl
~~~

Linux 历史复验分别加载 32K 和 8K。前者运行 `python3 benchmarks/measure.py --order linux --run b --out linux-b.jsonl`，后者运行 `python3 benchmarks/measure.py --order linux --run a --out linux-a.jsonl`。该选项按已存 Linux CSV 中的题型行序回放，组内保留 JSONL 顺序。窗口、驱动、草稿与输出路径的差异都可能改变结果。`windows_no_draft_match` 只对比 Windows 正文，不能直接作为 Linux 正确性判断。只需连通性测试可用 `python benchmarks/replay.py --run b --one`。

### 真机长台账

另启 `python engine.py serve --ctx 262144`。在新终端依次执行下列命令。每条发送两份输入，打印后自动检查实际输入长度、输出、缓存和核验码。更换端口时给客户端和引擎加相同的 `--port`。

~~~console
python benchmarks/ledger.py --ctx 32768
python benchmarks/ledger.py --ctx 65536
python benchmarks/ledger.py --ctx 131072
python benchmarks/ledger.py --ctx 262144
~~~

只想做短答检索时用 `python benchmarks/long_context.py --ctx 262144`。该脚本会先校准输入长度，不计入上述台账。提交数据前请阅读[贡献说明](../CONTRIBUTING.md)。
