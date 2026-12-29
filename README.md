# 弧光 · Arclume

**两张 Intel Arc A770 16 GB，跑一个 Qwen4-35B-A3B INT4。** Linux 与 Windows 各有独立的纯引擎源码包。网页管理台和带密钥的 API 网关按需安装。

[![Windows 双 A770 实测，分段预填充最高 3,629 token/s，单次代码修补 490.59 token/s，实测 256K 总容量](docs/performance.svg)](benchmarks/README.md)

[完整实测](benchmarks/README.md) · [Linux 源码包](https://github.com/fenfeida/Arclume/releases/download/v0.1.0/Arclume-linux-source.zip) · [Windows 源码包](https://github.com/fenfeida/Arclume/releases/download/v0.1.0/Arclume-windows-source.zip) · [AI 部署清单](DEPLOY.md) · [优化细节](docs/OPTIMIZATIONS.md) · [可选网页](docs/CONSOLE.md)

## 双 A770 能跑多快

| 实测场景 | 结果 | 量了什么 |
| --- | ---: | --- |
| [长文预填充](benchmarks/native/prefill.csv) | **3,629 token/s** | Windows 历史分段峰值，15 次调用共 38,400 词元。这次纯引擎峰值 3,420 |
| [工具调用后修补 Python](benchmarks/native/agent-1536.jsonl) | **490.59 token/s** | 单次最高。改一个比较符、返回完整文件，439 个输出词元，语法树匹配。主要是复写已有代码 |
| [结构化转换](benchmarks/native/windows-01.jsonl) | **504.45 token/s** | 本次混合题 x36，按原顺序转 CSV。历史 Windows 单条最高 [516.51](benchmarks/windows-requests.csv)，Linux S842 [523.01](benchmarks/linux-requests.csv) |
| [本机 DSH 实际任务](benchmarks/dsh-aggregate.json) | **约 408 token/s** | 思考流连续一秒的重新分词估计，347 个完整区间里 1 个超过 400。23 条完整回复合并 **231.70**，单条最高 **379.14** |
| [上下文容量](benchmarks/native/ledgers.json) | **256K** | 261,888 输入 + 256 输出。四档长度共 8 份台账，24/24 个核验码顺序正确，缓存命中 0 |

### 常规任务的实际速度

下表为本次 Windows 纯引擎复测。两次独立启动，32K 窗口，TP2，单请求，6 线程，Mix DFlash2。解码列扣除首字等待，端到端列包含首字。输入提示长度与窗口上限分开记录。

| 任务 | 样本 | 解码 token/s | 含首字 token/s |
| --- | ---: | ---: | ---: |
| B 短题首遍 | 36 | 232.86 | 213.44 |
| **B 短题热遍** | **36** | **250.43** | **229.27** |
| A 混合任务 | 104，计速 102 | 212.81 | 168.81 |
| 对话，贪心 / 温度 0.6 | 热遍各 6 | 218.51 / 217.05 | 201.95 / 201.51 |
| 写代码，贪心 / 温度 0.6 | 热遍各 6 | 338.40 / 340.54 | 301.93 / 305.74 |
| 数学 / 故事，温度 0.6 | 热遍各 6 | 371.91 / 161.43 | 317.21 / 153.37 |
| 工具读取后修补文件 | 同题 5 次 | **478.09** | 360.97 |
| 工具读取后从头写单测 | 同题 5 次 | **388.57** | 372.77 |

标准请求 **176/176** 与同平台无草稿参考的正文 SHA-256 一致。工具任务用 4,096 输出上限，表中只计第二次模型请求。两步请求平均合计分别为 **1.67 秒**和 **6.90 秒**。修补题验证目标语法树，新单测只检查语法，未执行模型生成的代码。

### 长文读入与生成

同一个 256K 实例从短到长，每档各跑两份不同内容。有效读入速度为输入词元总数除以首字等待总时间，包含客户端和调度开销。

| 输入 + 输出 | 有效读入 token/s | 平均首字 | 平均总耗时 | 解码 token/s | 检索 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32,512 + 256 | 3,026 | 10.75 s | 11.81 s | 240.10 | 6/6 |
| 65,280 + 256 | 3,209 | 20.34 s | 21.46 s | 228.58 | 6/6 |
| 130,816 + 256 | 3,303 | 39.61 s | 40.85 s | 205.66 | 6/6 |
| 261,888 + 256 | 3,216 | 81.44 s | 83.04 s | 159.54 | 6/6 |

### 之前的版本对照

| 历史引擎 | B 首遍 | B 热遍 | A 混合 | 窗口和说明 |
| --- | ---: | ---: | ---: | --- |
| Windows s842u1 | 240.58 | 248.13 | 225.26 | B、A 均为 32K |
| Windows 250 | 245.85 | **254.71** | 221.41 | 热遍提升 2.65%，混合题下降 1.71% |
| Linux S842 | **248.27**（单次 B 复验） | — | **235.43** | B 用 32K，A 用 8K。两平台草稿、生成内容和环境不同 |

历史 Windows 源码版 128K 和 256K 分别为 209.54 和 175.07 token/s。原始 Linux 32K 至 256K 长台账来自更早的 S276。当前 Linux 整理版完成了离线检查，仍待 Linux 双 A770 实机重新编译和推理。

[完整结果与逐条数据](benchmarks/README.md) · [测试参数和公式](benchmarks/METHODS.md) · [机器可读汇总](benchmarks/summary.json) · [离线复算脚本](benchmarks/report.py)

## 先部署纯推理引擎

两个源码包只包含本平台的构建与运行组件。**需要自己编译，权重另下**。使用兼容驱动、支持 AVX2 的 x86-64 处理器和 Python 3.11+。建议 32 GB 系统内存、60 GiB 以上可用 SSD。主模型和一个草稿约 42.21 GiB。支持 4K 至 256K 七档窗口。

| 平台 | 下载 | 需要准备 | 默认草稿 |
| --- | --- | --- | --- |
| Linux x86-64 | [纯引擎源码 ZIP](https://github.com/fenfeida/Arclume/releases/download/v0.1.0/Arclume-linux-source.zip) | [oneAPI、oneDNN、Level Zero、ocloc、CMake、Ninja](linux/README.md) | DBlaze-FT |
| Windows x64 | [纯引擎源码 ZIP](https://github.com/fenfeida/Arclume/releases/download/v0.1.0/Arclume-windows-source.zip) | [VS 2022 C++、Windows SDK](windows/README.md)，Intel 工具由 setup 准备 | Mix DFlash2 |

[发行说明及校验值](https://github.com/fenfeida/Arclume/releases/tag/v0.1.0) · [模型下载、校验和复用](docs/MODELS.md) · [可直接交给其他 AI 的部署步骤](DEPLOY.md)

### Linux

~~~bash
source /opt/intel/oneapi/setvars.sh
python3 engine.py build
python3 engine.py models
python3 engine.py doctor
python3 engine.py serve --ctx 32768
~~~

### Windows

~~~powershell
py -3 engine.py setup
py -3 engine.py build
py -3 engine.py models
py -3 engine.py doctor
py -3 engine.py serve --ctx 32768
~~~

在解压后的根目录逐步执行。超过两张 A770 时，按 `doctor` 显示的实际十进制 PCI 总线给 doctor 和 serve 加相同的 `--gpus`。看到 `READY` 后，另开终端执行 `python3 engine.py smoke` 或 `py -3 engine.py smoke`。OpenAI 兼容地址为 `http://127.0.0.1:18089/v1`，模型名 `qwen4-35b-a3b`。仅限本机，无认证，勿直接暴露到局域网。用 Ctrl+C 释放双卡。

## 哪些优化可以复刻

引擎基于 Xenithium / B-Line。共用 TP2、INT8-v4 KV、分块预填充和树形推测解码。Linux 保留 S842 的 5 个替换编译单元与 17 个共享库。Windows 另做了页表预传、候选计算录图、候选筛选和分支搬运优化。

**我们为贪心和采样分别拟合了草稿候选排序器。** 本地没有改写主模型与草稿神经网络权重。用 72 条独立合成提示生成 36,668 个分类样本，拟合出的 6 × 32 个系数已编入 Windows 内核。下载固定权重就能使用。需要研究该方法时，可在 CPU 上从公开特征重新拟合。

- [逐项优化、源码位置和消融结果](docs/OPTIMIZATIONS.md)
- [U72 数据、192 个系数与 CPU 复现](calibration/README.md)
- [实测配置与复验命令](benchmarks/README.md)

## 可选网页管理台与 API

[下载完整项目](https://github.com/fenfeida/Arclume/archive/refs/tags/v0.1.0.zip)，或 `git clone https://github.com/fenfeida/Arclume.git`。Windows 双击 `Start.cmd`，Linux 加载 oneAPI 后运行 `bash start.sh`。管理台支持模型校验、调参、显卡监测、多轮对话、实时上下文与解码读数。需要 DeepSeek Harness、思考档位、本机密钥或局域网 HTTPS 时使用完整项目的网关。

[网页使用说明](docs/CONSOLE.md) · [API 和 Harness](docs/API.md) · [示例客户端](examples/harness/README.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/console-dark.png">
  <img alt="弧光可选网页管理台" src="docs/console.png">
</picture>

## 源码与许可

[Linux](linux/) 和 [Windows](windows/) 各自维护引擎源码。[arc/](arc/) 共用下载、硬件和生命周期管理。[web/](web/) 存放可选界面。[构建与验证](CONTRIBUTING.md)列出离线检查和单平台打包命令。

沿用 [Apache License 2.0](LICENSE)。第三方文件遵循各自许可，见 [NOTICE](NOTICE) 和 [来源与变更](THIRD_PARTY.md)。不分发模型权重、厂商工具链、驱动、本地凭据和真实对话。
