<p align="center"><img src="web/mark.svg" width="76" alt="Arclume"></p>
<h1 align="center">弧光 · Arclume</h1>
<p align="center">专为两张 Intel Arc A770 16 GB 设计的 Qwen4 文本推理引擎与本地控制台</p>
<p align="center"><a href="windows/README.md">Windows</a>　·　<a href="linux/README.md">Linux</a>　·　<a href="docs/API.md">API 接入</a>　·　<a href="benchmarks/README.md">实测与复验</a>　·　<a href="THIRD_PARTY.md">来源与许可</a></p>

Arclume 基于 Xenithium / B-Line 和 S842 系列优化。两张卡以 TP2 共同运行一个 Qwen4-35B-A3B INT4 实例，使用推测解码、INT8 KV 缓存和单请求队列。支持 4K、8K、16K、32K、64K、128K、256K 窗口。支持本机及可信局域网的纯文本客户端，共用一个推理槽位。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/console-dark.png">
  <img alt="弧光本地控制台，双 A770 加载 256K 窗口" src="docs/console.png">
</picture>

[浅色](docs/console.png) · [深色](docs/console-dark.png) · [窄屏](docs/console-narrow.png)　· [生成中](docs/streaming.png)　实机截图展示了两轮对话、词元占用和解码速度。

## 先确认硬件

- 两张 **Intel Arc A770 16 GB**，设备 ID 为 `8086:56a0`，都能被 Level Zero 枚举。需要支持 AVX2 的 x86-64 处理器。建议 32 GB 或更多系统内存、SSD 和至少 60 GiB 可用空间。显卡连接方式、驱动和系统负载都会影响速度。
- Python 3.11 或更高版本，控制台仅用标准库。安装对应平台的编译工具和 Intel 显卡驱动。初次构建需编译大量 SYCL 内核，请留足时间。
- 在短路径下解压或检出，例如 Windows 的 `C:\Arclume` 或 Linux 的 `~/Arclume`。构建目录应可写。Linux 的动态库路径不能含空格或冒号。
- 双卡空闲时启动。若检测到超过两张符合条件的卡，需用 `--gpus` 指定两条 **十进制 PCI 总线号**。程序先枚举再复核选择。不会自动关闭其他占用显卡的程序。

## 首次启动

**[Windows x64](windows/README.md)**　安装 Python、Visual Studio 2022 C++ 桌面开发工具和 Windows SDK 后双击 `Start.cmd`。首次启动会下载锁定版本的编译器组件、编译引擎并打开网页。

**[Linux x86-64](linux/README.md)**　安装 Intel oneAPI、oneDNN、Level Zero、CMake 和 Ninja，加载环境后执行 `bash start.sh`。Linux 目录来自 S842 历史工程，当前整理版已检查构建图，仍待在 Linux 双卡主机上完整编译和复测。

1. 打开 [本机控制台](http://127.0.0.1:17842/)，选择「下载并校验」。主模型和一个平台默认草稿合计约 42.21 GiB。也可以先按下文复用现有文件。
2. 确认两张显卡和模型已就绪，保持默认 32K 或选择需要的窗口，保存参数并启动引擎。首次加载需预热。
3. 在网页发送短问题，观察首字延迟、生成速度、草稿接受率和两张卡的状态。网页只统计从本页提交的请求。切换窗口和线程数须停止后重新启动，采样参数影响下次网页请求。
4. 使用「停止引擎」释放资源。关闭浏览器标签页会保留服务。用终端的 Ctrl+C 退出控制台。设置与诊断日志保存在本地 `.local/`。

## 多轮对话与实时读数

- **继续对话**　点击发送或按 Ctrl + Enter，Enter 换行。新问题连同本页的完整问答历史按原角色提交。每个浏览器标签页有独立的会话，使用 sessionStorage 保留已完成的轮次，刷新后可继续。点击「新对话」可清空当前页。浏览器存储空间不足时仅在当前页面内保留。服务端的统计列表不保存问题和回答。
- **输入时**　停顿片刻后，CPU 分词组件使用与引擎相同的 Qwen4 模板、分词器和关闭思考配置，计算完整输入，包括历史、模板和草稿。输入与输出共用同一个窗口。预留的输出上限另行计算，不计入当前用量。容量不足会提示超出多少词元，程序不会自动删除旧消息。
- **生成时**　上方显示本轮输入加已生成的词元数。控制台在收到流式文本时约每 200 ms 采样一次推理进程的真实词元计数，以最近约 1 秒的增量计算解码速度。请求过短、计数器不可用或检测到并发请求干扰时，部分读数暂时显示为横线。
- **结束后**　以推理接口的 usage 核对本轮总量。均速按 (输出词元数 − 1) / (请求结束时间 − 首字时间) 计算，首字耗时另列。占用表示本轮实际使用的上下文，不代表空闲时仍驻留的 KV 显存。下轮会重新套用模板并分词，数字可能略有变化。
- **操作**　右上角可展开对话，Esc 返回。按「停止生成」可中断回答，原问题退回输入框，未完成的问答不带入下一轮。长文本预填充时，引擎可能需要等到下一次流式写入才释放请求。
- **本地接口**　控制台的 `/api/chat` 接受交替的 user 与 assistant 文本消息数组 `messages`，最后一条为 user，兼容旧版 `prompt`。流式响应依次包含文字增量、过程读数和最后的统计。对外部应用请使用下文的 OpenAI 兼容接口。

## 模型与命令行

以下命令从仓库根目录执行。Linux 将 `python` 换成 `python3`。Windows 默认使用 Mix DFlash2，Linux 默认使用 DBlaze。其他组合需要自行复验。

```console
python arclume.py models
python arclume.py models --verify
python arclume.py doctor
python arclume.py web --open
```

下载使用 [models.lock.json](models.lock.json) 中的提交、文件大小和 SHA-256。支持断点续传，临时文件以 `.part` 结尾。遇到同名且校验失败的文件会保留原件并报告错误。已有模型放在同一个父目录下，使用环境变量 `ARCLUME_MODELS` 或每次传入 `--models-dir` 指定父目录。默认布局如下。

| 子目录 | 固定来源 | 用途 |
| --- | --- | --- |
| `models/bl-q4/` | [Qwen4-35B-A3B-B-Line-int4](https://huggingface.co/nxtlvltech/Qwen4-35B-A3B-B-Line-int4/tree/031439bdcdaacf3a9ff8b741cd2f23fef68917bd) | 两个平台共用的主模型 |
| `models/bl-mix/` | [Mix DFlash2](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-Mix-DFlash2/tree/0ca5ccef413f7f54aa7fd8826435f47b4990c2d1) | Windows 默认草稿 |
| `models/bl-dblaze/` | [DBlaze](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B/tree/4f54d2e66098c7875f8a507e6e45e29dc35318e8) | Linux 默认草稿 |

- `models --draft both` 下载主模型和两个草稿。加 `--verify` 只读校验，`--metadata-only` 跳过权重分片。控制台的就绪判定按文件大小，外部导入的目录建议先做完整校验。
- `python arclume.py doctor --gpus 3,7` 仅示范如何选卡。换成本机实际总线，后续启动时使用同样选项，或设置 `ARCLUME_GPUS`。仅有两张合适显卡时可省略。
- `python arclume.py web --ctx 131072 --open` 以 128K 打开控制台。256K 使用 `--ctx 262144`。可加 `--draft mix` 或 `--draft dblaze` 选择草稿。
- 无需网页时运行 `python arclume.py serve --ctx 32768`。等待 `READY` 后即可调用下方 API。同一对显卡同时使用一种启动方式。
- 控制台、原生端口和带认证的 API 分别使用 `--web-port`、`--port` 和 `--api-port`。控制台与无密钥的原生端口只绑定本机，请勿将它们转发到其他设备。

## 接入 Harness

启动引擎后，点击控制台「API 接入」或打开[接入页](http://127.0.0.1:18090/)，在客户端选择 **OpenAI Compatible**，填写模型 `qwen4-35b-a3b` 和接入页复制的弧光密钥。建议先使用 Chat Completions，最大并发设为 1。

- **本机**　Base URL 为 `http://127.0.0.1:18090/v1`。
- **局域网**　默认关闭。在接入页选择可信网卡的地址与前缀，启用 HTTPS 后，下载局域网接入包。在其他电脑指定包内的服务器证书，并单独输入密钥。共享设置立即生效，重启后保留。
- **验证**　解压接入包并运行 `python connect.py --chat`。详见 [API、证书和防火墙配置](docs/API.md) 和 [客户端说明](examples/harness/README.md)。

### 在 DeepSeek Harness 切换思考等级

打开[思考预设](http://127.0.0.1:18090/thinking)可调整轻快、平衡和深入三组预算与采样参数。保存后从下一次 Chat Completions 请求生效。下载接入包内的 `deepseek-harness.yml`，在 Harness 中按样例添加弧光服务商并选择推理等级。详细映射、预留和参数优先级见 [API 指南](docs/API.md#deepseek-harness-和思考预设)。

## 窗口与速度

这里的 256K 指 **262,144 个词元的总容量**，含聊天模板、输入和生成。留出 256 个生成位置后，可容纳 261,888 个已编码输入词元。网页允许输入长文本，字符数不能直接换算为词元数。长输入会显著增加首字等待时间和内存压力，建议按需要开启。

| 双 A770 实测 | 条件 | 结果 |
| --- | --- | --- |
| Windows 250 配置 | B 组短提示，第二遍，两轮合并 | **254.71 token/s** |
| Linux S842 | 同组短提示的历史参考 | **248.27 token/s** |
| Windows 250 配置 | 256K 台账，两轮各输入 261,888，生成 256 | 平均首字 **83.21 s**，生成 **168.57 token/s**，核验码 6/6 |
| Windows 源码版 | 256K 台账，两轮各输入 261,888，生成 256 | 平均首字 **75.73 s**，生成 **175.07 token/s**，核验码 6/6 |

短提示成绩只适用于对应请求集。混合题、首轮、长上下文和端到端延迟请查看 [复验说明与逐请求数据](benchmarks/README.md)。跨平台的窗口、草稿和输出存在差异。256K 台账是检索与容量测试，不能代表所有长文任务的质量。

## 源码与贡献

[windows/](windows/) 和 [linux/](linux/) 分别保存平台引擎源码及构建入口。共享的 Python 启动器与设备监控在 [arc/](arc/)，静态网页在 [web/](web/)。无需 Node.js 即可使用控制台。提交改动前可在根目录执行以下离线检查。

```console
python -m unittest discover -s tests -v
python benchmarks/replay.py
node --check web/app.js
node --check web/chat.js
node --check web/access.js
node --check web/thinking.js
```

代码沿用 [Apache License 2.0](LICENSE)，第三方文件保留各自许可。请阅读 [NOTICE](NOTICE) 和 [来源与变更](THIRD_PARTY.md)。仓库不包含权重、厂商编译工具、驱动文件和本机生成物。
