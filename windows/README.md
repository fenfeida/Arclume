# Windows x64 · 纯引擎

从源码根目录启动。核心服务仅开放本机回环端口 18089。[部署清单与客户端示例](../DEPLOY.md)适用于独立源码包和完整仓库。

## 先决条件

- Windows x64，支持 AVX2 的 CPU，双 Intel Arc A770 16 GB。先安装兼容两张显卡的 [Intel 显卡驱动](https://www.intel.com/content/www/us/en/download-center/home.html)。历史参考机使用 32.0.101.9261。实际 AOT 编译结果会受驱动和系统环境影响。
- [Python 3.11+ x64](https://www.python.org/downloads/windows/)，确保 `py -3` 或 `python` 可用，终端可运行 `tar.exe` 且能解压 zstd 压缩的 tar。建议使用近期 Windows 11。
- [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2022)，安装「使用 C++ 的桌面开发」、MSVC x64/x86 工具、Windows SDK。构建会用 vswhere 查找 Visual Studio 并进入 x64 环境。
- 首次安装需要访问 Intel 软件仓库、GitHub 原始文件和 Hugging Face。先阅读[来源和许可](../THIRD_PARTY.md)。如使用网络代理，按 Python 的标准环境变量配置。没有运行时 CDN 依赖。

## 分步执行

以下命令在 PowerShell 中执行。也可用 `python` 替代 `py -3`。

```powershell
py -3 engine.py setup
py -3 engine.py build --jobs 2
py -3 engine.py models
py -3 engine.py doctor
py -3 engine.py serve --ctx 32768
```

1. `setup` 读取 [oneapi-lock.json](tools/oneapi-lock.json)，下载约 632 MiB 的 14 个 Intel 软件包和一个显卡监控头文件。检查 SHA-256 后本地展开到 `windows/tools/oneapi`，下载缓存位于 `windows/tools/packages`。仅改变构建及运行子进程环境。
2. `build` 构建双卡枚举器、温度采样器和 143 个主机编译单元。随后将含 SYCL 内核的单元逐个编译为 DG2 设备代码并链接为 `windows/runtime/arclume.exe`。检测到配套的 Intel 驱动组件时，两个内核会使用该驱动附带的编译后端。初次全量编译可能超过一小时，部分大内核会长时间没有新行。请避免同时多次启动构建。
3. `models` 选择主模型和 Mix DFlash2。若已有下载，可先将 `$env:ARCLUME_MODELS` 设为模型子文件夹所在的父目录，再使用 `py -3 engine.py models --verify`。尽量在空闲时做全量校验。
4. `doctor` 核验可执行文件、权重大小和设备。多卡时按实际总线设置 `$env:ARCLUME_GPUS='3,7'`，重新运行 doctor。确认只选中了要使用的两张卡。
5. `serve` 使用 Windows 250 配置与 Mix 草稿。等待 READY 后另开终端执行 `py -3 engine.py smoke`。要检查实际参数，执行 `py -3 engine.py plan --ctx 131072`，再将计划命令中的 plan 改为 serve 启动 128K 服务。

有完整仓库时，另可用 [Start.cmd 启动网页管理台](https://github.com/fenfeida/Arclume/blob/main/docs/CONSOLE.md)。纯引擎构建会跳过网页预览计数器。仅需推理时不要求有 Start.cmd。

## 构建复核

在 Windows 11、两张 A770 16 GB、Intel 驱动 32.0.101.9261 上，用 Intel 2026.2.1 和本仓库源码完成了 143 个编译单元和 83 个设备构建任务，含 62 个带内核的设备映像。链接器报告 LNK4078，涉及重复的 SYCL offload 节属性。保留该警告供复查。本机可加载、生成，见[复验说明](https://github.com/fenfeida/Arclume/blob/main/benchmarks/README.md)。如换驱动后出现加载失败或结果差异，请保留编译日志和硬件版本。

## 排查

- **下载中断**　重新运行相同命令，下载器会尝试续传。如果校验失败，先把提示的异常文件移到其他目录，再重试。避免两个实例同时向同一模型目录下载。
- **编译失败**　查看 `windows/logs` 里对应单元的日志。内存紧张时尝试 `--jobs 1`。中断后可重跑 `build` 使用已有单元。切换工具链、更新驱动或改动公共头文件后，退出服务并把 `windows/build` 移到另一个空位置，再显式运行 `build` 做全量重建。
- **设备检测失败**　确认两张显卡都能使用 Intel Level Zero，两个设备 ID 均为 `56a0`，且所选总线无重复。进程在启动前后分别复核卡号。支持的机器无需管理员权限。
- **温度或显存异常**　采样来自 Intel Graphics Control Library 和 Windows 显存计数器，功耗为能量差值估算。专用显存包括其他程序的占用。温度不可读、卡上已有较大显存占用或温度过高时会拒绝启动。检查驱动、退出占用双卡的程序，待温度正常再试。
- **加载或端口冲突**　查看仓库根目录 `.local/engine-*.log` 的末尾。程序不会接管已有的推理进程。必要时使用 `--port` 选择空闲端口。停止服务后等待两卡释放。

[部署参数](../DEPLOY.md) · [模型权重清单](../models.lock.json) · [Windows 配置](profiles/verified250.json)
