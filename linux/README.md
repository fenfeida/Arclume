# Linux 构建与运行

本目录整理自实测 S842 的 Linux 工程。历史双卡数据见[复验记录](../benchmarks/README.md)。本次在 Windows 上检查了 CMake 目标和文件依赖，尚未在 Linux 双 A770 环境重新完成编译与推理。欢迎附上驱动、工具链版本和脱敏测试结果。

## 构建条件

- Linux x86-64，双 A770 16 GB，用户对对应的 `/dev/dri/renderD*` 有读写权限。使用支持 DG2 的 [Intel Compute Runtime](https://github.com/intel/compute-runtime)、Level Zero 加载器和开发头文件，以及 `ocloc`。发行版的包名称可能不同。
- [Intel oneAPI DPC++/C++ 编译器](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler-download.html) 的 `icpx`，支持 SYCL 的 [oneDNN](https://github.com/uxlfoundation/oneDNN) 开发包。可设置 `DNNLROOT` 指向 oneDNN 安装前缀，确保运行时也能找到 `libdnnl.so`。
- CMake 3.28+、Ninja、Bash、Python 3.11+。在不含空格或冒号的本地文件系统目录构建。建议 32 GB 以上系统内存和充足的交换空间。

## 从仓库根目录启动

```bash
source /opt/intel/oneapi/setvars.sh
command -v icpx ocloc cmake ninja
python3 arclume.py build --jobs 2
python3 arclume.py models
python3 arclume.py doctor
python3 arclume.py web --open
```

如果 oneAPI 安装在其他目录，替换首行路径。也可加载环境后用 `bash start.sh` 自动构建并在网页中下载模型。没有桌面环境时省略 `--open`，或改为 `python3 arclume.py serve --ctx 32768`。控制台和原生引擎只绑定本机回环地址。带密钥的 API 默认在 `127.0.0.1:18090`，首次启用局域网 HTTPS 需要 OpenSSL 3。详见 [Harness 和 API 接入](../docs/API.md)。

在多卡机器上，根据 `doctor` 报告选择实际总线，例如 `export ARCLUME_GPUS=3,7`。总线按十进制填写。若使用现成模型，设置 `ARCLUME_MODELS`，在该路径下准备 `bl-q4` 和 `bl-dblaze`，再运行 `python3 arclume.py models --verify`。目录说明见[首页](../README.md)。

## 构建结构和排查

- [build.sh](build.sh) 从 `src/b-line` 配置 Ninja，生成 `linux/build`。可设置 `ARCLUME_JOBS=1 bash linux/build.sh` 减少并发。启动脚本仅在缺少主程序或设备枚举器时构建，更新代码后请显式运行构建命令。
- [overlays.json](overlays.json) 保留 S842 启动链的 5 个替换编译单元和 17 个共享库。[overlays.cmake](overlays.cmake) 将它们加入构建。启动器只给推理子进程按清单顺序设置 `LD_PRELOAD`，不要将这些库全局导出。
- 输出包括 `xenithium-server`、`devices`、用于预览对话长度的 `arclume-count` 及共享库。缺少设备时检查 Level Zero、设备访问权限和内核驱动。缺库时先在同一终端加载 oneAPI 环境，再检查 `ldd linux/build/xenithium-server` 的输出。请勿用 root 启动网页。
- 页面尽可能读取 sysfs 和 hwmon 传感器。缺少整卡显存计数器时尝试用本进程的 DRM fdinfo 统计驻留量。缺失读数会留空。用户须自行确认显卡空闲并查看散热情况。
- 先完成 `python3 benchmarks/replay.py --run b --one`，再按[复验说明](../benchmarks/README.md)切换长窗口。历史长上下文记录来自 S276，复验结果需另记版本、草稿和窗口。
