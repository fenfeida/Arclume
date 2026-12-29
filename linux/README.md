# Linux x86-64 · 纯引擎

本目录整理自实测 S842 的 Linux 工程。历史双卡数据见[复验记录](https://github.com/fenfeida/Arclume/blob/main/benchmarks/README.md)。本次在 Windows 上检查了 CMake 目标和文件依赖，尚未在 Linux 双 A770 环境重新完成编译与推理。欢迎附上驱动、工具链版本和脱敏测试结果。

## 构建条件

- Linux x86-64，双 A770 16 GB，用户对对应的 `/dev/dri/renderD*` 有读写权限。使用支持 DG2 的 [Intel Compute Runtime](https://github.com/intel/compute-runtime)、Level Zero 加载器和开发头文件，以及 `ocloc`。发行版的包名称可能不同。
- [Intel oneAPI DPC++/C++ 编译器](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler-download.html) 的 `icpx`，支持 SYCL 的 [oneDNN](https://github.com/uxlfoundation/oneDNN) 开发包。可设置 `DNNLROOT` 指向 oneDNN 安装前缀，确保运行时也能找到 `libdnnl.so`。
- CMake 3.28+、Ninja、Bash、Python 3.11+。在不含空格或冒号的本地文件系统目录构建。建议 32 GB 以上系统内存和充足的交换空间。

## 从仓库根目录启动

```bash
source /opt/intel/oneapi/setvars.sh
command -v icpx ocloc cmake ninja
python3 engine.py build --jobs 2
python3 engine.py models
python3 engine.py doctor
python3 engine.py serve --ctx 32768
```

按实际安装路径修改第一行。在同一终端保持 oneAPI 环境。收到 READY 后，在另一终端运行 `python3 engine.py smoke`。该服务仅监听本机 18089。需要网页和密钥网关时请使用[完整项目的可选组件](https://github.com/fenfeida/Arclume/blob/main/docs/CONSOLE.md)。

在多卡机器上，根据 `doctor` 报告选择实际总线，例如 `export ARCLUME_GPUS=3,7`。总线按十进制填写。若使用现成模型，设置 `ARCLUME_MODELS`，在该路径下准备 `bl-q4` 和 `bl-dblaze`，再运行 `python3 engine.py models --verify`。目录说明见[部署清单](../DEPLOY.md)。

## 构建结构和排查

- [build.sh](build.sh) 从 `src/b-line` 配置 Ninja，生成 `linux/build`。可设置 `python3 engine.py build --jobs 1` 减少并发。更新代码或从网页构建切换时请重新运行构建命令。
- [overlays.json](overlays.json) 保留 S842 启动链的 5 个替换编译单元和 17 个共享库。[overlays.cmake](overlays.cmake) 将它们加入构建。启动器只给推理子进程按清单顺序设置 `LD_PRELOAD`，不要将这些库全局导出。
- 输出包括 `xenithium-server`、`devices`及 17 个共享库。仅完整仓库的网页构建会增加 `arclume-count`。缺少设备时检查 Level Zero、设备访问权限和内核驱动。缺库时先在同一终端加载 oneAPI 环境，再检查 `ldd linux/build/xenithium-server` 的输出。请使用普通用户启动服务。
- 启动器尽可能读取 sysfs 和 hwmon 传感器。缺少整卡显存计数器时尝试用本进程的 DRM fdinfo 统计驻留量。缺失读数会留空。用户须自行确认显卡空闲并查看散热情况。
- [性能复验脚本](https://github.com/fenfeida/Arclume/tree/main/benchmarks)位于完整仓库。历史 S842 的 B 组使用 32K，A 组使用 8K。Linux 长台账数据属于 S276。
