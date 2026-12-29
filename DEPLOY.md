# 纯引擎部署清单 · Headless deployment

给负责部署的用户或 AI。工作目录是解压后的 `Arclume/` 或完整仓库根目录。只使用当前平台的源码。两种发行包都保留模型下载器、选卡、温度检查、进程锁和本地 OpenAI 兼容推理，不加载管理台、密钥网关或网页设置。Python 启动器仅用标准库。

**运行边界**　需要两张 Intel Arc A770 16 GB（`8086:56a0`）、x86-64 AVX2、Python 3.11+、Intel GPU 驱动和 Level Zero。建议 32 GB 以上内存和 60 GiB 以上可用 SSD。双卡 TP2，一个请求槽。模型需单独下载。若设备不匹配、正在工作或端口被占用，请先报告原因，保留其他服务。不要自动结束进程、关闭硬件保护或更改驱动和防火墙。

## 1　先看计划，再构建

`plan` 输出可解析 JSON，包含目标模型 revision、窗口、线程数、程序参数和生效的配置变量，不探测设备、不下载、不启动服务。它不会列出继承的系统环境。实际总线由 `doctor` 和启动时的二次枚举确认。`plan` 可能包含本地路径，分享前请脱敏。

### Linux x86-64

安装 icpx、oneDNN SYCL、Level Zero、ocloc、CMake 3.28+、Ninja。构建目录避免空格或冒号，确认当前用户有 render 节点权限。按实际路径加载 oneAPI 环境。

~~~bash
source /opt/intel/oneapi/setvars.sh
python3 engine.py plan
python3 engine.py build --jobs 2
python3 engine.py models
python3 engine.py doctor
python3 engine.py serve --ctx 32768
~~~

### Windows x64

安装 Visual Studio 2022 C++ 桌面工具、Windows SDK 和支持 zstd 的 tar.exe。PowerShell 中可用 `python` 替换 `py -3`。`setup` 下载锁定版本的工具链，不注册为系统编译器。

~~~powershell
py -3 engine.py plan
py -3 engine.py setup
py -3 engine.py build --jobs 2
py -3 engine.py models
py -3 engine.py doctor
py -3 engine.py serve --ctx 32768
~~~

每一步检查退出码，失败时停止。构建可能超过一小时。已有模型请先指定模型父目录，对同一草稿执行 `models --verify`，无需重新下载。`doctor` 核对文件大小和设备，完整 SHA-256 由 `models` 或 `models --verify` 检查。

## 2　等到 READY 再发请求

等待标准输出出现 `READY http://127.0.0.1:18089/v1`。先开第二个终端，在同一目录执行 `python3 engine.py smoke` 或 `py -3 engine.py smoke`。成功返回 JSON，检查 `ok`、`usage.completion_tokens` 和答案，算术例题应答 5。该检查发送真实请求，正式冷启动复验前须重启。

~~~json
{
  "base_url": "http://127.0.0.1:18089/v1",
  "model": "qwen4-35b-a3b",
  "endpoint": "/chat/completions",
  "stream": true,
  "max_concurrency": 1
}
~~~

`GET /v1/models` 只用于发现模型。可用任意支持 Chat Completions 的客户端，若 SDK 要求填写 api_key，本机原生端口可填占位值 `local`。该端口仅监听回环，没有认证。切勿直接转发到局域网。需要 HTTPS、密钥或思考档位时使用[完整仓库的 API 指南](https://github.com/fenfeida/Arclume/blob/main/docs/API.md)。

~~~python
import json
from urllib.request import Request, urlopen

request = Request("http://127.0.0.1:18089/v1/chat/completions",
                  data=json.dumps({
                      "model": "qwen4-35b-a3b",
                      "messages": [{"role": "user", "content": "Write a Python queue."}],
                      "temperature": 0, "max_tokens": 512,
                      "chat_template_kwargs": {"enable_thinking": False}
                  }).encode(), headers={"Content-Type": "application/json"})
with urlopen(request, timeout=180) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
~~~

## 3　复用权重与变更参数

| 需要 | 做法 |
| --- | --- |
| 已下载权重 | 设置 `ARCLUME_MODELS` 为父目录，或每次加 `--models-dir PATH`。默认 `models/bl-q4` 加一个草稿目录。文件名、大小、SHA-256 和固定提交见 [models.lock.json](models.lock.json) |
| 切换草稿 | Windows 默认 `--draft mix` 对应 `bl-mix`，Linux 默认 `--draft dblaze` 对应 `bl-dblaze`。`models --draft both` 可预下载二者。切换后给 models、doctor、plan、serve 指定同一草稿 |
| 有多张 A770 | `doctor` 输出十进制总线号。选择两张空闲卡，给 doctor、plan、serve 加同样的 `--gpus`，例如 `--gpus 3,7`。也可设置 `ARCLUME_GPUS`。这些数字是示例，不是 GPU 序号 |
| 长上下文 | `--ctx` 接受 4096、8192、16384、32768、65536、131072、262144。预算包含模板、历史、工具、思考与回答。256K 下预留 256 个输出词元时，最多容纳 261,888 个输入词元 |
| 线程和端口 | `--threads 6`，范围 2 至 32。`--port 18089`，自定义时给 smoke 和回放程序同步修改 |
| 草稿树消融 | Windows Mix 的 `plan` 和 `serve` 支持 `--policy 0/1/2/3`，依次为关闭额外排序、只对采样、只对贪心、两者均用。0 仍保留推测解码 |
| 安全退出 | 在 serve 的终端按 Ctrl+C。等待程序退出后再使用双卡。载入或退出异常先查看 `.local/engine-*.log`，不要上传整份运行日志 |

## For an automated installer

Start at the extracted root. Use Python 3.11+ with the standard library. Run `engine.py plan` first. Run `setup` on Windows only, then `build`, `models` and `doctor` using the platform commands above. Fail on a nonzero exit code. Do not guess PCI buses. Start `serve` in the foreground, wait for the exact READY URL, then call `smoke` in a separate process. Keep the process alive for the client. Do not expose port 18089 or start any web service. See the [benchmark protocol](https://github.com/fenfeida/Arclume/blob/main/benchmarks/README.md) before measuring performance.
