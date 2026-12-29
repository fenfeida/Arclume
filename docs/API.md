# 弧光 API 接入

弧光在推理主机上提供 OpenAI 兼容的文本接口。每台客户端只需要自己的 Harness、弧光密钥，以及局域网连接使用的公开证书。模型和 Intel 运行库留在主机。

本指南使用完整仓库中的 `arclume.py`。仅需本机无鉴权的 18089 时，请使用[单平台纯引擎](../DEPLOY.md)。`engine.py serve` 不启动网关，`arclume.py serve` 启动引擎与网关，`arclume.py web` 还会提供管理台。三种方式选择其一。

## 先在主机上操作

1. 按 [Windows](../windows/README.md) 或 [Linux](../linux/README.md) 说明启动控制台，加载模型并等待引擎就绪。点击「API 接入」或进入 [本机接入页](http://127.0.0.1:18090/)。
2. 只在本机使用时，选「本机」并点击「测试连接」。需要共享时，在「局域网共享」填入主机在可信局域网中的 IPv4 地址和前缀，例如 `192.168.1.20/24`。检查网段后点击「开启 HTTPS」。首次签发证书需要命令行可用的 OpenSSL 3 或 Windows 上的 PowerShell 7.4+（`pwsh.exe`）。
3. 局域网连接还要在主机防火墙放行相应的入站 TCP 端口。网页不会修改防火墙。主机上的「测试连接」能检查证书、密钥和模型，跨机连通性须在客户端验证。
4. 切到对应的「本机」或「局域网」标签并下载接入包。将局域网包交给指定的电脑，**通过单独的可信渠道传递密钥**。「复制配置」的内容含有密钥，请勿粘贴到公共聊天、工单或仓库。

| 服务 | 默认地址示例 | 可见范围 |
| --- | --- | --- |
| 网页控制台 | `http://127.0.0.1:17842/` | 仅主机 |
| 接入页 | `http://127.0.0.1:18090/` | 仅主机 |
| 本机 Base URL | `http://127.0.0.1:18090/v1` | 仅主机，要求密钥 |
| 局域网 Base URL | `https://192.168.1.20:18090/v1` | 默认关闭，开启后限制来源网段并要求密钥 |
| 原生推理接口 | `http://127.0.0.1:18089/v1` | 仅主机，未设置认证，供控制台和基准脚本使用 |

主机上的其他本地进程可以访问接入页和原生接口。请在受信任的主机上运行。不要向公网转发任何上述端口。

## 在 Harness 中配置

选择 **OpenAI Compatible / Chat Completions**。Base URL 取自接入包中的 `connection.json`，保留一次 `/v1`。模型名填 `qwen4-35b-a3b`，API Key 使用弧光接入页生成的密钥。客户端使用 `Authorization: Bearer <key>` 请求头。建议将并发设为 1。极长输入可以把超时时间提高至 180 秒以上。

使用 HTTPS 时，将包内的 `arclume.pem` 指定为这个提供方的受信任证书。它是绑定服务器 IP 的自签名终端证书。通过可信渠道获取接入包，可在主机接入页比对 SHA-256 指纹。使用 OpenSSL 时执行 `openssl x509 -in arclume.pem -noout -fingerprint -sha256`。保留 TLS 验证，避免全局修改操作系统的信任列表。

在客户端解压并进入目录，用 Python 3.11+ 运行。脚本只用标准库，交互输入时密钥不回显。

```console
python connect.py
python connect.py --chat
```

第一条读取实际模型和上下文长度，第二条额外发一轮对话。若客户端支持 `OPENAI_BASE_URL`、`OPENAI_API_KEY` 和 `OPENAI_MODEL` 环境变量，将以下 `PROGRAM` 换成可信客户端的启动命令。脚本会先做连接检查，然后只为子进程配置环境变量和证书。部分应用需要在设置里手动指定模型或证书，详见[接入包说明](../examples/harness/README.md)。

```console
python connect.py -- PROGRAM
```

## DeepSeek Harness 和思考预设

在主机的 [思考预设](http://127.0.0.1:18090/thinking) 页面选择一组方案，调整数值后点击「保存并启用」。正在生成的请求继续使用旧配置，之后的新请求读取新配置。三套参数分开保存到 `.local/api/thinking.json`。只有主机能修改预设，同一网关的所有客户端共享当前方案。

| Harness 推理等级 | 发送的 `reasoning_effort` | 轻快 | 平衡（默认） | 深入 |
| --- | --- | ---: | ---: | ---: |
| Off | `none` | 关闭 | 关闭 | 关闭 |
| Low | `low` | 1,024 | 2,048 | 4,096 |
| Medium | `high` | 4,096 | 8,192 | 16,384 |
| High | `xhigh` | 8,192 | 16,384 | 24,576 |

每个数字是单次调用的思考词元上限。模型可以提前结束，多轮工具调用分别计算。菜单名称由 [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/providers.md#reasoning-effort) 映射到 [Qwen4 原生等级](https://huggingface.co/Qwen/Qwen4-35B-A3B#thinking-control)。手动把 Medium 发送成 medium 会与原生 high 合并。保留表中映射即可区分各档。

1. 下载[本机配置样例](http://127.0.0.1:18090/deepseek-local.yml)，或使用接入包内的 `deepseek-harness.yml`。样例不含密钥。可在设置的自定义模型 API 中按模板填写，选择 OpenAI Chat Completions，启用「推理等级」并逐项填写映射。启动器正常加载后即可使用，不需要额外的预算启动脚本。
2. 直接编辑 `cordis.patch.yml` 时请保留其他服务商。已有 `llm-pi-ai` 时只合并 `config.providers.arclume` 并保留原凭据引用。`ARCLUME_API_KEY` 是样例引用，通过 Harness 的设置保存自己的弧光密钥。重置弧光密钥后需在 Harness 更新。模板示例使用 256K 窗口和 32K 最大输出，按主机实际容量调整。局域网仍需按上文配置证书。
3. 在对话框下方选择 **Arclume Qwen4 35B A3B** 并切换「推理等级」。建议 Medium 起步。旧会话可能保留之前的模型选择。客户端只需发送等级，模板关闭数字预算传递。旧模板中如有 `thinkingTokenBudgetField` 和 `thinkingBudgets` 请移除，并将 `supportsThinkingTokenBudget` 设为 `false`。
4. 在「最近一次等级请求」核对预设、等级和网关分配的上限。它不计量模型实际思考词元，不保存聊天内容。预算测试可额外检查原生引擎的 `xenithium:thinking_cuts_total` 计数。

**生效范围**　带密钥入口的 `POST /v1/chat/completions`，本机和局域网一致。没有显式请求思考时，网关沿用默认关闭。Responses、原生回环接口和网页版自身的对话不套用这里的预算。旧版进程需要退出后用更新版 `web` 或 `serve` 重新启动一次。单独附加 `api` 到旧引擎无法替它启用原生预算。

**参数优先级**　显式关闭思考优先。思考请求若带非负 `thinking_token_budget`，按它和网页上限的较小者执行。客户端指定总输出上限时，还会为正文预留词元，预留不超过总输出的四分之一。温度、Top P、Top K 用于补充思考请求缺少的参数，客户端显式值优先。极短输出可能不足以容纳完整回答或工具调用。

## 请求示例

以下示例安装 [OpenAI Python SDK](https://github.com/openai/openai-python) 后在接入包目录运行。只使用连接文件和交互输入的弧光密钥。

```python
import getpass
import json
from pathlib import Path
import ssl
from openai import OpenAI, DefaultHttpxClient

cfg = json.loads(Path("connection.json").read_text(encoding="utf-8"))
verify = True
if cfg["base_url"].startswith("https://"):
    verify = ssl.create_default_context(cafile="arclume.pem")

with OpenAI(
    base_url=cfg["base_url"],
    api_key=getpass.getpass("Arclume API Key > "),
    http_client=DefaultHttpxClient(verify=verify, trust_env=False),
    timeout=180,
) as client:
    stream = client.chat.completions.create(
        model=cfg["model"],
        messages=[{"role": "user", "content": "请用一句话描述日落。"}],
        stream=True,
        max_tokens=128,
    )
    for event in stream:
        if event.choices:
            print(event.choices[0].delta.content or "", end="", flush=True)
    print()
```

## 兼容范围

| 路径 | 用法 |
| --- | --- |
| `GET /v1/models` | 列出当前模型，过滤硬件信息 |
| `GET /v1/models/qwen4-35b-a3b` | `max_model_len` 表示当前窗口总词元数 |
| `POST /v1/chat/completions` | [Chat Completions](https://developers.openai.com/api/reference/resources/chat) 文本消息、流式输出、函数调用 |
| `POST /v1/responses` | [Responses](https://developers.openai.com/api/reference/resources/responses/methods/create) 无状态文本请求和流式输出，设置 `store=false`，每轮传入完整 `input`，省略 `previous_response_id` |
| `POST /v1/completions` | 旧式文本补全 |

- 多轮对话由客户端保存完整历史。Chat Completions 调用工具时，将含 `tool_calls` 的助手消息和匹配 `tool_call_id` 的 `tool` 结果一并带入下一轮。工具授权、参数校验和执行由 Harness 负责。
- 请求体使用 `application/json`，上限 16 MiB，需含 Content-Length。流式响应为 SSE。网关默认关闭思考模式，保留显式推理选项。256K 时模板、历史、当前问题与输出合计不超过 262,144 词元。
- 接口面向桌面和后端程序。网页应用请通过自己的后端调用，避免在前端嵌入密钥。网关未开放跨域访问、模型下载、引擎启停或调参。未提供向量嵌入、图像、语音或托管工具执行。
- 遇到 401 时重新复制弧光密钥。404 时检查路径和协议。503 时在主机确认引擎已就绪。证书错误请核对主机 IP、系统时间和接入包。跨机超时请检查防火墙、子网、代理和无线网络的客户端隔离。

## 启动与关闭共享

`web` 打开控制台并启动网关，`serve` 启动网关和引擎。二者任选其一。以下每条命令都是独立的启动方式，Linux 使用 `python3`。请替换示例地址，按实际设备添加 `--gpus` 等选项。

```console
python arclume.py web --open
python arclume.py web --lan 192.168.1.20/24 --open
python arclume.py serve --ctx 32768 --lan 192.168.1.20/24
python arclume.py web --no-lan --open
```

- `--lan` 仅接受私有 IPv4 主机地址和 /16 至 /30 前缀。仅监听所选 IP，并限制来源网段。共享设置保存在 `.local/api/network.json`。在接入页「关闭局域网共享」可立即停止接受新连接，也可以在下次启动时传入 `--no-lan` 清除设置。防火墙规则需独立管理。
- `--api-port` 修改带密钥的本机和局域网端口。`--web-port` 修改控制台端口，`--port` 修改原生引擎端口。仅在已有旧版控制台及兼容引擎运行且无网关时，使用 `python arclume.py api --watch-web --open` 附加网关。
- 两个入口共用 `.local/api/api.key`。点击「重置访问密钥」后旧密钥无法发起新请求，所有客户端都要更新。不要分享 `.local` 或 `server.key`。更换 IP 后重新选择网卡、检查防火墙并分发新接入包。证书有效期为 365 天，更新时退出服务，将对应 `.local/api/<IP>` 文件夹移至私有备份位置，重新启动共享并分发新证书。

## 防火墙示例

Windows 可按 [New-NetFirewallRule](https://learn.microsoft.com/en-us/powershell/module/netsecurity/new-netfirewallrule) 为当前网卡、程序、IP、端口和来源网段建立一条入站规则。以下示例假定可信网络的配置文件为 Private。先核对网络配置文件、接口名和实际运行弧光的 Python 路径，按需替换。在管理员 PowerShell 中运行。Linux 主机使用本机防火墙设置同等限制。

```powershell
Get-NetConnectionProfile
$program = (Get-Command python.exe).Source
New-NetFirewallRule -Name 'Arclume-HTTPS-Example' -DisplayName 'Arclume LAN HTTPS' `
  -Direction Inbound -Action Allow -Profile Private -Program $program `
  -InterfaceAlias 'Ethernet' -Protocol TCP -LocalPort 18090 `
  -LocalAddress 192.168.1.20 -RemoteAddress 192.168.1.0/24 -EdgeTraversalPolicy Block
```

若不再共享，可以在接入页关闭共享，随后用 `Remove-NetFirewallRule -Name 'Arclume-HTTPS-Example'` 移除上面的示例规则。
