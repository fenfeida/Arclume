# 弧光 · Harness 接入

本目录由弧光接入页生成。使用从主机所有者直接取得的接入包，核对 connection.json 中的主机地址。局域网包还包含该主机的公开证书 arclume.pem。请分别传递接入包和密钥，不要将密钥放进共享仓库。

## 配置客户端

1. 在 Harness 选择 OpenAI Compatible 或自定义 OpenAI 服务。把 connection.json 中的 base_url 复制到 Base URL，保留结尾的 /v1。如果应用单独补上 /v1，则只填写主机和端口。
2. 在 API Key 填写本机接入页复制的弧光密钥。认证头使用 Authorization 和 Bearer。请勿填写个人云服务密钥。
3. 选择模型 qwen4-35b-a3b。优先选 Chat Completions。支持流式返回、工具调用和无状态 Responses。每轮发送完整消息列表，关闭 store，不传 previous_response_id。模型返回工具名称与参数，由客户端按自身授权执行。
4. 局域网 HTTPS 请在应用的 CA 文件设置中选择 arclume.pem。证书仅对该 IP 有效。请保留 TLS 验证，避免将它全局安装为系统根证书。密钥重置后更新客户端，IP 或证书改变时重新下载接入包。

## DeepSeek Harness

本包的 `deepseek-harness.yml` 使用 OpenAI Chat Completions。将其作为配置样例，保留原有服务商和密钥引用。通过设置单独输入弧光密钥。示例为 256K 窗口和 32K 最大输出，请按主机实际窗口调整。使用 HTTPS 时按上文设置证书。

在模型选项启用四个推理等级，按 Off → none、Low → low、Medium → high、High → xhigh 对应填写。切换到 Arclume 后即可在对话中更改等级，推荐 Medium。主机「思考预设」页面控制各档实际预算。模板仅发送等级，若沿用旧的数字预算字段，较小的客户端预算仍会限制结果。

## 连通性检查

安装 Python 3.11 或更高版本并解压接入包。在当前目录运行以下命令，按提示粘贴密钥。第一条检查网络、证书、密钥和模型，第二条发一条真实对话。Windows 也可使用 py -3，Linux 使用 python3。

```console
python connect.py
python connect.py --chat
```

若 Harness 支持 OPENAI_BASE_URL、OPENAI_API_KEY、OPENAI_MODEL，可以让脚本以这些环境变量启动客户端。把 PROGRAM 换成实际的可信程序，后面可附加参数。

```console
python connect.py -- PROGRAM
```

脚本只修改该子进程的环境。HTTPS 模式还会设置 SSL_CERT_FILE、REQUESTS_CA_BUNDLE、NODE_EXTRA_CA_CERTS 和代理例外。不同客户端的配置项可能优先于环境变量。部分应用将 CA 文件作为唯一信任列表，如果还要访问其他服务，优先在应用中为这个提供方单独配置证书。若客户端不支持自定义地址或证书，应使用支持该功能的连接方式。

## 常见问题

- 超时或拒绝连接时，检查主机服务、IP、子网、防火墙和无线网络的客户端隔离。其他电脑不能使用 127.0.0.1 访问主机。
- 401 表示缺少有效弧光密钥。404 时检查地址是否重复包含 /v1，以及所选协议。503 时检查推理引擎是否已就绪。
- 256K 是含历史和输出的总容量。极长输入建议设置至少 180 秒超时。双卡当前为单槽，建议客户端最大并发设为 1。
- 接入包不提供网页调参、引擎启停或模型下载权限。浏览器前端应用请通过自己的后端接入，避免把密钥暴露给网页。
