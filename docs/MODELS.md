# 模型下载与离线复用

下载使用 [models.lock.json](../models.lock.json) 中的提交、文件大小和 SHA-256。支持断点续传，临时文件以 `.part` 结尾。遇到同名且校验失败的文件会保留原件并报告错误。已有模型放在同一个父目录下，使用环境变量 `ARCLUME_MODELS` 或每次传入 `--models-dir` 指定父目录。默认布局如下。

| 子目录 | 固定来源 | 用途 |
| --- | --- | --- |
| `models/bl-q4/` | [Qwen4-35B-A3B-B-Line-int4](https://huggingface.co/nxtlvltech/Qwen4-35B-A3B-B-Line-int4/tree/031439bdcdaacf3a9ff8b741cd2f23fef68917bd) | 两个平台共用的主模型 |
| `models/bl-mix/` | [Mix DFlash2](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-Mix-DFlash2/tree/0ca5ccef413f7f54aa7fd8826435f47b4990c2d1) | Windows 默认草稿 |
| `models/bl-dblaze/` | [DBlaze](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B/tree/4f54d2e66098c7875f8a507e6e45e29dc35318e8) | Linux 默认草稿 |

- `python engine.py models --draft both` 下载主模型和两个草稿。加 `--verify` 只读校验，`--metadata-only` 跳过权重分片。控制台的就绪判定按文件大小，外部导入的目录建议先做完整校验。

在仓库根目录运行，Linux 将 `python` 换成 `python3`。Windows 默认 Mix，Linux 默认 DBlaze。主模型约 41.47 GiB，每个草稿约 0.74 GiB。总目录由 `ARCLUME_MODELS` 或 `--models-dir` 指定。

~~~console
python engine.py models
python engine.py models --verify
python engine.py models --draft both --verify
~~~

第三条只适用于已备好两种草稿的环境。使用自选草稿时，请对下载、检查与服务使用相同的 `--draft mix` 或 `--draft dblaze`。模型目录应来自可信来源。文件摘要与 [模型许可说明](../THIRD_PARTY.md) 一并核对。草稿来源、校准范围及限制见[引擎优化](OPTIMIZATIONS.md)。
