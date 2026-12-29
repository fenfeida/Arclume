# 验证和打包

在完整仓库根目录运行。Python 3.11+，Linux 可用 python3。离线检查使用 Python 标准库。JavaScript 语法检查需要 Node.js。

~~~console
python -m unittest discover -s tests -v
python benchmarks/replay.py
python benchmarks/replay.py --long
python benchmarks/report.py --check
python calibration/reproduce.py
python tools/package.py
python tools/check_package.py
node --check web/app.js
node --check web/chat.js
node --check web/access.js
node --check web/thinking.js
~~~

`python tools/package.py` 从当前 Git HEAD 打包两个纯引擎源码 ZIP，输出到 `dist/`，另有 `SHA256SUMS`。脚本明确列出共享组件，按平台筛选源码，跳过网页和对话计数器。只包含已提交内容，未提交文件不参与。`SOURCE_COMMIT` 记录源提交。U72 的拟合矩阵是单独的研究附件，摘要见 [features.json](calibration/features.json)。

提交测试记录时，请写明提交号、平台、驱动、板卡、系统内存、窗口、草稿 revision、并发、预热、测试顺序、完成数、首字和解码时间。使用 [benchmarks/](benchmarks/) 中的脚本保存公共用例的数值记录。不同测试集、新旧版本和不同硬件请分列。保留失败和截断样本，移除真实会话、路径、令牌、证书、设备标识和本地日志。请勿提交模型或编译器。
