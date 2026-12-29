# U72 · 在 CPU 上复现 Windows 草稿树排序器

运行引擎不需要这个目录。默认的 Mix 路径已带全部参数。只想验证发布源码时，在完整仓库根目录执行 `python calibration/reproduce.py`。脚本逐位比较 [policy.json](policy.json) 转换为 float32 后的数值和 [dflash.cpp](../windows/src/src/b-line/src/kernels/drafter/dflash.cpp) 中的 `local_policy`。

## 重新拟合 192 个系数

1. 下载单独的 [Arclume-U72-features.bin.gz](https://github.com/fenfeida/Arclume/releases/download/v0.1.0/Arclume-U72-features.bin.gz)，保留压缩格式。清单 [features.json](features.json) 包含 SHA-256。需要完整仓库、Python 3.11+、C++20 编译器和约 160 MB 的临时磁盘空间，无需 GPU 或模型权重。
2. 在完整仓库根目录编译下方的独立程序。将下载文件放在当前目录，或修改 `--features` 后面的路径。脚本先核对压缩文件，再解到临时目录，结束后清理临时文件。
3. 查看 192 个参数的最大绝对误差。Windows x64 / MSVC 的本地复验在输出 12 位有效数字时得到 0，跨编译器容差为 1e-6。脚本只做比较，不会更改推理内核。

Windows 使用 VS 2022 的 x64 Native Tools Command Prompt。

~~~bat
cl /std:c++20 /EHsc /O2 /fp:precise calibration\fit.cpp /Fe:fit.exe
py -3 calibration\reproduce.py --fit .\fit.exe --features Arclume-U72-features.bin.gz
~~~

Linux 使用支持 C++20 的编译器。

~~~bash
c++ -std=c++20 -O2 -ffp-contract=off calibration/fit.cpp -o fit
python3 calibration/reproduce.py --fit ./fit --features Arclume-U72-features.bin.gz
~~~

## 数据和算法

- [U72 请求集](u72.jsonl) 包含 12 类合成主题，每类 6 条，独立于 A 和 B。win316 记录了 8,890 个验证位置。按请求种子分三折，同一请求的位置留在同一折。测试用的 win520 有另外 8,006 个位置，不参与拟合。
- 按主模型实际接受的前缀构造分类标签。每层有 16 个候选，目标在候选外时标成第 17 类并停止沿这条路径展开。总计 36,668 个分类样本。输入特征与 [score_tree](../windows/src/src/b-line/src/kernels/drafter/dflash.cpp) 对应，含候选相对分数、相邻位置的草稿分布和采样噪声。真实后续词元只用于离线标签。
- 特征包是拟合时的数值矩阵，不包含模型权重、激活张量、提示正文或词元 ID。每条依次为桶号、折号、标签各 1 字节（从 0 开始），接下来按类别优先顺序写入 17 × 32 个小端 IEEE 754 双精度数，共 4,355 字节。前 3 桶为贪心，后 3 桶为采样，分别按深度 1、2、3 至 7 分组。
- [fit.cpp](fit.cpp) 用带 L2 惩罚的多项逻辑回归估计每个桶的系数。按完整 U72 重新拟合发布参数，历史三折和独立集回放数据另存。复现范围从特征矩阵到最终参数。原始 GPU 轨迹、工具链和完整训练采集环境没有打包。
- 推理时只改变候选分支的优先级，最终词元仍经主模型验证。训练代码和 U72 请求不随单平台推理包发布。

## 离线覆盖与在线吞吐分别看

| 固定历史起点 | 位置数 | 原始累计推进 | 校准后累计推进 |
| --- | ---: | ---: | ---: |
| [U72 三折](cross-validation.csv) | 8,890 | 27,163 | 27,361 |
| [独立检查，贪心](held-out.csv) | 6,264 | 21,715 | 21,779 |
| 独立检查，采样 | 1,742 | 6,068 | 6,164 |
| 独立检查，合计 | 8,006 | 27,783 | 27,943 |

CSV 中 `blend=1` 表示完整排序权重，`fold=3` 表示合计，`sampled=0/1/2` 表示贪心、采样、合计。独立集累计推进约增加 0.58%。离线比较固定了每步的起点，实际运行的接受路径会变化。请另看[真实服务的排序消融](../docs/OPTIMIZATIONS.md)。
