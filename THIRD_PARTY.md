# Sources, notices and distribution

Arclume is an independent dual Intel Arc A770 project. It builds on the [Xenithium](https://github.com/Niluthon/Xenithium) and [B-Line](https://github.com/nxtlvlyt/b-line) code included in the original S842 project. The local S842 snapshot is the basis for this tree. The upstream repositories may have moved ahead of that snapshot. Arclume is not endorsed by the upstream projects, Intel or the model authors.

## Engine changes

Source is provided under the [Apache License 2.0](LICENSE), subject to the third-party notices below. Retain the upstream [NOTICE](NOTICE), [change history](UPSTREAM-CHANGES.md), copyright notices and applicable licenses when redistributing. Upstream history describes additional models and features outside the scope of this build.

- `linux/` includes the A770 S842 compilation units and shared libraries, PCI checks and the CMake integration for the original Linux source tree.
- `windows/` contains the adapted S842 compilation units, Windows I/O and networking, communication and inference optimizations, device and sensor utilities, and the DG2 AOT build scripts.
- `arc/`, `arclume.py`, `web/`, the launch scripts, test fixtures and release checks provide local installation, control, monitoring and measurement. Benchmark summaries are derived from the project’s own test runs. The input sets contain synthetic tasks and checksums, without captured answer text.

## Header files included under windows/vendor/include

| Project | Files | License |
| --- | --- | --- |
| [Level Zero](https://github.com/oneapi-src/level-zero) | `level_zero/` | [License](licenses/level-zero/LICENSE) |
| [oneDNN](https://github.com/uxlfoundation/oneDNN) | `dnnl*`, `oneapi/dnnl/` | [License](licenses/oneDNN/LICENSE) |
| [OpenCL Headers](https://github.com/KhronosGroup/OpenCL-Headers) | `CL/` | [License](licenses/OpenCL-Headers/LICENSE) |

## External downloads

Windows setup obtains the Intel compiler, oneDNN, runtime and support packages specified in [oneapi-lock.json](windows/tools/oneapi-lock.json) from the [Intel software repository](https://software.repos.intel.com/python/conda/win-64/). It also downloads [igcl_api.h at a fixed revision](https://github.com/intel/drivers.gpu.control-library/blob/52c15725b52e372ca53a9896976cf08f47a39053/include/igcl_api.h) from the [Intel Graphics Control Library](https://github.com/intel/drivers.gpu.control-library). Review the terms supplied by Intel for those components. Generated import libraries, Intel compiler packages, monitoring header, driver components, build outputs and runtime binaries are excluded from version control.

Model files are downloaded directly from the repositories pinned in [models.lock.json](models.lock.json). The code license does not grant rights to model weights. Review the terms provided with each checkpoint. The downloader includes the LICENSE files with the model files.

- [Qwen4-35B-A3B B-Line INT4](https://huggingface.co/nxtlvltech/Qwen4-35B-A3B-B-Line-int4)
- [Mix DFlash2](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-Mix-DFlash2)
- [DBlaze FT](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B)

Distribute the tracked source tree with `git archive`. Local working directories may contain licensed dependencies, weights, settings and logs excluded by [the ignore file](.gitignore).
