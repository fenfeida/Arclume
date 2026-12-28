#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v icpx >/dev/null && [[ -f /opt/intel/oneapi/setvars.sh ]]; then
  set +u
  source /opt/intel/oneapi/setvars.sh >/dev/null
  set -u
fi
for tool in icpx cmake ninja ocloc; do
  command -v "$tool" >/dev/null || { echo "Missing $tool. See linux/README.md"; exit 1; }
done
jobs=${ARCLUME_JOBS:-2}
cmake -G Ninja -S src/b-line -B build -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release \
  -DXENITHIUM_LINK_JOBS="$jobs" -DXENITHIUM_SYCL_DEVICE=dg2 \
  -DXENITHIUM_BUILD_REV=Arclume-S842
cmake --build build --target arclume --parallel "$jobs"
