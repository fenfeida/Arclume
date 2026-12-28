#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v icpx >/dev/null && [[ -f /opt/intel/oneapi/setvars.sh ]]; then
  set +u
  source /opt/intel/oneapi/setvars.sh >/dev/null
  set -u
fi
python3 -c 'import sys; sys.exit("Python 3.11+ required" if sys.version_info < (3,11) else 0)'
if [[ ! -x linux/build/xenithium-server || ! -x linux/build/devices || ! -x linux/build/arclume-count ]]; then
  bash linux/build.sh
fi
exec python3 -B arclume.py web --open "$@"
