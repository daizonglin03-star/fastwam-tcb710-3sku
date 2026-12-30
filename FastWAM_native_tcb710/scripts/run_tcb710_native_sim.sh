#!/usr/bin/env bash
set -euo pipefail
native_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$native_root"
export PYTHONPATH="$native_root/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl
native_python="${TCB710_FASTWAM_PYTHON:-/home/yhn/miniforge3/envs/fastwam/bin/python}"
exec "$native_python" scripts/tcb710_native_online.py "$@"
