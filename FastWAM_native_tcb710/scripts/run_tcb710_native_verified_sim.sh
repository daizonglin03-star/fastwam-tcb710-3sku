#!/usr/bin/env bash
set -euo pipefail
native_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$native_root"
export PYTHONPATH="$native_root/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl
native_python="${TCB710_FASTWAM_PYTHON:-/home/yhn/miniforge3/envs/fastwam/bin/python}"
# All model execution settings are the accepted ones. Only the output path,
# source position and random seed are exposed by this convenience launcher.
if (( $# == 0 )); then
  printf 'Usage: %s OUTPUT_DIRECTORY [SOURCE_X SOURCE_Y [SEED]]\n' "$0"
  exit 2
fi
if (( $# != 1 && $# != 3 && $# != 4 )); then
  printf 'Expected OUTPUT_DIRECTORY, optional SOURCE_X SOURCE_Y, optional SEED.\n' >&2
  exit 2
fi
native_output="$1"
native_x="${2:-0.17}"
native_y="${3:--0.27}"
native_seed="${4:-2026112401}"
exec "$native_python" scripts/tcb710_native_online.py \
  --checkpoint checkpoints/tcb710_native_r11/fastwam_tcb710_native.pt \
  --out "$native_output" --source-xy "$native_x" "$native_y" --seed "$native_seed" \
  --denoise-steps 20 --chunk-steps 16 --fp32-flow
