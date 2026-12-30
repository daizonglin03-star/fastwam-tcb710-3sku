#!/usr/bin/env bash
set -euo pipefail
native_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$native_root"
if [[ $# -lt 2 ]]; then
  printf 'Usage: %s SKU_OR_PROMPT OUTPUT_DIR [SCENE_SEED]\n' "$0" >&2
  exit 2
fi
export PYTHONPATH="$native_root/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl
native_python="${TCB710_FASTWAM_PYTHON:-/home/yhn/miniforge3/envs/fastwam/bin/python}"
demo_args=(--out "$2" --record-native)
case "$1" in
  wtnmc_box|wznnhz_box|ylcnn_box) demo_args+=(--sku "$1") ;;
  *) demo_args+=(--prompt "$1") ;;
esac
if [[ $# -ge 3 ]]; then
  demo_args+=(--scene-seed "$3")
fi
exec "$native_python" scripts/tcb710_sku_run.py "${demo_args[@]}"
