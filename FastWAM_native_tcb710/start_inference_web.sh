#!/usr/bin/env bash
# 从任意目录运行：启动/复用本机推理网页，不恢复或启动训练。
set -euo pipefail
FASTWAM_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FASTWAM_WEB_PYTHON="${FASTWAM_PYTHON:-/home/yhn/miniforge3/envs/fastwam/bin/python}"
if [[ ! -x "$FASTWAM_WEB_PYTHON" ]]; then
    printf '找不到 Python：%s\n可用 FASTWAM_PYTHON 指定 fastwam 环境的 Python。\n' "$FASTWAM_WEB_PYTHON" >&2
    exit 1
fi
cd -- "$FASTWAM_PROJECT_DIR"
export PYTHONPATH="$FASTWAM_PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
exec "$FASTWAM_WEB_PYTHON" "$FASTWAM_PROJECT_DIR/scripts/fastwam_inference_web.py" launch "$@"
