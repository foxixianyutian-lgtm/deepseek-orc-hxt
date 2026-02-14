#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ ! -x ".venv/bin/python" ]; then
  echo "[info] .venv not found. Running setup_ubuntu.sh..."
  bash ./setup_ubuntu.sh
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:128}"

echo "[info] Starting DeepSeek OCR 2 GUI at http://127.0.0.1:7860"
exec .venv/bin/python gui_app.py --host 127.0.0.1 --port 7860 "$@"
