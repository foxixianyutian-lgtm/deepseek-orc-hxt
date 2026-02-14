#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[ERROR] $PYTHON_BIN not found. Install Python 3.10+ and rerun."
  exit 1
fi

"$PYTHON_BIN" - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit("Python 3.10+ is required.")
print(f"[info] Python {sys.version.split()[0]}")
PY

if [ ! -x ".venv/bin/python" ]; then
  echo "[info] Creating virtual environment in .venv ..."
  "$PYTHON_BIN" -m venv .venv
else
  echo "[info] Reusing existing .venv"
fi

source .venv/bin/activate

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:128}"

echo "[info] Upgrading pip tools..."
python -m pip install --upgrade pip setuptools wheel

install_torch_cuda() {
  local index_url="$1"
  echo "[info] Installing PyTorch from $index_url ..."
  python -m pip install --upgrade --index-url "$index_url" torch torchvision torchaudio
}

if ! install_torch_cuda "https://download.pytorch.org/whl/cu124"; then
  echo "[warn] cu124 install failed. Trying cu121..."
  if ! install_torch_cuda "https://download.pytorch.org/whl/cu121"; then
    echo "[warn] CUDA wheel install failed. Trying default PyPI..."
    python -m pip install --upgrade torch torchvision torchaudio
  fi
fi

echo "[info] Installing project dependencies..."
python -m pip install -r requirements.base.txt

python - <<'PY'
import torch, transformers, gradio
print("[ok] torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("[ok] transformers", transformers.__version__, "gradio", gradio.__version__)
PY

echo
echo "[done] Environment setup completed."
echo "[done] Start GUI with: ./launch_gui.sh"
