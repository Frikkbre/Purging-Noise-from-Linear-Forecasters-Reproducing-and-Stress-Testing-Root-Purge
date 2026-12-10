#!/usr/bin/env bash
# Creates the Python environment for reproducing RootPurge, using uv (CPU-only by default, optional CUDA on Linux; works on macOS and Linux).
# The venv lives outside the project folder by default, because OneDrive syncing a venv is slow and can break it.
# Usage: ./setup.sh
#        VENV_DIR=/some/other/path ./setup.sh
#        TORCH_CUDA=cu121 ./setup.sh     # Linux + NVIDIA GPU: install the CUDA 12.1 build of torch instead of CPU-only
set -euo pipefail

VENV_DIR="${VENV_DIR:-$HOME/.virtualenvs/Introduction-to-Machine-Learning-Portfolio}"
PYTHON_VERSION="3.10"   # the repo pins pandas==1.5.3, which has no wheels for Python 3.12+

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. Install it with:  brew install uv   (or: curl -LsSf https://astral.sh/uv/install.sh | sh)"
  exit 1
fi

if [ -x "$VENV_DIR/bin/python" ]; then
  echo "Reusing existing venv at $VENV_DIR"
else
  echo "Creating venv at $VENV_DIR (Python $PYTHON_VERSION)..."
  uv venv --python "$PYTHON_VERSION" "$VENV_DIR"
fi

PY="$VENV_DIR/bin/python"

# On Linux plain `pip install torch` pulls ~2 GB of CUDA libraries; use the CPU-only wheel unless TORCH_CUDA is set.
# torch 2.2.2 has CUDA wheels for cu118 and cu121. --reinstall-package swaps an existing CPU/CUDA build in place.
TORCH_CUDA="${TORCH_CUDA:-}"
if [ "$(uname -s)" = "Linux" ]; then
  case "$TORCH_CUDA" in
    "")          TORCH_INDEX=cpu ;;
    cu118|cu121) TORCH_INDEX="$TORCH_CUDA" ;;
    *) echo "TORCH_CUDA must be cu118 or cu121 (torch 2.2.2 wheels), got: $TORCH_CUDA"; exit 1 ;;
  esac
  uv pip install --python "$PY" torch==2.2.2 --index-url "https://download.pytorch.org/whl/$TORCH_INDEX" \
    --reinstall-package torch
else
  [ -n "$TORCH_CUDA" ] && echo "TORCH_CUDA is ignored on $(uname -s): no CUDA wheels; using the default torch build."
  uv pip install --python "$PY" torch==2.2.2
fi

# Versions pinned to the official RootPurge repo (README + requirements.txt).
# seaborn is imported by Rank_Reduction/run_RRR.py but missing from their requirements.txt.
# patool and sktime are imported by RootPurge's data_provider (needed by linear_model/run_forecasting.py).
uv pip install --python "$PY" \
  numpy==1.26.0 \
  patool==1.12 \
  sktime==1.2.0 \
  pandas==1.5.3 \
  scikit-learn==1.2.2 \
  scipy==1.10.1 \
  matplotlib==3.9.2 \
  einops==0.8.0 \
  sympy==1.11.1 \
  tqdm==4.64.1 \
  seaborn \
  jupyter \
  ipykernel

"$PY" -c "import torch, numpy, pandas, sklearn, seaborn, patoolib, sktime; print('torch', torch.__version__, '| cuda', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available', '| numpy', numpy.__version__, '| OK')"

echo
echo "Done. Interpreter for PyCharm:  $PY"
echo "Activate in a shell with:       source $VENV_DIR/bin/activate"
