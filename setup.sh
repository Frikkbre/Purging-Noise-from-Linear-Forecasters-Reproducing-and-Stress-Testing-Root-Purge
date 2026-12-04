#!/usr/bin/env bash
# Creates the conda environment for reproducing RootPurge (CPU-only, works on macOS).
# Usage: ./setup.sh            (env name defaults to "rootpurge")
#        ENV_NAME=foo ./setup.sh
set -euo pipefail

ENV_NAME="${ENV_NAME:-rootpurge}"
PYTHON_VERSION="3.10"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Install Miniforge first, then open a new terminal and re-run:"
  echo "  brew install --cask miniforge && conda init \"\$(basename \"\$SHELL\")\""
  exit 1
fi

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Environment '$ENV_NAME' already exists, reusing it."
else
  echo "Creating environment '$ENV_NAME' (Python $PYTHON_VERSION)..."
  conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" -y
fi

# Versions pinned to the official RootPurge repo (README + requirements.txt).
# The README's pytorch-cuda line is left out: no CUDA on macOS, and the linear models run fine on CPU.
# seaborn is imported by Rank_Reduction/run_RRR.py but missing from their requirements.txt.
conda run -n "$ENV_NAME" python -m pip install --upgrade pip
# On Linux (e.g. the Docker image) plain `pip install torch` pulls ~2 GB of CUDA libraries; use the CPU-only wheel instead.
if [ "$(uname -s)" = "Linux" ]; then
  conda run -n "$ENV_NAME" python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
else
  conda run -n "$ENV_NAME" python -m pip install torch==2.2.2
fi
conda run -n "$ENV_NAME" python -m pip install \
  numpy==1.26.0 \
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

# Register the env as a Jupyter kernel so the notebooks in src/ can select it.
conda run -n "$ENV_NAME" python -m ipykernel install --user --name "$ENV_NAME" --display-name "Python ($ENV_NAME)"

conda run -n "$ENV_NAME" python -c "import torch, numpy, pandas, sklearn; print('torch', torch.__version__, '| numpy', numpy.__version__, '| OK')"

echo
echo "Done. Activate with:  conda activate $ENV_NAME"
