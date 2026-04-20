#!/usr/bin/env bash
set -euo pipefail
ENV_NAME=${ENV_NAME:-calib_dspo}
if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Install Miniconda/Mambaforge first." >&2
  exit 1
fi
conda create -n "$ENV_NAME" python=3.10 -y
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
echo "Done. Activate with: conda activate $ENV_NAME"
