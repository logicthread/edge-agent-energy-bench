#!/usr/bin/env bash
# All installed files, caches, models and portable runtimes stay inside this workspace.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.tools/python"
export PIP_CACHE_DIR="$PWD/.cache/pip"
export HF_HUB_CACHE="$PWD/.cache/huggingface/hub"
export HF_XET_CACHE="$PWD/.cache/huggingface/xet"
export HF_ASSETS_CACHE="$PWD/.cache/huggingface/assets"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
mkdir -p .tools .cache dist
if [[ ! -x .tools/uv-venv/bin/uv ]]; then
  python3 -m venv .tools/uv-venv
  .tools/uv-venv/bin/python -m pip install 'uv==0.9.3'
fi
UV="$PWD/.tools/uv-venv/bin/uv"
"$UV" python install 3.12
if [[ ! -x .venv/bin/python ]]; then
  "$UV" venv --python 3.12 .venv
fi
"$UV" pip install --python .venv/bin/python -e '.[stage,dev,plots]'
.venv/bin/ruff format src tests scripts/*.py
.venv/bin/ruff check src tests scripts/*.py
.venv/bin/python -m pytest
.venv/bin/python -m quant_frontier bundle
.venv/bin/python -m quant_frontier stage "$@"
.venv/bin/python -m quant_frontier verify
echo 'Models/data are staged and verified. Optional offline wheels: bash scripts/prepare_wheels.sh cu126'
