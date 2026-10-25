#!/usr/bin/env bash
# Resume local downloads in priority order; never connects to the GPU server.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
exec 9>dist/preparation.lock
flock -n 9 || { echo 'A preparation job is already running.' >&2; exit 2; }
export HF_HUB_CACHE="$PWD/.cache/huggingface/hub"
export HF_XET_CACHE="$PWD/.cache/huggingface/xet"
export HF_ASSETS_CACHE="$PWD/.cache/huggingface/assets"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
FAILED=0
phase() {
  local label="$1"
  shift
  printf '%s\tSTART\t%s\n' "$(date -u +%FT%TZ)" "$label" | tee -a dist/preparation-phases.tsv
  if "$@"; then
    printf '%s\tDONE\t%s\n' "$(date -u +%FT%TZ)" "$label" | tee -a dist/preparation-phases.tsv
  else
    local status=$?
    FAILED=1
    printf '%s\tFAILED(%s)\t%s\n' "$(date -u +%FT%TZ)" "$status" "$label" | tee -a dist/preparation-phases.tsv
  fi
}
phase setup-and-gemma bash scripts/prepare_local.sh --models qat
[[ -x .venv/bin/python ]] || exit 2
phase qwen .venv/bin/python -m quant_frontier stage --models qwen3-4b
phase cuda126-wheels bash scripts/prepare_wheels.sh cu126
phase local-runtime-install .venv/bin/python -m pip install --no-index --find-links dist/wheels/cu126 -r requirements/torch-cu126.txt -r requirements/runtime.txt
phase real-model-smoke bash -c '.venv/bin/python -c "import torch, transformers, tokenizers" && .venv/bin/python -m pytest -q'
phase remaining-proposal-models .venv/bin/python -m quant_frontier stage --models proposal
phase cuda118-wheels bash scripts/prepare_wheels.sh cu118
phase cuda128-wheels bash scripts/prepare_wheels.sh cu128
phase artifact-verification .venv/bin/python -m quant_frontier verify
phase source-bundle .venv/bin/python -m quant_frontier bundle
.venv/bin/python -m quant_frontier status > dist/artifact-status.json
printf '%s\tFINISHED\tfailures=%s\n' "$(date -u +%FT%TZ)" "$FAILED" | tee -a dist/preparation-phases.tsv
exit "$FAILED"
