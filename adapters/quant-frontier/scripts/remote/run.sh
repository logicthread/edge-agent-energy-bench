#!/usr/bin/env bash
# Run this inside the allocation after copying code/artifacts. The cap is required.
set -euo pipefail
SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/run.sh"
cd "$(dirname "$0")/../.."
if [[ -n "${ALLOCATION_END_UTC:-}" ]]; then
  SLOT_SECONDS=$(( $(date -d "$ALLOCATION_END_UTC" +%s) - $(date +%s) - 30 ))
fi
[[ "${SLOT_SECONDS:-}" =~ ^[0-9]+$ ]] && (( SLOT_SECONDS >= 120 )) || { echo 'Set SLOT_SECONDS to the actual time remaining, or ALLOCATION_END_UTC to the lab allocation end.' >&2; exit 2; }
if [[ -n "${STAGE_SECONDS:-}" ]]; then
  [[ "$STAGE_SECONDS" =~ ^[0-9]+$ ]] && (( STAGE_SECONDS >= 120 )) || { echo 'STAGE_SECONDS must be at least 120.' >&2; exit 2; }
  (( STAGE_SECONDS >= SLOT_SECONDS )) || SLOT_SECONDS=$STAGE_SECONDS
fi
if [[ "${QF_BOUNDED_LAUNCH:-0}" != 1 ]]; then
  exec timeout --signal=TERM --kill-after=10 "$SLOT_SECONDS" env QF_BOUNDED_LAUNCH=1 SLOT_SECONDS="$SLOT_SECONDS" bash "$SCRIPT_PATH" "$@"
fi
START_SECONDS=$SECONDS
bash scripts/remote/bootstrap.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -m quant_frontier detect
REMAINING=$((SLOT_SECONDS - (SECONDS - START_SECONDS) - 60))
(( REMAINING >= 60 )) || { echo 'Setup consumed the execution budget.' >&2; exit 2; }
RUN_DIR="${RUN_DIR:-results/$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$RUN_DIR"
set +e
timeout --signal=TERM --kill-after=10 "$REMAINING" .venv/bin/python -u -m quant_frontier run --run-dir "$RUN_DIR" --budget-seconds "$((REMAINING - 15))" "$@" 2>&1 | tee "$RUN_DIR/progress.log"
EXIT_CODE=${PIPESTATUS[0]}
set -e
.venv/bin/python -m quant_frontier analyze "$RUN_DIR" --plots || true
echo "Results: $RUN_DIR (worker exit $EXIT_CODE)"
exit "$EXIT_CODE"
