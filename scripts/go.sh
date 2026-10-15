#!/usr/bin/env bash
# Setup + score run in one go. Everything is logged to results/ so progress can be checked from elsewhere.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
RUN_ID="${1:-$(date +%Y-%m-%d)_scores}"
echo "== setup ($(date)) ==" | tee -a results/setup.log
if ! bash scripts/setup_mac.sh 2>&1 | tee -a results/setup.log; then echo "SETUP FAILED" | tee -a results/setup.log; exit 1; fi
grep -q "SETUP DONE" results/setup.log || { echo "SETUP FAILED (see results/setup.log)"; exit 1; }
echo "== scoring run $RUN_ID ($(date)) =="
bash scripts/run_scores.sh "$RUN_ID"
echo "ALL DONE: results/$RUN_ID/summary.md"
