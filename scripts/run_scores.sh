#!/usr/bin/env bash
# Task-score run, no energy: 4 models x 10 personal-files tasks. Resumable: pass the same RUN_ID again.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN_ID="${1:-$(date +%Y-%m-%d)_scores}"
caffeinate -i python3 -m harness.core.run --run-id "$RUN_ID" 2>&1 | tee -a "results/$RUN_ID.console.log"
