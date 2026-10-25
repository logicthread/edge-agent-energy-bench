#!/usr/bin/env bash
# Launched once; GNU timeout bounds bootstrap and all GPU descendants.
set -euo pipefail
cd "$(dirname "$0")/../.."
SPEC="$1"
BENCHMARK_END="$2"
REMAINING=$(( BENCHMARK_END - $(date +%s) ))
(( REMAINING >= 120 )) || exit 2
if [[ "${QF_STREAM_BOUNDED:-0}" != 1 ]]; then
  printf '%s\n' "$$" > "$(dirname "$SPEC")/controller.pid"
  exec timeout --signal=TERM --kill-after=5 "$REMAINING" env QF_STREAM_BOUNDED=1 bash scripts/remote/stream.sh "$SPEC" "$BENCHMARK_END"
fi
if [[ -n "${QF_EXISTING_PYTHON:-}" ]]; then
  (cd dist && sha256sum -c python-runtime.tar.gz.sha256)
  [[ -x python-runtime/bin/python3.12 ]] || tar -xzf dist/python-runtime.tar.gz
  PYTHON="$QF_EXISTING_PYTHON"
else
  bash scripts/remote/bootstrap.sh
  PYTHON=.venv/bin/python
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec "$PYTHON" -u -m quant_frontier stream "$SPEC"
