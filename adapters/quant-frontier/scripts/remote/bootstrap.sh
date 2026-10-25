#!/usr/bin/env bash
# Offline, repeatable installation; run.sh bounds this inside the allocation.
set -euo pipefail
cd "$(dirname "$0")/../.."
FLAVOR="${WHEEL_FLAVOR:-cu126}"
case "$FLAVOR" in
  cu126) EXPECTED_TORCH='2.8.0+cu126'; EXPECTED_CUDA='12.6' ;;
  cu128) EXPECTED_TORCH='2.8.0+cu128'; EXPECTED_CUDA='12.8' ;;
  cu118) EXPECTED_TORCH='2.7.1+cu118'; EXPECTED_CUDA='11.8' ;;
  *) echo 'Unsupported WHEEL_FLAVOR' >&2; exit 2 ;;
esac
if [[ ! -x .venv/bin/python ]]; then
  [[ -f dist/python-runtime.tar.gz ]] || { echo 'Missing offline Python runtime.' >&2; exit 2; }
  [[ -f dist/python-runtime.tar.gz.sha256 ]] || { echo 'Missing Python runtime checksum.' >&2; exit 2; }
  (cd dist && sha256sum -c python-runtime.tar.gz.sha256)
  tar -xzf dist/python-runtime.tar.gz
  python-runtime/bin/python3.12 -m venv .venv
fi
.venv/bin/python - <<'PY' "$FLAVOR"
import hashlib
import json
import pathlib
import sys

folder = pathlib.Path('dist/wheels') / sys.argv[1]
entries = json.loads((folder / 'manifest.json').read_text())
if not entries:
    raise SystemExit('Wheel manifest is empty')
for entry in entries:
    path = folder / entry['file']
    with path.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    if path.stat().st_size != entry['bytes'] or digest != entry['sha256']:
        raise SystemExit('Wheel transport verification failed: ' + path.name)
print(f'Verified {len(entries)} offline wheels', flush=True)
PY
INSTALLED_TORCH="$(.venv/bin/python - <<'PY'
import importlib.metadata
try:
    print(importlib.metadata.version('torch'))
except importlib.metadata.PackageNotFoundError:
    print('absent')
PY
)"
INSTALL_FLAGS=()
if [[ "$INSTALLED_TORCH" != absent && "$INSTALLED_TORCH" != "$EXPECTED_TORCH" ]]; then
  INSTALL_FLAGS+=(--force-reinstall)
fi
# Re-run installation even if a previous attempt left an incomplete .venv.
.venv/bin/python -m pip install --no-index --find-links "dist/wheels/$FLAVOR" "${INSTALL_FLAGS[@]}" -r "requirements/torch-$FLAVOR.txt" -r requirements/runtime.txt -r requirements/verification.txt
.venv/bin/python -m pip check
.venv/bin/python - <<'PY' "$EXPECTED_TORCH" "$EXPECTED_CUDA" "$FLAVOR"
import json
import pathlib
import sys

import torch
import transformers
import tokenizers

if torch.__version__ != sys.argv[1] or torch.version.cuda != sys.argv[2]:
    raise SystemExit(f'Unexpected Torch/CUDA build: {torch.__version__}/{torch.version.cuda}')
state = {'wheel_flavor': sys.argv[3], 'torch': torch.__version__, 'cuda': torch.version.cuda, 'transformers': transformers.__version__}
pathlib.Path('.venv/runtime-ready.json').write_text(json.dumps(state, indent=2) + '\n')
print('Offline runtime ready:', json.dumps(state), flush=True)
PY
