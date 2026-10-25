#!/usr/bin/env bash
# Stage Linux x86_64 / CPython 3.12 dependencies and a relocatable Python runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
FLAVOR="${1:-cu126}"
case "$FLAVOR" in
  cu126) TORCH_VERSION=2.8.0 ;;
  cu128) TORCH_VERSION=2.8.0 ;;
  cu118) TORCH_VERSION=2.7.1 ;;
  *) echo 'Choose cu126, cu128 or cu118' >&2; exit 2 ;;
esac
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { echo 'Prepare target wheels on Linux x86_64.' >&2; exit 2; }
[[ -x .venv/bin/python ]] || { echo 'Run scripts/prepare_local.sh first.' >&2; exit 2; }
export PIP_CACHE_DIR="$PWD/.cache/pip"
export UV_CACHE_DIR="$PWD/.cache/uv"
mkdir -p "dist/wheels/$FLAVOR"
.tools/uv-venv/bin/uv pip install --python .venv/bin/python pip
REUSE_FLAGS=()
[[ "$FLAVOR" != cu128 ]] || REUSE_FLAGS+=(--find-links dist/wheels/cu126)
.venv/bin/python -m pip download --only-binary=:all: --dest "dist/wheels/$FLAVOR" "${REUSE_FLAGS[@]}" --index-url "https://download.pytorch.org/whl/$FLAVOR" "torch==$TORCH_VERSION+$FLAVOR"
.venv/bin/python -m pip download --only-binary=:all: --dest "dist/wheels/$FLAVOR" --find-links "dist/wheels/$FLAVOR" -c "requirements/torch-$FLAVOR.txt" -r requirements/runtime.txt -r requirements/verification.txt 'setuptools>=75' wheel
.venv/bin/python - <<'PY'
import sys
import tarfile
from pathlib import Path
import hashlib
import json
base = Path(sys.base_prefix)
with tarfile.open('dist/python-runtime.tar.gz', 'w:gz') as archive:
    archive.add(base, arcname='python-runtime')
print('Prepared portable Python:', base)
path = Path('dist/python-runtime.tar.gz')
with path.open('rb') as handle:
    digest = hashlib.file_digest(handle, 'sha256').hexdigest()
Path('dist/python-runtime.tar.gz.json').write_text(json.dumps({'file': path.name, 'bytes': path.stat().st_size, 'sha256': digest}, indent=2) + '\n')
Path('dist/python-runtime.tar.gz.sha256').write_text(f'{digest}  {path.name}\n')
PY
.venv/bin/python scripts/hash_wheels.py "dist/wheels/$FLAVOR"
echo "Offline wheelhouse ready: dist/wheels/$FLAVOR"
