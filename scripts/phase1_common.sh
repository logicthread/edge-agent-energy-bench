# Shared by scripts/setup_phase1_m4.sh and scripts/setup_phase1_rtx.sh (sourced, not run). Needs ROOT, say().
# STRICT_FREEZE=0 turns a freeze mismatch into a warning (Linux wheels can differ from the macOS freeze; record it).
sha256_check() { if command -v shasum >/dev/null; then shasum -a 256 -c -; else sha256sum -c -; fi; }

check_freeze() {  # $1 venv, $2 freeze file: installed set must equal the frozen set (editable lines aside)
  if diff <(grep -v '^#' "$2" | grep -v '^-e' | sort) <(uv pip freeze --python "$1/bin/python" 2>/dev/null | grep -v '^-e' | sort) \
       > "work/upstream/$(basename $1).freeze.diff"; then echo "$1 matches $2"
  elif [ "${STRICT_FREEZE:-1}" = 0 ]; then echo "WARNING: $1 differs from $2 (work/upstream/$(basename $1).freeze.diff); recorded, continuing"
  else cat "work/upstream/$(basename $1).freeze.diff"; echo "$1 differs from $2"; exit 1; fi
}

phase1_envs() {
  mkdir -p work/upstream
  say ".venv-bfcl: bfcl-eval 2026.3.23 --no-deps + frozen deps (D-084)"
  SD=work/upstream/bfcl_eval-2026.3.23.tar.gz
  [ -f $SD ] || curl -sfL -o $SD "$(curl -sfL https://pypi.org/pypi/bfcl-eval/2026.3.23/json | python3 -c 'import json,sys;print([u["url"] for u in json.load(sys.stdin)["urls"] if u["packagetype"]=="sdist"][0])')"
  echo "4a3869673721fa59be93d8f55ca92d69ab5797058aed792149c6adafda064bc1  $SD" | sha256_check
  [ -x .venv-bfcl/bin/python ] || uv venv -q .venv-bfcl --python 3.12
  uv pip install -q --python .venv-bfcl/bin/python --no-deps $SD
  uv pip install -q --python .venv-bfcl/bin/python -r <(grep -v '^bfcl-eval==' configs/env/bfcl-freeze.txt)
  check_freeze .venv-bfcl configs/env/bfcl-freeze.txt

  say ".venv-tau2: tau2-bench v1.0.1 from its uv.lock (D-051)"
  T=work/upstream/tau2-v1.0.1
  [ -d $T/.git ] || git clone -q --depth 1 --branch v1.0.1 https://github.com/sierra-research/tau2-bench.git $T
  [ "$(git -C $T rev-parse HEAD)" = fc0055dc4e0a316c3f83133267fbd6faaa770992 ] || { echo "$T not at v1.0.1"; exit 1; }
  UV_PROJECT_ENVIRONMENT=$ROOT/.venv-tau2 uv sync -q --frozen --no-dev --python 3.12 --project $T
  check_freeze .venv-tau2 configs/env/tau2-freeze.txt

  say ".venv (report plots: matplotlib 3.11.2, numpy 2.5.4 as on unit 1)"
  [ -x .venv/bin/python ] || uv venv -q .venv --python 3.12
  uv pip install -q --python .venv/bin/python matplotlib==3.11.2 numpy==2.5.4

  say ".venv-convert: llama.cpp b11146 convert_hf_to_gguf requirements + its own gguf-py"
  SRC=third_party/llama.cpp-b11146-src
  [ -x .venv-convert/bin/python ] || uv venv -q .venv-convert --python 3.12
  uv pip install -q --python .venv-convert/bin/python --index-strategy unsafe-best-match -r $SRC/requirements/requirements-convert_hf_to_gguf.txt
  uv pip install -q --python .venv-convert/bin/python ./$SRC/gguf-py
  uv pip freeze --python .venv-convert/bin/python > work/upstream/convert-freeze.txt
  .venv-convert/bin/python -c "import torch, transformers, gguf; print('convert env ok', torch.__version__, transformers.__version__)"
}

phase1_verify() {  # $1 = comma-separated config ids for the queue listing
  python3 -m unittest tests.test_phase1_runner tests.test_phase1_tasks 2>&1 | tail -3
  .venv-bfcl/bin/python benchmarks/phase1/replay_gold_bfcl.py | tail -3
  .venv-tau2/bin/python benchmarks/phase1/replay_gold_tau2.py | tail -3
  python3 -m harness.phase1.runner run --list --subset subset_150 --modes on --passes 1 --configs "$1"
}
