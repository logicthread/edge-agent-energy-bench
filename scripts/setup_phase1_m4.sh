#!/usr/bin/env bash
# Phase 1 setup on a fresh M4 (D-087: second M4 unit runs Nemotron 3 Nano 4B + Qwen3-8B). Idempotent; re-run
# after a failure. Downloads ~27 GB of weights (+~16 GB transient for the Nemotron Q8_0 build); needs uv, git,
# Xcode command line tools. Never run while a measured Phase 1 run is going (D-082).
#
#   bash scripts/setup_phase1_m4.sh            # everything
#   STEPS="envs" bash scripts/setup_phase1_m4.sh   # subset: any of llama calib envs weights verify
set -eo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
export NO_COLOR=1
STEPS="${STEPS:-llama calib envs weights verify}"
has() { [[ " $STEPS " == *" $1 "* ]]; }
say() { printf '\n== %s\n' "$*"; }

[ "$(uname -s)/$(uname -m)" = Darwin/arm64 ] || { echo "Apple-silicon macOS only"; exit 1; }
for t in uv git clang++ curl; do command -v $t >/dev/null || { echo "missing $t (uv: brew install uv; clang++: xcode-select --install)"; exit 1; }; done
echo "Host: $(sysctl -n hw.model) / $(sysctl -n machdep.cpu.brand_string) / $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB / macOS $(sw_vers -productVersion)"
df -h . | tail -1

if has llama; then
  say "llama.cpp b11146 prebuilt (llama-server, llama-quantize) + source tree for the converter"
  SKIP_ROSTER=1 bash scripts/setup_mac.sh >/dev/null 2>&1 || { echo "scripts/setup_mac.sh failed; run it directly to see why"; exit 1; }
  cat third_party/llama-server.path
  SRC=third_party/llama.cpp-b11146-src
  [ -d $SRC/.git ] || git clone -q --depth 1 --branch b11146 https://github.com/ggml-org/llama.cpp.git $SRC
  [ "$(git -C $SRC rev-parse HEAD)" = 7fe450e19305b828c199d602c23a8337aaa1f03b ] || { echo "$SRC not at b11146"; exit 1; }
fi

if has calib; then
  say "energy probe (tools/energy_calib/calib)"
  (cd tools/energy_calib && clang++ -std=c++17 -O2 -fobjc-arc calib.mm -framework Foundation -framework Metal -framework IOKit -o calib)
  CALIB_TKEYS="$(cat tools/energy_calib/tkeys.txt)" tools/energy_calib/calib therm
fi

check_freeze() {  # $1 venv, $2 freeze file: installed set must equal the frozen set (editable lines aside)
  diff <(grep -v '^#' "$2" | grep -v '^-e' | sort) <(uv pip freeze --python "$1/bin/python" 2>/dev/null | grep -v '^-e' | sort) \
    && echo "$1 matches $2" || { echo "$1 differs from $2 (see diff above)"; exit 1; }
}

if has envs; then
  mkdir -p work/upstream
  say ".venv-bfcl: bfcl-eval 2026.3.23 --no-deps + frozen deps (D-084)"
  SD=work/upstream/bfcl_eval-2026.3.23.tar.gz
  [ -f $SD ] || curl -sfL -o $SD "$(curl -sfL https://pypi.org/pypi/bfcl-eval/2026.3.23/json | python3 -c 'import json,sys;print([u["url"] for u in json.load(sys.stdin)["urls"] if u["packagetype"]=="sdist"][0])')"
  echo "4a3869673721fa59be93d8f55ca92d69ab5797058aed792149c6adafda064bc1  $SD" | shasum -a 256 -c -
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
fi

if has weights; then
  say "weights: pinned revisions, sha256-verified (D-082)"
  # m4-gguf-lfm25-q4_k_m = the heat-soak workload, same file on both M4s (cross-unit anchor, D-087); not a queued run
  python3 scripts/stage_variant.py m4-gguf-lfm25-q4_k_m m4-gguf-nemotron3-q4_k_m m4-gguf-qwen3-8b-q4_k_m m4-gguf-qwen3-8b-q8_0
  [ -f models/phase1/m4-gguf-nemotron3-q8_0/STAGED.json ] || python3 scripts/build_converted_variant.py m4-gguf-nemotron3-q8_0
fi

if has verify; then
  say "verify: unit tests + gold replays through the official checkers"
  python3 -m unittest tests.test_phase1_runner tests.test_phase1_tasks 2>&1 | tail -3
  .venv-bfcl/bin/python benchmarks/phase1/replay_gold_bfcl.py | tail -3
  .venv-tau2/bin/python benchmarks/phase1/replay_gold_tau2.py | tail -3
  PHASE1_OUT=results/2026-10-27_phase1_m4b python3 -m harness.phase1.runner run --list --subset subset_150 --modes on --passes 1 \
    --configs m4-gguf-nemotron3-q4_k_m,m4-gguf-qwen3-8b-q4_k_m,m4-gguf-nemotron3-q8_0,m4-gguf-qwen3-8b-q8_0
fi
say "SETUP DONE. Next: docs/phase1-second-m4.md (dev smoke first)"
