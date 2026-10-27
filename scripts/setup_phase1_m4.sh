#!/usr/bin/env bash
# Phase 1 setup on m4b (D-090: local weights, FP8-derived Q8_0, no LFM). Idempotent; re-run
# after a failure. Reuses weights already in models/; downloads setup dependencies only.
# Needs uv, git, Homebrew and Xcode command line tools. Never run while measuring (D-082).
#
#   bash scripts/setup_phase1_m4.sh            # everything
#   bash scripts/setup_phase1_m4.sh envs     # subset: llama calib envs checks weights verify
set -eo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
export NO_COLOR=1
# The historical workspace fixtures expect portable tar entries and GNU chmod's
# `--` handling. Configure their tools here without changing tasks or gold.
export COPYFILE_DISABLE=1
if [ -x /opt/homebrew/opt/coreutils/libexec/gnubin/chmod ]; then
  export PATH="/opt/homebrew/opt/coreutils/libexec/gnubin:$PATH"
fi
STEPS="${1:-${STEPS:-llama calib envs weights verify}}"
NEMOTRON_Q8=m4-gguf-nemotron3-q8_0-from-fp8
has() { [[ " $STEPS " == *" $1 "* ]]; }
say() { printf '\n== %s\n' "$*"; }

[ "$(uname -s)/$(uname -m)" = Darwin/arm64 ] || { echo "Apple-silicon macOS only"; exit 1; }
for t in uv git clang++ curl; do command -v $t >/dev/null || { echo "missing $t (uv: brew install uv; clang++: xcode-select --install)"; exit 1; }; done
echo "Host: $(sysctl -n hw.model) / $(sysctl -n machdep.cpu.brand_string) / $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB / macOS $(sw_vers -productVersion)"
df -h . | tail -1

if has llama; then
  if [ ! -x /opt/homebrew/opt/coreutils/libexec/gnubin/chmod ]; then
    say "GNU coreutils for the existing workspace fixtures (no task/gold edits)"
    HOMEBREW_NO_AUTO_UPDATE=1 brew install coreutils
    export PATH="/opt/homebrew/opt/coreutils/libexec/gnubin:$PATH"
  fi
  say "llama.cpp b11146 prebuilt (llama-server, llama-quantize) + source tree for the converter"
  mkdir -p work/phase1_setup_m4b
  SETUP_LOG="work/phase1_setup_m4b/setup_mac_$(date +%Y%m%d_%H%M%S).log"
  SKIP_ROSTER=1 bash scripts/setup_mac.sh >"$SETUP_LOG" 2>&1 || {
    cat "$SETUP_LOG"
    echo "scripts/setup_mac.sh failed; log preserved at $SETUP_LOG"
    exit 1
  }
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

source scripts/phase1_common.sh

if has envs; then
  phase1_envs
fi

if has checks; then
  say "isolated CPU verification tools"
  [ -x .venv-check/bin/python ] || uv venv -q .venv-check --python 3.12
  uv pip install -q --python .venv-check/bin/python pytest==8.4.2 ruff==0.14.1 numpy==2.2.6 pandas==2.2.3 matplotlib==3.10.6
fi

if has weights; then
  say "weights: pinned revisions, sha256-verified (D-082)"
  # D-090: no model downloads and no LFM; preserve the local source records.
  python3 scripts/phase1_local_artifacts.py m4-gguf-nemotron3-q4_k_m m4-gguf-qwen3-8b-q4_k_m m4-gguf-qwen3-8b-q8_0
  if [ -f "models/phase1/$NEMOTRON_Q8/STAGED.json" ]; then
    python3 scripts/phase1_local_artifacts.py "$NEMOTRON_Q8"
  else
    python3 scripts/build_converted_variant.py "$NEMOTRON_Q8"
  fi
fi

if has verify; then
  say "verify: unit tests + gold replays through the official checkers"
  PHASE1_OUT=results/2026-10-27_phase1_m4b phase1_verify m4-gguf-nemotron3-q4_k_m,m4-gguf-qwen3-8b-q4_k_m,$NEMOTRON_Q8,m4-gguf-qwen3-8b-q8_0
fi
if has llama && has calib && has envs && has weights && has verify; then
  say "SETUP DONE. Next: docs/phase1-second-m4.md (dev smoke first)"
else
  say "SELECTED STEPS DONE ($STEPS). Full setup still requires every validation gate."
fi
