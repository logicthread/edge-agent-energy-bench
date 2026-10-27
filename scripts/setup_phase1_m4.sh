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

source scripts/phase1_common.sh

if has envs; then
  phase1_envs
fi

if has weights; then
  say "weights: pinned revisions, sha256-verified (D-082)"
  # m4-gguf-lfm25-q4_k_m = the heat-soak workload, same file on both M4s (cross-unit anchor, D-087); not a queued run
  python3 scripts/stage_variant.py m4-gguf-lfm25-q4_k_m m4-gguf-nemotron3-q4_k_m m4-gguf-qwen3-8b-q4_k_m m4-gguf-qwen3-8b-q8_0
  [ -f models/phase1/m4-gguf-nemotron3-q8_0/STAGED.json ] || python3 scripts/build_converted_variant.py m4-gguf-nemotron3-q8_0
fi

if has verify; then
  say "verify: unit tests + gold replays through the official checkers"
  PHASE1_OUT=results/2026-10-27_phase1_m4b phase1_verify m4-gguf-nemotron3-q4_k_m,m4-gguf-qwen3-8b-q4_k_m,m4-gguf-nemotron3-q8_0,m4-gguf-qwen3-8b-q8_0
fi
say "SETUP DONE. Next: docs/phase1-second-m4.md (dev smoke first)"
