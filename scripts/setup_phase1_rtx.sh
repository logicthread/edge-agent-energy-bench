#!/usr/bin/env bash
# Phase 1 setup on a Linux + NVIDIA RTX box (D-088). Same tasks, subset, weights, chat templates, checkers and
# protocol as the M4s; llama.cpp b11146 built from source with CUDA (no prebuilt CUDA binary for Linux).
# Idempotent; re-run after a failure. Downloads ~36 GB of weights (+~16 GB transient for the Nemotron Q8_0 build).
#
#   bash scripts/setup_phase1_rtx.sh
#   STEPS="envs verify" bash scripts/setup_phase1_rtx.sh      # any of: llama envs weights verify
#   STRICT_FREEZE=0 ...                                        # warn (not fail) if Linux wheels differ from the freeze
set -eo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
export NO_COLOR=1
STEPS="${STEPS:-llama envs weights verify}"
has() { [[ " $STEPS " == *" $1 "* ]]; }
say() { printf '\n== %s\n' "$*"; }

[ "$(uname -s)" = Linux ] || { echo "Linux only (Windows: use WSL2 with the NVIDIA driver's WSL support)"; exit 1; }
for t in uv git curl cmake gcc g++ nvidia-smi nvcc python3; do
  command -v $t >/dev/null || { echo "missing $t (CUDA toolkit for nvcc; uv: curl -LsSf https://astral.sh/uv/install.sh | sh)"; exit 1; }
done
nvidia-smi --query-gpu=index,name,driver_version,memory.total,power.limit --format=csv
nvcc --version | tail -2
df -h . | tail -1
mkdir -p work/upstream third_party

if has llama; then
  say "llama.cpp b11146 from source, CUDA (llama-server, llama-bench, llama-quantize)"
  SRC=third_party/llama.cpp-b11146-src
  [ -d $SRC/.git ] || git clone -q --depth 1 --branch b11146 https://github.com/ggml-org/llama.cpp.git $SRC
  [ "$(git -C $SRC rev-parse HEAD)" = 7fe450e19305b828c199d602c23a8337aaa1f03b ] || { echo "$SRC not at b11146"; exit 1; }
  if [ ! -x $SRC/build-cuda/bin/llama-server ]; then
    cmake -S $SRC -B $SRC/build-cuda -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
      -DCMAKE_CUDA_ARCHITECTURES=native > work/upstream/llama-cmake.log
    cmake --build $SRC/build-cuda -j"$(nproc)" --target llama-server llama-bench llama-quantize > work/upstream/llama-build.log
  fi
  echo "$ROOT/$SRC/build-cuda/bin/llama-server" > third_party/llama-server.path
  $SRC/build-cuda/bin/llama-server --version 2>&1 | grep -E "^version|built with"
  { nvcc --version | tail -1; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > work/upstream/llama-build-env.txt
fi

source scripts/phase1_common.sh

if has envs; then
  phase1_envs
fi

# Default RTX queue: all five models at Q4 and Q8 (GGUF, same files as the M4 configs).
CONFIGS=m4-gguf-minicpm5-q4_k_m,m4-gguf-lfm25-qad-q4_0,m4-gguf-granite42-q4_k_m,m4-gguf-nemotron3-q4_k_m,m4-gguf-qwen3-8b-q4_k_m,m4-gguf-minicpm5-q8_0,m4-gguf-lfm25-q8_0,m4-gguf-granite42-q8_0,m4-gguf-nemotron3-q8_0,m4-gguf-qwen3-8b-q8_0

if has weights; then
  say "weights: pinned revisions, sha256-verified (D-082); m4-gguf-lfm25-q4_k_m = heat-soak workload only"
  python3 scripts/stage_variant.py m4-gguf-lfm25-q4_k_m $(echo $CONFIGS | tr , '\n' | grep -v nemotron3-q8_0)
  [ -f models/phase1/m4-gguf-nemotron3-q8_0/STAGED.json ] || python3 scripts/build_converted_variant.py m4-gguf-nemotron3-q8_0
fi

if has verify; then
  say "verify: NVML probe, unit tests, gold replays, queue"
  python3 -m harness.phase1.nvprobe selftest
  phase1_verify $CONFIGS
fi
say "SETUP DONE. Next: docs/phase1-rtx.md (dev smoke first)"
