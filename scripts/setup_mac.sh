#!/usr/bin/env bash
# One-time setup on the benchmark Mac: pinned llama.cpp (D-020: b11146 prebuilt, not Homebrew) + roster GGUFs.
set -eo pipefail
cd "$(dirname "$0")/.."
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then echo "Run this on Apple-silicon macOS."; exit 1; fi
B=b11146
mkdir -p third_party
if [ ! -s third_party/llama-server.path ]; then
  for ext in tar.gz zip; do
    url="https://github.com/ggml-org/llama.cpp/releases/download/$B/llama-$B-bin-macos-arm64.$ext"
    if curl -L --fail -o "third_party/llama-$B.$ext" "$url"; then break; fi
    rm -f "third_party/llama-$B.$ext"
  done
  rm -rf "third_party/llama-$B" && mkdir -p "third_party/llama-$B"
  if [ -f "third_party/llama-$B.tar.gz" ]; then tar -xzf "third_party/llama-$B.tar.gz" -C "third_party/llama-$B";
  else unzip -q "third_party/llama-$B.zip" -d "third_party/llama-$B"; fi
  shasum -a 256 third_party/llama-$B.* | tee "third_party/llama-$B.sha256"
  xattr -dr com.apple.quarantine "third_party/llama-$B" 2>/dev/null || true
  BIN="$(find "$PWD/third_party/llama-$B" -name llama-server -type f | head -1)"
  [ -n "$BIN" ] || { echo "llama-server not found in the release archive"; exit 1; }
  chmod +x "$BIN"
  echo "$BIN" > third_party/llama-server.path
fi
BIN="$(cat third_party/llama-server.path)"
echo "llama-server: $BIN"; "$BIN" --version 2>&1 | tail -2
echo "Free disk:"; df -h . | tail -1
echo "Host: $(sysctl -n hw.model) / $(sysctl -n machdep.cpu.brand_string) / $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB / macOS $(sw_vers -productVersion)"
python3 --version
[ -n "$SKIP_ROSTER" ] || python3 scripts/fetch_models.py   # SKIP_ROSTER=1: Phase 1 hosts (old roster not needed)
python3 -m unittest discover tests
echo "SETUP DONE"
