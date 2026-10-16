#!/bin/bash
# Serial quantization-study pipeline for one model (GPU jobs never overlap: run models one after another).
# usage: tools/quant/pipeline.sh <lfm|granite|qwen> [source.gguf.ok to wait for]
set -e
cd "$(dirname "$0")/../.."
M=$1; PY=.venv/bin/python; RUN=results/2026-10-17_mixed_precision_4gb
[ -n "$2" ] && until [ -f "$2" ]; do sleep 30; done
while pgrep -f "tools/quant/energy.py" >/dev/null; do sleep 30; done  # never overlap an energy run
echo "[$(date +%T)] $M: start"
# 1. reference + uniform ladder + group probes + per-block probes (study.py skips rows already in kl.jsonl)
$PY tools/quant/study.py $M vendor u_q8 u_q6k u_q5k u_q4k km_q4km p_embed p_ffn_gate_up p_ffn_down p_attn
$PY tools/quant/study.py $M $($PY -c "import sys;sys.path.insert(0,'tools/quant');import recipes as R;print(' '.join(k for k in R.RECIPES['$M'] if k.startswith(('p_','pb'))))")
# keep only energy-run candidates on disk (every recipe rebuilds bit-identically from source + imatrix)
rm -f work/quant/$M/u_q4k.gguf work/quant/$M/u_q5k.gguf work/quant/$M/km_q4km.gguf
# 2. knapsack allocations at iso-memory points and at the 4 GB-tier fill budget
$PY tools/quant/allocate.py $M ks_iso_vendor iso:vendor
$PY tools/quant/allocate.py $M ks_iso_q5k iso:u_q5k
$PY tools/quant/allocate.py $M ks_iso_q6k iso:u_q6k
TOP=q8_0; [ $M = lfm ] && TOP=q8_0,f16  # F16 only where the source is BF16
$PY tools/quant/allocate.py $M ks_fill36 fill:3.6 --types q4_k,q5_k,q6_k,$TOP
$PY tools/quant/study.py $M ks_fill36 ks_iso_vendor ks_iso_q5k ks_iso_q6k
rm -f work/quant/$M/ks_iso_*.gguf
# 3. measured peak footprint (d065 flags) of every kept recipe
$PY tools/energy_calib/footprint.py $RUN/footprint_$M d065 $(ls work/quant/$M/{u_q8,u_q6k,ks_fill36}.gguf 2>/dev/null)
rm -f work/quant/$M/base_*.kld
echo "[$(date +%T)] $M: done; disk free $(df -h . | awk 'NR==2{print $4}')"
