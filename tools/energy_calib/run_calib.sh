#!/bin/zsh
# Build + run the M4 energy calibration, then measure llama.cpp prefill/decode energy.
# Plug in the charger with battery at 100%, fixed screen brightness, close other apps.
set -e -o pipefail  # pipefail: a failing `calib run` must not be masked by `| tee`
ROOT="${0:A:h:h:h}"  # resolve before cd: ${0:A} is relative to the cwd (bug in run 2, 2026-10-15)
cd "${0:A:h}"
OUT="${OUT:-$ROOT/results/$(date +%Y-%m-%d)_energy_calib}"; mkdir -p "$OUT"  # OUT overridable (battery vs charger runs)
clang++ -std=c++17 -O2 -fobjc-arc calib.mm -framework Foundation -framework Metal -framework IOKit -o calib
pmset -g batt | tee "$OUT/battery.txt"
{ echo "date: $(date -Iseconds)"; sw_vers; echo "chip: $(sysctl -n machdep.cpu.brand_string)  mem: $(sysctl -n hw.memsize)";
  pmset -g batt; echo "lowpowermode: $(pmset -g | awk '/lowpowermode/{print $2}')";
  echo "brightness (user-reported): ${BRIGHTNESS:-unreported}"; echo "top CPU procs:"; ps -Ao pcpu,comm -r | awk 'NR<=6'; } > "$OUT/conditions.txt"  # awk not head: head's early exit SIGPIPEs under pipefail
./calib calib 10 | tee "$OUT/calib.txt"
BENCH="$ROOT/third_party/llama-b11146/llama-b11146/llama-bench"
[[ -x $BENCH ]] || { echo "llama-bench not found: $BENCH" >&2; exit 1; }
for m in LFM2.5-2.6B-QAD-Q4_0 granite-4.0-h-micro-Q4_0 Qwen3.5-4B-Q4_K_M gemma-4-E2B_q4_0-it; do
  ./calib run "$BENCH -m $ROOT/models/$m.gguf -ngl 99 -p 0 -n 256 -r 3 -o json > $OUT/${m}_tg.json 2>>$OUT/llama-bench.stderr.log" | tee "$OUT/${m}_tg_energy.txt"
  ./calib run "$BENCH -m $ROOT/models/$m.gguf -ngl 99 -p 512 -n 0 -r 3 -o json > $OUT/${m}_pp.json 2>>$OUT/llama-bench.stderr.log" | tee "$OUT/${m}_pp_energy.txt"
  # longer prefill (D-056): pp512 windows were too short for a stable PSTR reading on fast models
  ./calib run "$BENCH -m $ROOT/models/$m.gguf -ngl 99 -p 2048 -n 0 -r 3 -o json > $OUT/${m}_pp2048.json 2>>$OUT/llama-bench.stderr.log" | tee "$OUT/${m}_pp2048_energy.txt"
done
# thermal-throttle check (fanless Air): repeat decode of the first model at the end
m=LFM2.5-2.6B-QAD-Q4_0
./calib run "$BENCH -m $ROOT/models/$m.gguf -ngl 99 -p 0 -n 256 -r 3 -o json > $OUT/${m}_tg_rerun.json 2>>$OUT/llama-bench.stderr.log" | tee "$OUT/${m}_tg_rerun_energy.txt"
pmset -g batt >> "$OUT/conditions.txt"
python3 analyze.py "$OUT" > /dev/null && echo "summary -> $OUT/summary.md"
echo "DONE -> $OUT"
