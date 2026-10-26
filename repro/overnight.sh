#!/bin/zsh
# Overnight 2026-10-25: slots 7..13 back to back; analyze + commit + push after each slot.
cd "${0:A:h}/.."
LOG=work/repro/overnight.log
say() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
commit() {
  .venv-repro/bin/python repro/analyze.py >> $LOG 2>&1 || say "analyze failed"
  git add results/2026-10-17_repro_quant_tradeoffs
  git commit -q -m "Repro slot $1: $2 (overnight run)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push -q >> $LOG 2>&1
  say "committed slot $1"
}
for s in 7 8 9 10 11 12 13; do  # labels only; each iteration runs the next unfinished slot
  if [[ $s == 10 ]]; then
    # GGUFs need ~60 GB; free disk is ~37 GB. MLX conversions are deterministic and regenerable in ~1 min each.
    n=$(ls results/2026-10-17_repro_quant_tradeoffs/perf/ | grep -E "__mlx-(bf16|q8|q4)\.json$" | wc -l | tr -d ' ')
    if [[ $n == 15 ]]; then
      say "all 15 MLX perf results present; freeing work/repro/mlx for GGUFs"
      rm -rf work/repro/mlx
    else
      say "only $n/15 MLX perf results; keeping mlx dir"
    fi
    df -h . | tail -1 | tee -a $LOG
  fi
  pmset -g batt | head -1 | tee -a $LOG
  say "slot $s begin"
  .venv-repro/bin/python repro/slots.py run 1 >> $LOG 2>&1  # "run N" = next N unfinished slots
  say "slot $s exit rc=$?"
  case $s in 7|8|9) d="MLX energy";; 10|11) d="llama.cpp convert/quality";; *) d="llama.cpp energy";; esac
  commit $s "$d"
done
say "overnight done"
