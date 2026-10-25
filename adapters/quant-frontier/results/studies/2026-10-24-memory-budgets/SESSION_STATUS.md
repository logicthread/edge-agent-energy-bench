# Completed allocation handoff

Status: **complete; no owned GPU producer remains and no further launch is scheduled**. Booking: 24 October 2026,18:00–20:00 IST. The final repeat stopped when unrelated GPU PID616280 appeared; its affected point is quarantined. Do not restart GPU work without a new user authorization and allocation.

Server `team05@10.4.25.63`, project `/data/cs3406/team05/quant-frontier`. Cached checkpoints/data remain at `artifacts/slot-20261016-1800`; training inputs remain at `artifacts/mixed-precision-calibration/`. No model download or transfer was required in this allocation. No credentials are stored in this handoff.

## Frozen runtime identities

- `campaign-code/mixed-precision/src`:61b9e6c9d66886c8a9a28e80413fe9062d5839dc209855a5837a23e7d60fa540 — Falcon,Smol,Gemma original/vendor QAT and their repeats.
- `campaign-code/mixed-precision-b1/src`:44f4dc0a02f8ff79a557c5eb12017e1d3115e16668e36a3e9d83903150d812e9 — Qwen,Phi,Granite. Adds only allowlisted unpadded B1 quality; larger batches remain unsupported. Only backend/evaluation differ from the parent. Twelve CPU tests and24heldout GPU acquisitions verified this path.
- Original `src/quant_frontier`, earlier frozen sources, historical results and AGENTS.md were not changed. October23 experimental metrics/policies remain discarded.

## Remote results, all collected locally

Each path ends in `/slot-20261024-1800`:

- `results/memory-budget-studies`:pilot,90complete records.
- `results/memory-budget-studies-extension`:Gemma pair,84complete plus38unsupported/dependent Qwen attempts.
- `results/memory-budget-studies-native-b1`:Qwen/Phi/Granite,156complete.
- `results/memory-budget-repeats`:47complete,onequarantined.
- `results/memory-budget-diagnostics`:separate Falcon Nsight trio under `falcon-predeclared-trio`.

Local canonical archives/receipts/audits: `results/studies/2026-10-24-memory-budgets/raw/`. README links the final seven-page report, initial63figure set, repeated-policy ranges/frontiers, Nsight reports and teammate comparison. Raw archives include all failure evidence and source/dataset/model identities; weights are excluded.

## Portable commands

Use `scripts/run_memory_budget_study.py` with a fresh config and explicit aware timestamps for a future slot. Default mode previews; `--execute` is required. Preserve lexical `.venv/bin/python` (do not resolve its symlink). `scripts/run_memory_budget_repeats.py` reuses byte-exact frozen plans, fresh campaign controls and independent deadlines. Use the matching library/source digest. The dated configs in `configs/` are historical and cannot run outside their recorded window.

After a stopped export, collect with `scripts/collect_mixed_precision_results.py --remote-session-dir ABSOLUTE_PATH`; a done campaign between stages is not the entire workflow's completion. CPU tools: audit_memory_budget_metrics.py, plot_memory_budget_results.py, analyze_memory_budget_repeats.py, report_mixed_nsight.py, build_memory_budget_report.py. Their help documents arguments. Never include profiler replay timings or energy in performance frontiers.

## Interpretation and next work

Official serving-memory filters5/6/8/10/12GiB, supplementary smaller bins; actual self-limit12GiB, admin quota unknown. Quality is same-checkpoint BF16-relative,32767token targets and128ARCitems; repetitions reuse those examples. GPU request energy differs from M4 decode/system-above-idle domains. Vendor QAT targetsQ4_0,notNF4. The provided teammate report motivates matched-memory controls, representative agent TRAIN data, BF16-teacher KL and multi-choice allocation; see reference/COMPARISON.md. These are future work, not completed experiments.
