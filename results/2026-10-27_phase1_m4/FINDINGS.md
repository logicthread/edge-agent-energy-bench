# Phase 1 on the M4 Air: findings so far (2026-10-28)

Every number below comes from this folder: `report.md`, `runs.json` and `tasks.csv`. Regenerate them with `.venv/bin/python -m harness.phase1.runner report --subset subset_150`.

Setup:
- MacBook Air M4, 16 GB, fanless, on AC.
- llama.cpp b11146 Metal, 16K context, greedy decoding, prefix cache on (reset per task).
- Heat-soaked to its throttled steady state before running (D-079, D-085).
- The tasks are the frozen `subset_150`: 100 BFCL v4 single-turn, 30 BFCL v4 multi-turn and 20 tau2 telecom (solo). They are identical for every run (D-086).
- Scoring is the official BFCL / tau2 checkers only.

Energy:
- Source: SMC PSTR (SoC + DRAM), lag-corrected, integrated over each task's wall-clock window.
- Reported **above the idle floor** of each run's own trace.
- Peak memory = lifetime-max `phys_footprint` of llama-server.

## Headline (subset_150, 150 tasks each)

| Model (Q4 GGUF, label) | Thinking | Success | 95% CI | J/task | J/success | Peak GiB | Median task s | Decode tok/s (median) | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| Granite 4.2 3B Q4_K_M (vendor PTQ) | on | **108 (72.0%)** | 64–79% | 1991 | 2765 | 3.52 | 20.2 | 29.5 | 8.2 h |
| LFM2.5 2.6B QAD Q4_0 (vendor QAD) | on* | 103 (68.7%) | 61–76% | **552** | **803** | **1.92** | **7.5** | **49.8** | 1.9 h |
| MiniCPM5 2B Q4_K_M (vendor PTQ) | on | 98 (65.3%) | 57–72% | 1370 | 2096 | 2.29 | 26.7 | 36.8 | 5.3 h |
| MiniCPM5 2B Q4_K_M (vendor PTQ) | off | 77 (51.3%) | 43–59% | 191 | 372 | 2.30 | 5.1 | 41.3 | 0.9 h |

\* LFM2.5 is a reasoning-only model, with no off switch (D-080).

The 95% CIs are Wilson intervals on the subset. They overlap for the three thinking-on runs, so **accuracy differences between them are not significant at n=150**. Energy differences are large.

## Breakdown by source (success, J/task)

| Run | Single-turn (100) | BFCL multi-turn (30) | Telecom (20) |
|---|---|---|---|
| Granite 4.2 Q4_K_M, on | 89%, 222 J | 43%, 5209 J | **30%**, 6006 J |
| LFM2.5 QAD Q4_0 | 85%, **75 J** | **60%**, 1892 J | 0%, 925 J |
| MiniCPM5 Q4_K_M, on | 89%, 212 J | 17%, 5131 J | 20%, 1517 J |
| MiniCPM5 Q4_K_M, off | 74%, 42 J | 10%, 239 J | 0%, 866 J |

## What the data says
1. **LFM2.5 QAD Q4_0 is the energy-efficiency leader.**
   - Its accuracy is within the CI of the best: 68.7% vs Granite's 72.0%.
   - It uses **3.6× less energy per task** than Granite (552 vs 1991 J) and 2.5× less than MiniCPM5 thinking on.
   - It also has the smallest footprint (1.92 GiB) and the fastest decode (49.8 tok/s).
   - J/success: 803 (LFM2.5) vs 2096 (MiniCPM5) vs 2765 (Granite).
2. **Granite 4.2 is the most accurate, and the only model that works at telecom** (6/20). It pays for that with long trajectories: telecom tasks take 6–25 min, use 10–26 tool calls and often fill 13–16K tokens of context.
3. **Thinking is expensive and pays off unevenly** (MiniCPM5, same weights):
   - +14 points overall (51% → 65%) for **7.2× the energy per task** (191 → 1370 J).
   - Single-turn gains 15 points, at 5× the energy.
   - Multi-turn barely moves (10% → 17%) because 19 of its 30 multi-turn tasks overflow the 16K context while thinking.
   - J/success rises 5.6× (372 → 2096).
4. **Reasoning tokens dominate output.** They are 87–96% of all generated tokens with thinking on: mean output per task is 3,979 (MiniCPM5), 3,635 (Granite) and 1,766 (LFM2.5) tokens. Energy tracks generated tokens much more than model size.
5. **Failure modes differ by model** (subset):

   | Run | Main failures |
   |---|---|
   | LFM2.5 | all 20 telecom tasks end in `agent_error`: a text reply where tau2 solo mode requires a tool call (tau2's own rule, D-085) |
   | MiniCPM5, thinking on | 20 context overflows (19 multi-turn, 1 single-turn), 16 `agent_error` |
   | Granite | spread over wrong final state (27), wrong call (7), overflow (4) |

6. **Power is similar across models** (mean 11.8–14.1 W while working), so energy differences come mostly from **time × tokens**, not from instantaneous power.

## Caveats (state these in any presentation)
- **One device, one pass, n=150 per config.** CIs above; no repeats yet.
- **MiniCPM5 thinking-on runs mix two sessions.** 104 of its subset tasks ran on 2026-10-27 at 100% battery. The remaining 46 ran on 2026-10-28 after a new heat soak, with the battery charging from 43% (D-068 asks for 100%). The other runs started at 100% battery (Granite, LFM2.5), or ran on the 27th (MiniCPM5 thinking off).
- **MiniCPM5 thinking-off ran in the full-400 protocol before the subset existed.** Its subset numbers are the same 150 tasks, taken from that run.
- **No output-token cap** beyond the 16K context (user decision, D-085), so thinking models can spend the whole window. A cap would change both accuracy and energy.
- **No constrained decoding** (D-085). Telecom failures from text replies would partly disappear with tool-call grammars, which is a planned ablation.
- Energy is SoC+DRAM on the M4. The RTX box (D-088) measures GPU board energy only, so **do not compare joules across devices**.

## Not run yet (next phase)
- **Q8_0** for MiniCPM5, LFM2.5 and Granite: started, then dropped for time (D-089). A MiniCPM5 Q8_0 stub was set aside as `ABORTED_…` (it loaded the model, then paused before any task).
- **LFM3-1.7B QAD Q4_0** (released 2026-10-27), D-089: config and template ready.
  - It needs llama.cpp ≥ b11935; b11946 is planned, and its download is waiting on operator approval.
  - Runtime-version confound: a proposed anchor re-runs LFM2.5 QAD Q4_0 on b11946.
- **Nemotron 3 Nano 4B and Qwen3-8B** on the second M4 (D-087; runbook `docs/phase1-second-m4.md`). Qwen3-8B Q8_0 may not fit at 16K.
- **RTX box**, all five models at Q4/Q8 (D-088; runbook `docs/phase1-rtx.md`), on a GPU-only energy boundary.
- **Ablations from the spec** (Part C §3B): output-token cap or thinking budget, constrained tool-call decoding, prefix cache off, KV-cache quantization, QAD vs PTQ at the same format (LFM2.5 Q4_0 twin).
- Repeats (≥3 per config, Part C §7) and the full 400-task set, if time allows.
