## Conditions (2026-10-16)
- Re-run of the 2026-10-15 AC campaign with **display brightness 0** (user set backlight fully off), to remove the display confound (D-061) found in the previous run.
- On AC, battery 100% charged, Low Power Mode off. Same models, steps and code as 2026-10-15 (campaign.py, brightness note now recorded per step).
- Pre-start idle check: PSTR 2.74 W (≈ the display-off floor P0_off 2.75 W of the previous run).
- Ran 00:29–06:08 unattended. 14 phases, all ok: A1 ×3, A3 ×2, cool tasks ×3, soak, hot bench ×2, hot tasks ×3 (`campaign.log`). Same phase set as 2026-10-15.

## Findings (hand-written 2026-10-16 morning)

### 0. Display confound is gone
- IOReport `DISP` reads ≈ 0.01 W all night, so every sample counts as "display off" (120/120 task pairs). No display correction is involved anywhere.
- The cool-idle floor is **1.94 W**, not the 2.75 W "display off" floor of 2026-10-15. Last night's "off" state still drew ~0.8 W more. I can't tell from the logs why (possibly display sleep with the panel still powered vs. backlight at 0). So absolute cPSTR numbers across the two nights differ by ~0.8 W × task time. Raw PSTR and own-idle Δ agree within ±5% (§3).

### 1. Calibration: 7th and 8th runs agree
- DRAM 30.86–31.13 pJ/B, memory subsystem 67.9–69.9 pJ/B, GPU 2.57–2.90 pJ/FLOP. C1–C4 pass in all 5 runs; C5a passes in all.

### 2. Unexplained slow window, 01:18–~02:45 (new, important for method)
- Same tokens, same tasks, but per-step decode speed was ~20–25% lower in this window: median LFM 36.0 vs 43.4–44.7 tok/s, Qwen 16.3 vs 20.8–20.9, Gemma 34.8 vs 44.5–44.8 (cool r0 vs cool r1/r2). Granite was unaffected (32.8 vs 32.5). Hot LFM r0 (02:31) was also slow (32.6 vs 44).
- Inside the window: GPU power while busy was lower (Gemma median 2.1 vs 3.0 W), DRAM power lower, die cooler (~70 vs ~76 °C), thermal state 0. That looks like a lower GPU clock state, not contention: ANE stays 0, idle CPU/GPU power looks normal, and `pmset -g log` shows no thermal, power-source or Low Power Mode events (only caffeinate assertions).
- **Cause unknown.** The llama-bench runs before (A3, 01:00–01:16) were at full speed.
- Effect on results: in the cool r0 runs of LFM/Qwen/Gemma, tasks took ~25% longer and **used ~13–20% less energy**. Those cool r0 pairs are the 15 points at "hot faster but costs more" in `figs/thermal_paired_ratios.png`. So the same lever as throttling (lower clocks → less energy per token) also operated here, without heat.
- Affected phases: cool tasks r0 (LFM, Qwen, Gemma), soak (02:00–02:20), first hot bench (02:20–02:28), hot tasks r0 (LFM). The soak's 32–33 tok/s plateau (vs 38–42 on 2026-10-15) may be partly this, not only heat.
- So the clean thermal comparison below uses **repeats r1 and r2 only**, which ran after the window.
- Also, 2026-10-15's task decode speeds were steady all evening but ~10–12% below tonight's normal (LFM ~38–40 vs ~44, Qwen 18.3 vs 20.9, Gemma ~39 vs 44.5). llama-bench decode was identical both nights (LFM 58.3 tok/s). Candidates (unverified): display state/backlight power budget, ambient temperature. **Short llama-bench numbers don't reveal the clock state that long agent runs get.** Proposal: record per-step decode tok/s with every task row and flag runs whose speed departs from the per-model reference (D-062).

### 3. Thermal result reproduces (clean pairs r1+r2, 20 pairs per model)

| model | total energy hot/cool | median task hot/cool | total latency hot/cool | 2026-10-15 total energy (same pairs) |
|---|---|---|---|---|
| LFM2.5-2.6B | 0.81 | 0.97 | 1.05 | 0.80 |
| Granite-4.0-H-Micro | 0.75 | 0.74 | 1.17 | 0.66 |
| Qwen3.5-4B | 0.85 | 0.96 | 1.09 | 0.83 |
| Gemma 4 E2B | 0.89 | 0.99 | 1.05 | 0.86 |

- All 120 pairs again have identical tokens and outcomes.
- Heat-soaked runs save 11–19% total task energy (Granite 25%), concentrated in the long tasks; the median task barely changes. Same picture as 2026-10-15, within 1–3 points except Granite (−25% vs −34%).
- Over all 3 repeats (incl. the slow-window r0) the totals are 0.80 / 0.76 / 0.90 / 0.94 (`report.md`); those mix in the anomaly of §2.

### 4. Bench: cool (cooldown per model) vs. hot (after 10-min soak), both nights

Decode mJ/token cPSTR and pp2048 mJ/token. These use the corrected steady-window rule (D-063); 2026-10-15's hot values were 10–25% too high before the fix.

| model | 2026-10-15 decode | 2026-10-16 decode | 2026-10-15 pp2048 | 2026-10-16 pp2048 |
|---|---|---|---|---|
| LFM2.5 | 407 → 300 (−26%) | 431 → 352 (−18%) | 51.3 → 40.3 (−21%) | 53.0 → 46.4 (−12%) |
| Granite | 611 → 579 (−5%) | 644 → 644 (0%) | 69.3 → 52.9 (−24%) | 71.9 → 63.6 (−12%) |
| Qwen3.5 | 882 → 731 (−17%) | 917 → 737 (−20%) | 89.0 → 56.5 (−37%) | 93.5 → 65.5 (−30%) |
| Gemma 4 | 382 → 249 (−35%) | 400 → 282 (−29%) | 41.1 → 27.9 (−32%) | 41.0 → 30.3 (−26%) |

- Tonight's 10-min soak heated the machine less: LFM and Granite finished at thermal state 0. That would fit a cooler room overnight (not measured), and the savings are smaller where there was less throttling.
- Decode speed cost when hot: 0% to −15% (larger for Qwen and Gemma, which throttled).

### 5. Accuracy vs. energy (cool)

| model | success | J/success cPSTR, all 3 repeats | J/success, r1+r2 only | 2026-10-15 (all 3) |
|---|---|---|---|---|
| LFM2.5-2.6B | 21/30 | 695 | 710 | 668 |
| Qwen3.5-4B | 21/30 | 800 | 824 | 772 |
| Granite-4.0-H-Micro | 12/30 | 344 | 345 | 339 |
| Gemma 4 E2B | 18/30 | 1307 | 1356 | 1246 |

- Outcomes are identical to 2026-10-15 and 2026-10-04 (7/4/7/6 of 10 tasks).
- Ranking and ratios reproduce: LFM matches Qwen's success at ~13% less energy; Gemma costs ~1.9× LFM per success; Granite cheapest per success but 40%.
- Tonight's cPSTR J/success is 2–5% above 2026-10-15's because the floor subtracted is 0.8 W lower (§0). On raw PSTR tonight's mean J/task is 4–5% *below* 2026-10-15. Absolute J/success therefore carries a ±5% floor/state uncertainty across sessions; within-session comparisons don't.

### Caveats
- §2's slow window is unexplained; it contaminates r0 and the soak.
- No ambient temperature log. Overnight room temperature likely differed from 2026-10-15 evening.
- No external meter (D-036).
