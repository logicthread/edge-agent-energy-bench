## Findings (hand-written 2026-10-15; revised ~21:45 after finding a display confound (see §0); final numbers 23:35 after 3 repeats)

### 0. Correction: the display toggled during the run
- caffeinate didn't hold the display in one state. The IOReport `DISP` channel shows it **off** during A1, C1, all hot task runs and cool repeat r1, and **on** during A3, cool r0 and the start of the soak.
- The backlight costs ≈ 1.0 W (median cool idle PSTR 3.73 W with the display on vs 2.75 W off).
- My first write-up (~20:15) compared display-on cool tasks with display-off hot tasks, so it overstated the thermal saving ("13–39% per task").
- All numbers below use **cPSTR with a per-sample floor**: P0_on or P0_off according to each sample's own display state. A display-off-only subset is reported as a robustness check, and it agrees.

**Setup.**
- On AC at 99–100% battery, display at max brightness (assumed unchanged), Low Power Mode off.
- llama.cpp b11146 Metal; the same four GGUFs as `models/manifest.json`; temperature 0.
- "Cool" = waited until macOS thermal state was nominal and the max GPU/SoC sensor was ≤ 50 °C.
- "Hot" = straight after a 20-min sustained decode soak, plus a 3-min decode heater before each model.

**Energy metric used in the charts: cPSTR.** System power (SMC PSTR) minus the cool-idle floor that matches the display state at that moment (§0). The tables also give raw PSTR and the old "own idle" Δ.

Why the switch: once the chip is hot, its idle power is higher (leakage), so subtracting each run's own idle would hide part of what a hot chip costs. With one common floor, the hot numbers keep that cost.

### 1. Calibration is stable across 6 runs, battery/AC and cool/hot
- DRAM channel: 30.8–31.5 pJ/B.
- Memory subsystem (DRAM + DCS + AMCC): 68.6–70.3 pJ/B.
- GPU: 2.72–2.89 pJ/FLOP.
- C1–C4 pass in every run. C5b (IOReport idle drift) fails in every run, because its threshold is relative to a ~0.2 W base.
- C5a (PSTR idle drift) failed once (A1 run 2).
- PSTR pJ/B moves more (84–105), because PSTR updates at ~1 Hz with a lag and also sees temperature-dependent leakage.

### 2. Fixed model order heats the later models (method lesson)
- In the A1 runs, models run back-to-back: LFM → Granite → Qwen → Gemma.
- Qwen's decode reaches ~100 °C, so Gemma runs at thermal state 1, with lower tok/s and a smaller GPU share.
- A3 (cooldown before each model) gives Gemma's true cool numbers: 58.3 tok/s and 391 mJ/token cPSTR, consistent with the battery runs.
- Conclusion: the order of a benchmark is a confounder on a fanless machine. Cool down per model, or randomize the order.

### 3. Throttling on the fanless Air: slower, but cheaper per token
- **Sustained load.** 20 min of LFM2.5 decode, starting already warm.
  - tok/s fell from ~45 to ~36–38 within 2 min, then settled around 38–42.
  - The cool rate is ~58 tok/s, so sustained throughput is ~30% lower.
  - System power fell from ~27 W (cool decode) to ~12.7 W, and GPU power from ~10.5 W to ~2.3 W.
  - macOS thermal state stayed at 1 ("fair"), and the die held at ~73 °C (cool decode peaks at 78–100 °C).
- **Energy per token goes down when throttled.** Decode is limited by memory bandwidth, so at lower GPU clocks (and voltage) the GPU still keeps most of the DRAM bandwidth busy, while spending far less power doing it.
  - LFM2.5 in the soak: ~225–260 mJ/token at 24–28 ms/token, vs ~410 mJ/token at 17 ms/token cool.
  - The hot bench run (C1) shows the same effect even at near-full speed: LFM2.5 at 56.9 tok/s (−2%) draws 6.2 W GPU (vs 10.5 W) and 320 mJ/token (vs 407–420).
- **Clean bench replication (both display off): cool per-model run 2 vs. hot bench 2 after a 10-min soak.**

  | model | decode tok/s cool → hot | decode mJ/token (cPSTR) | pp2048 tok/s | pp2048 mJ/token |
  |---|---|---|---|---|
  | LFM2.5 | 58.2 → 56.2 | 407 → 300 (−26%) | 577 → 510 | 51.2 → 40.2 (−21%) |
  | Granite | 33.0 → 32.1 | 611 → 578 (−5%) | 375 → 331 | 69.3 → 52.9 (−24%) |
  | Qwen3.5 | 30.5 → 26.4 | 881 → 731 (−17%) | 311 → 246 | 89.0 → 56.5 (−37%) |
  | Gemma 4 | 58.9 → 49.8 | 382 → 249 (−35%) | 679 → 543 | 41.1 → 27.9 (−32%) |

  Prefill is compute-bound, so it loses more speed (−12% to −21%) than decode; it saves 21–37% energy per token, decode 5–35%.

  *Corrected 2026-10-16:* the LFM and Gemma decode and the Qwen pp2048 hot values were 357, 338 and 71.7 before. The old steady-window rule (GPU > 50% of its peak) caught only the short start-up power spike above a throttled plateau, so throttled rows were measured 10–25% too high. Fixed in `analyze.py` (D-063); `report.md` is regenerated.
- **Where the saving comes from** (`figs/decode_j_per_token_breakdown.png`): DRAM and DCS+AMCC energy per token are the same cool and hot. The bytes per token don't change, and neither does their cost per byte (calibration: 30.8 vs 31.5 pJ/B). All of the saving is GPU energy, from lower clock and voltage. So quantization (fewer bytes) and thermal/DVFS state (cheaper compute per byte moved) act on *different* parts of decode energy.
- **Agent tasks: real, but smaller and concentrated in long tasks.**
  - All 120 cool/hot pairs (same model, task, repeat; 3 repeats) produced *identical* output tokens, steps and outcomes. So the difference is only the hardware state.
  - Cool runs spent 0% of the time in thermal state ≥1; hot runs spent 100%.
  - Display-off-only pairs (77), total task energy hot/cool: LFM 0.80, Qwen 0.83, Gemma 0.84, Granite 0.65. For the larger half of the tasks: 0.75, 0.81, 0.80 and 0.63. All 120 pairs, display-corrected: 0.79, 0.82, 0.86 and 0.65.
  - The *median* task barely changes (0.96–0.98) for LFM, Qwen and Gemma. Short tasks are dominated by prefill, tool calls and idle, where throttling doesn't matter.
  - Granite saves ~35% on every task. Its cool runs draw the most GPU power (~10 W during tasks), so the power cap bites hardest there.
  - Latency cost: median +2% to +8% (Granite +25%).
  - Success is unchanged (it can't change with identical tokens).

What this means:
- On this machine, the OS's thermal management works like an energy-saving mode for *sustained* LLM decode. Full-speed decode spends extra power for little extra speed. For short agent tasks the effect is small.
- For the study, **thermal state is a first-class experimental variable**. A J/token or J/task number without the thermal state attached isn't reproducible.
- Every result row should carry thermal state and die temperature, as the traces now do.

### 4. Agent tasks: accuracy vs. energy (cool, 3 attempts per task)

| model | success | mean J/task (cPSTR) | J/success (cPSTR) |
|---|---|---|---|
| LFM2.5-2.6B | 21/30 | ~468 | ~668 |
| Qwen3.5-4B | 21/30 | ~540 | ~772 |
| Granite-4.0-H-Micro | 12/30 | ~135 | ~339 |
| Gemma 4 E2B | 18/30 | ~748 | ~1246 |

- At temperature 0, repeats 2 and 3 reproduced every outcome, so this is still effectively 10 distinct tasks. The repeats measure energy repeatability, not accuracy.
- LFM2.5 matches Qwen3.5's success for ~13% less energy per task.
- Granite is the cheapest per success, because its attempts are short (it gives up or finishes fast), but it solves only 40%.
- Gemma is the most expensive. It reasons on every step (D-029a: thinking mode isn't controlled yet), producing many tokens: ~278 mJ per output token is cheap per token, but there are a lot of tokens.
- The 95% CIs on success are wide (the Wilson intervals in the table treat the 30 attempts as independent, which they aren't; with 10 distinct tasks, 7/10 is really 40–89%). The ranking LFM ≈ Qwen > Gemma > Granite is *not* statistically settled. Accuracy needs more tasks, not more repeats.
- Accuracy is identical to the 2026-10-04 scoring run (7/4/7/6), so outcomes reproduce.

### 5. Energy per output token in agent tasks vs. pure decode
- Cool runs, mJ per output token: agent tasks vs. the pure-decode benchmark.
  - LFM: 335 vs ~410.
  - Gemma: 276 vs ~390.
  - Qwen: 705 vs ~890–970.
  - Granite: 746 vs ~610–625.
- That's surprising, because task energy also pays for prefill (long tool schemas, growing context), tool execution and idle gaps.
- A likely reason (not verified): task decode runs in short bursts between tool calls, so the GPU may not ramp to the clocks that a sustained decode benchmark reaches. That's the same DVFS effect as §3.
- Granite's attempts are short and prefill-heavy (few output tokens), which fits its higher per-token cost.
- Either way, "decode J/token × tokens" doesn't predict task energy. Measure the task.

### Caveats
- The display toggled on/off (§0): ≈ 1.0 W of backlight. cPSTR removes it per sample. The display-off-only subset agrees.
- AC at ~100% charge: PSTR may still include a small trickle-charge component. The battery runs gave consistent calibration constants (§1).
- No external-meter validation yet (D-036).
- The 1-in-~1300 trace lines that couldn't be rebuilt (harness output spliced into the trace) were gap-filled with neighbour means. Coverage of task time is 1.000 ± 0.0005.
- The soak started warm, so its "first-3 → last-3 −8.6%" understates the drop. Compare with the cool rate instead (§3).
