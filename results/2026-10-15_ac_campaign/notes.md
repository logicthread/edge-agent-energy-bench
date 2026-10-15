## Findings (hand-written 2026-10-15 ~20:15, from the tables above; numbers that change with later repeats are regenerated, this text is not)

**Setup.**
- On AC at 99–100% battery, display at max brightness (assumed unchanged), Low Power Mode off.
- llama.cpp b11146 Metal; the same four GGUFs as `models/manifest.json`; temperature 0.
- "Cool" = waited until macOS thermal state was nominal and the max GPU/SoC sensor was ≤ 50 °C.
- "Hot" = straight after a 20-min sustained decode soak, plus a 3-min decode heater before each model.

**Energy metric used in the charts: cPSTR.** System power (SMC PSTR) minus one common floor, P0 = median idle PSTR of the cool runs (≈ 3.0 W, mostly the max-brightness display). The tables also give raw PSTR and the old "own idle" Δ.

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
- **Agent tasks show it too, cleanly.**
  - All 40 cool/hot pairs (same model, task, repeat) produced *identical* output tokens, steps and outcomes (50,358 tokens each side). So the difference is only the hardware state.
  - Cool runs spent 0% of the time in thermal state ≥1; hot runs spent 100%.
  - Median energy ratio hot/cool: LFM 0.87, Qwen 0.85, Gemma 0.87, Granite 0.61.
  - Median latency ratio: 1.06, 1.04, 1.03 and 1.19.
  - Success is unchanged (it can't change with identical tokens).

What this means:
- On this machine, the OS's thermal management works like an energy-saving mode for LLM inference. Full-speed ("race to idle") decode wastes energy.
- For the study, **thermal state is a first-class experimental variable**. A J/token or J/task number without the thermal state attached isn't reproducible.
- Every result row should carry thermal state and die temperature, as the traces now do.

### 4. Agent tasks: accuracy vs. energy (cool, 1 attempt per task so far)

| model | success | mean J/task (cPSTR) | J/success (cPSTR) |
|---|---|---|---|
| LFM2.5-2.6B | 7/10 | ~504 | ~720 |
| Qwen3.5-4B | 7/10 | ~581 | ~830 |
| Granite-4.0-H-Micro | 4/10 | ~141 | ~352 |
| Gemma 4 E2B | 6/10 | ~803 | ~1340 |

- LFM2.5 matches Qwen3.5's success for ~13% less energy per task.
- Granite is the cheapest per success, because its attempts are short (it gives up or finishes fast), but it solves only 40%.
- Gemma is the most expensive. It reasons on every step (D-029a: thinking mode isn't controlled yet), producing many tokens: 280–300 mJ per output token is cheap per token, but there are a lot of tokens.
- The success rates come from 10 tasks each, so the 95% CIs are wide (e.g. 40–89% for 7/10). The ranking LFM ≈ Qwen > Gemma > Granite is *not* statistically settled. More repeats are running, but at temperature 0 repeats mostly re-measure energy, not accuracy. Accuracy needs more tasks.
- Accuracy is identical to the 2026-10-04 scoring run (7/4/7/6), so outcomes reproduce.

### 5. Energy per output token in agent tasks vs. pure decode
- Cool runs, mJ per output token: agent tasks vs. the pure-decode benchmark.
  - LFM: 360 vs ~410.
  - Gemma: 298 vs ~391.
  - Qwen: 761 vs ~890–970.
  - Granite: 780 vs ~613–627.
- That's surprising, because task energy also pays for prefill (long tool schemas, growing context), tool execution and idle gaps.
- A likely reason (not verified): task decode runs in short bursts between tool calls, so the GPU may not ramp to the clocks that a sustained decode benchmark reaches. That's the same DVFS effect as §3.
- Granite's attempts are short and prefill-heavy (few output tokens), which fits its higher per-token cost.
- Either way, "decode J/token × tokens" doesn't predict task energy. Measure the task.

### Caveats
- Display at max brightness: P0 ≈ 3.0 W of every second is mostly backlight. cPSTR removes it.
- AC at ~100% charge: PSTR may still include a small trickle-charge component. The battery runs gave consistent calibration constants (§1).
- No external-meter validation yet (D-036).
- The 1-in-~1300 trace lines that couldn't be rebuilt (harness output spliced into the trace) were gap-filled with neighbour means. Coverage of task time is 1.000 ± 0.0005.
- The soak started warm, so its "first-3 → last-3 −8.6%" understates the drop. Compare with the cool rate instead (§3).
