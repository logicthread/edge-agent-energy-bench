## 3. What this means (hand-written 2026-10-15, after looking at the data)

**Run conditions.** On battery (38% → 35%), max brightness, Low Power Mode off, nothing heavy running. This deviates from the directive (charger, 100%); a charger run is planned later today. On battery, SMC PSTR is the system draw from the battery, so there's no charging power mixed in.

**Q1: does the DRAM channel track DRAM traffic? Yes.**
- Streaming 1 GiB from DRAM adds 3.23 W on `DRAM`.
- Reading a 2 MiB buffer that stays on-chip adds 0.28 W, even though the GPU moves 7× more bytes per second (745 vs 105 GB/s). That's 0.38 vs 30.8 pJ/B (C2).
- Pure FMA compute adds 0.27 W (C3).
- Read and copy agree at 30.8 vs 33.1 pJ/B (C4).

So the channel responds to bytes that cross the DRAM interface, not to GPU activity. C1–C4 pass.

**Q2: what it costs to move one byte.**
- DRAM channel ≈ 31 pJ/B.
- The memory controller and fabric (`DCS`, `AMCC`) rise with DRAM traffic too, not with on-chip traffic. DRAM+DCS+AMCC ≈ 69 pJ/B.
- The GPU spends another ≈ 58 pJ/B just issuing the loads.
- All-in at the system rail (PSTR) it's ≈ 94 pJ/B.
- One fp32 FLOP costs ≈ 2.7 pJ on the GPU channel, ≈ 4.7 pJ at PSTR.

**Q3: decode energy split (IOReport Σ, idle-subtracted).**
- DRAM channel: 14–16%. Whole memory subsystem: 31–35%. GPU: 53–63%.
- These shares are steady across all four models.
- "Memory-bound" describes where decode *time* goes, not where the *joules* go. The GPU burns more energy waiting on and issuing loads than the DRAM chips spend serving them.
- For LFM2.5 and Qwen, measured DRAM J/token = (GGUF bytes × 30.8 pJ/B) × 1.03 and × 1.13.

**Model-specific deviations, each with a plausible cause (not yet verified):**
- **Gemma 4 E2B: 0.47× predicted, implied bandwidth 194 GB/s.** That's physically impossible (the calibrated peak is 105 GB/s), so the file-size assumption is wrong for this model. Likely cause: E2B's per-layer embedding tables are part of the 3.35 GB file but are only looked up sparsely, like token embeddings. The DRAM channel implies ≈ 1.5 GB actually read per token. Next step: sum the GGUF tensor sizes by type and check.
- **Granite-4.0-H-Micro: 1.24× predicted, effective bandwidth only 61 GB/s.** Exploratory hypothesis: the DRAM rail has a fixed cost (≈ 1.0 W once DRAM is awake) plus ≈ 21 pJ/B of incremental traffic cost. Slower, less bandwidth-saturated models pay the fixed part for longer per token.
  - This comes from a two-point fit (read 104.9 GB/s → 3.23 W, copy 85.2 GB/s → 2.82 W). Copy includes writes, so the fit is shaky.
  - Still, it predicts decode DRAM power for LFM (2.98 vs 2.96 W), Granite (2.31 vs 2.33 W) and Qwen (2.78 vs 2.89 W).
  - Next step: a bandwidth sweep with the read kernel (throttled) to fit fixed + per-byte properly.
- **Prefill:** compute-bound, as expected (GPU ≈ 85%, DRAM ≈ 5%). The "weights once per 512 tokens" byte model under-predicts DRAM energy by ≈ 20×, because activations, KV writes and fixed DRAM cost dominate. The pp512 windows are short (1.8–5 s), and the PSTR lag fit is poor for LFM (r = 0.40) and Gemma (r = 0.55). Treat the prefill PSTR numbers as rough; use a longer prefill (pp2048 or more reps) next time.

**IOReport vs. PSTR disagree, in both directions.**
- IOReport Σ ΔW / PSTR ΔW = 1.35 for DRAM streaming, 1.03 for on-chip reads, and 0.64 for FMA.
- In decode, PSTR ΔJ/token is 1.19–1.31× IOReport Σ.
- IOReport is an on-chip *model estimate*. PSTR is a measured system rail that also covers voltage-regulator losses and temperature-dependent leakage (in the earlier step-response smoke test, PSTR kept climbing during FMA while IOReport GPU stayed flat).
- So IOReport channel values are a good *decomposition* signal (C1–C4), but they're not a substitute for a system total. Neither has yet been checked against an external meter (D-036).

**C5b fails, and is reported as such.** IOReport idle Σ went from 0.183 to 0.156 W (−14%). The threshold is relative to a very small idle base: 27 mW is negligible next to the ≈ 10–20 W loads. PSTR idle drift is 2.1% (C5a pass). The threshold was not changed.

**Thermal (fanless Air).** Repeating LFM decode at the end of the ~12 min session: tok/s −1.6%, power +4%, J/token +5%. Small but real. Order and warm-up should be randomized or controlled in the real runs.

**Which energy boundary to use as the headline J/token: proposal (D-054, pending).**
- Headline: idle-subtracted SMC PSTR, lag-corrected. It's the only measured, system-level number, and it passes the drift check.
- IOReport DRAM/GPU split: secondary, labelled "SoC energy-model estimate".
- Both stay provisional until the external-meter check (D-036, 15% rule).

**What this implies for comparing quantization formats.**
- Decode energy/token is not just "bytes × pJ/B". Cutting weight bytes in half saves at most the memory-subsystem share (~1/3 of SoC ΔJ/token) plus the GPU's load-issue energy. It also saves time per token, which cuts the fixed costs (DRAM awake, GPU on).
- Throughput (tok/s) is therefore as important as bytes. A format that shrinks the file but uses slower dequant kernels can lose on J/token.
- File size can be a poor proxy for bytes read per token (Gemma). Measure J/token directly, and use the DRAM channel to check bytes/token, rather than predicting from GGUF size.
