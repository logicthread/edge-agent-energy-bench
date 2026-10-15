# M4 energy calibration — 2026-10-15_energy_calib_battery

## 0. Conditions

```
date: 2026-10-15T14:06:46+05:30
ProductName:		macOS
ProductVersion:		15.5
BuildVersion:		24F74
chip: Apple M4  mem: 17179869184
Now drawing from 'Battery Power'
 -InternalBattery-0 (id=20578403)	38%; discharging; 5:05 remaining present: true
lowpowermode: 0
brightness (user-reported): maximum; on battery by user choice (deviation from directive: charger run to follow)
top CPU procs:
 %CPU COMM
  9.5 claude
  4.4 /System/Library/CoreServices/SystemUIServer.app/Contents/MacOS/SystemUIServer
  3.0 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer
  2.4 /Applications/Visual Studio Code.app/Contents/Frameworks/Code Helper (Plugin).app/Contents/MacOS/Code Helper (Plugin)
  2.2 /Applications/Visual Studio Code.app/Contents/Frameworks/Code Helper (Plugin).app/Contents/MacOS/Code Helper (Plugin)
Now drawing from 'Battery Power'
 -InternalBattery-0 (id=20578403)	35%; discharging; 4:05 remaining present: true
```

## 1. Calibration (GPU micro-kernels)

Every row is one phase. **W** = mean power during the phase. **ΔW** = W minus the first idle phase. **ΔpJ/unit** = ΔW × seconds / bytes moved (pJ/byte) or / FLOPs (pJ/FLOP).

| phase | throughput | AMCC | AVE | DCS | DISP | DISPEXT | DRAM | ECPM | ECPU | GPU | ISP | MSR | PCPM | PCPU | IOReport Σ | SMC PSTR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idle | — | 0.060 | 0.003 | 0.016 | 0.011 | 0.005 | 0.025 | 0.008 | 0.021 | 0.002 | 0.009 | 0.002 | 0.001 | 0.020 | 0.183 | 5.593 |
| dram_read_1GiB | 104.9 GB/s | 1.936 / Δ1.876 / 17.88 | 0.005 / Δ0.002 / 0.02 | 2.106 / Δ2.090 / 19.92 | 0.011 / Δ-0.001 / -0.01 | 0.005 / Δ0.000 / 0.00 | 3.255 / Δ3.230 / 30.78 | 0.009 / Δ0.001 / 0.01 | 0.024 / Δ0.003 / 0.03 | 6.090 / Δ6.088 / 58.02 | 0.015 / Δ0.006 / 0.05 | 0.003 / Δ0.001 / 0.01 | 0.003 / Δ0.002 / 0.02 | 0.035 / Δ0.015 / 0.14 | 13.497 / Δ13.315 / 126.90 | 15.492 / Δ9.899 / 94.34 |
| dram_copy_1GiB | 85.2 GB/s | 1.640 / Δ1.580 / 18.55 | 0.005 / Δ0.002 / 0.02 | 1.602 / Δ1.586 / 18.61 | 0.023 / Δ0.011 / 0.13 | 0.005 / Δ0.000 / 0.00 | 2.841 / Δ2.816 / 33.06 | 0.012 / Δ0.003 / 0.04 | 0.029 / Δ0.008 / 0.10 | 5.728 / Δ5.726 / 67.21 | 0.015 / Δ0.006 / 0.07 | 0.003 / Δ0.001 / 0.01 | 0.010 / Δ0.009 / 0.10 | 0.064 / Δ0.044 / 0.52 | 11.977 / Δ11.795 / 138.44 | 14.877 / Δ9.284 / 108.97 |
| onchip_read_2MiB | 745.0 GB/s | 0.353 / Δ0.293 / 0.39 | 0.004 / Δ0.001 / 0.00 | 0.434 / Δ0.418 / 0.56 | 0.018 / Δ0.007 / 0.01 | 0.005 / Δ0.000 / 0.00 | 0.307 / Δ0.282 / 0.38 | 0.013 / Δ0.005 / 0.01 | 0.030 / Δ0.009 / 0.01 | 11.545 / Δ11.543 / 15.49 | 0.013 / Δ0.004 / 0.01 | 0.004 / Δ0.002 / 0.00 | 0.015 / Δ0.014 / 0.02 | 0.098 / Δ0.078 / 0.10 | 12.840 / Δ12.658 / 16.99 | 17.831 / Δ12.239 / 16.43 |
| fma_compute | 3348 GFLOP/s | 0.333 / Δ0.274 / 0.08 | 0.009 / Δ0.006 / 0.00 | 0.429 / Δ0.413 / 0.12 | 0.018 / Δ0.007 / 0.00 | 0.011 / Δ0.006 / 0.00 | 0.296 / Δ0.271 / 0.08 | 0.010 / Δ0.002 / 0.00 | 0.028 / Δ0.008 / 0.00 | 9.108 / Δ9.106 / 2.72 | 0.029 / Δ0.020 / 0.01 | 0.007 / Δ0.004 / 0.00 | 0.002 / Δ0.001 / 0.00 | 0.015 / Δ-0.004 / -0.00 | 10.296 / Δ10.114 / 3.02 | 21.312 / Δ15.719 / 4.70 |
| idle_end | — | 0.054 / Δ-0.006 | 0.003 / Δ0.000 | 0.014 / Δ-0.002 | 0.010 / Δ-0.001 | 0.005 / Δ0.000 | 0.019 / Δ-0.006 | 0.008 / Δ-0.000 | 0.021 / Δ0.000 | 0.000 / Δ-0.002 | 0.009 / Δ0.000 | 0.002 / Δ0.000 | 0.001 / Δ-0.000 | 0.011 / Δ-0.009 | 0.156 / Δ-0.026 | 5.476 / Δ-0.117 |

Cell format: `W / ΔW / ΔpJ per byte-or-FLOP`.

### Channel hierarchy check

| phase | CPU Energy | ECPU+PCPU | GPU Energy | GPU |
|---|---|---|---|---|
| idle | 0.040 | 0.040 | 0.002 | 0.002 |
| dram_read_1GiB | 0.059 | 0.058 | 6.080 | 6.090 |
| dram_copy_1GiB | 0.093 | 0.093 | 5.723 | 5.728 |
| onchip_read_2MiB | 0.127 | 0.127 | 11.538 | 11.545 |
| fma_compute | 0.044 | 0.043 | 9.115 | 9.108 |
| idle_end | 0.031 | 0.031 | 0.000 | 0.000 |

`CPU Energy` and `GPU Energy` are aggregates/duplicates and are excluded from IOReport Σ. All other top-level channels (no digits in name) are summed. Per-core channels (ECPU0, PCPUDTL…) are sub-channels and skipped.

### Validation checks (thresholds fixed in the directive before the run)

| check | rule | numbers | result |
|---|---|---|---|
| C1 | dram_read ΔDRAM W > 5 × idle→idle_end DRAM spread | 3.230 W vs 5×0.006 = 0.029 W | PASS |
| C2 | onchip ΔDRAM pJ/B < 0.2 × dram_read ΔDRAM pJ/B | 0.378 vs 0.2×30.78 = 6.16 pJ/B | PASS |
| C3 | fma ΔDRAM W < 10% of dram_read ΔDRAM W | 0.271 vs 0.323 W | PASS |
| C4 | copy vs read ΔDRAM pJ/B within ±35% | copy 33.06 / read 30.78 = 1.074 | PASS |
| C5a | idle vs idle_end drift < 10% (SMC PSTR) | 5.593 → 5.476 W (2.1%) | PASS |
| C5b | idle vs idle_end drift < 10% (IOReport Σ) | 0.183 → 0.156 W (14.4%) | FAIL |

### Coverage: IOReport Σ ΔW / SMC PSTR ΔW

Below 1 = power the SoC counters don't see (VRM/PMIC losses, SSD, backlight changes, leakage the model misses). Above 1 = IOReport's model over-estimates relative to the measured system rail.

| phase | IOReport Σ ΔW | PSTR ΔW | coverage |
|---|---|---|---|
| dram_read_1GiB | 13.315 | 9.899 | 1.345 |
| dram_copy_1GiB | 11.795 | 9.284 | 1.270 |
| onchip_read_2MiB | 12.658 | 12.239 | 1.034 |
| fma_compute | 10.114 | 15.719 | 0.643 |

### Calibrated constants

- DRAM channel: **30.78 pJ/byte** (read), 33.06 pJ/byte (copy)
- Memory subsystem (DRAM+DCS+AMCC): **68.57 pJ/byte** (read)
- System (PSTR): 94.34 pJ/byte (read, all-in, includes GPU doing the loads)
- GPU channel: **2.720 pJ/FLOP** (fp32 FMA); PSTR 4.696 pJ/FLOP
- Achieved DRAM read bandwidth: 104.9 GB/s

## 2. llama.cpp decode / prefill energy

Steady window = trace samples with GPU power > 50% of its max, skipping the first 1 s of each burst (excludes model load and gaps between reps). J/token = mean window power / llama-bench avg tok/s. Δ = minus the 8 s idle baseline taken just before each command. PSTR samples are shifted by the per-trace lag estimated by cross-correlation.

Assumption: decode bytes/token ≈ GGUF file size (every weight read once per token; this over-counts the token-embedding table, which is read sparsely, and ignores KV-cache traffic, negligible at this short context). Prefill bytes/token ≈ GGUF size / 512 (weights streamed once per 512-token batch).

### Decode (tg256)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 58.3±0.2 | 12.3 | 2.83 (r=0.99) | 19.09 / 28.76 | 327.319 | 323.907 | 397.918 | 50.703 | 49.060 | 1.03 | 112.424 | 109.301 | 1.03 | 16% | 35% | 54% | 93.0 |
| granite-4.0-h-micro-Q4_0 | 33.0±0.0 | 22.4 | 2.83 (r=0.99) | 16.92 / 25.41 | 512.598 | 507.700 | 604.200 | 70.645 | 57.112 | 1.24 | 159.221 | 127.242 | 1.25 | 14% | 31% | 62% | 61.2 |
| Qwen3.5-4B-Q4_K_M | 30.4±0.0 | 24.1 | 2.32 (r=0.96) | 20.51 / 32.26 | 674.406 | 668.705 | 877.545 | 95.106 | 84.365 | 1.13 | 216.234 | 187.960 | 1.15 | 14% | 32% | 63% | 83.4 |
| gemma-4-E2B_q4_0-it | 57.9±0.7 | 12.3 | 2.83 (r=0.97) | 18.90 / 28.82 | 326.512 | 322.511 | 402.001 | 48.049 | 103.097 | 0.47 | 107.867 | 229.693 | 0.47 | 15% | 33% | 53% | 193.9 |

### Prefill (pp512)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 599.7±4.2 | 2.3 | 1.28 (r=0.40) | 22.05 / 31.14 | 36.771 | 36.493 | 42.802 | 2.053 | 0.096 | 21.42 | 5.097 | 0.213 | 23.88 | 6% | 14% | 85% | 1.9 |
| granite-4.0-h-micro-Q4_0 | 384.9±2.2 | 4.4 | 3.08 (r=1.00) | 19.56 / 30.57 | 50.808 | 50.375 | 65.206 | 2.666 | 0.112 | 23.90 | 6.975 | 0.249 | 28.07 | 5% | 14% | 85% | 1.4 |
| Qwen3.5-4B-Q4_K_M | 335.9±0.5 | 5.1 | 3.33 (r=0.99) | 22.08 / 36.45 | 65.722 | 64.551 | 91.660 | 3.192 | 0.165 | 19.37 | 8.851 | 0.367 | 24.11 | 5% | 14% | 86% | 1.8 |
| gemma-4-E2B_q4_0-it | 717.4±5.3 | 1.8 | 1.03 (r=0.55) | 21.76 / 25.23 | 30.330 | 29.802 | 27.010 | 1.635 | 0.201 | 8.12 | 4.059 | 0.449 | 9.05 | 5% | 14% | 86% | 4.7 |

### Decode re-run (thermal check)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 57.4±0.6 | 12.3 | 2.31 (r=0.98) | 19.87 / 29.46 | 346.321 | 341.271 | 412.242 | 51.978 | 49.060 | 1.06 | 116.892 | 109.301 | 1.07 | 15% | 34% | 54% | 91.5 |

Calibrated dram_read bandwidth for reference: 104.9 GB/s. Shares are of IOReport Σ ΔJ/token.

### Thermal check (first model, decode, start vs end of session)

- tok/s 58.3 → 57.4 (-1.6%)
- GPU W 10.27 → 10.62; IOReport Σ W 19.09 → 19.87; PSTR W 28.76 → 29.46
- ΔmJ/tok Σ 323.907 → 341.271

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
