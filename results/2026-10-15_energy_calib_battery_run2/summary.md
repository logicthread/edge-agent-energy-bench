# M4 energy calibration — 2026-10-15_energy_calib_battery_run2

## 0. Conditions

```
date: 2026-10-15T14:20:21+05:30
ProductName:		macOS
ProductVersion:		15.5
BuildVersion:		24F74
chip: Apple M4  mem: 17179869184
Now drawing from 'Battery Power'
 -InternalBattery-0 (id=20578403)	33%; discharging; 2:45 remaining present: true
lowpowermode: 0
brightness (user-reported): maximum (assumed unchanged from run 1); on battery; repeatability run 2 (third attempt after script fixes)
top CPU procs:
 %CPU COMM
  7.0 claude
  3.1 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer
  2.4 /private/var/folders/lr/sjywpbcd51z550rcfb1cp69h0000gn/T/AppTranslocation/1763A094-1E3D-45E4-B618-729D082303FC/d/WezTerm.app/Contents/MacOS/wezterm-gui
  1.4 /usr/sbin/mDNSResponder
  1.0 /System/Library/CoreServices/WindowManager.app/Contents/MacOS/WindowManager
Now drawing from 'Battery Power'
 -InternalBattery-0 (id=20578403)	29%; discharging; 1:55 remaining present: true
```

## 1. Calibration (GPU micro-kernels)

Every row is one phase. **W** = mean power during the phase. **ΔW** = W minus the first idle phase. **ΔpJ/unit** = ΔW × seconds / bytes moved (pJ/byte) or / FLOPs (pJ/FLOP).

| phase | throughput | AMCC | AVE | DCS | DISP | DISPEXT | DRAM | ECPM | ECPU | GPU | ISP | MSR | PCPM | PCPU | IOReport Σ | SMC PSTR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idle | — | 0.060 | 0.003 | 0.014 | 0.010 | 0.005 | 0.025 | 0.009 | 0.022 | 0.000 | 0.009 | 0.002 | 0.001 | 0.014 | 0.177 | 5.570 |
| dram_read_1GiB | 104.9 GB/s | 1.936 / Δ1.875 / 17.89 | 0.005 / Δ0.002 / 0.02 | 2.106 / Δ2.091 / 19.94 | 0.010 / Δ0.000 / 0.00 | 0.005 / Δ-0.000 / -0.00 | 3.255 / Δ3.231 / 30.81 | 0.009 / Δ0.000 / 0.00 | 0.024 / Δ0.002 / 0.01 | 6.107 / Δ6.107 / 58.25 | 0.015 / Δ0.006 / 0.05 | 0.003 / Δ0.001 / 0.01 | 0.003 / Δ0.001 / 0.01 | 0.024 / Δ0.009 / 0.09 | 13.504 / Δ13.327 / 127.11 | 15.445 / Δ9.875 / 94.18 |
| dram_copy_1GiB | 87.0 GB/s | 1.667 / Δ1.606 / 18.47 | 0.005 / Δ0.002 / 0.02 | 1.614 / Δ1.599 / 18.39 | 0.011 / Δ0.000 / 0.00 | 0.005 / Δ-0.000 / -0.00 | 2.860 / Δ2.835 / 32.61 | 0.009 / Δ0.000 / 0.01 | 0.024 / Δ0.001 / 0.02 | 5.686 / Δ5.686 / 65.39 | 0.015 / Δ0.006 / 0.06 | 0.003 / Δ0.001 / 0.01 | 0.005 / Δ0.004 / 0.05 | 0.045 / Δ0.030 / 0.35 | 11.951 / Δ11.774 / 135.40 | 14.719 / Δ9.149 / 105.22 |
| onchip_read_2MiB | 743.5 GB/s | 0.353 / Δ0.292 / 0.39 | 0.005 / Δ0.003 / 0.00 | 0.432 / Δ0.417 / 0.56 | 0.018 / Δ0.007 / 0.01 | 0.005 / Δ-0.000 / -0.00 | 0.304 / Δ0.279 / 0.37 | 0.013 / Δ0.004 / 0.01 | 0.031 / Δ0.008 / 0.01 | 11.562 / Δ11.562 / 15.55 | 0.014 / Δ0.004 / 0.01 | 0.005 / Δ0.003 / 0.00 | 0.016 / Δ0.014 / 0.02 | 0.110 / Δ0.096 / 0.13 | 12.868 / Δ12.691 / 17.07 | 17.863 / Δ12.293 / 16.53 |
| fma_compute | 3348 GFLOP/s | 0.337 / Δ0.277 / 0.08 | 0.009 / Δ0.006 / 0.00 | 0.432 / Δ0.418 / 0.12 | 0.018 / Δ0.007 / 0.00 | 0.011 / Δ0.006 / 0.00 | 0.308 / Δ0.283 / 0.08 | 0.017 / Δ0.008 / 0.00 | 0.058 / Δ0.036 / 0.01 | 9.142 / Δ9.142 / 2.73 | 0.029 / Δ0.019 / 0.01 | 0.007 / Δ0.004 / 0.00 | 0.003 / Δ0.002 / 0.00 | 0.025 / Δ0.011 / 0.00 | 10.397 / Δ10.220 / 3.05 | 21.277 / Δ15.707 / 4.69 |
| idle_end | — | 0.067 / Δ0.006 | 0.003 / Δ0.000 | 0.017 / Δ0.002 | 0.010 / Δ-0.000 | 0.005 / Δ-0.000 | 0.027 / Δ0.002 | 0.010 / Δ0.001 | 0.026 / Δ0.003 | 0.000 / Δ0.000 | 0.009 / Δ0.000 | 0.002 / Δ0.000 | 0.003 / Δ0.001 | 0.041 / Δ0.026 | 0.219 / Δ0.042 | 5.498 / Δ-0.072 |

Cell format: `W / ΔW / ΔpJ per byte-or-FLOP`.

### Channel hierarchy check

| phase | CPU Energy | ECPU+PCPU | GPU Energy | GPU |
|---|---|---|---|---|
| idle | 0.037 | 0.037 | 0.000 | 0.000 |
| dram_read_1GiB | 0.048 | 0.047 | 6.114 | 6.107 |
| dram_copy_1GiB | 0.068 | 0.068 | 5.685 | 5.686 |
| onchip_read_2MiB | 0.140 | 0.140 | 11.576 | 11.562 |
| fma_compute | 0.083 | 0.083 | 9.149 | 9.142 |
| idle_end | 0.066 | 0.066 | 0.000 | 0.000 |

`CPU Energy` and `GPU Energy` are aggregates/duplicates and are excluded from IOReport Σ. All other top-level channels (no digits in name) are summed. Per-core channels (ECPU0, PCPUDTL…) are sub-channels and skipped.

### Validation checks (thresholds fixed in the directive before the run)

| check | rule | numbers | result |
|---|---|---|---|
| C1 | dram_read ΔDRAM W > 5 × idle→idle_end DRAM spread | 3.231 W vs 5×0.002 = 0.011 W | PASS |
| C2 | onchip ΔDRAM pJ/B < 0.2 × dram_read ΔDRAM pJ/B | 0.375 vs 0.2×30.81 = 6.16 pJ/B | PASS |
| C3 | fma ΔDRAM W < 10% of dram_read ΔDRAM W | 0.283 vs 0.323 W | PASS |
| C4 | copy vs read ΔDRAM pJ/B within ±35% | copy 32.61 / read 30.81 = 1.058 | PASS |
| C5a | idle vs idle_end drift < 10% (SMC PSTR) | 5.570 → 5.498 W (1.3%) | PASS |
| C5b | idle vs idle_end drift < 10% (IOReport Σ) | 0.177 → 0.219 W (23.8%) | FAIL |

### Coverage: IOReport Σ ΔW / SMC PSTR ΔW

Below 1 = power the SoC counters don't see (VRM/PMIC losses, SSD, backlight changes, leakage the model misses). Above 1 = IOReport's model over-estimates relative to the measured system rail.

| phase | IOReport Σ ΔW | PSTR ΔW | coverage |
|---|---|---|---|
| dram_read_1GiB | 13.327 | 9.875 | 1.350 |
| dram_copy_1GiB | 11.774 | 9.149 | 1.287 |
| onchip_read_2MiB | 12.691 | 12.293 | 1.032 |
| fma_compute | 10.220 | 15.707 | 0.651 |

### Calibrated constants

- DRAM channel: **30.81 pJ/byte** (read), 32.61 pJ/byte (copy)
- Memory subsystem (DRAM+DCS+AMCC): **68.64 pJ/byte** (read)
- System (PSTR): 94.18 pJ/byte (read, all-in, includes GPU doing the loads)
- GPU channel: **2.731 pJ/FLOP** (fp32 FMA); PSTR 4.692 pJ/FLOP
- Achieved DRAM read bandwidth: 104.9 GB/s

## 2. llama.cpp decode / prefill energy

Steady window = trace samples with GPU power > 50% of its max, skipping the first 1 s of each burst (excludes model load and gaps between reps). J/token = mean window power / llama-bench avg tok/s. Δ = minus the 8 s idle baseline taken just before each command. PSTR samples are shifted by the per-trace lag estimated by cross-correlation.

Assumption: decode bytes/token ≈ GGUF file size (every weight read once per token; this over-counts the token-embedding table, which is read sparsely, and ignores KV-cache traffic, negligible at this short context). Prefill bytes/token ≈ GGUF size / 512 (weights streamed once per 512-token batch).

### Decode (tg256)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 58.4±0.1 | 12.2 | 2.35 (r=0.96) | 19.74 / 29.61 | 337.979 | 329.142 | 402.353 | 50.830 | 49.108 | 1.04 | 112.801 | 109.404 | 1.03 | 15% | 34% | 54% | 93.1 |
| granite-4.0-h-micro-Q4_0 | 32.9±0.2 | 22.4 | 2.62 (r=0.99) | 16.82 / 25.26 | 511.399 | 504.718 | 598.232 | 70.590 | 57.169 | 1.23 | 159.046 | 127.361 | 1.25 | 14% | 32% | 63% | 61.0 |
| Qwen3.5-4B-Q4_K_M | 30.3±0.2 | 24.5 | 2.89 (r=0.98) | 20.42 / 32.41 | 674.566 | 664.588 | 888.244 | 94.813 | 84.449 | 1.12 | 215.805 | 188.136 | 1.15 | 14% | 32% | 63% | 83.0 |
| gemma-4-E2B_q4_0-it | 58.7±0.1 | 11.9 | 2.60 (r=0.98) | 18.86 / 28.36 | 321.339 | 316.740 | 388.245 | 47.525 | 103.200 | 0.46 | 106.402 | 229.909 | 0.46 | 15% | 34% | 54% | 196.6 |

### Prefill (pp512)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 598.0±4.2 | 2.3 | 1.31 (r=0.43) | 22.10 / 28.44 | 36.946 | 36.568 | 38.169 | 2.049 | 0.096 | 21.36 | 5.121 | 0.214 | 23.97 | 6% | 14% | 85% | 1.9 |
| granite-4.0-h-micro-Q4_0 | 384.0±2.1 | 4.2 | 2.88 (r=0.99) | 19.96 / 30.52 | 51.991 | 51.108 | 64.836 | 2.633 | 0.112 | 23.58 | 6.905 | 0.249 | 27.76 | 5% | 14% | 86% | 1.4 |
| Qwen3.5-4B-Q4_K_M | 335.6±0.7 | 5.0 | 2.88 (r=0.98) | 22.52 / 36.57 | 67.097 | 66.176 | 92.138 | 3.261 | 0.165 | 19.77 | 9.049 | 0.367 | 24.63 | 5% | 14% | 86% | 1.8 |
| gemma-4-E2B_q4_0-it | 715.8±4.4 | 1.8 | 1.05 (r=0.52) | 21.71 / 22.47 | 30.329 | 29.983 | 23.640 | 1.658 | 0.202 | 8.22 | 4.117 | 0.449 | 9.17 | 6% | 14% | 86% | 4.7 |

### Decode re-run (thermal check)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 58.2±0.1 | 12.1 | 2.84 (r=1.00) | 19.74 / 29.39 | 339.394 | 330.770 | 403.424 | 50.601 | 49.108 | 1.03 | 113.490 | 109.404 | 1.04 | 15% | 34% | 56% | 92.7 |

Calibrated dram_read bandwidth for reference: 104.9 GB/s. Shares are of IOReport Σ ΔJ/token.

### Thermal check (first model, decode, start vs end of session)

- tok/s 58.4 → 58.2 (-0.4%)
- GPU W 10.46 → 10.70; IOReport Σ W 19.74 → 19.74; PSTR W 29.61 → 29.39
- ΔmJ/tok Σ 329.142 → 330.770

## 3. Repeatability vs. run 1 (hand-written 2026-10-15)

**Conditions.** Same as run 1 (`2026-10-15_energy_calib_battery`): on battery (33% → 29%), brightness assumed still at maximum, Low Power Mode off. This was the third launch. The first two failed because of `run_calib.sh` bugs, both now fixed (D-056a):
- In the first launch, every llama-bench call failed: `ROOT` was resolved after `cd`, and `2>/dev/null` hid the error. That attempt is kept in `..._run2_FAILED_script_bug/`.
- The second launch died from a SIGPIPE in the conditions block, before anything was measured.

**Same verdict as run 1.**
- C1–C4 PASS, C5a PASS.
- C5b FAIL again (IOReport idle Σ 0.177 → 0.219 W). That's +42 mW on a ~0.2 W base, so the relative threshold is too tight for this base. The threshold is unchanged.

**Calibrated constants, run 1 → run 2:**
- DRAM 30.78 → 30.81 pJ/B.
- DRAM+DCS+AMCC 68.57 → 68.64 pJ/B.
- GPU 2.720 → 2.731 pJ/FLOP.
- All within 0.4%.

**Decode ΔJ/token, run 2 vs run 1:**
- IOReport Σ: within ±1.8% for all four models.
- PSTR: within ±1.2%, except Gemma at −3.4%.
- Measured/predicted DRAM is unchanged: LFM 1.04, Granite 1.23, Qwen 1.12, Gemma 0.46.
- So the Gemma and Granite deviations are properties of those models, not noise.

**Prefill.**
- IOReport Σ ΔJ/token is within 2.5%.
- PSTR for LFM (−10.8%) and Gemma (−12.5%) is *not* repeatable. These are the two traces with a poor lag fit (r ≈ 0.4–0.5) and windows under 2.5 s. This confirms that the pp512 PSTR numbers for fast models are too short to trust; a longer prefill is needed.
- Granite and Qwen prefill PSTR (r ≈ 0.98–0.99) are within 0.6%.

**Thermal.**
- The end-of-session LFM re-run moved only −0.4% tok/s and +0.5% ΔJ/token (run 1: −1.6% and +5.4%).
- So the run-1 drift doesn't reproduce. It's more likely a session-start effect (cold vs. warm, or background activity at start) than steady throttling over ~12 min.
- A 15-minute sustained run (Part C §7) is still needed before ruling out throttling.
