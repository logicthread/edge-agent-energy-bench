# M4 energy calibration — A1_cool_bench_1

## 0. Conditions

```
date: 2026-10-16T00:31:28+05:30
ProductName:		macOS
ProductVersion:		15.5
BuildVersion:		24F74
chip: Apple M4  mem: 17179869184
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
lowpowermode: 0
brightness (user-reported): 0 (backlight off, user-set 2026-10-16); on AC; cool run 1
top CPU procs:
 %CPU COMM
  0.7 /usr/sbin/notifyd
  0.5 zsh
  0.3 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer
  0.3 ps
  0.3 /usr/libexec/logd
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
```

## 1. Calibration (GPU micro-kernels)

Every row is one phase. **W** = mean power during the phase. **ΔW** = W minus the first idle phase. **ΔpJ/unit** = ΔW × seconds / bytes moved (pJ/byte) or / FLOPs (pJ/FLOP).

| phase | throughput | AMCC | AVE | DCS | DISP | DISPEXT | DRAM | ECPM | ECPU | GPU | ISP | MSR | PCPM | PCPU | IOReport Σ | SMC PSTR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idle | — | 0.044 | 0.003 | 0.012 | 0.010 | 0.005 | 0.012 | 0.006 | 0.017 | 0.000 | 0.009 | 0.002 | 0.001 | 0.016 | 0.137 | 1.847 |
| dram_read_1GiB | 105.1 GB/s | 1.935 / Δ1.891 / 18.00 | 0.005 / Δ0.002 / 0.02 | 2.105 / Δ2.093 / 19.93 | 0.010 / Δ0.000 / 0.00 | 0.005 / Δ-0.000 / -0.00 | 3.254 / Δ3.242 / 30.86 | 0.006 / Δ0.001 / 0.01 | 0.017 / Δ0.001 / 0.01 | 6.133 / Δ6.133 / 58.38 | 0.015 / Δ0.006 / 0.05 | 0.003 / Δ0.001 / 0.01 | 0.007 / Δ0.007 / 0.06 | 0.025 / Δ0.009 / 0.08 | 13.523 / Δ13.387 / 127.43 | 12.208 / Δ10.361 / 98.63 |
| dram_copy_1GiB | 87.6 GB/s | 1.671 / Δ1.627 / 18.58 | 0.005 / Δ0.002 / 0.02 | 1.622 / Δ1.611 / 18.39 | 0.011 / Δ0.000 / 0.01 | 0.005 / Δ0.000 / 0.00 | 2.880 / Δ2.868 / 32.75 | 0.008 / Δ0.002 / 0.03 | 0.023 / Δ0.006 / 0.07 | 5.723 / Δ5.723 / 65.36 | 0.015 / Δ0.005 / 0.06 | 0.003 / Δ0.001 / 0.01 | 0.005 / Δ0.004 / 0.05 | 0.046 / Δ0.030 / 0.34 | 12.019 / Δ11.882 / 135.70 | 11.444 / Δ9.597 / 109.59 |
| onchip_read_2MiB | 743.1 GB/s | 0.352 / Δ0.308 / 0.41 | 0.008 / Δ0.005 / 0.01 | 0.431 / Δ0.419 / 0.56 | 0.018 / Δ0.007 / 0.01 | 0.007 / Δ0.002 / 0.00 | 0.301 / Δ0.289 / 0.39 | 0.011 / Δ0.005 / 0.01 | 0.026 / Δ0.009 / 0.01 | 11.610 / Δ11.610 / 15.62 | 0.024 / Δ0.014 / 0.02 | 0.007 / Δ0.004 / 0.01 | 0.016 / Δ0.015 / 0.02 | 0.104 / Δ0.088 / 0.12 | 12.914 / Δ12.778 / 17.19 | 14.567 / Δ12.720 / 17.12 |
| fma_compute | 3350 GFLOP/s | 0.332 / Δ0.288 / 0.09 | 0.009 / Δ0.006 / 0.00 | 0.426 / Δ0.415 / 0.12 | 0.018 / Δ0.007 / 0.00 | 0.011 / Δ0.006 / 0.00 | 0.292 / Δ0.280 / 0.08 | 0.007 / Δ0.001 / 0.00 | 0.021 / Δ0.005 / 0.00 | 9.207 / Δ9.207 / 2.75 | 0.028 / Δ0.019 / 0.01 | 0.007 / Δ0.004 / 0.00 | 0.002 / Δ0.002 / 0.00 | 0.018 / Δ0.002 / 0.00 | 10.380 / Δ10.244 / 3.06 | 18.142 / Δ16.295 / 4.86 |
| idle_end | — | 0.048 / Δ0.005 | 0.003 / Δ0.000 | 0.013 / Δ0.001 | 0.010 / Δ-0.000 | 0.005 / Δ0.000 | 0.016 / Δ0.004 | 0.006 / Δ0.001 | 0.018 / Δ0.002 | 0.000 / Δ0.000 | 0.009 / Δ-0.000 | 0.002 / Δ-0.000 | 0.001 / Δ0.000 | 0.019 / Δ0.003 | 0.152 / Δ0.015 | 1.885 / Δ0.037 |

Cell format: `W / ΔW / ΔpJ per byte-or-FLOP`.

### Channel hierarchy check

| phase | CPU Energy | ECPU+PCPU | GPU Energy | GPU |
|---|---|---|---|---|
| idle | 0.033 | 0.033 | 0.000 | 0.000 |
| dram_read_1GiB | 0.042 | 0.042 | 6.138 | 6.133 |
| dram_copy_1GiB | 0.069 | 0.069 | 5.729 | 5.723 |
| onchip_read_2MiB | 0.130 | 0.130 | 11.625 | 11.610 |
| fma_compute | 0.039 | 0.039 | 9.221 | 9.207 |
| idle_end | 0.038 | 0.037 | 0.000 | 0.000 |

`CPU Energy` and `GPU Energy` are aggregates/duplicates and are excluded from IOReport Σ. All other top-level channels (no digits in name) are summed. Per-core channels (ECPU0, PCPUDTL…) are sub-channels and skipped.

### Validation checks (thresholds fixed in the directive before the run)

| check | rule | numbers | result |
|---|---|---|---|
| C1 | dram_read ΔDRAM W > 5 × idle→idle_end DRAM spread | 3.242 W vs 5×0.004 = 0.018 W | PASS |
| C2 | onchip ΔDRAM pJ/B < 0.2 × dram_read ΔDRAM pJ/B | 0.388 vs 0.2×30.86 = 6.17 pJ/B | PASS |
| C3 | fma ΔDRAM W < 10% of dram_read ΔDRAM W | 0.280 vs 0.324 W | PASS |
| C4 | copy vs read ΔDRAM pJ/B within ±35% | copy 32.75 / read 30.86 = 1.061 | PASS |
| C5a | idle vs idle_end drift < 10% (SMC PSTR) | 1.847 → 1.885 W (2.0%) | PASS |
| C5b | idle vs idle_end drift < 10% (IOReport Σ) | 0.137 → 0.152 W (11.0%) | FAIL |

### Coverage: IOReport Σ ΔW / SMC PSTR ΔW

Below 1 = power the SoC counters don't see (VRM/PMIC losses, SSD, backlight changes, leakage the model misses). Above 1 = IOReport's model over-estimates relative to the measured system rail.

| phase | IOReport Σ ΔW | PSTR ΔW | coverage |
|---|---|---|---|
| dram_read_1GiB | 13.387 | 10.361 | 1.292 |
| dram_copy_1GiB | 11.882 | 9.597 | 1.238 |
| onchip_read_2MiB | 12.778 | 12.720 | 1.005 |
| fma_compute | 10.244 | 16.295 | 0.629 |

### Calibrated constants

- DRAM channel: **30.86 pJ/byte** (read), 32.75 pJ/byte (copy)
- Memory subsystem (DRAM+DCS+AMCC): **68.79 pJ/byte** (read)
- System (PSTR): 98.63 pJ/byte (read, all-in, includes GPU doing the loads)
- GPU channel: **2.749 pJ/FLOP** (fp32 FMA); PSTR 4.864 pJ/FLOP
- Achieved DRAM read bandwidth: 105.1 GB/s

## 2. llama.cpp decode / prefill energy

Steady window = trace samples with GPU power > 50% of its max, skipping the first 1 s of each burst (excludes model load and gaps between reps). J/token = mean window power / llama-bench avg tok/s. Δ = minus the 8 s idle baseline taken just before each command. PSTR samples are shifted by the per-trace lag estimated by cross-correlation.

Assumption: decode bytes/token ≈ GGUF file size (every weight read once per token; this over-counts the token-embedding table, which is read sparsely, and ignores KV-cache traffic, negligible at this short context). Prefill bytes/token ≈ GGUF size / 512 (weights streamed once per 512-token batch).

### Decode (tg256)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 58.3±0.1 | 12.1 | 2.63 (r=0.99) | 19.49 / 25.78 | 334.223 | 331.292 | 410.752 | 51.290 | 49.188 | 1.04 | 114.636 | 109.643 | 1.05 | 15% | 35% | 54% | 93.0 |
| granite-4.0-h-micro-Q4_0 | 33.0±0.0 | 22.4 | 2.37 (r=1.00) | 17.26 / 22.51 | 523.595 | 517.513 | 625.629 | 70.859 | 57.261 | 1.24 | 161.644 | 127.639 | 1.27 | 14% | 31% | 63% | 61.2 |
| Qwen3.5-4B-Q4_K_M | 30.5±0.1 | 23.9 | 1.85 (r=0.99) | 21.03 / 29.82 | 690.570 | 683.879 | 916.499 | 95.322 | 84.585 | 1.13 | 219.180 | 188.547 | 1.16 | 14% | 32% | 63% | 83.5 |
| gemma-4-E2B_q4_0-it | 56.0±0.8 | 10.3 | 1.32 (r=0.89) | 13.82 / 19.74 | 247.085 | 243.029 | 316.769 | 47.357 | 103.366 | 0.46 | 106.344 | 230.410 | 0.46 | 19% | 44% | 44% | 187.4 |

### Prefill (pp512)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 595.6±4.5 | 2.4 | 1.05 (r=0.55) | 22.11 / 30.78 | 37.115 | 36.832 | 48.520 | 2.070 | 0.096 | 21.55 | 5.245 | 0.214 | 24.49 | 6% | 14% | 85% | 1.9 |
| granite-4.0-h-micro-Q4_0 | 380.4±1.9 | 4.2 | 1.84 (r=1.00) | 20.04 / 27.27 | 52.698 | 52.141 | 66.561 | 2.742 | 0.112 | 24.52 | 7.262 | 0.249 | 29.13 | 5% | 14% | 86% | 1.4 |
| Qwen3.5-4B-Q4_K_M | 331.7±3.5 | 5.0 | 2.11 (r=0.99) | 22.03 / 33.27 | 66.425 | 65.657 | 94.071 | 3.325 | 0.165 | 20.13 | 9.478 | 0.368 | 25.74 | 5% | 14% | 85% | 1.8 |
| gemma-4-E2B_q4_0-it | 645.9±33.3 | 1.8 | 1.05 (r=0.45) | 16.44 / 26.75 | 25.454 | 25.127 | 38.445 | 1.683 | 0.202 | 8.33 | 4.167 | 0.450 | 9.26 | 7% | 17% | 82% | 4.2 |

### Prefill (pp2048)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 578.4±2.7 | 13.1 | 2.37 (r=0.99) | 22.22 / 31.27 | 38.426 | 38.178 | 50.777 | 2.107 | 0.024 | 87.73 | 5.450 | 0.054 | 101.80 | 6% | 14% | 85% | 0.5 |
| granite-4.0-h-micro-Q4_0 | 375.3±1.2 | 20.5 | 2.37 (r=0.99) | 20.45 / 27.96 | 54.488 | 53.887 | 69.351 | 2.788 | 0.028 | 99.71 | 7.520 | 0.062 | 120.65 | 5% | 14% | 85% | 0.3 |
| Qwen3.5-4B-Q4_K_M | 306.6±7.8 | 25.0 | 1.58 (r=0.92) | 19.34 / 28.87 | 63.072 | 62.395 | 87.948 | 3.420 | 0.041 | 82.80 | 9.658 | 0.092 | 104.90 | 5% | 15% | 84% | 0.4 |
| gemma-4-E2B_q4_0-it | 614.6±5.7 | 12.1 | 2.37 (r=0.81) | 16.12 / 22.13 | 26.229 | 25.833 | 32.863 | 1.657 | 0.050 | 32.84 | 4.119 | 0.113 | 36.61 | 6% | 16% | 83% | 1.0 |

### Decode re-run (thermal check)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 57.8±0.4 | 12.1 | 2.11 (r=0.99) | 17.66 / 23.95 | 305.738 | 301.636 | 379.415 | 51.516 | 49.188 | 1.05 | 116.165 | 109.643 | 1.06 | 17% | 39% | 49% | 92.1 |

Calibrated dram_read bandwidth for reference: 105.1 GB/s. Shares are of IOReport Σ ΔJ/token.

### Thermal check (first model, decode, start vs end of session)

- tok/s 58.3 → 57.8 (-1.0%)
- GPU W 10.48 → 8.46; IOReport Σ W 19.49 → 17.66; PSTR W 25.78 → 23.95
- ΔmJ/tok Σ 331.292 → 301.636

