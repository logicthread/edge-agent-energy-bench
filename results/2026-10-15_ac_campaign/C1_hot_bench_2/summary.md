# M4 energy calibration — C1_hot_bench_2

## 0. Conditions

```
date: 2026-10-15T21:58:59+05:30
ProductName:		macOS
ProductVersion:		15.5
BuildVersion:		24F74
chip: Apple M4  mem: 17179869184
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
lowpowermode: 0
brightness (user-reported): maximum (assumed); on AC; hot run 2 (after 10 min soak)
top CPU procs:
 %CPU COMM
  0.4 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer
  0.2 /usr/libexec/locationd
  0.1 zsh
  0.1 /usr/libexec/corebrightnessd
  0.1 /System/Library/PrivateFrameworks/AmbientDisplay.framework/Versions/A/XPCServices/com.apple.AmbientDisplayAgent.xpc/Contents/MacOS/com.apple.AmbientDisplayAgent
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
```

## 1. Calibration (GPU micro-kernels)

Every row is one phase. **W** = mean power during the phase. **ΔW** = W minus the first idle phase. **ΔpJ/unit** = ΔW × seconds / bytes moved (pJ/byte) or / FLOPs (pJ/FLOP).

| phase | throughput | AMCC | AVE | DCS | DISP | DISPEXT | DRAM | ECPM | ECPU | GPU | GPU SRAM | ISP | MSR | PCPM | PCPU | IOReport Σ | SMC PSTR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idle | — | 0.077 | 0.006 | 0.019 | 0.018 | 0.011 | 0.012 | 0.006 | 0.016 | 0.000 | 0.000 | 0.020 | 0.005 | 0.001 | 0.017 | 0.207 | 2.678 |
| dram_read_1GiB | 97.8 GB/s | 1.842 / Δ1.765 / 18.04 | 0.010 / Δ0.004 / 0.04 | 1.982 / Δ1.964 / 20.07 | 0.018 / Δ0.000 / 0.00 | 0.011 / Δ-0.000 / -0.00 | 3.041 / Δ3.029 / 30.96 | 0.008 / Δ0.003 / 0.03 | 0.025 / Δ0.009 / 0.10 | 1.607 / Δ1.607 / 16.43 | 0.056 / Δ0.056 / 0.58 | 0.030 / Δ0.010 / 0.11 | 0.007 / Δ0.002 / 0.02 | 0.005 / Δ0.003 / 0.03 | 0.036 / Δ0.019 / 0.19 | 8.681 / Δ8.473 / 86.62 | 10.382 / Δ7.704 / 78.75 |
| dram_copy_1GiB | 80.9 GB/s | 1.562 / Δ1.485 / 18.35 | 0.009 / Δ0.003 / 0.04 | 1.556 / Δ1.538 / 19.00 | 0.018 / Δ0.000 / 0.00 | 0.011 / Δ-0.000 / -0.00 | 2.719 / Δ2.706 / 33.44 | 0.008 / Δ0.003 / 0.03 | 0.024 / Δ0.008 / 0.10 | 4.120 / Δ4.120 / 50.90 | 0.000 / Δ0.000 / 0.00 | 0.029 / Δ0.009 / 0.11 | 0.007 / Δ0.001 / 0.02 | 0.008 / Δ0.007 / 0.08 | 0.035 / Δ0.018 / 0.22 | 10.108 / Δ9.901 / 122.32 | 11.035 / Δ8.357 / 103.24 |
| onchip_read_2MiB | 697.8 GB/s | 0.360 / Δ0.283 / 0.41 | 0.009 / Δ0.003 / 0.00 | 0.170 / Δ0.151 / 0.22 | 0.018 / Δ-0.000 / -0.00 | 0.011 / Δ-0.000 / -0.00 | 0.125 / Δ0.112 / 0.16 | 0.012 / Δ0.007 / 0.01 | 0.032 / Δ0.016 / 0.02 | 10.126 / Δ10.126 / 14.51 | 0.000 / Δ0.000 / 0.00 | 0.028 / Δ0.009 / 0.01 | 0.007 / Δ0.001 / 0.00 | 0.014 / Δ0.013 / 0.02 | 0.083 / Δ0.066 / 0.09 | 10.994 / Δ10.787 / 15.46 | 13.540 / Δ10.861 / 15.57 |
| fma_compute | 3321 GFLOP/s | 0.461 / Δ0.384 / 0.12 | 0.009 / Δ0.003 / 0.00 | 0.343 / Δ0.324 / 0.10 | 0.028 / Δ0.010 / 0.00 | 0.011 / Δ-0.000 / -0.00 | 0.228 / Δ0.215 / 0.06 | 0.009 / Δ0.004 / 0.00 | 0.031 / Δ0.016 / 0.00 | 9.418 / Δ9.418 / 2.84 | 0.000 / Δ0.000 / 0.00 | 0.029 / Δ0.009 / 0.00 | 0.007 / Δ0.001 / 0.00 | 0.004 / Δ0.002 / 0.00 | 0.037 / Δ0.019 / 0.01 | 10.615 / Δ10.408 / 3.13 | 18.933 / Δ16.254 / 4.89 |
| idle_end | — | 0.083 / Δ0.006 | 0.006 / Δ0.000 | 0.021 / Δ0.002 | 0.018 / Δ-0.000 | 0.011 / Δ-0.000 | 0.019 / Δ0.006 | 0.006 / Δ0.000 | 0.014 / Δ-0.001 | 0.000 / Δ0.000 | 0.000 / Δ0.000 | 0.020 / Δ0.000 | 0.005 / Δ-0.000 | 0.002 / Δ0.001 | 0.031 / Δ0.013 | 0.235 / Δ0.028 | 2.725 / Δ0.047 |

Cell format: `W / ΔW / ΔpJ per byte-or-FLOP`.

### Channel hierarchy check

| phase | CPU Energy | ECPU+PCPU | GPU Energy | GPU |
|---|---|---|---|---|
| idle | 0.033 | 0.033 | 0.000 | 0.000 |
| dram_read_1GiB | 0.061 | 0.061 | 1.665 | 1.607 |
| dram_copy_1GiB | 0.059 | 0.059 | 4.118 | 4.120 |
| onchip_read_2MiB | 0.114 | 0.114 | 10.121 | 10.126 |
| fma_compute | 0.068 | 0.068 | 9.411 | 9.418 |
| idle_end | 0.045 | 0.045 | 0.000 | 0.000 |

`CPU Energy` and `GPU Energy` are aggregates/duplicates and are excluded from IOReport Σ. All other top-level channels (no digits in name) are summed. Per-core channels (ECPU0, PCPUDTL…) are sub-channels and skipped.

### Validation checks (thresholds fixed in the directive before the run)

| check | rule | numbers | result |
|---|---|---|---|
| C1 | dram_read ΔDRAM W > 5 × idle→idle_end DRAM spread | 3.029 W vs 5×0.006 = 0.031 W | PASS |
| C2 | onchip ΔDRAM pJ/B < 0.2 × dram_read ΔDRAM pJ/B | 0.161 vs 0.2×30.96 = 6.19 pJ/B | PASS |
| C3 | fma ΔDRAM W < 10% of dram_read ΔDRAM W | 0.215 vs 0.303 W | PASS |
| C4 | copy vs read ΔDRAM pJ/B within ±35% | copy 33.44 / read 30.96 = 1.080 | PASS |
| C5a | idle vs idle_end drift < 10% (SMC PSTR) | 2.678 → 2.725 W (1.7%) | PASS |
| C5b | idle vs idle_end drift < 10% (IOReport Σ) | 0.207 → 0.235 W (13.5%) | FAIL |

### Coverage: IOReport Σ ΔW / SMC PSTR ΔW

Below 1 = power the SoC counters don't see (VRM/PMIC losses, SSD, backlight changes, leakage the model misses). Above 1 = IOReport's model over-estimates relative to the measured system rail.

| phase | IOReport Σ ΔW | PSTR ΔW | coverage |
|---|---|---|---|
| dram_read_1GiB | 8.473 | 7.704 | 1.100 |
| dram_copy_1GiB | 9.901 | 8.357 | 1.185 |
| onchip_read_2MiB | 10.787 | 10.861 | 0.993 |
| fma_compute | 10.408 | 16.254 | 0.640 |

### Calibrated constants

- DRAM channel: **30.96 pJ/byte** (read), 33.44 pJ/byte (copy)
- Memory subsystem (DRAM+DCS+AMCC): **69.08 pJ/byte** (read)
- System (PSTR): 78.75 pJ/byte (read, all-in, includes GPU doing the loads)
- GPU channel: **2.836 pJ/FLOP** (fp32 FMA); PSTR 4.895 pJ/FLOP
- Achieved DRAM read bandwidth: 97.8 GB/s

## 2. llama.cpp decode / prefill energy

Steady window = trace samples with GPU power > 50% of its max, skipping the first 1 s of each burst (excludes model load and gaps between reps). J/token = mean window power / llama-bench avg tok/s. Δ = minus the 8 s idle baseline taken just before each command. PSTR samples are shifted by the per-trace lag estimated by cross-correlation.

Assumption: decode bytes/token ≈ GGUF file size (every weight read once per token; this over-counts the token-embedding table, which is read sparsely, and ignores KV-cache traffic, negligible at this short context). Prefill bytes/token ≈ GGUF size / 512 (weights streamed once per 512-token batch).

### Decode (tg256)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 56.2±0.3 | 12.6 | 1.58 (r=0.90) | 13.24 / 19.62 | 235.814 | 232.440 | 300.086 | 51.153 | 49.352 | 1.04 | 111.803 | 110.106 | 1.02 | 22% | 48% | 40% | 89.5 |
| granite-4.0-h-micro-Q4_0 | 32.1±0.4 | 22.9 | 1.85 (r=0.99) | 15.39 / 21.31 | 479.593 | 471.584 | 579.735 | 71.271 | 57.452 | 1.24 | 163.196 | 128.179 | 1.27 | 15% | 35% | 59% | 59.5 |
| Qwen3.5-4B-Q4_K_M | 26.4±1.0 | 3.2 | 1.58 (r=0.87) | 14.43 / 22.08 | 545.785 | 535.941 | 729.501 | 99.810 | 84.867 | 1.18 | 225.661 | 189.344 | 1.19 | 19% | 42% | 52% | 72.5 |
| gemma-4-E2B_q4_0-it | 49.8±0.2 | 14.4 | 1.58 (r=0.93) | 9.77 / 15.17 | 196.076 | 190.882 | 249.161 | 46.196 | 103.711 | 0.45 | 100.018 | 231.385 | 0.43 | 24% | 52% | 36% | 166.9 |

### Prefill (pp512)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 529.4±29.3 | 2.6 | 1.58 (r=0.90) | 15.94 / 26.01 | 30.113 | 29.678 | 44.040 | 2.062 | 0.096 | 21.39 | 5.199 | 0.215 | 24.17 | 7% | 18% | 82% | 1.6 |
| granite-4.0-h-micro-Q4_0 | 341.7±20.1 | 4.7 | 2.37 (r=0.81) | 15.00 / 22.49 | 43.902 | 43.195 | 57.731 | 2.702 | 0.112 | 24.08 | 7.127 | 0.250 | 28.47 | 6% | 16% | 83% | 1.2 |
| Qwen3.5-4B-Q4_K_M | 248.4±2.9 | 6.8 | 1.84 (r=0.80) | 10.55 / 16.52 | 42.454 | 41.534 | 55.446 | 3.150 | 0.166 | 19.00 | 8.139 | 0.370 | 22.01 | 8% | 20% | 78% | 1.3 |
| gemma-4-E2B_q4_0-it | 548.1±11.0 | 2.4 | 1.32 (r=0.74) | 11.08 / 17.74 | 20.218 | 19.843 | 27.572 | 1.607 | 0.203 | 7.93 | 3.585 | 0.452 | 7.93 | 8% | 18% | 80% | 3.6 |

### Prefill (pp2048)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 510.4±11.1 | 13.4 | 1.58 (r=0.84) | 15.84 / 23.30 | 31.038 | 30.620 | 40.369 | 2.103 | 0.024 | 87.27 | 5.308 | 0.054 | 98.73 | 7% | 17% | 82% | 0.4 |
| granite-4.0-h-micro-Q4_0 | 330.8±4.6 | 23.1 | 2.37 (r=0.80) | 14.25 / 20.26 | 43.068 | 42.426 | 52.914 | 2.743 | 0.028 | 97.79 | 7.171 | 0.063 | 114.58 | 6% | 17% | 82% | 0.3 |
| Qwen3.5-4B-Q4_K_M | 245.9±3.9 | 31.8 | 1.58 (r=0.63) | 10.66 / 16.65 | 43.354 | 42.405 | 56.681 | 3.134 | 0.041 | 75.62 | 8.227 | 0.092 | 88.98 | 7% | 19% | 78% | 0.3 |
| gemma-4-E2B_q4_0-it | 543.3±3.6 | 2.9 | 2.10 (r=0.89) | 12.89 / 17.91 | 23.722 | 23.246 | 28.096 | 1.638 | 0.051 | 32.35 | 3.820 | 0.113 | 33.81 | 7% | 16% | 83% | 0.9 |

### Decode re-run (thermal check)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 56.3±0.3 | 12.6 | 2.37 (r=0.82) | 13.23 / 19.19 | 235.041 | 231.163 | 294.335 | 51.002 | 49.352 | 1.03 | 112.009 | 110.106 | 1.02 | 22% | 48% | 40% | 89.7 |

Calibrated dram_read bandwidth for reference: 97.8 GB/s. Shares are of IOReport Σ ΔJ/token.

### Thermal check (first model, decode, start vs end of session)

- tok/s 56.2 → 56.3 (0.2%)
- GPU W 5.20 → 5.16; IOReport Σ W 13.24 → 13.23; PSTR W 19.62 → 19.19
- ΔmJ/tok Σ 232.440 → 231.163

