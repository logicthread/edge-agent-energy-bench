# M4 energy calibration — C1_hot_bench_1

## 0. Conditions

```
date: 2026-10-15T19:15:08+05:30
ProductName:		macOS
ProductVersion:		15.5
BuildVersion:		24F74
chip: Apple M4  mem: 17179869184
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
lowpowermode: 0
brightness (user-reported): maximum (assumed); on AC; hot run 1 (right after soak)
top CPU procs:
 %CPU COMM
  0.4 /System/Library/Frameworks/CoreServices.framework/Frameworks/Metadata.framework/Versions/A/Support/mdworker_shared
  0.4 /System/Library/Frameworks/CoreServices.framework/Frameworks/Metadata.framework/Versions/A/Support/mds_stores
  0.4 /System/Library/Frameworks/CoreServices.framework/Frameworks/Metadata.framework/Support/mds
  0.4 /Applications/Claude.app/Contents/MacOS/Claude
  0.3 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
```

## 1. Calibration (GPU micro-kernels)

Every row is one phase. **W** = mean power during the phase. **ΔW** = W minus the first idle phase. **ΔpJ/unit** = ΔW × seconds / bytes moved (pJ/byte) or / FLOPs (pJ/FLOP).

| phase | throughput | AMCC | AVE | DCS | DISP | DISPEXT | DRAM | ECPM | ECPU | GPU | GPU SRAM | ISP | MSR | PCPM | PCPU | IOReport Σ | SMC PSTR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idle | — | 0.102 | 0.006 | 0.023 | 0.018 | 0.011 | 0.028 | 0.011 | 0.033 | 0.000 | 0.000 | 0.019 | 0.005 | 0.002 | 0.029 | 0.288 | 2.681 |
| dram_read_1GiB | 99.1 GB/s | 1.893 / Δ1.791 / 18.06 | 0.010 / Δ0.004 / 0.04 | 2.061 / Δ2.038 / 20.56 | 0.058 / Δ0.040 / 0.40 | 0.011 / Δ0.000 / 0.00 | 3.147 / Δ3.119 / 31.46 | 0.014 / Δ0.003 / 0.03 | 0.036 / Δ0.003 / 0.03 | 2.120 / Δ2.120 / 21.38 | 0.067 / Δ0.067 / 0.68 | 0.030 / Δ0.011 / 0.11 | 0.007 / Δ0.002 / 0.02 | 0.018 / Δ0.016 / 0.16 | 0.246 / Δ0.217 / 2.19 | 9.719 / Δ9.432 / 95.13 | 11.241 / Δ8.561 / 86.34 |
| dram_copy_1GiB | 61.3 GB/s | 1.340 / Δ1.238 / 20.20 | 0.009 / Δ0.003 / 0.05 | 1.376 / Δ1.353 / 22.07 | 0.097 / Δ0.079 / 1.30 | 0.011 / Δ0.000 / 0.00 | 2.383 / Δ2.355 / 38.42 | 0.015 / Δ0.005 / 0.08 | 0.039 / Δ0.006 / 0.09 | 5.513 / Δ5.513 / 89.94 | 0.000 / Δ0.000 / 0.00 | 0.029 / Δ0.009 / 0.15 | 0.007 / Δ0.001 / 0.02 | 0.023 / Δ0.022 / 0.35 | 0.263 / Δ0.234 / 3.81 | 11.107 / Δ10.819 / 176.51 | 11.701 / Δ9.020 / 147.16 |
| onchip_read_2MiB | 710.7 GB/s | 0.362 / Δ0.260 / 0.37 | 0.009 / Δ0.003 / 0.00 | 0.201 / Δ0.178 / 0.25 | 0.023 / Δ0.005 / 0.01 | 0.011 / Δ0.000 / 0.00 | 0.155 / Δ0.127 / 0.18 | 0.013 / Δ0.002 / 0.00 | 0.032 / Δ-0.001 / -0.00 | 10.777 / Δ10.777 / 15.16 | 0.000 / Δ0.000 / 0.00 | 0.028 / Δ0.009 / 0.01 | 0.007 / Δ0.001 / 0.00 | 0.016 / Δ0.014 / 0.02 | 0.150 / Δ0.121 / 0.17 | 11.785 / Δ11.498 / 16.18 | 14.616 / Δ11.935 / 16.79 |
| fma_compute | 3351 GFLOP/s | 0.456 / Δ0.354 / 0.11 | 0.009 / Δ0.003 / 0.00 | 0.445 / Δ0.422 / 0.13 | 0.027 / Δ0.009 / 0.00 | 0.011 / Δ0.000 / 0.00 | 0.304 / Δ0.276 / 0.08 | 0.006 / Δ-0.005 / -0.00 | 0.017 / Δ-0.016 / -0.00 | 9.678 / Δ9.678 / 2.89 | 0.000 / Δ0.000 / 0.00 | 0.029 / Δ0.009 / 0.00 | 0.007 / Δ0.001 / 0.00 | 0.003 / Δ0.001 / 0.00 | 0.027 / Δ-0.002 / -0.00 | 11.021 / Δ10.733 / 3.20 | 19.516 / Δ16.835 / 5.02 |
| idle_end | — | 0.086 / Δ-0.016 | 0.006 / Δ-0.000 | 0.021 / Δ-0.002 | 0.018 / Δ-0.000 | 0.011 / Δ0.000 | 0.019 / Δ-0.009 | 0.008 / Δ-0.002 | 0.023 / Δ-0.010 | 0.000 / Δ0.000 | 0.000 / Δ0.000 | 0.020 / Δ0.000 | 0.005 / Δ0.000 | 0.002 / Δ0.000 | 0.031 / Δ0.001 | 0.250 / Δ-0.038 | 2.800 / Δ0.120 |

Cell format: `W / ΔW / ΔpJ per byte-or-FLOP`.

### Channel hierarchy check

| phase | CPU Energy | ECPU+PCPU | GPU Energy | GPU |
|---|---|---|---|---|
| idle | 0.062 | 0.062 | 0.000 | 0.000 |
| dram_read_1GiB | 0.282 | 0.282 | 2.187 | 2.120 |
| dram_copy_1GiB | 0.302 | 0.302 | 5.516 | 5.513 |
| onchip_read_2MiB | 0.182 | 0.182 | 10.780 | 10.777 |
| fma_compute | 0.044 | 0.045 | 9.673 | 9.678 |
| idle_end | 0.053 | 0.054 | 0.000 | 0.000 |

`CPU Energy` and `GPU Energy` are aggregates/duplicates and are excluded from IOReport Σ. All other top-level channels (no digits in name) are summed. Per-core channels (ECPU0, PCPUDTL…) are sub-channels and skipped.

### Validation checks (thresholds fixed in the directive before the run)

| check | rule | numbers | result |
|---|---|---|---|
| C1 | dram_read ΔDRAM W > 5 × idle→idle_end DRAM spread | 3.119 W vs 5×0.009 = 0.045 W | PASS |
| C2 | onchip ΔDRAM pJ/B < 0.2 × dram_read ΔDRAM pJ/B | 0.179 vs 0.2×31.46 = 6.29 pJ/B | PASS |
| C3 | fma ΔDRAM W < 10% of dram_read ΔDRAM W | 0.276 vs 0.312 W | PASS |
| C4 | copy vs read ΔDRAM pJ/B within ±35% | copy 38.42 / read 31.46 = 1.221 | PASS |
| C5a | idle vs idle_end drift < 10% (SMC PSTR) | 2.681 → 2.800 W (4.5%) | PASS |
| C5b | idle vs idle_end drift < 10% (IOReport Σ) | 0.288 → 0.250 W (13.1%) | FAIL |

### Coverage: IOReport Σ ΔW / SMC PSTR ΔW

Below 1 = power the SoC counters don't see (VRM/PMIC losses, SSD, backlight changes, leakage the model misses). Above 1 = IOReport's model over-estimates relative to the measured system rail.

| phase | IOReport Σ ΔW | PSTR ΔW | coverage |
|---|---|---|---|
| dram_read_1GiB | 9.432 | 8.561 | 1.102 |
| dram_copy_1GiB | 10.819 | 9.020 | 1.199 |
| onchip_read_2MiB | 11.498 | 11.935 | 0.963 |
| fma_compute | 10.733 | 16.835 | 0.638 |

### Calibrated constants

- DRAM channel: **31.46 pJ/byte** (read), 38.42 pJ/byte (copy)
- Memory subsystem (DRAM+DCS+AMCC): **70.08 pJ/byte** (read)
- System (PSTR): 86.34 pJ/byte (read, all-in, includes GPU doing the loads)
- GPU channel: **2.888 pJ/FLOP** (fp32 FMA); PSTR 5.023 pJ/FLOP
- Achieved DRAM read bandwidth: 99.1 GB/s

## 2. llama.cpp decode / prefill energy

Steady window = trace samples with GPU power > 50% of its max, skipping the first 1 s of each burst (excludes model load and gaps between reps). J/token = mean window power / llama-bench avg tok/s. Δ = minus the 8 s idle baseline taken just before each command. PSTR samples are shifted by the per-trace lag estimated by cross-correlation.

Assumption: decode bytes/token ≈ GGUF file size (every weight read once per token; this over-counts the token-embedding table, which is read sparsely, and ignores KV-cache traffic, negligible at this short context). Prefill bytes/token ≈ GGUF size / 512 (weights streamed once per 512-token batch).

### Decode (tg256)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 56.9±0.4 | 8.8 | 1.86 (r=0.99) | 14.55 / 21.23 | 255.746 | 252.646 | 325.276 | 51.435 | 50.139 | 1.03 | 114.033 | 111.695 | 1.02 | 20% | 45% | 43% | 90.7 |
| granite-4.0-h-micro-Q4_0 | 32.3±0.1 | 22.6 | 1.88 (r=0.99) | 16.05 / 22.13 | 496.655 | 489.559 | 598.865 | 71.377 | 58.369 | 1.22 | 163.366 | 130.028 | 1.26 | 15% | 33% | 60% | 60.0 |
| Qwen3.5-4B-Q4_K_M | 26.7±1.0 | 7.2 | 1.88 (r=0.92) | 13.78 / 21.05 | 515.688 | 507.246 | 683.292 | 97.418 | 86.222 | 1.13 | 220.162 | 192.076 | 1.15 | 19% | 43% | 52% | 73.3 |
| gemma-4-E2B_q4_0-it | 50.1±0.3 | 14.4 | 1.87 (r=0.94) | 9.95 / 15.30 | 198.572 | 188.576 | 246.566 | 46.412 | 105.366 | 0.44 | 100.405 | 234.723 | 0.43 | 25% | 53% | 38% | 167.9 |

### Prefill (pp512)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 545.2±20.5 | 2.4 | 1.61 (r=0.38) | 17.49 / 27.85 | 32.080 | 31.634 | 45.982 | 2.087 | 0.098 | 21.31 | 5.290 | 0.218 | 24.25 | 7% | 17% | 83% | 1.7 |
| granite-4.0-h-micro-Q4_0 | 346.6±14.5 | 4.5 | 1.88 (r=0.94) | 15.59 / 23.75 | 44.986 | 44.306 | 60.436 | 2.735 | 0.114 | 23.99 | 7.193 | 0.254 | 28.32 | 6% | 16% | 83% | 1.3 |
| Qwen3.5-4B-Q4_K_M | 249.9±4.4 | 6.9 | 1.88 (r=0.81) | 10.67 / 16.56 | 42.694 | 40.885 | 54.683 | 3.099 | 0.168 | 18.40 | 8.005 | 0.375 | 21.34 | 8% | 20% | 78% | 1.3 |
| gemma-4-E2B_q4_0-it | 548.4±10.5 | 2.4 | 1.61 (r=0.39) | 11.21 / 18.60 | 20.440 | 20.043 | 28.802 | 1.623 | 0.206 | 7.89 | 3.613 | 0.458 | 7.88 | 8% | 18% | 80% | 3.6 |

### Prefill (pp2048)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 523.9±2.2 | 14.1 | 2.14 (r=0.90) | 16.55 / 23.94 | 31.599 | 31.184 | 40.487 | 2.093 | 0.024 | 85.49 | 5.280 | 0.055 | 96.82 | 7% | 17% | 82% | 0.4 |
| granite-4.0-h-micro-Q4_0 | 333.6±4.0 | 23.0 | 1.88 (r=0.93) | 14.54 / 20.82 | 43.568 | 42.952 | 54.253 | 2.775 | 0.029 | 97.38 | 7.244 | 0.063 | 114.10 | 6% | 17% | 82% | 0.3 |
| Qwen3.5-4B-Q4_K_M | 247.0±3.6 | 31.8 | 1.61 (r=0.76) | 10.77 / 16.87 | 43.600 | 42.541 | 57.105 | 3.145 | 0.042 | 74.69 | 8.268 | 0.094 | 88.16 | 7% | 19% | 78% | 0.3 |
| gemma-4-E2B_q4_0-it | 538.3±7.2 | 3.2 | 1.88 (r=0.89) | 12.58 / 17.82 | 23.371 | 22.970 | 28.077 | 1.687 | 0.051 | 32.79 | 3.915 | 0.115 | 34.16 | 7% | 17% | 82% | 0.9 |

### Decode re-run (thermal check)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 56.2±0.3 | 12.6 | 1.88 (r=0.98) | 13.21 / 19.56 | 234.926 | 230.102 | 297.845 | 50.767 | 50.139 | 1.01 | 111.344 | 111.695 | 1.00 | 22% | 48% | 40% | 89.7 |

Calibrated dram_read bandwidth for reference: 99.1 GB/s. Shares are of IOReport Σ ΔJ/token.

### Thermal check (first model, decode, start vs end of session)

- tok/s 56.9 → 56.2 (-1.1%)
- GPU W 6.20 → 5.14; IOReport Σ W 14.55 → 13.21; PSTR W 21.23 → 19.56
- ΔmJ/tok Σ 252.646 → 230.102

