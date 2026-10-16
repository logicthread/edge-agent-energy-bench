# M4 energy calibration — C1_hot_bench_1

## 0. Conditions

```
date: 2026-10-16T02:20:10+05:30
ProductName:		macOS
ProductVersion:		15.5
BuildVersion:		24F74
chip: Apple M4  mem: 17179869184
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
lowpowermode: 0
brightness (user-reported): 0 (backlight off, user-set 2026-10-16); on AC; hot run 1 (right after soak)
top CPU procs:
 %CPU COMM
  3.9 docker
  3.8 docker
  3.7 docker
  2.2 /Applications/Visual Studio Code.app/Contents/Frameworks/Code Helper (Plugin).app/Contents/MacOS/Code Helper (Plugin)
  2.1 /Applications/Visual Studio Code.app/Contents/Frameworks/Code Helper (Plugin).app/Contents/MacOS/Code Helper (Plugin)
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
```

## 1. Calibration (GPU micro-kernels)

Every row is one phase. **W** = mean power during the phase. **ΔW** = W minus the first idle phase. **ΔpJ/unit** = ΔW × seconds / bytes moved (pJ/byte) or / FLOPs (pJ/FLOP).

| phase | throughput | AMCC | AVE | DCS | DISP | DISPEXT | DRAM | ECPM | ECPU | GPU | GPU SRAM | ISP | MSR | PCPM | PCPU | IOReport Σ | SMC PSTR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idle | — | 0.079 | 0.006 | 0.019 | 0.016 | 0.010 | 0.018 | 0.006 | 0.015 | 0.000 | 0.000 | 0.018 | 0.005 | 0.001 | 0.019 | 0.213 | 1.950 |
| dram_read_1GiB | 89.3 GB/s | 1.606 / Δ1.528 / 17.11 | 0.009 / Δ0.003 / 0.03 | 1.777 / Δ1.757 / 19.68 | 0.018 / Δ0.002 / 0.02 | 0.011 / Δ0.001 / 0.01 | 2.798 / Δ2.779 / 31.13 | 0.007 / Δ0.001 / 0.01 | 0.019 / Δ0.004 / 0.05 | 1.258 / Δ1.258 / 14.09 | 0.049 / Δ0.049 / 0.55 | 0.028 / Δ0.010 / 0.11 | 0.007 / Δ0.002 / 0.02 | 0.003 / Δ0.002 / 0.02 | 0.025 / Δ0.006 / 0.07 | 7.617 / Δ7.404 / 82.93 | 8.412 / Δ6.462 / 72.38 |
| dram_copy_1GiB | 74.8 GB/s | 1.461 / Δ1.383 / 18.49 | 0.009 / Δ0.003 / 0.04 | 1.399 / Δ1.379 / 18.45 | 0.018 / Δ0.002 / 0.02 | 0.011 / Δ0.001 / 0.02 | 2.526 / Δ2.507 / 33.54 | 0.007 / Δ0.001 / 0.02 | 0.019 / Δ0.005 / 0.06 | 2.901 / Δ2.901 / 38.80 | 0.043 / Δ0.043 / 0.58 | 0.028 / Δ0.010 / 0.13 | 0.007 / Δ0.002 / 0.02 | 0.009 / Δ0.008 / 0.11 | 0.030 / Δ0.011 / 0.14 | 8.470 / Δ8.257 / 110.44 | 8.997 / Δ7.047 / 94.25 |
| onchip_read_2MiB | 654.8 GB/s | 0.336 / Δ0.257 / 0.39 | 0.009 / Δ0.003 / 0.00 | 0.104 / Δ0.085 / 0.13 | 0.018 / Δ0.001 / 0.00 | 0.011 / Δ0.001 / 0.00 | 0.071 / Δ0.052 / 0.08 | 0.010 / Δ0.004 / 0.01 | 0.023 / Δ0.008 / 0.01 | 8.471 / Δ8.471 / 12.94 | 0.000 / Δ0.000 / 0.00 | 0.027 / Δ0.008 / 0.01 | 0.006 / Δ0.001 / 0.00 | 0.016 / Δ0.014 / 0.02 | 0.091 / Δ0.072 / 0.11 | 9.193 / Δ8.980 / 13.72 | 10.961 / Δ9.010 / 13.76 |
| fma_compute | 3170 GFLOP/s | 0.423 / Δ0.345 / 0.11 | 0.009 / Δ0.003 / 0.00 | 0.158 / Δ0.139 / 0.04 | 0.026 / Δ0.009 / 0.00 | 0.011 / Δ0.001 / 0.00 | 0.085 / Δ0.067 / 0.02 | 0.008 / Δ0.002 / 0.00 | 0.023 / Δ0.008 / 0.00 | 8.154 / Δ8.154 / 2.57 | 0.000 / Δ0.000 / 0.00 | 0.028 / Δ0.009 / 0.00 | 0.007 / Δ0.001 / 0.00 | 0.002 / Δ0.001 / 0.00 | 0.022 / Δ0.003 / 0.00 | 8.958 / Δ8.745 / 2.76 | 16.100 / Δ14.149 / 4.46 |
| idle_end | — | 0.100 / Δ0.021 | 0.006 / Δ0.000 | 0.022 / Δ0.003 | 0.018 / Δ0.001 | 0.011 / Δ0.001 | 0.024 / Δ0.006 | 0.012 / Δ0.007 | 0.037 / Δ0.023 | 0.000 / Δ0.000 | 0.000 / Δ0.000 | 0.020 / Δ0.001 | 0.005 / Δ0.000 | 0.001 / Δ-0.000 | 0.017 / Δ-0.002 | 0.274 / Δ0.061 | 2.021 / Δ0.071 |

Cell format: `W / ΔW / ΔpJ per byte-or-FLOP`.

### Channel hierarchy check

| phase | CPU Energy | ECPU+PCPU | GPU Energy | GPU |
|---|---|---|---|---|
| idle | 0.034 | 0.034 | 0.000 | 0.000 |
| dram_read_1GiB | 0.044 | 0.044 | 1.307 | 1.258 |
| dram_copy_1GiB | 0.049 | 0.049 | 2.943 | 2.901 |
| onchip_read_2MiB | 0.114 | 0.114 | 8.468 | 8.471 |
| fma_compute | 0.045 | 0.045 | 8.160 | 8.154 |
| idle_end | 0.054 | 0.054 | 0.000 | 0.000 |

`CPU Energy` and `GPU Energy` are aggregates/duplicates and are excluded from IOReport Σ. All other top-level channels (no digits in name) are summed. Per-core channels (ECPU0, PCPUDTL…) are sub-channels and skipped.

### Validation checks (thresholds fixed in the directive before the run)

| check | rule | numbers | result |
|---|---|---|---|
| C1 | dram_read ΔDRAM W > 5 × idle→idle_end DRAM spread | 2.779 W vs 5×0.006 = 0.029 W | PASS |
| C2 | onchip ΔDRAM pJ/B < 0.2 × dram_read ΔDRAM pJ/B | 0.080 vs 0.2×31.13 = 6.23 pJ/B | PASS |
| C3 | fma ΔDRAM W < 10% of dram_read ΔDRAM W | 0.067 vs 0.278 W | PASS |
| C4 | copy vs read ΔDRAM pJ/B within ±35% | copy 33.54 / read 31.13 = 1.077 | PASS |
| C5a | idle vs idle_end drift < 10% (SMC PSTR) | 1.950 → 2.021 W (3.6%) | PASS |
| C5b | idle vs idle_end drift < 10% (IOReport Σ) | 0.213 → 0.274 W (28.7%) | FAIL |

### Coverage: IOReport Σ ΔW / SMC PSTR ΔW

Below 1 = power the SoC counters don't see (VRM/PMIC losses, SSD, backlight changes, leakage the model misses). Above 1 = IOReport's model over-estimates relative to the measured system rail.

| phase | IOReport Σ ΔW | PSTR ΔW | coverage |
|---|---|---|---|
| dram_read_1GiB | 7.404 | 6.462 | 1.146 |
| dram_copy_1GiB | 8.257 | 7.047 | 1.172 |
| onchip_read_2MiB | 8.980 | 9.010 | 0.997 |
| fma_compute | 8.745 | 14.149 | 0.618 |

### Calibrated constants

- DRAM channel: **31.13 pJ/byte** (read), 33.54 pJ/byte (copy)
- Memory subsystem (DRAM+DCS+AMCC): **67.92 pJ/byte** (read)
- System (PSTR): 72.38 pJ/byte (read, all-in, includes GPU doing the loads)
- GPU channel: **2.572 pJ/FLOP** (fp32 FMA); PSTR 4.463 pJ/FLOP
- Achieved DRAM read bandwidth: 89.3 GB/s

## 2. llama.cpp decode / prefill energy

Steady window = trace samples with GPU power > 50% of its max, skipping the first 1 s of each burst (excludes model load and gaps between reps). J/token = mean window power / llama-bench avg tok/s. Δ = minus the 8 s idle baseline taken just before each command. PSTR samples are shifted by the per-trace lag estimated by cross-correlation.

Assumption: decode bytes/token ≈ GGUF file size (every weight read once per token; this over-counts the token-embedding table, which is read sparsely, and ignores KV-cache traffic, negligible at this short context). Prefill bytes/token ≈ GGUF size / 512 (weights streamed once per 512-token batch).

### Decode (tg256)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 50.8±0.5 | 13.9 | 2.10 (r=0.90) | 10.15 / 14.76 | 199.731 | 195.771 | 250.560 | 50.512 | 49.621 | 1.02 | 109.916 | 108.264 | 1.02 | 26% | 56% | 34% | 81.0 |
| granite-4.0-h-micro-Q4_0 | 29.6±0.7 | 15.0 | 1.58 (r=0.93) | 11.75 / 16.39 | 396.989 | 387.171 | 485.121 | 72.062 | 57.766 | 1.25 | 157.829 | 126.034 | 1.25 | 19% | 41% | 51% | 54.9 |
| Qwen3.5-4B-Q4_K_M | 22.0±1.2 | 34.2 | 1.84 (r=0.94) | 8.98 / 13.88 | 408.307 | 398.285 | 542.153 | 93.999 | 85.331 | 1.10 | 204.201 | 186.175 | 1.10 | 24% | 51% | 45% | 60.3 |
| gemma-4-E2B_q4_0-it | 42.1±0.6 | 17.3 | 1.84 (r=0.91) | 7.65 / 11.56 | 181.802 | 176.477 | 229.886 | 46.261 | 104.277 | 0.44 | 98.094 | 227.512 | 0.43 | 26% | 56% | 34% | 140.9 |

### Prefill (pp512)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 457.7±20.0 | 3.2 | 1.84 (r=0.91) | 11.47 / 17.37 | 25.060 | 24.509 | 33.679 | 1.995 | 0.097 | 20.59 | 4.555 | 0.211 | 21.54 | 8% | 19% | 80% | 1.4 |
| granite-4.0-h-micro-Q4_0 | 295.4±10.7 | 5.5 | 2.37 (r=0.76) | 10.69 / 15.03 | 36.202 | 35.471 | 44.198 | 2.660 | 0.113 | 23.57 | 6.327 | 0.246 | 25.70 | 7% | 18% | 80% | 1.1 |
| Qwen3.5-4B-Q4_K_M | 212.1±2.0 | 8.4 | 2.11 (r=0.56) | 7.69 / 11.84 | 36.273 | 35.162 | 46.577 | 3.102 | 0.167 | 18.61 | 6.730 | 0.364 | 18.51 | 9% | 19% | 78% | 1.1 |
| gemma-4-E2B_q4_0-it | 462.2±23.1 | 3.2 | 1.84 (r=0.79) | 8.08 / 11.78 | 17.472 | 17.001 | 21.295 | 1.612 | 0.204 | 7.91 | 3.401 | 0.444 | 7.65 | 9% | 20% | 76% | 3.0 |

### Prefill (pp2048)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 453.8±1.4 | 2.9 | 2.11 (r=0.88) | 12.95 / 17.46 | 28.527 | 28.058 | 34.176 | 2.132 | 0.024 | 87.99 | 5.023 | 0.053 | 95.03 | 8% | 18% | 81% | 0.4 |
| granite-4.0-h-micro-Q4_0 | 289.3±3.9 | 2.4 | 2.37 (r=0.64) | 11.69 / 15.69 | 40.395 | 39.573 | 47.395 | 2.778 | 0.028 | 98.50 | 6.762 | 0.062 | 109.87 | 7% | 17% | 82% | 0.3 |
| Qwen3.5-4B-Q4_K_M | 216.7±5.2 | 36.6 | 1.58 (r=0.67) | 8.16 / 12.46 | 37.643 | 36.667 | 48.926 | 3.157 | 0.042 | 75.78 | 6.981 | 0.091 | 76.80 | 9% | 19% | 78% | 0.3 |
| gemma-4-E2B_q4_0-it | 490.7±2.9 | 15.5 | 2.11 (r=0.88) | 9.55 / 13.54 | 19.462 | 18.953 | 23.721 | 1.579 | 0.051 | 31.02 | 3.472 | 0.111 | 31.26 | 8% | 18% | 79% | 0.8 |

### Decode re-run (thermal check)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 50.9±0.4 | 13.9 | 1.32 (r=0.76) | 10.32 / 15.41 | 202.696 | 196.506 | 264.906 | 50.472 | 49.621 | 1.02 | 109.273 | 108.264 | 1.01 | 26% | 56% | 34% | 81.2 |

Calibrated dram_read bandwidth for reference: 89.3 GB/s. Shares are of IOReport Σ ΔJ/token.

### Thermal check (first model, decode, start vs end of session)

- tok/s 50.8 → 50.9 (0.2%)
- GPU W 3.34 → 3.39; IOReport Σ W 10.15 → 10.32; PSTR W 14.76 → 15.41
- ΔmJ/tok Σ 195.771 → 196.506

