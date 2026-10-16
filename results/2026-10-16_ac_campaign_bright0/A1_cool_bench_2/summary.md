# M4 energy calibration — A1_cool_bench_2

## 0. Conditions

```
date: 2026-10-16T00:41:15+05:30
ProductName:		macOS
ProductVersion:		15.5
BuildVersion:		24F74
chip: Apple M4  mem: 17179869184
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
lowpowermode: 0
brightness (user-reported): 0 (backlight off, user-set 2026-10-16); on AC; cool run 2
top CPU procs:
 %CPU COMM
  0.6 /usr/sbin/notifyd
  0.5 zsh
  0.3 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer
  0.2 /sbin/launchd
  0.2 /usr/libexec/logd
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
```

## 1. Calibration (GPU micro-kernels)

Every row is one phase. **W** = mean power during the phase. **ΔW** = W minus the first idle phase. **ΔpJ/unit** = ΔW × seconds / bytes moved (pJ/byte) or / FLOPs (pJ/FLOP).

| phase | throughput | AMCC | AVE | DCS | DISP | DISPEXT | DRAM | ECPM | ECPU | GPU | ISP | MSR | PCPM | PCPU | IOReport Σ | SMC PSTR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idle | — | 0.054 | 0.003 | 0.020 | 0.010 | 0.005 | 0.022 | 0.006 | 0.016 | 0.000 | 0.009 | 0.002 | 0.005 | 0.100 | 0.253 | 1.907 |
| dram_read_1GiB | 104.7 GB/s | 2.032 / Δ1.978 / 18.90 | 0.005 / Δ0.002 / 0.02 | 2.121 / Δ2.101 / 20.07 | 0.018 / Δ0.007 / 0.07 | 0.005 / Δ-0.000 / -0.00 | 3.253 / Δ3.231 / 30.87 | 0.006 / Δ-0.001 / -0.01 | 0.015 / Δ-0.001 / -0.01 | 6.268 / Δ6.268 / 59.88 | 0.015 / Δ0.006 / 0.05 | 0.004 / Δ0.002 / 0.02 | 0.003 / Δ-0.002 / -0.02 | 0.025 / Δ-0.075 / -0.71 | 13.772 / Δ13.519 / 129.16 | 12.364 / Δ10.457 / 99.91 |
| dram_copy_1GiB | 83.9 GB/s | 1.719 / Δ1.665 / 19.84 | 0.010 / Δ0.007 / 0.09 | 1.597 / Δ1.577 / 18.80 | 0.018 / Δ0.008 / 0.10 | 0.009 / Δ0.004 / 0.05 | 2.793 / Δ2.771 / 33.03 | 0.007 / Δ0.000 / 0.01 | 0.019 / Δ0.003 / 0.04 | 5.848 / Δ5.848 / 69.69 | 0.031 / Δ0.022 / 0.26 | 0.007 / Δ0.005 / 0.06 | 0.008 / Δ0.003 / 0.03 | 0.031 / Δ-0.069 / -0.82 | 12.100 / Δ11.847 / 141.19 | 11.557 / Δ9.651 / 115.02 |
| onchip_read_2MiB | 743.1 GB/s | 0.351 / Δ0.297 / 0.40 | 0.009 / Δ0.006 / 0.01 | 0.429 / Δ0.410 / 0.55 | 0.018 / Δ0.007 / 0.01 | 0.011 / Δ0.006 / 0.01 | 0.308 / Δ0.286 / 0.38 | 0.011 / Δ0.004 / 0.01 | 0.026 / Δ0.010 / 0.01 | 11.804 / Δ11.804 / 15.88 | 0.029 / Δ0.019 / 0.03 | 0.007 / Δ0.004 / 0.01 | 0.017 / Δ0.012 / 0.02 | 0.111 / Δ0.011 / 0.02 | 13.132 / Δ12.879 / 17.33 | 14.963 / Δ13.056 / 17.57 |
| fma_compute | 3349 GFLOP/s | 0.426 / Δ0.372 / 0.11 | 0.009 / Δ0.006 / 0.00 | 0.446 / Δ0.426 / 0.13 | 0.026 / Δ0.016 / 0.00 | 0.011 / Δ0.006 / 0.00 | 0.308 / Δ0.286 / 0.09 | 0.007 / Δ0.001 / 0.00 | 0.021 / Δ0.005 / 0.00 | 9.449 / Δ9.449 / 2.82 | 0.029 / Δ0.019 / 0.01 | 0.007 / Δ0.004 / 0.00 | 0.002 / Δ-0.003 / -0.00 | 0.020 / Δ-0.080 / -0.02 | 10.762 / Δ10.509 / 3.14 | 18.551 / Δ16.644 / 4.97 |
| idle_end | — | 0.061 / Δ0.008 | 0.005 / Δ0.002 | 0.015 / Δ-0.004 | 0.014 / Δ0.004 | 0.008 / Δ0.003 | 0.013 / Δ-0.009 | 0.005 / Δ-0.001 | 0.014 / Δ-0.002 | 0.000 / Δ0.000 | 0.015 / Δ0.006 | 0.004 / Δ0.002 | 0.001 / Δ-0.004 | 0.022 / Δ-0.078 | 0.179 / Δ-0.074 | 1.876 / Δ-0.031 |

Cell format: `W / ΔW / ΔpJ per byte-or-FLOP`.

### Channel hierarchy check

| phase | CPU Energy | ECPU+PCPU | GPU Energy | GPU |
|---|---|---|---|---|
| idle | 0.116 | 0.116 | 0.000 | 0.000 |
| dram_read_1GiB | 0.040 | 0.040 | 6.266 | 6.268 |
| dram_copy_1GiB | 0.050 | 0.050 | 5.852 | 5.848 |
| onchip_read_2MiB | 0.137 | 0.137 | 11.818 | 11.804 |
| fma_compute | 0.041 | 0.041 | 9.461 | 9.449 |
| idle_end | 0.036 | 0.036 | 0.000 | 0.000 |

`CPU Energy` and `GPU Energy` are aggregates/duplicates and are excluded from IOReport Σ. All other top-level channels (no digits in name) are summed. Per-core channels (ECPU0, PCPUDTL…) are sub-channels and skipped.

### Validation checks (thresholds fixed in the directive before the run)

| check | rule | numbers | result |
|---|---|---|---|
| C1 | dram_read ΔDRAM W > 5 × idle→idle_end DRAM spread | 3.231 W vs 5×0.009 = 0.043 W | PASS |
| C2 | onchip ΔDRAM pJ/B < 0.2 × dram_read ΔDRAM pJ/B | 0.385 vs 0.2×30.87 = 6.17 pJ/B | PASS |
| C3 | fma ΔDRAM W < 10% of dram_read ΔDRAM W | 0.286 vs 0.323 W | PASS |
| C4 | copy vs read ΔDRAM pJ/B within ±35% | copy 33.03 / read 30.87 = 1.070 | PASS |
| C5a | idle vs idle_end drift < 10% (SMC PSTR) | 1.907 → 1.876 W (1.6%) | PASS |
| C5b | idle vs idle_end drift < 10% (IOReport Σ) | 0.253 → 0.179 W (29.2%) | FAIL |

### Coverage: IOReport Σ ΔW / SMC PSTR ΔW

Below 1 = power the SoC counters don't see (VRM/PMIC losses, SSD, backlight changes, leakage the model misses). Above 1 = IOReport's model over-estimates relative to the measured system rail.

| phase | IOReport Σ ΔW | PSTR ΔW | coverage |
|---|---|---|---|
| dram_read_1GiB | 13.519 | 10.457 | 1.293 |
| dram_copy_1GiB | 11.847 | 9.651 | 1.228 |
| onchip_read_2MiB | 12.879 | 13.056 | 0.986 |
| fma_compute | 10.509 | 16.644 | 0.631 |

### Calibrated constants

- DRAM channel: **30.87 pJ/byte** (read), 33.03 pJ/byte (copy)
- Memory subsystem (DRAM+DCS+AMCC): **69.84 pJ/byte** (read)
- System (PSTR): 99.91 pJ/byte (read, all-in, includes GPU doing the loads)
- GPU channel: **2.821 pJ/FLOP** (fp32 FMA); PSTR 4.969 pJ/FLOP
- Achieved DRAM read bandwidth: 104.7 GB/s

## 2. llama.cpp decode / prefill energy

Steady window = trace samples with GPU power > 50% of its max, skipping the first 1 s of each burst (excludes model load and gaps between reps). J/token = mean window power / llama-bench avg tok/s. Δ = minus the 8 s idle baseline taken just before each command. PSTR samples are shifted by the per-trace lag estimated by cross-correlation.

Assumption: decode bytes/token ≈ GGUF file size (every weight read once per token; this over-counts the token-embedding table, which is read sparsely, and ignores KV-cache traffic, negligible at this short context). Prefill bytes/token ≈ GGUF size / 512 (weights streamed once per 512-token batch).

### Decode (tg256)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 58.3±0.1 | 12.1 | 2.37 (r=0.99) | 19.81 / 26.22 | 339.803 | 337.201 | 417.724 | 51.413 | 49.209 | 1.04 | 115.871 | 111.326 | 1.04 | 15% | 34% | 54% | 92.9 |
| granite-4.0-h-micro-Q4_0 | 33.0±0.1 | 22.3 | 2.11 (r=1.00) | 17.59 / 22.99 | 532.805 | 525.696 | 636.351 | 71.003 | 57.286 | 1.24 | 162.067 | 129.598 | 1.25 | 14% | 31% | 63% | 61.2 |
| Qwen3.5-4B-Q4_K_M | 27.3±1.0 | 13.7 | 1.58 (r=0.91) | 14.23 / 21.03 | 522.102 | 512.106 | 696.296 | 95.926 | 84.622 | 1.13 | 216.629 | 191.441 | 1.13 | 19% | 42% | 52% | 74.7 |
| gemma-4-E2B_q4_0-it | 52.5±0.3 | 13.4 | 1.58 (r=0.93) | 11.03 / 16.07 | 209.965 | 205.981 | 267.698 | 46.862 | 103.411 | 0.45 | 102.118 | 233.947 | 0.44 | 23% | 50% | 39% | 175.9 |

### Prefill (pp512)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 588.7±3.7 | 2.4 | 1.05 (r=0.51) | 22.20 / 30.77 | 37.704 | 37.349 | 49.008 | 2.104 | 0.096 | 21.89 | 5.341 | 0.217 | 24.56 | 6% | 14% | 85% | 1.8 |
| granite-4.0-h-micro-Q4_0 | 377.5±1.5 | 4.5 | 2.63 (r=1.00) | 19.65 / 27.53 | 52.071 | 51.466 | 67.783 | 2.685 | 0.112 | 24.00 | 7.118 | 0.253 | 28.12 | 5% | 14% | 86% | 1.4 |
| Qwen3.5-4B-Q4_K_M | 259.4±4.7 | 6.6 | 1.84 (r=0.83) | 11.79 / 17.51 | 45.431 | 44.552 | 59.536 | 3.147 | 0.165 | 19.04 | 8.502 | 0.374 | 22.74 | 7% | 19% | 79% | 1.4 |
| gemma-4-E2B_q4_0-it | 569.8±24.2 | 2.4 | 1.32 (r=0.69) | 12.25 / 19.77 | 21.504 | 21.119 | 31.149 | 1.628 | 0.202 | 8.06 | 3.648 | 0.457 | 7.98 | 8% | 17% | 81% | 3.7 |

### Prefill (pp2048)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 574.8±3.4 | 13.1 | 2.37 (r=0.98) | 22.38 / 31.62 | 38.931 | 38.599 | 51.675 | 2.143 | 0.024 | 89.19 | 5.571 | 0.054 | 102.49 | 6% | 14% | 85% | 0.4 |
| granite-4.0-h-micro-Q4_0 | 372.1±3.5 | 20.8 | 1.84 (r=0.99) | 20.27 / 27.96 | 54.494 | 53.901 | 69.945 | 2.816 | 0.028 | 100.68 | 7.640 | 0.063 | 120.74 | 5% | 14% | 85% | 0.3 |
| Qwen3.5-4B-Q4_K_M | 258.2±3.0 | 5.3 | 2.11 (r=0.77) | 12.69 / 17.92 | 49.156 | 48.272 | 61.613 | 3.255 | 0.041 | 78.77 | 8.798 | 0.093 | 94.12 | 7% | 18% | 81% | 0.3 |
| gemma-4-E2B_q4_0-it | 559.0±5.7 | 5.5 | 2.37 (r=0.69) | 13.55 / 17.97 | 24.240 | 23.829 | 28.627 | 1.652 | 0.050 | 32.72 | 3.907 | 0.114 | 34.20 | 7% | 16% | 83% | 0.9 |

### Decode re-run (thermal check)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 57.0±0.3 | 9.2 | 1.85 (r=0.99) | 14.58 / 20.45 | 255.951 | 251.832 | 323.980 | 51.263 | 49.209 | 1.04 | 114.094 | 111.326 | 1.02 | 20% | 45% | 43% | 90.8 |

Calibrated dram_read bandwidth for reference: 104.7 GB/s. Shares are of IOReport Σ ΔJ/token.

### Thermal check (first model, decode, start vs end of session)

- tok/s 58.3 → 57.0 (-2.3%)
- GPU W 10.70 → 6.12; IOReport Σ W 19.81 → 14.58; PSTR W 26.22 → 20.45
- ΔmJ/tok Σ 337.201 → 251.832

