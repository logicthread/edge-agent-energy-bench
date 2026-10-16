# M4 energy calibration — A1_cool_bench_3

## 0. Conditions

```
date: 2026-10-16T00:51:42+05:30
ProductName:		macOS
ProductVersion:		15.5
BuildVersion:		24F74
chip: Apple M4  mem: 17179869184
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
lowpowermode: 0
brightness (user-reported): 0 (backlight off, user-set 2026-10-16); on AC; cool run 3
top CPU procs:
 %CPU COMM
  0.6 /Applications/Visual Studio Code.app/Contents/Frameworks/Code Helper (Plugin).app/Contents/MacOS/Code Helper (Plugin)
  0.6 /Applications/Visual Studio Code.app/Contents/Frameworks/Code Helper (Plugin).app/Contents/MacOS/Code Helper (Plugin)
  0.5 /Applications/Visual Studio Code.app/Contents/Frameworks/Code Helper (Plugin).app/Contents/MacOS/Code Helper (Plugin)
  0.4 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer
  0.3 /usr/sbin/bluetoothd
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
```

## 1. Calibration (GPU micro-kernels)

Every row is one phase. **W** = mean power during the phase. **ΔW** = W minus the first idle phase. **ΔpJ/unit** = ΔW × seconds / bytes moved (pJ/byte) or / FLOPs (pJ/FLOP).

| phase | throughput | AMCC | AVE | DCS | DISP | DISPEXT | DRAM | ECPM | ECPU | GPU | ISP | MSR | PCPM | PCPU | IOReport Σ | SMC PSTR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idle | — | 0.060 | 0.003 | 0.017 | 0.010 | 0.005 | 0.023 | 0.010 | 0.029 | 0.000 | 0.009 | 0.002 | 0.003 | 0.053 | 0.225 | 1.991 |
| dram_read_1GiB | 104.6 GB/s | 2.040 / Δ1.980 / 18.93 | 0.006 / Δ0.003 / 0.03 | 2.122 / Δ2.105 / 20.12 | 0.018 / Δ0.008 / 0.07 | 0.005 / Δ0.000 / 0.00 | 3.253 / Δ3.230 / 30.87 | 0.006 / Δ-0.004 / -0.04 | 0.016 / Δ-0.013 / -0.13 | 6.279 / Δ6.279 / 60.02 | 0.016 / Δ0.007 / 0.06 | 0.005 / Δ0.003 / 0.03 | 0.004 / Δ0.001 / 0.01 | 0.023 / Δ-0.030 / -0.29 | 13.797 / Δ13.571 / 129.72 | 12.492 / Δ10.501 / 100.37 |
| dram_copy_1GiB | 85.9 GB/s | 1.767 / Δ1.707 / 19.88 | 0.011 / Δ0.008 / 0.09 | 1.628 / Δ1.611 / 18.76 | 0.018 / Δ0.008 / 0.09 | 0.011 / Δ0.006 / 0.07 | 2.850 / Δ2.826 / 32.92 | 0.007 / Δ-0.003 / -0.03 | 0.019 / Δ-0.010 / -0.11 | 5.875 / Δ5.875 / 68.43 | 0.031 / Δ0.022 / 0.26 | 0.007 / Δ0.005 / 0.06 | 0.007 / Δ0.004 / 0.04 | 0.039 / Δ-0.015 / -0.17 | 12.272 / Δ12.046 / 140.31 | 11.662 / Δ9.671 / 112.65 |
| onchip_read_2MiB | 743.0 GB/s | 0.351 / Δ0.291 / 0.39 | 0.009 / Δ0.006 / 0.01 | 0.430 / Δ0.413 / 0.56 | 0.018 / Δ0.007 / 0.01 | 0.011 / Δ0.006 / 0.01 | 0.310 / Δ0.287 / 0.39 | 0.011 / Δ0.001 / 0.00 | 0.026 / Δ-0.003 / -0.00 | 11.843 / Δ11.843 / 15.94 | 0.029 / Δ0.019 / 0.03 | 0.007 / Δ0.004 / 0.01 | 0.017 / Δ0.014 / 0.02 | 0.105 / Δ0.052 / 0.07 | 13.168 / Δ12.942 / 17.42 | 15.080 / Δ13.089 / 17.62 |
| fma_compute | 3349 GFLOP/s | 0.448 / Δ0.388 / 0.12 | 0.009 / Δ0.006 / 0.00 | 0.450 / Δ0.433 / 0.13 | 0.027 / Δ0.016 / 0.00 | 0.011 / Δ0.006 / 0.00 | 0.306 / Δ0.283 / 0.08 | 0.007 / Δ-0.003 / -0.00 | 0.021 / Δ-0.008 / -0.00 | 9.483 / Δ9.483 / 2.83 | 0.028 / Δ0.019 / 0.01 | 0.007 / Δ0.004 / 0.00 | 0.002 / Δ-0.001 / -0.00 | 0.015 / Δ-0.038 / -0.01 | 10.817 / Δ10.592 / 3.16 | 18.585 / Δ16.593 / 4.95 |
| idle_end | — | 0.080 / Δ0.020 | 0.006 / Δ0.003 | 0.019 / Δ0.002 | 0.015 / Δ0.005 | 0.009 / Δ0.004 | 0.019 / Δ-0.004 | 0.010 / Δ0.001 | 0.031 / Δ0.002 | 0.000 / Δ0.000 | 0.017 / Δ0.008 | 0.005 / Δ0.002 | 0.002 / Δ-0.001 | 0.028 / Δ-0.025 | 0.242 / Δ0.016 | 1.950 / Δ-0.042 |

Cell format: `W / ΔW / ΔpJ per byte-or-FLOP`.

### Channel hierarchy check

| phase | CPU Energy | ECPU+PCPU | GPU Energy | GPU |
|---|---|---|---|---|
| idle | 0.083 | 0.083 | 0.000 | 0.000 |
| dram_read_1GiB | 0.039 | 0.039 | 6.274 | 6.279 |
| dram_copy_1GiB | 0.058 | 0.058 | 5.871 | 5.875 |
| onchip_read_2MiB | 0.132 | 0.132 | 11.859 | 11.843 |
| fma_compute | 0.037 | 0.037 | 9.494 | 9.483 |
| idle_end | 0.060 | 0.060 | 0.000 | 0.000 |

`CPU Energy` and `GPU Energy` are aggregates/duplicates and are excluded from IOReport Σ. All other top-level channels (no digits in name) are summed. Per-core channels (ECPU0, PCPUDTL…) are sub-channels and skipped.

### Validation checks (thresholds fixed in the directive before the run)

| check | rule | numbers | result |
|---|---|---|---|
| C1 | dram_read ΔDRAM W > 5 × idle→idle_end DRAM spread | 3.230 W vs 5×0.004 = 0.019 W | PASS |
| C2 | onchip ΔDRAM pJ/B < 0.2 × dram_read ΔDRAM pJ/B | 0.386 vs 0.2×30.87 = 6.17 pJ/B | PASS |
| C3 | fma ΔDRAM W < 10% of dram_read ΔDRAM W | 0.283 vs 0.323 W | PASS |
| C4 | copy vs read ΔDRAM pJ/B within ±35% | copy 32.92 / read 30.87 = 1.066 | PASS |
| C5a | idle vs idle_end drift < 10% (SMC PSTR) | 1.991 → 1.950 W (2.1%) | PASS |
| C5b | idle vs idle_end drift < 10% (IOReport Σ) | 0.225 → 0.242 W (7.2%) | PASS |

### Coverage: IOReport Σ ΔW / SMC PSTR ΔW

Below 1 = power the SoC counters don't see (VRM/PMIC losses, SSD, backlight changes, leakage the model misses). Above 1 = IOReport's model over-estimates relative to the measured system rail.

| phase | IOReport Σ ΔW | PSTR ΔW | coverage |
|---|---|---|---|
| dram_read_1GiB | 13.571 | 10.501 | 1.292 |
| dram_copy_1GiB | 12.046 | 9.671 | 1.246 |
| onchip_read_2MiB | 12.942 | 13.089 | 0.989 |
| fma_compute | 10.592 | 16.593 | 0.638 |

### Calibrated constants

- DRAM channel: **30.87 pJ/byte** (read), 32.92 pJ/byte (copy)
- Memory subsystem (DRAM+DCS+AMCC): **69.93 pJ/byte** (read)
- System (PSTR): 100.37 pJ/byte (read, all-in, includes GPU doing the loads)
- GPU channel: **2.832 pJ/FLOP** (fp32 FMA); PSTR 4.955 pJ/FLOP
- Achieved DRAM read bandwidth: 104.6 GB/s

## 2. llama.cpp decode / prefill energy

Steady window = trace samples with GPU power > 50% of its max, skipping the first 1 s of each burst (excludes model load and gaps between reps). J/token = mean window power / llama-bench avg tok/s. Δ = minus the 8 s idle baseline taken just before each command. PSTR samples are shifted by the per-trace lag estimated by cross-correlation.

Assumption: decode bytes/token ≈ GGUF file size (every weight read once per token; this over-counts the token-embedding table, which is read sparsely, and ignores KV-cache traffic, negligible at this short context). Prefill bytes/token ≈ GGUF size / 512 (weights streamed once per 512-token batch).

### Decode (tg256)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 58.3±0.1 | 12.1 | 2.63 (r=0.99) | 19.88 / 26.33 | 340.728 | 338.398 | 418.685 | 51.473 | 49.211 | 1.05 | 116.132 | 111.458 | 1.04 | 15% | 34% | 54% | 93.0 |
| granite-4.0-h-micro-Q4_0 | 33.0±0.0 | 22.3 | 2.11 (r=1.00) | 17.62 / 23.16 | 533.909 | 526.851 | 640.969 | 70.908 | 57.289 | 1.24 | 162.088 | 129.752 | 1.25 | 13% | 31% | 63% | 61.2 |
| Qwen3.5-4B-Q4_K_M | 25.2±0.6 | 29.4 | 2.11 (r=0.92) | 11.13 / 16.66 | 441.472 | 433.325 | 586.830 | 93.600 | 84.626 | 1.11 | 210.334 | 191.668 | 1.10 | 22% | 49% | 47% | 69.1 |
| gemma-4-E2B_q4_0-it | 52.1±0.6 | 13.7 | 1.58 (r=0.87) | 10.76 / 15.75 | 206.527 | 200.581 | 265.255 | 46.488 | 103.415 | 0.45 | 100.725 | 234.225 | 0.43 | 23% | 50% | 39% | 174.5 |

### Prefill (pp512)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 587.9±3.3 | 2.4 | 1.05 (r=0.59) | 22.19 / 30.95 | 37.741 | 37.387 | 49.225 | 2.089 | 0.096 | 21.74 | 5.317 | 0.218 | 24.43 | 6% | 14% | 85% | 1.8 |
| granite-4.0-h-micro-Q4_0 | 377.2±1.6 | 4.5 | 2.63 (r=1.00) | 19.74 / 27.75 | 52.341 | 51.691 | 68.252 | 2.724 | 0.112 | 24.34 | 7.196 | 0.253 | 28.39 | 5% | 14% | 85% | 1.4 |
| Qwen3.5-4B-Q4_K_M | 252.3±3.0 | 6.8 | 2.11 (r=0.78) | 10.91 / 16.51 | 43.237 | 42.368 | 57.839 | 3.115 | 0.165 | 18.84 | 7.916 | 0.374 | 21.15 | 7% | 19% | 79% | 1.4 |
| gemma-4-E2B_q4_0-it | 567.3±15.5 | 2.4 | 1.05 (r=0.15) | 12.11 / 20.86 | 21.352 | 20.923 | 33.284 | 1.634 | 0.202 | 8.09 | 3.648 | 0.457 | 7.98 | 8% | 17% | 81% | 3.7 |

### Prefill (pp2048)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 573.7±4.3 | 13.1 | 2.37 (r=0.99) | 22.28 / 31.56 | 38.834 | 38.490 | 51.687 | 2.144 | 0.024 | 89.22 | 5.569 | 0.054 | 102.33 | 6% | 14% | 85% | 0.4 |
| granite-4.0-h-micro-Q4_0 | 294.6±2.2 | 5.5 | 2.11 (r=0.87) | 11.42 / 15.18 | 38.747 | 37.900 | 44.815 | 2.676 | 0.028 | 95.67 | 6.622 | 0.063 | 104.52 | 7% | 17% | 81% | 0.3 |
| Qwen3.5-4B-Q4_K_M | 256.1±2.1 | 30.8 | 2.11 (r=0.77) | 11.59 / 17.07 | 45.247 | 44.307 | 59.323 | 3.149 | 0.041 | 76.21 | 8.343 | 0.094 | 89.15 | 7% | 19% | 79% | 0.3 |
| gemma-4-E2B_q4_0-it | 556.3±4.4 | 7.6 | 2.11 (r=0.93) | 13.03 / 17.62 | 23.422 | 23.032 | 28.182 | 1.634 | 0.050 | 32.37 | 3.819 | 0.114 | 33.39 | 7% | 17% | 82% | 0.9 |

### Decode re-run (thermal check)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 56.5±0.3 | 3.7 | 1.58 (r=0.91) | 14.99 / 21.18 | 265.368 | 261.611 | 340.789 | 51.776 | 49.211 | 1.05 | 114.006 | 111.458 | 1.02 | 20% | 44% | 44% | 90.0 |

Calibrated dram_read bandwidth for reference: 104.6 GB/s. Shares are of IOReport Σ ΔJ/token.

### Thermal check (first model, decode, start vs end of session)

- tok/s 58.3 → 56.5 (-3.2%)
- GPU W 10.74 → 6.45; IOReport Σ W 19.88 → 14.99; PSTR W 26.33 → 21.18
- ΔmJ/tok Σ 338.398 → 261.611

