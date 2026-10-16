# M4 energy calibration — C1_hot_bench_2

## 0. Conditions

```
date: 2026-10-16T04:47:32+05:30
ProductName:		macOS
ProductVersion:		15.5
BuildVersion:		24F74
chip: Apple M4  mem: 17179869184
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
lowpowermode: 0
brightness (user-reported): 0 (backlight off, user-set 2026-10-16); on AC; hot run 2 (after 10 min soak)
top CPU procs:
 %CPU COMM
  0.3 zsh
  0.3 /System/Library/Frameworks/Security.framework/Versions/A/XPCServices/authd.xpc/Contents/MacOS/authd
  0.3 /usr/sbin/notifyd
  0.1 /usr/sbin/cfprefsd
  0.1 /Applications/Visual Studio Code.app/Contents/Frameworks/Code Helper (Plugin).app/Contents/MacOS/Code Helper (Plugin)
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
```

## 1. Calibration (GPU micro-kernels)

Every row is one phase. **W** = mean power during the phase. **ΔW** = W minus the first idle phase. **ΔpJ/unit** = ΔW × seconds / bytes moved (pJ/byte) or / FLOPs (pJ/FLOP).

| phase | throughput | AMCC | AVE | DCS | DISP | DISPEXT | DRAM | ECPM | ECPU | GPU | GPU SRAM | ISP | MSR | PCPM | PCPU | IOReport Σ | SMC PSTR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idle | — | 0.086 | 0.006 | 0.021 | 0.018 | 0.011 | 0.016 | 0.006 | 0.017 | 0.000 | 0.000 | 0.020 | 0.005 | 0.001 | 0.024 | 0.232 | 1.962 |
| dram_read_1GiB | 102.0 GB/s | 1.902 / Δ1.816 / 17.80 | 0.010 / Δ0.004 / 0.04 | 2.081 / Δ2.060 / 20.18 | 0.018 / Δ0.000 / 0.00 | 0.011 / Δ-0.000 / -0.00 | 3.178 / Δ3.161 / 30.98 | 0.007 / Δ0.001 / 0.01 | 0.020 / Δ0.003 / 0.03 | 2.977 / Δ2.977 / 29.17 | 0.051 / Δ0.051 / 0.50 | 0.030 / Δ0.010 / 0.10 | 0.007 / Δ0.002 / 0.02 | 0.013 / Δ0.012 / 0.11 | 0.037 / Δ0.013 / 0.13 | 10.344 / Δ10.112 / 99.09 | 10.678 / Δ8.715 / 85.40 |
| dram_copy_1GiB | 82.8 GB/s | 1.676 / Δ1.590 / 19.20 | 0.010 / Δ0.004 / 0.05 | 1.582 / Δ1.561 / 18.84 | 0.018 / Δ0.000 / 0.00 | 0.011 / Δ-0.000 / -0.00 | 2.767 / Δ2.750 / 33.20 | 0.006 / Δ-0.000 / -0.00 | 0.016 / Δ-0.001 / -0.01 | 5.371 / Δ5.371 / 64.84 | 0.000 / Δ0.000 / 0.00 | 0.031 / Δ0.011 / 0.13 | 0.007 / Δ0.002 / 0.02 | 0.008 / Δ0.006 / 0.08 | 0.031 / Δ0.007 / 0.08 | 11.535 / Δ11.303 / 136.46 | 11.311 / Δ9.349 / 112.87 |
| onchip_read_2MiB | 712.8 GB/s | 0.358 / Δ0.272 / 0.38 | 0.009 / Δ0.003 / 0.00 | 0.233 / Δ0.212 / 0.30 | 0.018 / Δ-0.000 / -0.00 | 0.011 / Δ-0.000 / -0.00 | 0.173 / Δ0.157 / 0.22 | 0.012 / Δ0.006 / 0.01 | 0.029 / Δ0.013 / 0.02 | 10.747 / Δ10.747 / 15.08 | 0.000 / Δ0.000 / 0.00 | 0.028 / Δ0.009 / 0.01 | 0.007 / Δ0.001 / 0.00 | 0.013 / Δ0.012 / 0.02 | 0.089 / Δ0.065 / 0.09 | 11.729 / Δ11.497 / 16.13 | 13.534 / Δ11.571 / 16.23 |
| fma_compute | 3349 GFLOP/s | 0.457 / Δ0.371 / 0.11 | 0.009 / Δ0.003 / 0.00 | 0.458 / Δ0.437 / 0.13 | 0.027 / Δ0.009 / 0.00 | 0.011 / Δ-0.000 / -0.00 | 0.320 / Δ0.304 / 0.09 | 0.008 / Δ0.002 / 0.00 | 0.025 / Δ0.008 / 0.00 | 9.708 / Δ9.708 / 2.90 | 0.000 / Δ0.000 / 0.00 | 0.028 / Δ0.009 / 0.00 | 0.007 / Δ0.002 / 0.00 | 0.003 / Δ0.002 / 0.00 | 0.030 / Δ0.006 / 0.00 | 11.093 / Δ10.861 / 3.24 | 19.028 / Δ17.066 / 5.10 |
| idle_end | — | 0.085 / Δ-0.002 | 0.006 / Δ0.000 | 0.020 / Δ-0.001 | 0.018 / Δ-0.000 | 0.011 / Δ-0.000 | 0.017 / Δ0.001 | 0.006 / Δ-0.000 | 0.017 / Δ-0.000 | 0.000 / Δ0.000 | 0.000 / Δ0.000 | 0.020 / Δ-0.000 | 0.005 / Δ-0.000 | 0.001 / Δ0.000 | 0.021 / Δ-0.003 | 0.228 / Δ-0.004 | 1.987 / Δ0.025 |

Cell format: `W / ΔW / ΔpJ per byte-or-FLOP`.

### Channel hierarchy check

| phase | CPU Energy | ECPU+PCPU | GPU Energy | GPU |
|---|---|---|---|---|
| idle | 0.041 | 0.041 | 0.000 | 0.000 |
| dram_read_1GiB | 0.057 | 0.057 | 3.031 | 2.977 |
| dram_copy_1GiB | 0.047 | 0.047 | 5.373 | 5.371 |
| onchip_read_2MiB | 0.118 | 0.118 | 10.745 | 10.747 |
| fma_compute | 0.055 | 0.055 | 9.703 | 9.708 |
| idle_end | 0.038 | 0.038 | 0.000 | 0.000 |

`CPU Energy` and `GPU Energy` are aggregates/duplicates and are excluded from IOReport Σ. All other top-level channels (no digits in name) are summed. Per-core channels (ECPU0, PCPUDTL…) are sub-channels and skipped.

### Validation checks (thresholds fixed in the directive before the run)

| check | rule | numbers | result |
|---|---|---|---|
| C1 | dram_read ΔDRAM W > 5 × idle→idle_end DRAM spread | 3.161 W vs 5×0.001 = 0.004 W | PASS |
| C2 | onchip ΔDRAM pJ/B < 0.2 × dram_read ΔDRAM pJ/B | 0.220 vs 0.2×30.98 = 6.20 pJ/B | PASS |
| C3 | fma ΔDRAM W < 10% of dram_read ΔDRAM W | 0.304 vs 0.316 W | PASS |
| C4 | copy vs read ΔDRAM pJ/B within ±35% | copy 33.20 / read 30.98 = 1.072 | PASS |
| C5a | idle vs idle_end drift < 10% (SMC PSTR) | 1.962 → 1.987 W (1.3%) | PASS |
| C5b | idle vs idle_end drift < 10% (IOReport Σ) | 0.232 → 0.228 W (1.8%) | PASS |

### Coverage: IOReport Σ ΔW / SMC PSTR ΔW

Below 1 = power the SoC counters don't see (VRM/PMIC losses, SSD, backlight changes, leakage the model misses). Above 1 = IOReport's model over-estimates relative to the measured system rail.

| phase | IOReport Σ ΔW | PSTR ΔW | coverage |
|---|---|---|---|
| dram_read_1GiB | 10.112 | 8.715 | 1.160 |
| dram_copy_1GiB | 11.303 | 9.349 | 1.209 |
| onchip_read_2MiB | 11.497 | 11.571 | 0.994 |
| fma_compute | 10.861 | 17.066 | 0.636 |

### Calibrated constants

- DRAM channel: **30.98 pJ/byte** (read), 33.20 pJ/byte (copy)
- Memory subsystem (DRAM+DCS+AMCC): **68.96 pJ/byte** (read)
- System (PSTR): 85.40 pJ/byte (read, all-in, includes GPU doing the loads)
- GPU channel: **2.899 pJ/FLOP** (fp32 FMA); PSTR 5.096 pJ/FLOP
- Achieved DRAM read bandwidth: 102.0 GB/s

## 2. llama.cpp decode / prefill energy

Steady window = trace samples with GPU power > 50% of its max, skipping the first 1 s of each burst (excludes model load and gaps between reps). J/token = mean window power / llama-bench avg tok/s. Δ = minus the 8 s idle baseline taken just before each command. PSTR samples are shifted by the per-trace lag estimated by cross-correlation.

Assumption: decode bytes/token ≈ GGUF file size (every weight read once per token; this over-counts the token-embedding table, which is read sparsely, and ignores KV-cache traffic, negligible at this short context). Prefill bytes/token ≈ GGUF size / 512 (weights streamed once per 512-token batch).

### Decode (tg256)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 57.5±0.4 | 12.3 | 2.11 (r=0.97) | 16.36 / 22.18 | 284.443 | 281.383 | 352.773 | 51.386 | 49.376 | 1.04 | 114.827 | 109.911 | 1.04 | 18% | 41% | 47% | 91.6 |
| granite-4.0-h-micro-Q4_0 | 33.0±0.0 | 22.1 | 1.85 (r=0.96) | 17.69 / 23.18 | 536.082 | 524.430 | 635.947 | 70.954 | 57.481 | 1.23 | 160.177 | 127.952 | 1.25 | 14% | 31% | 64% | 61.2 |
| Qwen3.5-4B-Q4_K_M | 28.9±0.6 | 25.5 | 1.85 (r=0.88) | 15.92 / 23.23 | 551.233 | 543.263 | 735.899 | 94.328 | 84.910 | 1.11 | 212.778 | 189.009 | 1.13 | 17% | 39% | 55% | 79.2 |
| gemma-4-E2B_q4_0-it | 54.1±0.6 | 13.2 | 1.84 (r=0.97) | 12.04 / 17.21 | 222.291 | 218.083 | 281.311 | 46.566 | 103.762 | 0.45 | 103.114 | 230.975 | 0.45 | 21% | 47% | 40% | 181.4 |

### Prefill (pp512)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 567.7±8.5 | 2.6 | 1.32 (r=0.55) | 19.05 / 28.91 | 33.550 | 33.148 | 47.477 | 2.021 | 0.096 | 20.95 | 5.121 | 0.215 | 23.85 | 6% | 15% | 84% | 1.8 |
| granite-4.0-h-micro-Q4_0 | 363.5±4.5 | 4.5 | 2.37 (r=0.92) | 17.97 / 24.56 | 49.441 | 48.840 | 62.193 | 2.758 | 0.112 | 24.57 | 7.277 | 0.250 | 29.12 | 6% | 15% | 85% | 1.3 |
| Qwen3.5-4B-Q4_K_M | 277.0±4.0 | 4.5 | 2.11 (r=0.90) | 14.03 / 20.40 | 50.629 | 49.734 | 66.385 | 3.253 | 0.166 | 19.61 | 8.778 | 0.369 | 23.78 | 7% | 18% | 81% | 1.5 |
| gemma-4-E2B_q4_0-it | 602.7±31.2 | 2.1 | 1.05 (r=0.25) | 13.61 / 24.58 | 22.589 | 22.228 | 37.574 | 1.612 | 0.203 | 7.95 | 3.762 | 0.451 | 8.34 | 7% | 17% | 82% | 3.9 |

### Prefill (pp2048)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 554.4±2.9 | 13.7 | 1.84 (r=0.91) | 19.56 / 27.68 | 35.280 | 34.890 | 46.471 | 2.123 | 0.024 | 88.07 | 5.439 | 0.054 | 101.34 | 6% | 16% | 84% | 0.4 |
| granite-4.0-h-micro-Q4_0 | 359.7±0.4 | 21.6 | 1.58 (r=0.82) | 18.01 / 24.81 | 50.083 | 49.503 | 63.626 | 2.816 | 0.028 | 100.33 | 7.525 | 0.062 | 120.45 | 6% | 15% | 84% | 0.3 |
| Qwen3.5-4B-Q4_K_M | 271.0±4.3 | 15.0 | 1.84 (r=0.78) | 13.60 / 19.67 | 50.179 | 49.337 | 65.458 | 3.262 | 0.041 | 78.68 | 8.774 | 0.092 | 95.08 | 7% | 18% | 81% | 0.4 |
| gemma-4-E2B_q4_0-it | 582.1±8.2 | 11.3 | 2.37 (r=0.82) | 14.49 / 19.56 | 24.887 | 24.515 | 30.363 | 1.656 | 0.051 | 32.69 | 4.051 | 0.113 | 35.92 | 7% | 17% | 82% | 1.0 |

### Decode re-run (thermal check)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 57.4±0.3 | 12.1 | 1.84 (r=0.94) | 15.69 / 21.62 | 273.578 | 269.433 | 342.484 | 51.270 | 49.376 | 1.04 | 114.720 | 109.911 | 1.04 | 19% | 43% | 45% | 91.4 |

Calibrated dram_read bandwidth for reference: 102.0 GB/s. Shares are of IOReport Σ ΔJ/token.

### Thermal check (first model, decode, start vs end of session)

- tok/s 57.5 → 57.4 (-0.2%)
- GPU W 7.56 → 6.99; IOReport Σ W 16.36 → 15.69; PSTR W 22.18 → 21.62
- ΔmJ/tok Σ 281.383 → 269.433

