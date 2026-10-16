# M4 energy calibration — A1_cool_bench_2

## 0. Conditions

```
date: 2026-10-15T17:41:52+05:30
ProductName:		macOS
ProductVersion:		15.5
BuildVersion:		24F74
chip: Apple M4  mem: 17179869184
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; finishing charge; 0:00 remaining present: true
lowpowermode: 0
brightness (user-reported): maximum (assumed); on AC; cool run 2
top CPU procs:
 %CPU COMM
  4.1 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer
  0.4 /Applications/Visual Studio Code.app/Contents/Frameworks/Code Helper (Plugin).app/Contents/MacOS/Code Helper (Plugin)
  0.1 /System/Library/ExtensionKit/Extensions/WallpaperVideoExtension.appex/Contents/MacOS/WallpaperVideoExtension
  0.1 /System/Library/Frameworks/Virtualization.framework/Versions/A/XPCServices/com.apple.Virtualization.VirtualMachine.xpc/Contents/MacOS/com.apple.Virtualization.VirtualMachine
  0.1 claude
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
```

## 1. Calibration (GPU micro-kernels)

Every row is one phase. **W** = mean power during the phase. **ΔW** = W minus the first idle phase. **ΔpJ/unit** = ΔW × seconds / bytes moved (pJ/byte) or / FLOPs (pJ/FLOP).

| phase | throughput | AMCC | AVE | DCS | DISP | DISPEXT | DRAM | ECPM | ECPU | GPU | ISP | MSR | PCPM | PCPU | IOReport Σ | SMC PSTR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idle | — | 0.069 | 0.003 | 0.019 | 0.073 | 0.005 | 0.041 | 0.010 | 0.025 | 0.000 | 0.009 | 0.002 | 0.003 | 0.029 | 0.287 | 5.059 |
| dram_read_1GiB | 103.7 GB/s | 2.034 / Δ1.965 / 18.95 | 0.005 / Δ0.002 / 0.02 | 2.116 / Δ2.097 / 20.23 | 0.102 / Δ0.029 / 0.28 | 0.005 / Δ-0.000 / -0.00 | 3.245 / Δ3.204 / 30.90 | 0.014 / Δ0.004 / 0.04 | 0.038 / Δ0.013 / 0.13 | 6.258 / Δ6.258 / 60.35 | 0.015 / Δ0.006 / 0.05 | 0.004 / Δ0.002 / 0.02 | 0.016 / Δ0.013 / 0.13 | 0.050 / Δ0.021 / 0.21 | 13.904 / Δ13.617 / 131.33 | 13.713 / Δ8.654 / 83.46 |
| dram_copy_1GiB | 85.1 GB/s | 1.747 / Δ1.679 / 19.73 | 0.010 / Δ0.008 / 0.09 | 1.618 / Δ1.600 / 18.81 | 0.102 / Δ0.029 / 0.34 | 0.008 / Δ0.003 / 0.04 | 2.835 / Δ2.794 / 32.85 | 0.009 / Δ-0.001 / -0.01 | 0.021 / Δ-0.004 / -0.05 | 5.848 / Δ5.848 / 68.75 | 0.031 / Δ0.022 / 0.26 | 0.007 / Δ0.005 / 0.06 | 0.020 / Δ0.017 / 0.20 | 0.049 / Δ0.021 / 0.24 | 12.309 / Δ12.022 / 141.32 | 12.585 / Δ7.526 / 88.47 |
| onchip_read_2MiB | 743.5 GB/s | 0.355 / Δ0.286 / 0.38 | 0.009 / Δ0.006 / 0.01 | 0.434 / Δ0.415 / 0.56 | 0.072 / Δ-0.001 / -0.00 | 0.011 / Δ0.006 / 0.01 | 0.320 / Δ0.279 / 0.38 | 0.013 / Δ0.003 / 0.00 | 0.029 / Δ0.004 / 0.01 | 11.783 / Δ11.783 / 15.85 | 0.028 / Δ0.019 / 0.03 | 0.007 / Δ0.004 / 0.01 | 0.019 / Δ0.017 / 0.02 | 0.123 / Δ0.095 / 0.13 | 13.205 / Δ12.918 / 17.37 | 15.874 / Δ10.814 / 14.54 |
| fma_compute | 3354 GFLOP/s | 0.415 / Δ0.346 / 0.10 | 0.009 / Δ0.006 / 0.00 | 0.443 / Δ0.425 / 0.13 | 0.048 / Δ-0.024 / -0.01 | 0.011 / Δ0.006 / 0.00 | 0.319 / Δ0.278 / 0.08 | 0.010 / Δ-0.000 / -0.00 | 0.027 / Δ0.002 / 0.00 | 9.426 / Δ9.426 / 2.81 | 0.029 / Δ0.019 / 0.01 | 0.007 / Δ0.004 / 0.00 | 0.003 / Δ0.001 / 0.00 | 0.028 / Δ-0.001 / -0.00 | 10.777 / Δ10.489 / 3.13 | 19.419 / Δ14.360 / 4.28 |
| idle_end | — | 0.065 / Δ-0.004 | 0.005 / Δ0.002 | 0.015 / Δ-0.004 | 0.017 / Δ-0.055 | 0.007 / Δ0.002 | 0.018 / Δ-0.023 | 0.006 / Δ-0.004 | 0.014 / Δ-0.011 | 0.000 / Δ-0.000 | 0.014 / Δ0.005 | 0.004 / Δ0.001 | 0.003 / Δ0.000 | 0.027 / Δ-0.002 | 0.195 / Δ-0.093 | 2.755 / Δ-2.304 |

Cell format: `W / ΔW / ΔpJ per byte-or-FLOP`.

### Channel hierarchy check

| phase | CPU Energy | ECPU+PCPU | GPU Energy | GPU |
|---|---|---|---|---|
| idle | 0.054 | 0.054 | 0.001 | 0.000 |
| dram_read_1GiB | 0.088 | 0.088 | 6.259 | 6.258 |
| dram_copy_1GiB | 0.071 | 0.071 | 5.845 | 5.848 |
| onchip_read_2MiB | 0.153 | 0.152 | 11.796 | 11.783 |
| fma_compute | 0.055 | 0.055 | 9.428 | 9.426 |
| idle_end | 0.041 | 0.041 | 0.000 | 0.000 |

`CPU Energy` and `GPU Energy` are aggregates/duplicates and are excluded from IOReport Σ. All other top-level channels (no digits in name) are summed. Per-core channels (ECPU0, PCPUDTL…) are sub-channels and skipped.

### Validation checks (thresholds fixed in the directive before the run)

| check | rule | numbers | result |
|---|---|---|---|
| C1 | dram_read ΔDRAM W > 5 × idle→idle_end DRAM spread | 3.204 W vs 5×0.023 = 0.117 W | PASS |
| C2 | onchip ΔDRAM pJ/B < 0.2 × dram_read ΔDRAM pJ/B | 0.375 vs 0.2×30.90 = 6.18 pJ/B | PASS |
| C3 | fma ΔDRAM W < 10% of dram_read ΔDRAM W | 0.278 vs 0.320 W | PASS |
| C4 | copy vs read ΔDRAM pJ/B within ±35% | copy 32.85 / read 30.90 = 1.063 | PASS |
| C5a | idle vs idle_end drift < 10% (SMC PSTR) | 5.059 → 2.755 W (45.5%) | FAIL |
| C5b | idle vs idle_end drift < 10% (IOReport Σ) | 0.287 → 0.195 W (32.3%) | FAIL |

### Coverage: IOReport Σ ΔW / SMC PSTR ΔW

Below 1 = power the SoC counters don't see (VRM/PMIC losses, SSD, backlight changes, leakage the model misses). Above 1 = IOReport's model over-estimates relative to the measured system rail.

| phase | IOReport Σ ΔW | PSTR ΔW | coverage |
|---|---|---|---|
| dram_read_1GiB | 13.617 | 8.654 | 1.574 |
| dram_copy_1GiB | 12.022 | 7.526 | 1.597 |
| onchip_read_2MiB | 12.918 | 10.814 | 1.194 |
| fma_compute | 10.489 | 14.360 | 0.730 |

### Calibrated constants

- DRAM channel: **30.90 pJ/byte** (read), 32.85 pJ/byte (copy)
- Memory subsystem (DRAM+DCS+AMCC): **70.08 pJ/byte** (read)
- System (PSTR): 83.46 pJ/byte (read, all-in, includes GPU doing the loads)
- GPU channel: **2.811 pJ/FLOP** (fp32 FMA); PSTR 4.281 pJ/FLOP
- Achieved DRAM read bandwidth: 103.7 GB/s

## 2. llama.cpp decode / prefill energy

Steady window = trace samples with GPU power > 50% of its max, skipping the first 1 s of each burst (excludes model load and gaps between reps). J/token = mean window power / llama-bench avg tok/s. Δ = minus the 8 s idle baseline taken just before each command. PSTR samples are shifted by the per-trace lag estimated by cross-correlation.

Assumption: decode bytes/token ≈ GGUF file size (every weight read once per token; this over-counts the token-embedding table, which is read sparsely, and ignores KV-cache traffic, negligible at this short context). Prefill bytes/token ≈ GGUF size / 512 (weights streamed once per 512-token batch).

### Decode (tg256)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 58.2±0.1 | 12.3 | 2.15 (r=0.99) | 19.68 / 26.86 | 337.932 | 335.111 | 413.616 | 51.215 | 49.254 | 1.04 | 115.365 | 111.703 | 1.03 | 15% | 34% | 54% | 92.8 |
| granite-4.0-h-micro-Q4_0 | 33.0±0.0 | 22.1 | 2.66 (r=0.94) | 17.55 / 23.69 | 531.844 | 524.714 | 632.973 | 71.211 | 57.338 | 1.24 | 162.573 | 130.038 | 1.25 | 14% | 31% | 63% | 61.2 |
| Qwen3.5-4B-Q4_K_M | 29.8±1.2 | 22.1 | 1.60 (r=0.97) | 19.98 / 29.82 | 671.637 | 663.470 | 904.585 | 95.957 | 84.699 | 1.13 | 220.768 | 192.089 | 1.15 | 14% | 33% | 62% | 81.5 |
| gemma-4-E2B_q4_0-it | 52.3±1.1 | 13.9 | 1.61 (r=0.92) | 12.04 / 18.55 | 230.221 | 221.408 | 291.367 | 47.680 | 103.505 | 0.46 | 104.330 | 234.740 | 0.44 | 22% | 47% | 40% | 175.2 |

### Prefill (pp512)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 589.8±3.7 | 2.4 | 1.34 (r=0.77) | 22.21 / 30.02 | 37.652 | 37.299 | 46.281 | 2.091 | 0.096 | 21.73 | 5.328 | 0.218 | 24.42 | 6% | 14% | 85% | 1.8 |
| granite-4.0-h-micro-Q4_0 | 378.3±1.5 | 4.3 | 1.88 (r=1.00) | 20.18 / 28.21 | 53.332 | 52.627 | 67.121 | 2.726 | 0.112 | 24.34 | 7.220 | 0.254 | 28.43 | 5% | 14% | 86% | 1.4 |
| Qwen3.5-4B-Q4_K_M | 268.9±7.8 | 6.1 | 1.34 (r=0.65) | 12.79 / 20.77 | 47.575 | 46.131 | 65.114 | 3.126 | 0.165 | 18.89 | 8.232 | 0.375 | 21.94 | 7% | 18% | 80% | 1.4 |
| gemma-4-E2B_q4_0-it | 556.3±13.1 | 2.4 | 1.87 (r=0.45) | 12.73 / 20.96 | 22.892 | 21.552 | 30.862 | 1.673 | 0.202 | 8.28 | 3.715 | 0.458 | 8.10 | 8% | 17% | 75% | 3.6 |

### Prefill (pp2048)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 575.6±2.8 | 13.0 | 1.88 (r=0.99) | 22.49 / 32.40 | 39.072 | 38.758 | 51.555 | 2.144 | 0.024 | 89.16 | 5.587 | 0.055 | 102.44 | 6% | 14% | 85% | 0.4 |
| granite-4.0-h-micro-Q4_0 | 373.3±2.5 | 20.8 | 2.41 (r=0.99) | 20.35 / 28.78 | 54.513 | 53.830 | 69.153 | 2.768 | 0.028 | 98.85 | 7.519 | 0.063 | 118.42 | 5% | 14% | 85% | 0.3 |
| Qwen3.5-4B-Q4_K_M | 264.4±2.3 | 2.9 | 1.88 (r=0.72) | 13.68 / 20.90 | 51.743 | 49.982 | 66.709 | 3.229 | 0.041 | 78.07 | 8.610 | 0.094 | 91.80 | 6% | 17% | 82% | 0.4 |
| gemma-4-E2B_q4_0-it | 576.5±1.0 | 9.6 | 1.88 (r=0.93) | 14.24 / 20.76 | 24.696 | 21.992 | 23.409 | 1.421 | 0.051 | 28.11 | 3.400 | 0.115 | 29.66 | 6% | 15% | 90% | 0.9 |

### Decode re-run (thermal check)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 57.2±0.2 | 12.2 | 1.87 (r=0.99) | 15.25 / 22.16 | 266.340 | 258.315 | 330.182 | 50.917 | 49.254 | 1.03 | 113.184 | 111.703 | 1.01 | 20% | 44% | 45% | 91.2 |

Calibrated dram_read bandwidth for reference: 103.7 GB/s. Shares are of IOReport Σ ΔJ/token.

### Thermal check (first model, decode, start vs end of session)

- tok/s 58.2 → 57.2 (-1.7%)
- GPU W 10.62 → 6.62; IOReport Σ W 19.68 → 15.25; PSTR W 26.86 → 22.16
- ΔmJ/tok Σ 335.111 → 258.315

