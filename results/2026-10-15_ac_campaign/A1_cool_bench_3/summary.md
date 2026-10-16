# M4 energy calibration — A1_cool_bench_3

## 0. Conditions

```
date: 2026-10-15T17:51:48+05:30
ProductName:		macOS
ProductVersion:		15.5
BuildVersion:		24F74
chip: Apple M4  mem: 17179869184
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
lowpowermode: 0
brightness (user-reported): maximum (assumed); on AC; cool run 3
top CPU procs:
 %CPU COMM
  1.4 /Applications/Visual Studio Code.app/Contents/Frameworks/Code Helper (Plugin).app/Contents/MacOS/Code Helper (Plugin)
  0.3 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer
  0.2 /System/Library/Frameworks/Virtualization.framework/Versions/A/XPCServices/com.apple.Virtualization.VirtualMachine.xpc/Contents/MacOS/com.apple.Virtualization.VirtualMachine
  0.1 /Applications/Claude.app/Contents/MacOS/Claude
  0.1 /System/Library/Frameworks/WebKit.framework/Versions/A/XPCServices/com.apple.WebKit.GPU.xpc/Contents/MacOS/com.apple.WebKit.GPU
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	100%; charged; 0:00 remaining present: true
```

## 1. Calibration (GPU micro-kernels)

Every row is one phase. **W** = mean power during the phase. **ΔW** = W minus the first idle phase. **ΔpJ/unit** = ΔW × seconds / bytes moved (pJ/byte) or / FLOPs (pJ/FLOP).

| phase | throughput | AMCC | AVE | DCS | DISP | DISPEXT | DRAM | ECPM | ECPU | GPU | ISP | MSR | PCPM | PCPU | IOReport Σ | SMC PSTR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idle | — | 0.050 | 0.003 | 0.012 | 0.010 | 0.005 | 0.017 | 0.006 | 0.015 | 0.000 | 0.009 | 0.002 | 0.002 | 0.025 | 0.159 | 2.641 |
| dram_read_1GiB | 104.2 GB/s | 2.036 / Δ1.986 / 19.07 | 0.005 / Δ0.002 / 0.02 | 2.119 / Δ2.107 / 20.23 | 0.018 / Δ0.007 / 0.07 | 0.005 / Δ-0.000 / -0.00 | 3.249 / Δ3.232 / 31.03 | 0.010 / Δ0.004 / 0.04 | 0.030 / Δ0.014 / 0.14 | 6.266 / Δ6.266 / 60.16 | 0.015 / Δ0.006 / 0.06 | 0.005 / Δ0.002 / 0.02 | 0.015 / Δ0.013 / 0.13 | 0.061 / Δ0.036 / 0.34 | 13.837 / Δ13.678 / 131.33 | 13.257 / Δ10.616 / 101.92 |
| dram_copy_1GiB | 85.9 GB/s | 1.760 / Δ1.710 / 19.91 | 0.010 / Δ0.007 / 0.09 | 1.629 / Δ1.617 / 18.83 | 0.018 / Δ0.008 / 0.09 | 0.009 / Δ0.004 / 0.05 | 2.852 / Δ2.835 / 33.01 | 0.009 / Δ0.003 / 0.03 | 0.023 / Δ0.008 / 0.09 | 5.858 / Δ5.858 / 68.23 | 0.031 / Δ0.022 / 0.26 | 0.007 / Δ0.005 / 0.06 | 0.007 / Δ0.005 / 0.05 | 0.061 / Δ0.036 / 0.42 | 12.279 / Δ12.120 / 141.15 | 12.431 / Δ9.789 / 114.01 |
| onchip_read_2MiB | 743.0 GB/s | 0.352 / Δ0.302 / 0.41 | 0.009 / Δ0.006 / 0.01 | 0.432 / Δ0.420 / 0.57 | 0.018 / Δ0.007 / 0.01 | 0.011 / Δ0.006 / 0.01 | 0.316 / Δ0.299 / 0.40 | 0.012 / Δ0.005 / 0.01 | 0.026 / Δ0.010 / 0.01 | 11.804 / Δ11.804 / 15.89 | 0.028 / Δ0.019 / 0.03 | 0.007 / Δ0.004 / 0.01 | 0.019 / Δ0.016 / 0.02 | 0.123 / Δ0.098 / 0.13 | 13.158 / Δ12.999 / 17.50 | 15.750 / Δ13.109 / 17.64 |
| fma_compute | 3357 GFLOP/s | 0.426 / Δ0.376 / 0.11 | 0.009 / Δ0.006 / 0.00 | 0.445 / Δ0.433 / 0.13 | 0.026 / Δ0.016 / 0.00 | 0.011 / Δ0.006 / 0.00 | 0.311 / Δ0.293 / 0.09 | 0.008 / Δ0.001 / 0.00 | 0.020 / Δ0.005 / 0.00 | 9.445 / Δ9.445 / 2.81 | 0.028 / Δ0.019 / 0.01 | 0.007 / Δ0.004 / 0.00 | 0.003 / Δ0.001 / 0.00 | 0.028 / Δ0.002 / 0.00 | 10.769 / Δ10.610 / 3.16 | 19.335 / Δ16.693 / 4.97 |
| idle_end | — | 0.084 / Δ0.034 | 0.005 / Δ0.002 | 0.018 / Δ0.005 | 0.014 / Δ0.004 | 0.008 / Δ0.003 | 0.024 / Δ0.007 | 0.011 / Δ0.005 | 0.033 / Δ0.018 | 0.000 / Δ0.000 | 0.015 / Δ0.006 | 0.004 / Δ0.002 | 0.002 / Δ0.000 | 0.025 / Δ-0.001 | 0.244 / Δ0.085 | 2.729 / Δ0.087 |

Cell format: `W / ΔW / ΔpJ per byte-or-FLOP`.

### Channel hierarchy check

| phase | CPU Energy | ECPU+PCPU | GPU Energy | GPU |
|---|---|---|---|---|
| idle | 0.041 | 0.041 | 0.000 | 0.000 |
| dram_read_1GiB | 0.091 | 0.091 | 6.259 | 6.266 |
| dram_copy_1GiB | 0.085 | 0.085 | 5.856 | 5.858 |
| onchip_read_2MiB | 0.149 | 0.149 | 11.792 | 11.804 |
| fma_compute | 0.048 | 0.048 | 9.457 | 9.445 |
| idle_end | 0.058 | 0.058 | 0.000 | 0.000 |

`CPU Energy` and `GPU Energy` are aggregates/duplicates and are excluded from IOReport Σ. All other top-level channels (no digits in name) are summed. Per-core channels (ECPU0, PCPUDTL…) are sub-channels and skipped.

### Validation checks (thresholds fixed in the directive before the run)

| check | rule | numbers | result |
|---|---|---|---|
| C1 | dram_read ΔDRAM W > 5 × idle→idle_end DRAM spread | 3.232 W vs 5×0.007 = 0.034 W | PASS |
| C2 | onchip ΔDRAM pJ/B < 0.2 × dram_read ΔDRAM pJ/B | 0.402 vs 0.2×31.03 = 6.21 pJ/B | PASS |
| C3 | fma ΔDRAM W < 10% of dram_read ΔDRAM W | 0.293 vs 0.323 W | PASS |
| C4 | copy vs read ΔDRAM pJ/B within ±35% | copy 33.01 / read 31.03 = 1.064 | PASS |
| C5a | idle vs idle_end drift < 10% (SMC PSTR) | 2.641 → 2.729 W (3.3%) | PASS |
| C5b | idle vs idle_end drift < 10% (IOReport Σ) | 0.159 → 0.244 W (53.3%) | FAIL |

### Coverage: IOReport Σ ΔW / SMC PSTR ΔW

Below 1 = power the SoC counters don't see (VRM/PMIC losses, SSD, backlight changes, leakage the model misses). Above 1 = IOReport's model over-estimates relative to the measured system rail.

| phase | IOReport Σ ΔW | PSTR ΔW | coverage |
|---|---|---|---|
| dram_read_1GiB | 13.678 | 10.616 | 1.288 |
| dram_copy_1GiB | 12.120 | 9.789 | 1.238 |
| onchip_read_2MiB | 12.999 | 13.109 | 0.992 |
| fma_compute | 10.610 | 16.693 | 0.636 |

### Calibrated constants

- DRAM channel: **31.03 pJ/byte** (read), 33.01 pJ/byte (copy)
- Memory subsystem (DRAM+DCS+AMCC): **70.33 pJ/byte** (read)
- System (PSTR): 101.92 pJ/byte (read, all-in, includes GPU doing the loads)
- GPU channel: **2.813 pJ/FLOP** (fp32 FMA); PSTR 4.972 pJ/FLOP
- Achieved DRAM read bandwidth: 104.2 GB/s

## 2. llama.cpp decode / prefill energy

Steady window = trace samples with GPU power > 50% of its max, skipping the first 1 s of each burst (excludes model load and gaps between reps). J/token = mean window power / llama-bench avg tok/s. Δ = minus the 8 s idle baseline taken just before each command. PSTR samples are shifted by the per-trace lag estimated by cross-correlation.

Assumption: decode bytes/token ≈ GGUF file size (every weight read once per token; this over-counts the token-embedding table, which is read sparsely, and ignores KV-cache traffic, negligible at this short context). Prefill bytes/token ≈ GGUF size / 512 (weights streamed once per 512-token batch).

### Decode (tg256)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 58.3±0.1 | 12.2 | 2.15 (r=0.99) | 19.80 / 26.86 | 339.860 | 336.617 | 414.621 | 51.232 | 49.461 | 1.04 | 115.486 | 112.100 | 1.03 | 15% | 34% | 54% | 92.9 |
| granite-4.0-h-micro-Q4_0 | 33.0±0.0 | 22.1 | 1.61 (r=0.98) | 17.61 / 23.72 | 533.634 | 526.606 | 636.990 | 71.241 | 57.579 | 1.24 | 162.711 | 130.500 | 1.25 | 14% | 31% | 63% | 61.2 |
| Qwen3.5-4B-Q4_K_M | 27.7±2.7 | 11.8 | 1.88 (r=0.99) | 20.67 / 30.00 | 744.899 | 736.045 | 982.852 | 104.005 | 85.055 | 1.22 | 238.679 | 192.772 | 1.24 | 14% | 32% | 63% | 76.0 |
| gemma-4-E2B_q4_0-it | 54.1±0.6 | 2.9 | 2.15 (r=0.93) | 13.42 / 18.98 | 248.033 | 243.521 | 301.174 | 48.520 | 103.940 | 0.47 | 105.936 | 235.574 | 0.45 | 20% | 44% | 44% | 181.2 |

### Prefill (pp512)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 589.0±3.5 | 2.4 | 1.33 (r=0.73) | 22.21 / 29.91 | 37.703 | 37.322 | 46.217 | 2.110 | 0.097 | 21.84 | 5.353 | 0.219 | 24.45 | 6% | 14% | 85% | 1.8 |
| granite-4.0-h-micro-Q4_0 | 377.7±1.5 | 4.3 | 2.14 (r=1.00) | 20.18 / 28.33 | 53.416 | 52.780 | 67.801 | 2.761 | 0.112 | 24.55 | 7.297 | 0.255 | 28.63 | 5% | 14% | 86% | 1.4 |
| Qwen3.5-4B-Q4_K_M | 246.6±7.2 | 7.2 | 2.14 (r=0.51) | 10.42 / 16.46 | 42.277 | 41.295 | 55.590 | 3.134 | 0.166 | 18.87 | 8.086 | 0.377 | 21.48 | 8% | 20% | 78% | 1.3 |
| gemma-4-E2B_q4_0-it | 580.4±34.1 | 2.4 | 1.61 (r=0.51) | 13.68 / 23.08 | 23.570 | 23.116 | 35.107 | 1.880 | 0.203 | 9.26 | 4.220 | 0.460 | 9.17 | 8% | 18% | 73% | 3.8 |

### Prefill (pp2048)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 575.1±3.3 | 13.0 | 1.88 (r=0.98) | 22.43 / 32.39 | 38.999 | 38.658 | 51.646 | 2.138 | 0.024 | 88.52 | 5.571 | 0.055 | 101.78 | 6% | 14% | 85% | 0.4 |
| granite-4.0-h-micro-Q4_0 | 372.5±3.1 | 20.8 | 2.41 (r=0.96) | 20.33 / 28.74 | 54.587 | 53.899 | 69.768 | 2.813 | 0.028 | 100.06 | 7.612 | 0.064 | 119.46 | 5% | 14% | 85% | 0.3 |
| Qwen3.5-4B-Q4_K_M | 258.1±2.5 | 30.6 | 1.88 (r=0.77) | 11.74 / 17.97 | 45.485 | 44.580 | 59.422 | 3.210 | 0.042 | 77.28 | 8.421 | 0.094 | 89.46 | 7% | 19% | 79% | 0.3 |
| gemma-4-E2B_q4_0-it | 595.9±5.5 | 11.2 | 2.14 (r=0.92) | 15.23 / 21.65 | 25.553 | 25.093 | 31.642 | 1.660 | 0.051 | 32.71 | 4.068 | 0.115 | 35.37 | 7% | 16% | 82% | 1.0 |

### Decode re-run (thermal check)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 57.4±0.5 | 12.2 | 1.58 (r=0.94) | 16.49 / 23.38 | 287.469 | 281.130 | 355.177 | 51.552 | 49.461 | 1.04 | 114.666 | 112.100 | 1.02 | 18% | 41% | 46% | 91.4 |

Calibrated dram_read bandwidth for reference: 104.2 GB/s. Shares are of IOReport Σ ΔJ/token.

### Thermal check (first model, decode, start vs end of session)

- tok/s 58.3 → 57.4 (-1.6%)
- GPU W 10.67 → 7.48; IOReport Σ W 19.80 → 16.49; PSTR W 26.86 → 23.38
- ΔmJ/tok Σ 336.617 → 281.130

