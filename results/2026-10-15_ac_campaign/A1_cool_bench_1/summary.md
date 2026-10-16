# M4 energy calibration — A1_cool_bench_1

## 0. Conditions

```
date: 2026-10-15T17:31:59+05:30
ProductName:		macOS
ProductVersion:		15.5
BuildVersion:		24F74
chip: Apple M4  mem: 17179869184
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	99%; finishing charge; 0:00 remaining present: true
lowpowermode: 0
brightness (user-reported): maximum (assumed); on AC; cool run 1
top CPU procs:
 %CPU COMM
  1.6 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer
  0.9 /private/var/folders/lr/sjywpbcd51z550rcfb1cp69h0000gn/T/AppTranslocation/1763A094-1E3D-45E4-B618-729D082303FC/d/WezTerm.app/Contents/MacOS/wezterm-gui
  0.8 claude
  0.4 /Applications/Visual Studio Code.app/Contents/Frameworks/Code Helper (Plugin).app/Contents/MacOS/Code Helper (Plugin)
  0.4 /System/Library/CoreServices/WindowManager.app/Contents/MacOS/WindowManager
Now drawing from 'AC Power'
 -InternalBattery-0 (id=20578403)	99%; finishing charge; 0:00 remaining present: true
```

## 1. Calibration (GPU micro-kernels)

Every row is one phase. **W** = mean power during the phase. **ΔW** = W minus the first idle phase. **ΔpJ/unit** = ΔW × seconds / bytes moved (pJ/byte) or / FLOPs (pJ/FLOP).

| phase | throughput | AMCC | AVE | DCS | DISP | DISPEXT | DRAM | ECPM | ECPU | GPU | ISP | MSR | PCPM | PCPU | IOReport Σ | SMC PSTR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idle | — | 0.107 | 0.003 | 0.047 | 0.075 | 0.005 | 0.109 | 0.016 | 0.037 | 0.121 | 0.009 | 0.002 | 0.003 | 0.032 | 0.572 | 3.270 |
| dram_read_1GiB | 100.9 GB/s | 1.900 / Δ1.793 / 17.76 | 0.005 / Δ0.002 / 0.02 | 2.078 / Δ2.031 / 20.12 | 0.053 / Δ-0.022 / -0.22 | 0.005 / Δ-0.000 / -0.00 | 3.235 / Δ3.126 / 30.97 | 0.012 / Δ-0.004 / -0.04 | 0.029 / Δ-0.008 / -0.08 | 6.735 / Δ6.615 / 65.54 | 0.015 / Δ0.006 / 0.06 | 0.004 / Δ0.001 / 0.01 | 0.014 / Δ0.011 / 0.11 | 0.115 / Δ0.083 / 0.82 | 14.201 / Δ13.630 / 135.04 | 13.842 / Δ10.572 / 104.74 |
| dram_copy_1GiB | 71.9 GB/s | 1.577 / Δ1.469 / 20.44 | 0.005 / Δ0.002 / 0.03 | 1.495 / Δ1.448 / 20.14 | 0.074 / Δ-0.001 / -0.01 | 0.005 / Δ0.000 / 0.00 | 2.608 / Δ2.499 / 34.76 | 0.013 / Δ-0.003 / -0.04 | 0.031 / Δ-0.007 / -0.09 | 6.674 / Δ6.554 / 91.16 | 0.014 / Δ0.005 / 0.07 | 0.003 / Δ0.001 / 0.01 | 0.019 / Δ0.016 / 0.22 | 0.192 / Δ0.159 / 2.22 | 12.712 / Δ12.141 / 168.87 | 12.823 / Δ9.552 / 132.87 |
| onchip_read_2MiB | 745.5 GB/s | 0.356 / Δ0.249 / 0.33 | 0.009 / Δ0.006 / 0.01 | 0.437 / Δ0.390 / 0.52 | 0.018 / Δ-0.057 / -0.08 | 0.011 / Δ0.005 / 0.01 | 0.319 / Δ0.210 / 0.28 | 0.014 / Δ-0.002 / -0.00 | 0.035 / Δ-0.002 / -0.00 | 11.738 / Δ11.617 / 15.58 | 0.028 / Δ0.019 / 0.03 | 0.007 / Δ0.004 / 0.01 | 0.020 / Δ0.017 / 0.02 | 0.153 / Δ0.121 / 0.16 | 13.145 / Δ12.573 / 16.87 | 15.867 / Δ12.596 / 16.90 |
| fma_compute | 3358 GFLOP/s | 0.333 / Δ0.226 / 0.07 | 0.009 / Δ0.006 / 0.00 | 0.429 / Δ0.382 / 0.11 | 0.018 / Δ-0.057 / -0.02 | 0.011 / Δ0.006 / 0.00 | 0.304 / Δ0.195 / 0.06 | 0.008 / Δ-0.008 / -0.00 | 0.021 / Δ-0.016 / -0.00 | 9.283 / Δ9.162 / 2.73 | 0.029 / Δ0.019 / 0.01 | 0.007 / Δ0.004 / 0.00 | 0.002 / Δ-0.000 / -0.00 | 0.020 / Δ-0.012 / -0.00 | 10.474 / Δ9.903 / 2.95 | 19.338 / Δ16.068 / 4.78 |
| idle_end | — | 0.056 / Δ-0.051 | 0.003 / Δ0.000 | 0.013 / Δ-0.033 | 0.011 / Δ-0.064 | 0.005 / Δ0.000 | 0.022 / Δ-0.087 | 0.008 / Δ-0.008 | 0.020 / Δ-0.017 | 0.000 / Δ-0.121 | 0.010 / Δ0.001 | 0.003 / Δ0.000 | 0.003 / Δ-0.000 | 0.030 / Δ-0.003 | 0.185 / Δ-0.386 | 2.945 / Δ-0.325 |

Cell format: `W / ΔW / ΔpJ per byte-or-FLOP`.

### Channel hierarchy check

| phase | CPU Energy | ECPU+PCPU | GPU Energy | GPU |
|---|---|---|---|---|
| idle | 0.070 | 0.070 | 0.091 | 0.121 |
| dram_read_1GiB | 0.144 | 0.144 | 6.741 | 6.735 |
| dram_copy_1GiB | 0.222 | 0.223 | 6.672 | 6.674 |
| onchip_read_2MiB | 0.188 | 0.188 | 11.742 | 11.738 |
| fma_compute | 0.041 | 0.041 | 9.281 | 9.283 |
| idle_end | 0.050 | 0.050 | 0.000 | 0.000 |

`CPU Energy` and `GPU Energy` are aggregates/duplicates and are excluded from IOReport Σ. All other top-level channels (no digits in name) are summed. Per-core channels (ECPU0, PCPUDTL…) are sub-channels and skipped.

### Validation checks (thresholds fixed in the directive before the run)

| check | rule | numbers | result |
|---|---|---|---|
| C1 | dram_read ΔDRAM W > 5 × idle→idle_end DRAM spread | 3.126 W vs 5×0.087 = 0.433 W | PASS |
| C2 | onchip ΔDRAM pJ/B < 0.2 × dram_read ΔDRAM pJ/B | 0.281 vs 0.2×30.97 = 6.19 pJ/B | PASS |
| C3 | fma ΔDRAM W < 10% of dram_read ΔDRAM W | 0.195 vs 0.313 W | PASS |
| C4 | copy vs read ΔDRAM pJ/B within ±35% | copy 34.76 / read 30.97 = 1.122 | PASS |
| C5a | idle vs idle_end drift < 10% (SMC PSTR) | 3.270 → 2.945 W (10.0%) | PASS |
| C5b | idle vs idle_end drift < 10% (IOReport Σ) | 0.572 → 0.185 W (67.6%) | FAIL |

### Coverage: IOReport Σ ΔW / SMC PSTR ΔW

Below 1 = power the SoC counters don't see (VRM/PMIC losses, SSD, backlight changes, leakage the model misses). Above 1 = IOReport's model over-estimates relative to the measured system rail.

| phase | IOReport Σ ΔW | PSTR ΔW | coverage |
|---|---|---|---|
| dram_read_1GiB | 13.630 | 10.572 | 1.289 |
| dram_copy_1GiB | 12.141 | 9.552 | 1.271 |
| onchip_read_2MiB | 12.573 | 12.596 | 0.998 |
| fma_compute | 9.903 | 16.068 | 0.616 |

### Calibrated constants

- DRAM channel: **30.97 pJ/byte** (read), 34.76 pJ/byte (copy)
- Memory subsystem (DRAM+DCS+AMCC): **68.85 pJ/byte** (read)
- System (PSTR): 104.74 pJ/byte (read, all-in, includes GPU doing the loads)
- GPU channel: **2.728 pJ/FLOP** (fp32 FMA); PSTR 4.785 pJ/FLOP
- Achieved DRAM read bandwidth: 100.9 GB/s

## 2. llama.cpp decode / prefill energy

Steady window = trace samples with GPU power > 50% of its max, skipping the first 1 s of each burst (excludes model load and gaps between reps). J/token = mean window power / llama-bench avg tok/s. Δ = minus the 8 s idle baseline taken just before each command. PSTR samples are shifted by the per-trace lag estimated by cross-correlation.

Assumption: decode bytes/token ≈ GGUF file size (every weight read once per token; this over-counts the token-embedding table, which is read sparsely, and ignores KV-cache traffic, negligible at this short context). Prefill bytes/token ≈ GGUF size / 512 (weights streamed once per 512-token batch).

### Decode (tg256)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 58.2±0.2 | 12.2 | 1.87 (r=0.98) | 19.52 / 26.69 | 335.394 | 332.789 | 408.759 | 51.346 | 49.360 | 1.04 | 115.152 | 109.741 | 1.05 | 15% | 35% | 54% | 92.8 |
| granite-4.0-h-micro-Q4_0 | 33.0±0.0 | 22.1 | 2.42 (r=0.97) | 17.38 / 23.58 | 527.271 | 520.569 | 625.725 | 71.113 | 57.462 | 1.24 | 162.117 | 127.753 | 1.27 | 14% | 31% | 63% | 61.1 |
| Qwen3.5-4B-Q4_K_M | 30.4±0.2 | 24.5 | 1.61 (r=0.97) | 20.82 / 30.53 | 685.946 | 677.322 | 905.289 | 94.831 | 84.882 | 1.12 | 218.185 | 188.715 | 1.16 | 14% | 32% | 63% | 83.2 |
| gemma-4-E2B_q4_0-it | 55.1±0.5 | 8.8 | 1.61 (r=0.90) | 13.02 / 19.63 | 236.477 | 230.986 | 301.337 | 47.414 | 103.729 | 0.46 | 104.423 | 230.616 | 0.45 | 21% | 45% | 43% | 184.4 |

### Prefill (pp512)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 593.5±4.0 | 2.4 | 1.34 (r=0.71) | 22.05 / 31.71 | 37.156 | 36.776 | 48.429 | 2.063 | 0.096 | 21.39 | 5.256 | 0.214 | 24.52 | 6% | 14% | 85% | 1.8 |
| granite-4.0-h-micro-Q4_0 | 379.5±1.8 | 4.2 | 2.67 (r=1.00) | 20.09 / 28.32 | 52.936 | 52.279 | 66.847 | 2.747 | 0.112 | 24.48 | 7.274 | 0.250 | 29.15 | 5% | 14% | 86% | 1.4 |
| Qwen3.5-4B-Q4_K_M | 329.7±5.2 | 5.1 | 2.68 (r=0.95) | 21.78 / 33.65 | 66.049 | 65.254 | 92.778 | 3.327 | 0.166 | 20.07 | 9.468 | 0.369 | 25.69 | 5% | 15% | 85% | 1.8 |
| gemma-4-E2B_q4_0-it | 647.7±18.3 | 2.1 | 1.34 (r=0.53) | 15.99 / 24.58 | 24.690 | 24.105 | 32.851 | 1.631 | 0.203 | 8.05 | 3.955 | 0.450 | 8.78 | 7% | 16% | 83% | 4.2 |

### Prefill (pp2048)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 577.8±2.1 | 13.1 | 2.68 (r=0.97) | 22.46 / 32.37 | 38.881 | 38.565 | 50.975 | 2.103 | 0.024 | 87.27 | 5.481 | 0.054 | 102.29 | 5% | 14% | 85% | 0.4 |
| granite-4.0-h-micro-Q4_0 | 374.7±1.2 | 20.8 | 2.14 (r=0.99) | 20.39 / 28.94 | 54.419 | 53.850 | 69.506 | 2.788 | 0.028 | 99.37 | 7.542 | 0.062 | 120.90 | 5% | 14% | 85% | 0.3 |
| Qwen3.5-4B-Q4_K_M | 252.8±2.3 | 31.1 | 2.14 (r=0.72) | 11.33 / 17.62 | 44.797 | 43.863 | 57.674 | 3.169 | 0.041 | 76.46 | 8.328 | 0.092 | 90.37 | 7% | 19% | 78% | 0.3 |
| gemma-4-E2B_q4_0-it | 628.2±1.9 | 11.7 | 2.14 (r=0.89) | 16.85 / 24.06 | 26.822 | 26.423 | 33.487 | 1.670 | 0.051 | 32.98 | 4.154 | 0.113 | 36.89 | 6% | 16% | 83% | 1.0 |

### Decode re-run (thermal check)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | 58.0±0.1 | 12.2 | 2.41 (r=0.99) | 18.47 / 25.79 | 318.459 | 314.331 | 391.868 | 51.344 | 49.360 | 1.04 | 115.777 | 109.741 | 1.06 | 16% | 37% | 51% | 92.4 |

Calibrated dram_read bandwidth for reference: 100.9 GB/s. Shares are of IOReport Σ ΔJ/token.

### Thermal check (first model, decode, start vs end of session)

- tok/s 58.2 → 58.0 (-0.4%)
- GPU W 10.53 → 9.33; IOReport Σ W 19.52 → 18.47; PSTR W 26.69 → 25.79
- ΔmJ/tok Σ 332.789 → 314.331

