# M4 energy calibration — 2026-10-15_energy_calib_battery_run2

## 0. Conditions

```
date: 2026-10-15T14:15:34+05:30
ProductName:		macOS
ProductVersion:		15.5
BuildVersion:		24F74
chip: Apple M4  mem: 17179869184
Now drawing from 'Battery Power'
 -InternalBattery-0 (id=20578403)	34%; discharging; 3:35 remaining present: true
lowpowermode: 0
brightness (user-reported): maximum (assumed unchanged from run 1); on battery; repeatability run 2
top CPU procs:
 %CPU COMM
  5.3 claude
  1.5 /System/Library/DriverExtensions/com.apple.DriverKit-AppleBCMWLAN.dext/com.apple.DriverKit-AppleBCMWLAN
  1.0 /usr/sbin/mDNSResponder
  0.7 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer
  0.4 /System/Library/CoreServices/WindowManager.app/Contents/MacOS/WindowManager
Now drawing from 'Battery Power'
 -InternalBattery-0 (id=20578403)	33%; discharging; 3:05 remaining present: true
```

## 1. Calibration (GPU micro-kernels)

Every row is one phase. **W** = mean power during the phase. **ΔW** = W minus the first idle phase. **ΔpJ/unit** = ΔW × seconds / bytes moved (pJ/byte) or / FLOPs (pJ/FLOP).

| phase | throughput | AMCC | AVE | DCS | DISP | DISPEXT | DRAM | ECPM | ECPU | GPU | ISP | MSR | PCPM | PCPU | IOReport Σ | SMC PSTR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idle | — | 0.073 | 0.003 | 0.020 | 0.011 | 0.005 | 0.038 | 0.013 | 0.042 | 0.001 | 0.009 | 0.002 | 0.001 | 0.020 | 0.240 | 5.489 |
| dram_read_1GiB | 104.9 GB/s | 1.938 / Δ1.866 / 17.79 | 0.005 / Δ0.002 / 0.02 | 2.105 / Δ2.085 / 19.88 | 0.011 / Δ-0.001 / -0.01 | 0.005 / Δ-0.000 / -0.00 | 3.252 / Δ3.215 / 30.65 | 0.009 / Δ-0.005 / -0.04 | 0.022 / Δ-0.020 / -0.19 | 6.122 / Δ6.121 / 58.36 | 0.015 / Δ0.006 / 0.05 | 0.003 / Δ0.001 / 0.01 | 0.015 / Δ0.014 / 0.13 | 0.046 / Δ0.025 / 0.24 | 13.550 / Δ13.310 / 126.91 | 15.599 / Δ10.110 / 96.40 |
| dram_copy_1GiB | 86.5 GB/s | 1.662 / Δ1.589 / 18.38 | 0.005 / Δ0.002 / 0.02 | 1.610 / Δ1.590 / 18.39 | 0.011 / Δ-0.000 / -0.00 | 0.005 / Δ-0.000 / -0.00 | 2.854 / Δ2.816 / 32.57 | 0.009 / Δ-0.004 / -0.05 | 0.023 / Δ-0.019 / -0.22 | 5.703 / Δ5.701 / 65.93 | 0.015 / Δ0.005 / 0.06 | 0.003 / Δ0.001 / 0.01 | 0.010 / Δ0.009 / 0.11 | 0.040 / Δ0.019 / 0.22 | 11.952 / Δ11.712 / 135.44 | 14.772 / Δ9.282 / 107.35 |
| onchip_read_2MiB | 743.6 GB/s | 0.358 / Δ0.285 / 0.38 | 0.007 / Δ0.004 / 0.01 | 0.437 / Δ0.417 / 0.56 | 0.018 / Δ0.006 / 0.01 | 0.005 / Δ-0.000 / -0.00 | 0.318 / Δ0.280 / 0.38 | 0.016 / Δ0.003 / 0.00 | 0.041 / Δ-0.001 / -0.00 | 11.604 / Δ11.602 / 15.60 | 0.019 / Δ0.010 / 0.01 | 0.007 / Δ0.004 / 0.01 | 0.021 / Δ0.020 / 0.03 | 0.191 / Δ0.171 / 0.23 | 13.043 / Δ12.803 / 17.22 | 18.115 / Δ12.625 / 16.98 |
| fma_compute | 3348 GFLOP/s | 0.334 / Δ0.261 / 0.08 | 0.009 / Δ0.006 / 0.00 | 0.429 / Δ0.409 / 0.12 | 0.018 / Δ0.006 / 0.00 | 0.011 / Δ0.006 / 0.00 | 0.301 / Δ0.263 / 0.08 | 0.009 / Δ-0.004 / -0.00 | 0.025 / Δ-0.017 / -0.01 | 9.168 / Δ9.166 / 2.74 | 0.028 / Δ0.019 / 0.01 | 0.007 / Δ0.004 / 0.00 | 0.002 / Δ0.001 / 0.00 | 0.017 / Δ-0.004 / -0.00 | 10.359 / Δ10.119 / 3.02 | 21.393 / Δ15.904 / 4.75 |
| idle_end | — | 0.059 / Δ-0.013 | 0.003 / Δ0.000 | 0.015 / Δ-0.005 | 0.010 / Δ-0.001 | 0.005 / Δ0.000 | 0.023 / Δ-0.015 | 0.008 / Δ-0.005 | 0.022 / Δ-0.020 | 0.000 / Δ-0.001 | 0.009 / Δ-0.000 | 0.002 / Δ-0.000 | 0.001 / Δ-0.000 | 0.018 / Δ-0.002 | 0.176 / Δ-0.064 | 5.547 / Δ0.057 |

Cell format: `W / ΔW / ΔpJ per byte-or-FLOP`.

### Channel hierarchy check

| phase | CPU Energy | ECPU+PCPU | GPU Energy | GPU |
|---|---|---|---|---|
| idle | 0.063 | 0.062 | 0.002 | 0.001 |
| dram_read_1GiB | 0.067 | 0.067 | 6.120 | 6.122 |
| dram_copy_1GiB | 0.063 | 0.063 | 5.698 | 5.703 |
| onchip_read_2MiB | 0.232 | 0.232 | 11.614 | 11.604 |
| fma_compute | 0.042 | 0.042 | 9.175 | 9.168 |
| idle_end | 0.040 | 0.040 | 0.000 | 0.000 |

`CPU Energy` and `GPU Energy` are aggregates/duplicates and are excluded from IOReport Σ. All other top-level channels (no digits in name) are summed. Per-core channels (ECPU0, PCPUDTL…) are sub-channels and skipped.

### Validation checks (thresholds fixed in the directive before the run)

| check | rule | numbers | result |
|---|---|---|---|
| C1 | dram_read ΔDRAM W > 5 × idle→idle_end DRAM spread | 3.215 W vs 5×0.015 = 0.077 W | PASS |
| C2 | onchip ΔDRAM pJ/B < 0.2 × dram_read ΔDRAM pJ/B | 0.376 vs 0.2×30.65 = 6.13 pJ/B | PASS |
| C3 | fma ΔDRAM W < 10% of dram_read ΔDRAM W | 0.263 vs 0.321 W | PASS |
| C4 | copy vs read ΔDRAM pJ/B within ±35% | copy 32.57 / read 30.65 = 1.063 | PASS |
| C5a | idle vs idle_end drift < 10% (SMC PSTR) | 5.489 → 5.547 W (1.0%) | PASS |
| C5b | idle vs idle_end drift < 10% (IOReport Σ) | 0.240 → 0.176 W (26.6%) | FAIL |

### Coverage: IOReport Σ ΔW / SMC PSTR ΔW

Below 1 = power the SoC counters don't see (VRM/PMIC losses, SSD, backlight changes, leakage the model misses). Above 1 = IOReport's model over-estimates relative to the measured system rail.

| phase | IOReport Σ ΔW | PSTR ΔW | coverage |
|---|---|---|---|
| dram_read_1GiB | 13.310 | 10.110 | 1.317 |
| dram_copy_1GiB | 11.712 | 9.282 | 1.262 |
| onchip_read_2MiB | 12.803 | 12.625 | 1.014 |
| fma_compute | 10.119 | 15.904 | 0.636 |

### Calibrated constants

- DRAM channel: **30.65 pJ/byte** (read), 32.57 pJ/byte (copy)
- Memory subsystem (DRAM+DCS+AMCC): **68.32 pJ/byte** (read)
- System (PSTR): 96.40 pJ/byte (read, all-in, includes GPU doing the loads)
- GPU channel: **2.738 pJ/FLOP** (fp32 FMA); PSTR 4.751 pJ/FLOP
- Achieved DRAM read bandwidth: 104.9 GB/s

## 2. llama.cpp decode / prefill energy

Steady window = trace samples with GPU power > 50% of its max, skipping the first 1 s of each burst (excludes model load and gaps between reps). J/token = mean window power / llama-bench avg tok/s. Δ = minus the 8 s idle baseline taken just before each command. PSTR samples are shifted by the per-trace lag estimated by cross-correlation.

Assumption: decode bytes/token ≈ GGUF file size (every weight read once per token; this over-counts the token-embedding table, which is read sparsely, and ignores KV-cache traffic, negligible at this short context). Prefill bytes/token ≈ GGUF size / 512 (weights streamed once per 512-token batch).

### Decode (tg256)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | ERROR JSONDecodeError('Expecting value: line 1 column 1 (char 0)') | | | | | | | | | | | | | | | | | |
| granite-4.0-h-micro-Q4_0 | ERROR JSONDecodeError('Expecting value: line 1 column 1 (char 0)') | | | | | | | | | | | | | | | | | |
| Qwen3.5-4B-Q4_K_M | ERROR JSONDecodeError('Expecting value: line 1 column 1 (char 0)') | | | | | | | | | | | | | | | | | |
| gemma-4-E2B_q4_0-it | ERROR JSONDecodeError('Expecting value: line 1 column 1 (char 0)') | | | | | | | | | | | | | | | | | |

### Prefill (pp512)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | ERROR JSONDecodeError('Expecting value: line 1 column 1 (char 0)') | | | | | | | | | | | | | | | | | |
| granite-4.0-h-micro-Q4_0 | ERROR JSONDecodeError('Expecting value: line 1 column 1 (char 0)') | | | | | | | | | | | | | | | | | |
| Qwen3.5-4B-Q4_K_M | ERROR JSONDecodeError('Expecting value: line 1 column 1 (char 0)') | | | | | | | | | | | | | | | | | |
| gemma-4-E2B_q4_0-it | ERROR JSONDecodeError('Expecting value: line 1 column 1 (char 0)') | | | | | | | | | | | | | | | | | |

### Decode re-run (thermal check)

| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B-QAD-Q4_0 | ERROR JSONDecodeError('Expecting value: line 1 column 1 (char 0)') | | | | | | | | | | | | | | | | | |

Calibrated dram_read bandwidth for reference: 104.9 GB/s. Shares are of IOReport Σ ΔJ/token.

