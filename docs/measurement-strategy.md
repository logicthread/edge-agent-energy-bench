# Energy & Memory Measurement Strategy — Apple Silicon, Qualcomm, Intel, AMD

Oct 3, 2026 · @log · Living version: [Claude Doc](https://claude.ai/code/artifact/2679bfc0-0031-4efe-8cf2-59c5ff8bb2f2)

## Summary

Use cumulative hardware energy counters read at phase boundaries, subtract a same-state idle baseline, and validate every probe once against an external meter. Telemetry quality varies sharply by vendor, so start where it is best: Apple Silicon first, then a Linux x86 laptop, and treat phones as relative-only unless a battery-bypass rig is available.

| Vendor | Primary probe | Layer | Measured or modelled | Isolation it allows | Estimate quality |
| --- | --- | --- | --- | --- | --- |
| Apple Silicon | IOReport Energy Model counters (no sudo) | Rails incl. DRAM | Modelled by firmware | CPU / GPU / ANE / DRAM per phase | Best of the four; needs meter check |
| Intel | RAPL package (+ psys) via powercap or Windows EMI | SoC, platform if psys | Measured-quality since Haswell | Cores vs. iGPU; no DRAM on laptops | Good above low load |
| AMD APU | amdgpu socket power + RAPL | SoC | RAPL modelled; socket power sampled | NPU / iGPU / CPU only by running backends separately | Fair; meter required |
| Qualcomm phone | Battery fuel gauge (`current_now` × `voltage_now`) | Platform (battery) | Measured, 2–10% error | Only via fitted cost model over long blocks | Relative only without bypass rig |
| Snapdragon X laptop | Battery discharge (WMI) or wall meter | Platform | Measured, coarse | Backend separation only | Poor; no on-chip telemetry on X1 |
| NVIDIA dGPU (gaming) | NVML total-energy counter + host RAPL | GPU + host SoC | Measured | GPU vs. host | Good; power reading is 1 s averaged |

## Core principles

Read cumulative energy counters at phase boundaries wherever they exist, and treat sampled power only as a fallback. A counter integrates every microsecond in hardware, while a power sampler only sees the instants it happens to poll. A short prefill can fall entirely between two samples.

```latex
E_{\text{phase}} = C(t_{\text{end}}) - C(t_{\text{start}}) \quad (\text{handle counter wrap-around})
```

```latex
E_{\text{dyn}} = E_{\text{raw}} - \bar{P}_{\text{idle}} \cdot \Delta t
```

**Three attribution layers.** Every device exposes some subset of these. Record all that exist, but compare devices only at a layer they all share.

| Layer | What it includes | Typical source | Use it for |
| --- | --- | --- | --- |
| Platform (wall or battery) | Everything: SoC, DRAM, SSD, display, VRMs, charger loss | External meter, battery fuel gauge | Cross-device headline: what the user pays |
| SoC / package | CPU + GPU + NPU + fabric (DRAM sometimes) | RAPL package, IOReport sum, amdgpu socket power | Comparing backends on one device |
| Rail / domain | One block: CPU, GPU, NPU, DRAM | IOReport channels, RAPL sub-domains, ODPM, NVML | Explaining *why* (memory-bound decode shows up on DRAM) |

**Report raw and idle-subtracted energy side by side.** Idle subtraction isolates the work, but it hides the cost of being slow: a model that takes twice as long burns twice the static power. Users pay raw energy; researchers compare dynamic energy. Measure idle in the same state as the run: model loaded, screen at the fixed brightness, same power profile.

**What a "good estimate" means here.** A number is usable when it meets four conditions:

1. **Long enough window.** Each measured window is at least 100× the counter's update period (aim for ≥ 1–2 s). Shorter phases are amplified by repetition or modelled (see the next section).
2. **Repeated.** At least 5 repetitions per configuration, reported as median and 95% bootstrap CI. Flag any configuration whose coefficient of variation exceeds 5%.
3. **Validated.** The software probe agrees with an external meter within 15% on a fixed reference workload, per device (the rule already in `CLAUDE.md` §7).
4. **Labelled.** Every number carries its layer (platform / SoC / rail) and whether it is measured or model-estimated. Apple's IOReport and AMD's RAPL are both partly *modelled* by firmware, not measured by a shunt resistor.

## Isolating workload measurements

Hardware counters are per *domain*, never per process, so isolation comes from controlling *when* and *where* work happens, not from the probe. Five techniques, used together:

**1. Phase markers on one clock.** The harness writes a monotonic timestamp and reads every counter at each boundary: `load → warmup → prefill → decode → tool/env action → idle gap`. Use the server's own timing fields (llama.cpp `timings.prompt_ms` / `predicted_ms`, MLX `prompt_tps` / `generation_tps`) to split prefill from decode inside one request. Model load and warmup are recorded but excluded from per-task energy.

![One agent task: counter reads at each phase boundary](measurement-phases.png)

Each dot is a full read of every counter; any phase's energy is the difference between its two dots.

**2. Calibration sweep, then a fitted cost model.** Single agent steps are often shorter than a counter can resolve. Run controlled micro-benchmarks per (device, backend, model, quant): prefill-only (`n_predict = 1`) at 5 prompt lengths, and decode-only at 3 context depths. Fit a linear model, then use it to attribute energy in real agent runs. The residual (measured minus predicted task energy) tells you how much is unexplained overhead.

```latex
E_{\text{step}} \approx a + b \cdot N_{\text{prefill}} + c \cdot N_{\text{decode}} + d \cdot N_{\text{decode}} \cdot L_{\text{ctx}}
```

**3. Repetition amplification.** When a phase is too short, repeat it k times inside one window and divide by k (for example, the same 200-token prefill 20 times with the prompt cache disabled). This is the standard fix for counters that update every 1 ms (RAPL) or slower.

**4. Differential measurement.** To cost one component, run the same task with it on and off and take the difference: screenshot capture, the tool-schema pruning trick T-1, prompt caching, the VLM image-token budget. This cancels everything the two runs share.

**5. Quiesce the machine.** Background load lands on the same counters.

- Close apps, pause indexing (Spotlight `mdutil -a -i off`, Windows Search), stop sync clients, disable auto-updates for the session.
- Fix screen brightness, or turn the display off for inference-only runs; phones in airplane mode with Wi-Fi only for adb.
- Fix the power profile: macOS Low Power Mode off, Linux `performance` governor, Windows "Best performance" plan. Record it in every result.
- Thermal control: a 2-minute warmup before measuring, a cooldown until the SoC is back to its idle temperature, and the temperature logged per run. Interleave configurations (A B C A B C, not A A A B B B) so drift spreads evenly.
- Run the orchestrator and checkers off-device where possible (the phone plan already does this over wireless adb). On a laptop they share the counters, so measure their cost once with a no-model dry run and report it.

**Which accelerator did the work?** Use rail counters where they exist (Apple CPU/GPU/ANE, Intel cores vs. graphics). Where they don't, run one backend at a time and attribute the package delta to it: never run a CPU backend and an NPU backend concurrently in the same measurement.

**OS energy estimators are sanity checks, not ground truth.** macOS *Energy Impact*, Android `batterystats`, and Windows E3 / SRUM give per-process numbers from a software model. Log them if cheap, but never put them in the headline.

## Apple Silicon (M4 Air, M5 Pro)

Apple has the best software energy telemetry of the four vendors: IOReport gives cumulative per-rail counters, including DRAM, with no sudo. Its weakness is that the values are firmware *estimates*, so it still needs an external-meter check.

| Source | Layer | What you get | Caveats |
| --- | --- | --- | --- |
| **IOReport "Energy Model" group** (primary, D-035) | Rail | Cumulative mJ for CPU (per cluster), GPU, GPU SRAM, ANE, DRAM, display, fabric | Private framework. Model-based estimate from utilisation, frequency and voltage. 1 mJ resolution; windows under ~10 ms are quantisation noise ([zeus-apple-silicon](https://github.com/ml-energy/zeus-apple-silicon)) |
| **powermetrics** (cross-check) | Rail | CPU / GPU / ANE power, sampled | Needs sudo; no DRAM rail; same underlying source, so it is not independent validation |
| **SMC `PSTR`** | Platform | System total power, about 1 Hz, no sudo | Sampled, not cumulative: integrate it, and use it only for long windows |
| **External meter** | Platform | Ground truth for validation | USB-C inline meter sees USB-C only, not MagSafe |

**Gotchas to design for:**

- **Sum only top-level channels.** IOReport nests per-core channels under roll-ups. Summing every channel matching "CPU" triple-counted energy on an M5 Max (106.7 W reported vs. 36.2 W true) ([all-smi #410](https://github.com/lablup/all-smi/issues/410)).
- **M5 publishes counters in ~2.1 s batches.** On M1–M4 the counters move every read; on M5 a 1 s poll alternates between 0 W and double the true value ([all-smi #410](https://github.com/lablup/all-smi/issues/410)). Read at phase boundaries, and treat any window shorter than ~4 s on the M5 Pro as unresolved: use repetition or the fitted model.
- **The M4 Air is fanless.** It throttles under sustained load, so a long sweep's later runs are slower and cost more energy. Log `ProcessInfo.thermalState` (or `pmset -g therm`) per run, cool down between runs, and expect the Air and the M5 Pro to rank backends differently.
- **Battery vs. AC.** On AC the charger tops up the battery and pollutes platform readings. Either run on battery (and keep charge between ~40% and 80% across runs) or hold the battery steady with Charge Limit (macOS ≥ 26.4, per the Phase 0 recon).
- **ANE work only shows on the ANE rail if a backend uses it.** MLX and llama.cpp run on GPU/CPU. A Core ML backend would be needed to exercise the ANE.

**Per-phase recipe:** read IOReport (top-level CPU, GPU, ANE, DRAM) at every phase marker; read SMC `PSTR` continuously in a 1 Hz side thread; report SoC+DRAM energy as the device's headline and the platform delta as the user-pays figure.

## Qualcomm (Android phones, Snapdragon X laptops)

Qualcomm devices give you no per-rail energy you can rely on, so the battery fuel gauge is the probe and long windows are mandatory. This is the platform your advisor flagged as hard, and the numbers below explain why.

**Android phone (Moto G45, Snapdragon 6s Gen 3)**

| Source | Layer | What you get | Caveats |
| --- | --- | --- | --- |
| **Fuel gauge** via `BatteryManager` (`CURRENT_NOW`, `CHARGE_COUNTER`, `ENERGY_COUNTER` if present) or `/sys/class/power_supply/battery/{current_now,voltage_now}` | Platform (battery) | Battery discharge current and voltage; integrate V·I | 2–10% error; noisy over short periods, usable over tens of seconds; Google recommends 6-minute windows for ±100 µA relative accuracy ([AOSP](https://source.android.com/docs/core/power/device), [Di Nucci et al.](https://ar5iv.arxiv.org/html/1701.07095)) |
| **Perfetto `android.power`** battery counters | Platform | Same fuel gauge, timestamped in a trace with CPU frequency and scheduling | Needs Android 10+ and power HAL support; poll at 250 ms ([Perfetto](https://perfetto.dev/docs/data-sources/battery-counters)) |
| **Perfetto ODPM power rails** | Rail | Per-rail energy (CPU clusters, GPU, DRAM, modem) | Dedicated hardware, "not yet available on most production phones" (mainly Pixels). Assume the G45 lacks it; check with `dumpsys android.hardware.power.stats.IPowerStats/default` |
| **Snapdragon Profiler** | Mixed | GPU / DSP counters, sometimes power | Vendor tool; useful for explaining utilisation, not as the energy probe |

**How to get good phone estimates:**

1. **Never charge during a run.** USB charging makes current positive and destroys the reading. Drive the phone over wireless adb (already the plan), screen off or fixed brightness, airplane mode plus Wi-Fi.
2. **Measure long blocks, not steps.** Batch 20–50 identical inferences into one 5–10 minute window and divide. Per-step energy on the phone comes from the fitted cost model in the isolation section, calibrated on these long blocks.
3. **Control the discharge curve.** Start every block between 80% and 40% charge and record the start level; the gauge's error shifts near empty.
4. **Idle in the same state.** A 5-minute idle block with the model loaded and screen in the same state, before each batch.
5. **Check for thermal throttling.** Log `/sys/class/thermal/thermal_zone*/temp` and CPU frequencies with Perfetto; phones throttle within minutes.
6. **Validate once.** The only real ground truth is a battery-bypass power monitor (e.g. a Monsoon-style supply on the battery terminals), which needs the phone opened. If that is impossible, report phone numbers as "fuel-gauge, unvalidated" and compare only within the phone, never as absolute joules against the Mac.

**Snapdragon X laptops (Windows on Arm)**

- **No software power telemetry on the X1 generation.** The HWiNFO author states package power reporting on X1 is "technically not possible" ([HWiNFO forum](https://www.hwinfo.com/forum/threads/i-am-trying-to-get-total-cpu-power-consumption-and-npu-metrics-using-a-tool-called-hwinfo64-but-unable-to-find-the-sensor-for-total-power-consumption.10053/)). Windows EMI is the right API if a future generation exposes rails: it reports cumulative energy in picowatt-hours ([Microsoft EMI](https://learn.microsoft.com/en-us/windows-hardware/drivers/powermeter/energy-meter-interface)).
- **Use battery discharge or a wall meter.** On battery, read `BatteryStatus.DischargeRate` (mW) and `RemainingCapacity` (mWh) from WMI `root\wmi`, and treat it like the phone: long blocks, same charge window, idle-subtracted. On AC, a wall meter with the battery held full.
- **NPU (Hexagon) energy** is only visible as the platform delta when the QNN / ONNX Runtime QNN backend runs alone.

## Intel (Core Ultra laptops, gaming laptops)

Intel RAPL is a cumulative counter that tracks external measurements well since Haswell, so it is the primary probe; its gaps are DRAM on client parts and accuracy at low power.

| Source | Layer | What you get | Caveats |
| --- | --- | --- | --- |
| **RAPL `package` (PKG)** via Linux powercap `/sys/class/powercap/intel-rapl:0/energy_uj` or `perf stat -e power/energy-pkg/` | SoC | Cumulative µJ: cores + iGPU + NPU + uncore | Root-only since the PLATYPUS fix ([Intel SA-00389](https://www.intel.com/content/www/us/en/developer/articles/technical/software-security-guidance/advisory-guidance/running-average-power-limit-energy-reporting.html)); `chmod` it or run a small root daemon. Wraps around: read `max_energy_range_uj` |
| **RAPL `core` (PP0)** | Rail | CPU cores only | Updates every ~1 ms, or every 8 ms when the energy filter is on (default on some Alder Lake parts) ([Schöne et al. ICPE'24](https://research.spec.org/icpe_proceedings/2024/proceedings/p95.pdf)) |
| **RAPL `uncore` (PP1)** | Rail | Integrated graphics | Reads 0 unless the iGPU is active; that is expected |
| **RAPL `dram`** | Rail | Memory | Usually reports 0 on client laptops: do not rely on it |
| **RAPL `psys`** | Platform | Whole platform from the PMIC, where the BIOS exposes it | The best laptop-level counter when present; check for `intel-rapl:1` named `psys` |
| **Windows EMI** | SoC / rails | RAPL bridged by Windows 11's PPM driver, cumulative, no custom driver | Validated within 1% of Linux RAPL on Intel ([green-metrics-tool #1801](https://github.com/green-coding-solutions/green-metrics-tool/pull/1801)). Intel Power Gadget is discontinued |

**Gotchas:**

- **Low-power divergence.** RAPL and wall power "diverge strongly" at low load on Alder Lake ([Schöne et al.](https://research.spec.org/icpe_proceedings/2024/proceedings/p95.pdf)). Small models on a big CPU sit in exactly that regime, so validate at the load you actually run.
- **Memory-bound decode is under-counted** when DRAM energy is missing. Decode is memory-bound, so package-only numbers flatter it relative to prefill.
- **Hybrid cores.** Pin inference threads to P-cores (`taskset`, or llama.cpp `--cpu-mask`) and record the mask; scheduling onto E-cores changes both speed and energy.
- **NPU and iGPU have no separate counter** in practice. Run one backend at a time (OpenVINO NPU, OpenVINO GPU, llama.cpp SYCL/Vulkan, CPU) and attribute the package delta.
- **Gaming laptop dGPU (NVIDIA).** Add NVML `nvmlDeviceGetTotalEnergyConsumption` (cumulative mJ, Volta and newer) for the GPU, keep RAPL for the host, and remember NVML's *power* reading is a 1 s average (D-003c). Sum host package + GPU for the SoC-level figure, and use a wall meter for platform.

## AMD (Ryzen AI APUs, Radeon gaming laptops)

On AMD APUs the most useful software reading is the amdgpu *socket* power, which covers CPU + iGPU + NPU together; AMD's RAPL is modelled and misses DRAM, so an external meter matters most here.

| Source | Layer | What you get | Caveats |
| --- | --- | --- | --- |
| **RAPL** via Linux powercap (`intel-rapl` path, AMD support since Zen) or `perf stat -e power/energy-pkg/` | SoC (CPU side) | Cumulative package and core energy, 1 ms updates | Modelled, not measured; no DRAM domain; reads well below external measurement on memory-heavy work. Schöne et al. call it "unsuitable to optimize total energy consumption" ([Zen 2 study](https://arxiv.org/html/2108.00808v2)) |
| **amdgpu hwmon `power1_average` / `power1_input`** | SoC | Average / instantaneous power in µW; "on APUs this includes the CPU" ([kernel docs](https://docs.kernel.org/gpu/amdgpu/thermal.html)) | Sampled power, not a counter: poll at ≥ 10 Hz and integrate. The best APU-wide number available |
| **amd-smi / rocm-smi** | SoC / GPU | Energy accumulator on supported GPUs | APU support is patchy: amd-smi reports all N/A on Strix Halo while hwmon works ([ROCm #6035](https://github.com/ROCm/ROCm/issues/6035)). Read sysfs directly as the fallback |
| **NPU (XDNA2)** | Rail (estimate) | Windows `xrt-smi` "Estimated Power" (Strix and newer); Linux 7.1 `amdxdna` power ioctl (per Phase 0 recon) | Estimates; XDNA1 parts (7040/8040) have no FastFlowLM path at all |
| **Windows** | SoC | AMD uProf power profiling, HWiNFO logs (PPT / socket power) | Logs at fixed intervals; align timestamps with the harness clock |

**Gotchas:**

- **Don't add RAPL and amdgpu socket power.** On an APU the socket figure already contains the CPU; summing them double-counts. Pick socket power as the APU headline and keep RAPL as a CPU-side breakdown.
- **Backend separation is the only NPU vs. iGPU vs. CPU split.** Run Lemonade/FastFlowLM (NPU), llama.cpp Vulkan/ROCm (iGPU) and llama.cpp CPU in separate measurements, each with its own idle baseline (the NPU driver's idle state differs).
- **Shared memory budget.** On an APU the iGPU's allocation comes out of system RAM; report the GTT/VRAM carve-out with each run (see memory section).
- **Radeon dGPU (gaming laptop).** Use amd-smi's energy accumulator where supported, else `power1_average` on the dGPU card, plus RAPL for the host CPU and a wall meter for platform. Some RDNA4 cards lack the energy accumulator entirely ([omnistat #327](https://github.com/ROCm/omnistat/issues/327)).
- **Validation is non-negotiable.** Because RAPL is modelled and socket power is sampled, run the reference workload against a wall meter before trusting any AMD number.

## Memory footprint

Report memory two ways, predicted and measured, and treat a gap between them as a bug to explain. The prediction is what decides whether a model fits a 4/8/12 GiB budget; the measurement proves it.

```latex
M_{\text{pred}} = M_{\text{weights}} + \underbrace{2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot L_{\text{ctx}} \cdot b_{\text{kv}}}_{\text{KV cache}} + M_{\text{compute buffers}} + M_{\text{runtime}}
```

For hybrid families (LFM2.5 conv, Mamba-2, Gated DeltaNet, RWKV-7) the KV term shrinks or becomes a fixed-size state, so take state sizes from the runtime's load log rather than the transformer formula.

**Load weights the same way everywhere.** Memory-mapped weights count as file-backed pages that the OS can evict, so RSS can undercount them. Either disable mmap (llama.cpp `--no-mmap`) for budget runs, or use a metric that counts mapped pages consistently (Apple `phys_footprint`, Android PSS).

| Platform | Peak memory probe | Budget enforcement | Notes |
| --- | --- | --- | --- |
| **Apple Silicon** | `proc_pid_rusage` `ri_phys_footprint` / `ri_lifetime_max_phys_footprint`; MLX `mx.get_peak_memory()`; llama.cpp buffer sizes from its load log | None at OS level: check post hoc and reject runs over budget | GPU working set is capped by Metal's `recommendedMaxWorkingSetSize`; record it and any `iogpu.wired_limit_mb` change |
| **Android** | `/proc/<pid>/status` `VmHWM` (peak RSS); `dumpsys meminfo <pid>` (PSS, graphics) | None without root: report `MemAvailable` before load as the effective budget | Low-memory killer may kill the run before the budget: log it as a failure, not a skip |
| **Linux x86 (Intel / AMD)** | cgroup v2 `memory.peak`; `VmHWM` | **cgroup v2 `memory.max`** (`systemd-run --user -p MemoryMax=8G`) enforces the budget exactly | The cleanest setup of all: the budget is a hard limit, not a check |
| **AMD APU** | Above, plus `/sys/class/drm/card*/device/mem_info_gtt_used` and `mem_info_vram_used` (poll) | cgroup for host side; iGPU carve-out set in BIOS | GTT is system RAM: count it inside the unified budget |
| **NVIDIA dGPU** | NVML per-process `usedGpuMemory` (poll) + host `VmHWM` | `--n-gpu-layers` / context length; VRAM is the budget (D-003 ladders) | Report host and device separately |
| **Windows (any)** | `PeakWorkingSetSize` and `PeakPagefileUsage` (private commit); PDH "GPU Process Memory" dedicated / shared | Job Objects can cap commit | Shared GPU memory is system RAM on iGPUs and NPUs |

Poll-based probes (NVML, GTT) need ≥ 10 Hz to catch the prefill peak; kernel high-water marks (`VmHWM`, `memory.peak`, lifetime max footprint) need no polling and are preferred.

## External validation and error budget

One external meter, used once per device on a fixed reference workload, is what turns software readings into defensible numbers. It does not need to run during every experiment.

**Validation procedure (per device, per backend):**

1. **Reference workload:** a fixed llama.cpp run, 512-token prefill + 256-token decode, repeated to fill ≥ 60 s; plus a 60 s idle block in the same state.
2. **Record both** the software probe and the meter on the same clock (log the meter over USB/serial, or start both from the harness).
3. **Compare deltas, not absolutes:** (load − idle) from software vs. (load − idle) from the meter. Subtracting idle removes the charger loss and the display, which software probes never see.
4. **Compute the ratio** k = meter delta / software delta at two or three load levels (CPU backend, GPU backend, small vs. large model). If k is stable, report it next to every result from that probe. Never apply it silently.
5. **Apply the 15% rule.** If |1 − k| > 0.15, the meter becomes the headline source for that device, and the software probe is used only for per-phase splits.

**Meter choices:** a logging wall meter covers every laptop (includes adapter loss, which the delta method cancels). A USB-C inline meter works only for USB-C-powered laptops, not MagSafe. Phones need a battery-bypass supply; without one, phone numbers stay relative.

**Error budget** (sources that are known; validation measures the rest):

| Error source | Size | Affects | Mitigation |
| --- | --- | --- | --- |
| Counter resolution | 1 mJ (IOReport), 61 µJ (Intel RAPL unit) | Very short windows | Windows ≥ 1–2 s, repetition |
| Counter update cadence | ~1 ms RAPL; 8 ms with PP0 filter; ~2.1 s IOReport batches on M5 | Per-phase splits | Boundary reads + fitted cost model |
| Firmware modelling bias | Unknown until validated (Apple, AMD RAPL) | Absolute joules | External meter ratio k |
| Missing DRAM rail | Large on memory-bound decode (Intel client, AMD) | Prefill vs. decode comparison | Platform delta from meter; Apple DRAM rail |
| Fuel gauge | 2–10%, noisy below tens of seconds | Phones, Snapdragon X | 5–10 min blocks |
| Run-to-run variance | Measured per config (target CV < 5%) | Everything | ≥ 5 reps, interleaving, thermal control |

## Protocol checklist and open questions

**Per device, once:**

- [ ] Probe discovery: list every counter the device exposes and its update cadence (IOReport channels, powercap domains, hwmon, EMI, fuel gauge)
- [ ] Validate each probe against the external meter on the reference workload; record k
- [ ] Measure the orchestrator's own cost with a no-model dry run
- [ ] Record the static config: OS, power profile, governor, brightness, thermal design (fan or fanless)

**Per batch:**

- [ ] Quiesce: apps closed, indexing paused, charge in the 40–80% window (battery devices)
- [ ] Warm up 2 min, then 60 s idle baseline with the model loaded (5 min on phones)
- [ ] Calibration sweep: prefill-only at 5 lengths, decode-only at 3 depths; fit the cost model

**Per run:**

- [ ] Read all counters at every phase marker on one monotonic clock
- [ ] Log temperature and throttling state; cool down to idle temperature before the next run
- [ ] Interleave configurations; ≥ 5 repetitions each
- [ ] Store raw counter values, not just deltas, so the math can be redone later

**Open questions for the team:**

1. Which external meter can we get, and can it log? Without one, nothing in this plan is validated.
2. Do we have access to a Linux x86 laptop (Intel or AMD)? It gives the cleanest setup: RAPL plus cgroup-enforced budgets.
3. Given the advisor's feedback, do we keep the phone as a relative-only comparison, or drop it for the course deadline?
4. Is a Snapdragon X laptop actually in scope? Its only probe is battery discharge.

## Sources

- [zeus-apple-silicon: IOReport energy measurement on Apple Silicon](https://github.com/ml-energy/zeus-apple-silicon)
- [all-smi #410: IOReport batch cadence and channel double-counting on M5 Max](https://github.com/lablup/all-smi/issues/410)
- [Perfetto: power data sources (battery counters, ODPM rails)](https://perfetto.dev/docs/data-sources/battery-counters)
- [AOSP: Measure device power (fuel gauge accuracy)](https://source.android.com/docs/core/power/device)
- [Di Nucci et al.: Validation of internal meters of mobile Android devices](https://ar5iv.arxiv.org/html/1701.07095)
- [Microsoft: Energy Meter Interface (EMI)](https://learn.microsoft.com/en-us/windows-hardware/drivers/powermeter/energy-meter-interface)
- [HWiNFO forum: no power reporting on Snapdragon X1](https://www.hwinfo.com/forum/threads/i-am-trying-to-get-total-cpu-power-consumption-and-npu-metrics-using-a-tool-called-hwinfo64-but-unable-to-find-the-sensor-for-total-power-consumption.10053/)
- [green-metrics-tool #1801: native RAPL via EMI on Windows 11](https://github.com/green-coding-solutions/green-metrics-tool/pull/1801)
- [Intel SA-00389: RAPL energy reporting (PLATYPUS)](https://www.intel.com/content/www/us/en/developer/articles/technical/software-security-guidance/advisory-guidance/running-average-power-limit-energy-reporting.html)
- [Schöne et al., ICPE'24: Energy efficiency features of Intel Alder Lake](https://research.spec.org/icpe_proceedings/2024/proceedings/p95.pdf)
- [Schöne et al.: Energy efficiency aspects of the AMD Zen 2 architecture](https://arxiv.org/html/2108.00808v2)
- [Linux kernel: amdgpu power and thermal monitoring](https://docs.kernel.org/gpu/amdgpu/thermal.html)
- [ROCm #6035: amd-smi N/A on Strix Halo, hwmon works](https://github.com/ROCm/ROCm/issues/6035)
- [omnistat #327: RDNA4 GPUs without an energy accumulator](https://github.com/ROCm/omnistat/issues/327)
- Project files: `CLAUDE.md`, `DECISIONS.md` (D-003c, D-035), `docs/phase0-recon.md`
