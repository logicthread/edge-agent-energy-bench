# DIRECTIVE: M4 energy calibration (do this first when Log opens Claude Code here)

Written 2026-10-15 by the claude.ai planning session. The repo rules in `CLAUDE.md` Part C still apply: verify, don't assume; never fabricate or "tune until it passes"; keep the raw outputs.

## The question
Decode is memory-bound, so most of the energy per token goes to moving weights out of DRAM. The project metric is ΔPPL vs. energy/token, so we need to know:
1. Does the M4's IOReport **DRAM** channel actually track DRAM traffic? It is readable without sudo (see `docs/phase0-recon.md`).
2. How many pJ does one byte of DRAM traffic cost, and one FLOP of GPU compute, at each measurement boundary (IOReport channels vs. SMC `PSTR` system total)?
3. For the 4 roster models, how much decode energy per token is DRAM vs. GPU vs. the rest? Does it match the prediction `bytes/token × pJ/byte`?

If (1) holds, M4 energy/token can be split into memory and compute energy using its own counters. If it doesn't, the headline metric has to be system power (PSTR, or the external meter, D-036). Either result is a valid finding. Report it as it is.

## Files (already written, not yet compiled or run)
- `calib.mm`: ObjC++ code that reads IOReport "Energy Model" (loaded via dlsym) and SMC `PSTR`, and has Metal kernels.
  - `./calib calib <secs>` runs these phases: idle → dram_read_1GiB → dram_copy_1GiB → onchip_read_2MiB → fma_compute → idle_end. It prints W, ΔW over idle, and ΔpJ/byte (or ΔpJ/FLOP) per channel, plus a `JSON {...}` line per phase.
  - `./calib run "<cmd>"` runs an 8 s idle baseline, then the command. It prints a `TS {...}` power trace every 250 ms (W per top-level channel, `_t`, `_pstr`) and the energy totals.
- `run_calib.sh`: builds, runs the calibration, then runs llama-bench decode (`-p 0 -n 256 -r 3`) and prefill (`-p 512 -n 0 -r 3`) under `calib run` for all 4 models. Output goes to `results/<date>_energy_calib/`.

## Steps
0. **Conditions:** charger connected (battery ideally 100%; check with `pmset -g batt`), fixed screen brightness, other heavy apps closed. Don't run anything else heavy during the runs; wait in the foreground. Write the conditions into the output folder (`conditions.txt`: date, `sw_vers`, chip, battery state, brightness as Log reports it).
1. **Build:** `cd tools/energy_calib && clang++ -std=c++17 -O2 -fobjc-arc calib.mm -framework Foundation -framework Metal -framework IOKit -o calib`. This code was never compiled, so fix compile errors minimally and note each fix in a comment. If `dlopen("/usr/lib/libIOReport.dylib")` fails, try `"libIOReport.dylib"` or link with `-lIOReport`. If PSTR isn't `flt `, print its type and fall back to NaN. Don't block on it.
2. **Smoke test:** `./calib calib 3`. Check:
   - channel names print;
   - dram_read bandwidth is plausible (M4 spec is ~120 GB/s; expect roughly 80–115);
   - fma_compute GFLOP/s is plausible (M4 10-core GPU is ~4 TFLOPS fp32 peak; expect hundreds to a few thousand).

   If bandwidth is far off, the kernel is wrong. Fix it before going further. List the full channel set once (from the JSON) and record which channels are sub-channels of others, so totals don't double-count.
3. **Full run:** `zsh tools/energy_calib/run_calib.sh` (about 10 min). Afterwards, add one extra decode run of the *first* model (LFM2.5) as a thermal-throttle check. The Air is fanless, so compare its tok/s and W to the first run.
4. **Analysis:** write `tools/energy_calib/analyze.py` (stdlib only). It parses `calib.txt`, the `*_energy.txt` traces and the llama-bench JSON, and writes `results/<date>_energy_calib/summary.md`.
   - **Calibration table:** each phase × channel: W, ΔW, ΔpJ/byte or ΔpJ/FLOP. Include PSTR.
   - **Validation checks** (print PASS/FAIL with the numbers; do not adjust thresholds after seeing the data):
     - C1: dram_read ΔDRAM power > 5× the spread between idle and idle_end DRAM power.
     - C2: onchip_read ΔDRAM pJ/byte < 0.2× dram_read ΔDRAM pJ/byte. This shows the channel tracks DRAM traffic, not GPU activity.
     - C3: fma_compute ΔDRAM W < 10% of dram_read ΔDRAM W.
     - C4: dram_copy and dram_read ΔDRAM pJ/byte agree within ±35%.
     - C5: idle vs. idle_end total power drift < 10%.
     - Coverage: Σ(non-overlapping IOReport ΔW) / ΔPSTR for each phase. The remainder is energy the SoC counters don't see (VRM losses, SSD, etc.).
   - **llama decode/prefill:** find the steady window in the TS trace: samples where GPU power is > 50% of its max, excluding the first second of each burst. This leaves out model load and the gaps between reps.
     - J/token per channel = mean window power / tok/s (llama-bench `avg_ts`).
     - Do the same with ΔW over the idle baseline.
     - Predicted DRAM J/token = bytes/token × calibrated DRAM pJ/byte. Use bytes/token ≈ GGUF file size, and state this assumption: it includes the embedding table, which is read sparsely, and KV traffic at short context is negligible.
     - Effective bandwidth = GGUF bytes × tok/s, compared with the calibrated dram_read GB/s.
     - Report measured/predicted and the DRAM share of decode energy per model, for decode and prefill separately.
   - Add a plain-language "What this means" section: which boundary to use as the headline J/token, and what the DRAM fraction implies for comparing quantization formats.
5. **Record:** add a `DECISIONS.md` §L entry. Propose the energy boundary for the headline metric based on C1–C5, marked *pending Log's approval*. Add a dated update line to `CLAUDE.md` Part A pointing to the summary.
6. **Tell Log:** the C1–C5 results, the per-model DRAM share of decode J/token, and the measured/predicted ratio. Explain each number so he can defend it to his advisor. Advisor feedback is that he must understand the work, so explain, don't just dump numbers.

## Out of scope for this directive
Changing models, quant formats or the agent harness; PPL measurement; the GB10 platform. Those come next, once the energy boundary is settled.
