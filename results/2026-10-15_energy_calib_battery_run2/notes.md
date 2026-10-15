## 3. Repeatability vs. run 1 (hand-written 2026-10-15)

**Conditions.** Same as run 1 (`2026-10-15_energy_calib_battery`): on battery (33% → 29%), brightness assumed still at maximum, Low Power Mode off. This was the third launch. The first two failed because of `run_calib.sh` bugs, both now fixed (D-056a):
- In the first launch, every llama-bench call failed: `ROOT` was resolved after `cd`, and `2>/dev/null` hid the error. That attempt is kept in `..._run2_FAILED_script_bug/`.
- The second launch died from a SIGPIPE in the conditions block, before anything was measured.

**Same verdict as run 1.**
- C1–C4 PASS, C5a PASS.
- C5b FAIL again (IOReport idle Σ 0.177 → 0.219 W). That's +42 mW on a ~0.2 W base, so the relative threshold is too tight for this base. The threshold is unchanged.

**Calibrated constants, run 1 → run 2:**
- DRAM 30.78 → 30.81 pJ/B.
- DRAM+DCS+AMCC 68.57 → 68.64 pJ/B.
- GPU 2.720 → 2.731 pJ/FLOP.
- All within 0.4%.

**Decode ΔJ/token, run 2 vs run 1:**
- IOReport Σ: within ±1.8% for all four models.
- PSTR: within ±1.2%, except Gemma at −3.4%.
- Measured/predicted DRAM is unchanged: LFM 1.04, Granite 1.23, Qwen 1.12, Gemma 0.46.
- So the Gemma and Granite deviations are properties of those models, not noise.

**Prefill.**
- IOReport Σ ΔJ/token is within 2.5%.
- PSTR for LFM (−10.8%) and Gemma (−12.5%) is *not* repeatable. These are the two traces with a poor lag fit (r ≈ 0.4–0.5) and windows under 2.5 s. This confirms that the pp512 PSTR numbers for fast models are too short to trust; a longer prefill is needed.
- Granite and Qwen prefill PSTR (r ≈ 0.98–0.99) are within 0.6%.

**Thermal.**
- The end-of-session LFM re-run moved only −0.4% tok/s and +0.5% ΔJ/token (run 1: −1.6% and +5.4%).
- So the run-1 drift doesn't reproduce. It's more likely a session-start effect (cold vs. warm, or background activity at start) than steady throttling over ~12 min.
- A 15-minute sustained run (Part C §7) is still needed before ruling out throttling.
