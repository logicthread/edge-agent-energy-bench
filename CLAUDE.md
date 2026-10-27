# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Working in this repo (current state, 2026-10-26)

Parts A/B and the four-model Mac campaigns below are historical. The active scope is
`DECISIONS.md` sections P/Q: five models, M4 and RTX deployment stacks, and 400
BFCL/telecom final tasks under `benchmarks/phase1/`. D-073 and D-075–D-082 supersede
older context, memory-tier, cooldown and roster rules for this study. Follow
`docs/integration/CURRENT_STUDY.md` for current implementation status: data/static
checks exist, while complete Phase 1 execution and official gold replay still need
verification. Legacy commands below remain specific to their historical protocols.

### Commands
```bash
bash scripts/go.sh [RUN_ID]                  # setup (pinned llama.cpp b11146 + sha256-verified GGUFs) + tests + task-score run
bash scripts/setup_mac.sh                    # setup only; writes third_party/llama-server.path
python3 -m unittest discover tests           # checker/agent-loop tests (stdlib only)
python3 -m unittest tests.test_tasks.TestTasks.test_noop_fails   # single test
python3 -m harness.core.run --models qwen3.5-4b-q4_k_m --tasks T01_march_invoices   # subset run
python3 -m harness.core.run --run-id <existing>   # resume: rows already in results/<id> are skipped
zsh tools/energy_calib/run_calib.sh          # energy calibration + llama-bench energy (~12 min; OUT= overrides dir)
python3 tools/energy_calib/campaign.py <dir> [--hours H]    # unattended resumable energy campaign (commits+pushes per step)
.venv/bin/python tools/energy_calib/build_dashboard.py      # rebuild docs/dashboard/index.html after new runs
.venv/bin/python tools/quant/study.py <gemma|lfm|granite|qwen> dry|<recipe>...   # build recipe GGUF + KL/top-1
.venv/bin/python tools/quant/allocate.py <model> <name> iso:<recipe>|fill:<GB>    # knapsack bit allocation
.venv/bin/python tools/quant/energy.py <run_dir> <models_file.json> <ids> | --report
python3 benchmarks/phase1/validate.py work/upstream          # Phase 1 BFCL/τ² task sets: static checks (see its README)
python3 -m harness.phase1.runner soak|run|status|report      # Phase 1 M4 runner (D-085); pause: touch work/phase1/PAUSE
python3 -m harness.phase1.runner run --list --subset subset_150 --modes on --passes 1 --configs <ids>   # current queue (D-086)
bash scripts/setup_phase1_m4.sh             # second M4 (Nemotron + Qwen, D-087); runbook docs/phase1-second-m4.md; PHASE1_OUT picks results dir
bash scripts/setup_phase1_rtx.sh            # Linux + NVIDIA RTX (D-088; NVML energy via harness/phase1/nvprobe.py); runbook docs/phase1-rtx.md
```
Phase 1 final tasks = `benchmarks/phase1/` (200 single-turn BFCL v4, 200 multi-turn BFCL + τ² telecom solo, 20+20 dev; DECISIONS §P). Gold lives in `benchmarks/phase1/answers/`; never feed it, `source_id` or category to a model. Tune only on the dev sets.
`harness/` is stdlib Python (system `python3`); `tools/` scripts that need extra deps use `.venv/bin/python`. No linter configured. `models/`, `third_party/`, `work/` are git-ignored (only `models/manifest.json` and `models/src/{fetch.py,sources.json}` tracked).

### Architecture
- **Harness** (`harness/`): `core/run.py` iterates models × tasks × repeats, appends one row per attempt to `results/<run-id>/attempts.jsonl` (git commit, device, model provenance, tags), and `core/report.py` aggregates it into `summary.md`; `core/config.py` loads `configs/models.json` (+ `--models-file` extras, used for quant recipes). `backends/llamacpp.py` spawns the pinned `llama-server` per model and calls its OpenAI `/v1/chat/completions`. `agents/loop.py` runs the step-capped tool loop against `envs/sandbox_fs.py` (temp-dir sandbox + tool schemas); `agents/toolparse.py` validates server `tool_calls` and also parses `<tool_call>` text — never trust `finish_reason` (D-025). Tasks = `tasks/llm/personal_files.py` (`TASKS`, each with files, prompt, oracle actions, `check()` on final FS state). Tests replay each oracle through the loop with a scripted backend — add an oracle for every new task.
- **Energy** (`tools/energy_calib/`): `calib.mm` (built by `run_calib.sh`) reads IOReport rails + SMC `PSTR` (keys in `tkeys.txt`); `calib run "<cmd>"` traces a command. Energy is **not** wired into `harness/probes/` — campaigns wrap harness runs in `calib run` and `analyze.py`/`campaign_report.py` integrate per attempt afterwards. Headline boundary = lag-corrected PSTR above idle floor (D-054/D-058, proposed); IOReport split is labelled an estimate. Peak memory = kernel lifetime-max `phys_footprint` via `footprint.py` (D-033, D-034/D-065 server flags); `harness/probes/memory.py` is RSS only, informational.
- **Quant study** (`tools/quant/`): `recipes.py` defines per-model recipes (base type with `--pure` + ordered anchored regex overrides, first match wins); `study.py` builds via `llama-quantize` into `work/quant/<model>/` and appends KL rows to `results/2026-10-17_mixed_precision_4gb/kl.jsonl`; `allocate.py` greedy/knapsack under exact byte budgets; `pipeline.sh <model>` runs the serial pipeline. 4 GB tier budget = 3.6 GB measured footprint (D-064).

### Run rules specific to this host
- Fanless Air: run order changes energy. Cool down per model (thermal nominal, SoC ≤ 50 °C; D-059); never overlap GPU jobs (pipeline.sh waits on `energy.py`). No network downloads during energy runs (see `_contaminated_downloads_*`).
- Energy runs on AC at 100% battery (D-068), brightness 0 (D-061), conditions logged to `conditions.txt`. Report tok/s next to energy (D-062 slow-clock state).
- New run = new `results/YYYY-MM-DD_<what>/` folder; never edit old results; keep failed runs as `*_FAILED_*`. New design choices go into `DECISIONS.md` as PROPOSED.
- The `energy-accuracy-and-latency-tradeoffs-of-llm-quantization` branch holds a paper reproduction (`results/2026-10-17_repro_quant_tradeoffs/notes.md`).

---

# Project handoff and governing spec

> Handoff from a claude.ai planning session (2026-09-28). Put this file at the root of an empty repo and start Claude Code there.
> This file has three parts:
> - **Part A:** how to proceed.
> - **Part B:** Phase 0 recon results already gathered.
> - **Part C:** the full original master prompt, verbatim. Part C is the governing spec; Parts A and B only record where we are.

---

## Part A — Status and how to proceed

**Current phase: end of Phase 0 (recon done, gate NOT yet passed).** Nothing has been built yet. Here's what to do.

> **Update 2026-09-28 (Claude Code session):** Steps 2–3 are done. Part B was re-verified against primary sources. The corrections are in `docs/phase0-recon.md`, the proposed decisions in `DECISIONS.md` (supersedes Part B §6), and the raw evidence in `recon/2026-09-28/`. Where they conflict with Part B, **those files win.** The gate is still waiting on the user's answers and approval. The pending questions are in `docs/phase0-gate-questions.md` (they replace the list below).

> **Update 2026-10-03 (handoff to a new machine):** The repo was imported from the 2026-09-28 → 10-02 session, which ran on a MacBook Pro M5 (16 GiB), into `~/iiith/pai_proj/edge-agent-energy-bench` on a **MacBook Air**. **D-001 and the host and disk facts in `docs/phase0-recon.md` §1 describe that MacBook Pro, not this machine.** Before Phase 1, confirm which Mac is the benchmark host and re-probe it (chip, unified memory, macOS version, Metal working set, free disk, power-probe access). The gate questions in `docs/phase0-gate-questions.md` are still unanswered.

> **Update 2026-10-04 (Phase 0 gate answers):** Host = **MacBook Air M4, 16 GB** (fanless). Roster = the **four-model** set (LFM2.5-2.6B, Gemma 4 E2B, Qwen3.5-4B, Granite-4.0-H-Micro). Scope = **M4 Air only**; gaming laptop and server deferred; phone, AMD and Snapdragon dropped for the course. See `DECISIONS.md` §J (D-001b, D-026, D-027). Only the external meter (D-036) is still open. **Next: Phase 1 on this Mac.** First step: probe the host (macOS version, Metal working set, disk, IOReport channels on M4).

> **Update 2026-10-15 (energy calibration):** Before anything else, follow `tools/energy_calib/DIRECTIVE.md`. It checks whether the M4 IOReport DRAM channel tracks memory traffic, calibrates pJ/byte and pJ/FLOP, and splits llama.cpp decode energy per token into DRAM and compute.

> **Update 2026-10-15 (calibration run 1, on battery):** Done. See `results/2026-10-15_energy_calib_battery/summary.md` and `DECISIONS.md` §L. C1–C4 pass: the DRAM channel tracks DRAM traffic. C5a passes, C5b fails (small idle base). Proposed headline boundary: idle-subtracted PSTR (D-054, pending approval). Repeat run 2 reproduces it (D-056a). The charger re-run is still to do.

> **Update 2026-10-16 (AC campaigns):** Two unattended campaigns on AC: `results/2026-10-15_ac_campaign/` (max brightness, display toggled) and `results/2026-10-16_ac_campaign_bright0/` (brightness 0, clean). The thermal result reproduces: heat-soaked runs did identical work for 11–20% less total task energy (Granite 25–34%). Calibration is stable over 8 runs. Open: an unexplained slow-clock window (D-062), the analyzer window fix (D-063), and proposals D-057–D-062 pending approval. Read each folder's `notes.md` first.

> **Update 2026-10-26 (branch `energy-accuracy-and-latency-tradeoffs-of-llm-quantization`, parallel direction):** Reproduction of the paper *Energy, Accuracy, and Latency Tradeoffs of LLM Quantization* on the M4 is complete: 5 models × paper stack (PyTorch MPS + bitsandbytes NF4), MLX and llama.cpp, quality and energy. Start with `results/2026-10-17_repro_quant_tradeoffs/notes.md` (findings, learnings, open issues), then `repro/PLAN.md` and `repro/DEVIATIONS.md`. Headline: quality reproduces; NF4 on MPS costs ~3× decode energy, whereas MLX/llama.cpp 4–8-bit save 32–61%.

1. Read Part C in full. All of its rules apply: phase gates, "verify, don't assume," never fabricate results, DECISIONS.md, and the fairness and quantization rules.
2. **Re-verify the Part B findings on this machine before relying on them.** They came from web research on 2026-09-28, and model repos and runtimes change monthly. Where anything differs, tell the user and update DECISIONS.md.
3. Detect the local hardware yourself first:
   - macOS: `sysctl -n machdep.cpu.brand_string`, `sysctl hw.memsize`, `sw_vers`, `system_profiler SPHardwareDataType`.
   - Android: `adb devices`, `adb shell getprop ro.product.model`, `ro.board.platform`, and `cat /proc/meminfo`.
   - AMD laptop: `lscpu`, `free -g`, `uname -r`, and check for `/dev/accel/accel0` (XDNA).

   Then ask the user **only the open questions below that you couldn't answer by probing**, all batched in one message.
4. Get explicit approval of the roster and decisions (Part B §6) before Phase 1.
5. Then start **Phase 1 — Mac vertical slice**:
   - Model: LFM2.5-1.2B-Instruct.
   - Task: one personal-files-assistant task with a filesystem-state checker.
   - Backends: MLX and llama.cpp.
   - Probes: powermetrics energy and a peak-memory probe.
   - Output: JSONL results and one plot.
   - Gate: an end-to-end demo plus energy validation against the external meter.

### Open questions for the user (ask whatever hardware probing can't answer)
1. **Mac:** model, chip, unified memory, macOS version. With ≤16 GB, the 12 GB budget leaves the OS very little room; with 8 GB it's untestable.
2. **Android phone:** model, SoC, RAM, Android version, and root status. Is it a Pixel? Pixels expose Perfetto power rails.
3. **AMD laptop:** exact APU (Ryzen AI 300/400/Max = XDNA2 NPU; 7040/8040 = XDNA1, no FastFlowLM), RAM, and Windows vs. Linux.
4. **External power meter:** which model, and does it log over USB/serial or only show on a display?
5. **Roster:** OK to drop Llama 3.2? Do they want Phi-4-mini or SmolLM3 in any comparator slot?
6. **τ-bench user simulator:** a cloud API model (their key, paid), a pinned local model on the host, or skip τ?
7. **Extra training-free tricks:** which of Part B §5 to add?

---

## Part B — Phase 0 recon results (as of 2026-09-28; re-verify)

### B1. Roster changes vs. the master prompt
- **LFM2-8B-A1B is superseded by LFM2.5-8B-A1B.** Use the LFM2.5 version.
- **The current LFM2.5 text collection** is 230M (new), 350M, 1.2B-Instruct, 1.2B-Thinking, 2.6B, and 8B-A1B (plus JP variants, which are out of scope).
  - Each has official GGUF.
  - Official MLX repos exist, e.g. `LiquidAI/LFM2.5-350M-MLX-5bit` and `-bf16`.
  - Source: https://huggingface.co/collections/LiquidAI/lfm25
- **LFM2.5-VL:** 450M and 1.6B (official GGUF), and **LFM2.5-VL-3B** (released August, separate repo, with MLX-8bit available).
  - Sources: https://huggingface.co/collections/LiquidAI/lfm25-vl and https://huggingface.co/LiquidAI/LFM2.5-VL-3B
- **DSpark drafters:**
  - `LiquidAI/LFM2.5-1.2B-Instruct-DSpark` and `LiquidAI/LFM2.5-2.6B-DSpark` (327.7M params, BF16, block 9).
  - `LiquidAI/LFM2.5-VL-3B-DSpark`, released 2026-09-24: about 280M params, supported in llama.cpp, SGLang, and MLX-VLM ≥0.7.2 (`--draft-model`, `--draft-block-size 8`). It's greedy/exact, so output equals the target alone.
  - **Liquid's speedups were measured at 16-bit only.** They state that quantized-model acceleration is out of scope, so whether DSpark still pays off at 4–8-bit under a memory cap is an open question worth measuring.
  - Source: https://huggingface.co/LiquidAI/LFM2.5-VL-3B-DSpark
- **LFM2-24B-A2B:** the smallest official GGUF is Q4_0 at 13.5 GB, so it doesn't fit the 12 GB budget. **Exclude it from the deployment track and log why.**
  - Architecture: 40 layers (10 attention + 30 conv), 64 experts, top-4, which means a small KV cache.
  - Community Q3/IQ3 quants (e.g. bartowski) would be about 10–10.5 GB of weights, which is borderline. Test only as an optional curiosity if the user wants.
- **Gemma 4 QAT:**
  - Official Q4_0 QAT GGUF for E2B, E4B, 12B, 26B A4B, and 31B, e.g. `google/gemma-4-E4B-it-qat-q4_0-gguf`.
  - Unquantized QAT checkpoints (`...-qat-q4_0-unquantized`).
  - Mobile-optimized **wNa8o8** for E2B and E4B (LiteRT).
  - MTP drafters: the drafter must be QAT at the same precision as the target.
  - **Fairness flag:** the MLX "QAT" repos, e.g. `mlx-community/gemma-4-E4B-it-qat-4bit`, are *re-quantizations* of the unquantized QAT weights, not bit-identical to Q4_0. Label them "QAT-derived" and prefer group_size 32 to match Q4_0 blocks.
- **Qwen:** Qwen3.5 Small (0.8B, 2B, 4B, 9B, released 2026-03-02, Apache-2.0).
  - Natively multimodal, so it covers the Qwen-VL slot too.
  - Thinking mode is on by default and uses a lot of tokens, so run both thinking and non-thinking configs.
  - Gated DeltaNet hybrid architecture, which is a useful second hybrid to compare against LFM's conv/attention in the sensitivity study.
  - No Qwen3.6 small dense models were found (only 35B-A3B).
- **Llama 3.2:** a 2024 generation. Recommend dropping it. Phi-4-mini and SmolLM3 currency is unverified.

**Proposed comparators (pending approval):**
- LLM (5): Gemma 4 E2B, E4B, 12B (QAT); Qwen3.5-4B and 9B.
- VLM (4): Gemma 4 E2B and E4B; Qwen3.5-4B; SmolVLM2-2.2B (verify current version).

### B2. Model × runtime support (✓ = seen on a current page; ? = unverified)
| Model | llama.cpp | MLX / MLX-VLM | LiteRT-LM | AMD NPU (FastFlowLM) |
|---|---|---|---|---|
| LFM2.5 text | ✓ official GGUF | ✓ official MLX | ? likely none | ✓ LFM2 kernel lib in FLM 0.9.46 (`liblfm2_npu.so`); exact tags ? |
| LFM2.5-VL | ✓ official GGUF, DSpark | ✓ (+DSpark ≥0.7.2) | ? | ? |
| Gemma 4 E2B/E4B/12B | ✓ official QAT Q4_0 | ✓ QAT-derived re-quants | ✓ `.litertlm` (litert-community), MTP since v0.11 | ✓ `libgemma4e_npu.so` |
| Qwen3.5 small | ✓ community (Unsloth imatrix) | ✓ community | ? | ✓ `libqwen3_5vl_npu.so` |

### B3. Runtimes and tools
- **LiteRT-LM** is at v0.15.x. It has CPU/GPU backends on Linux, macOS, and Windows, speculative decoding for Gemma 4 (`--enable-speculative-decoding=true`), and a C API with prebuilt libraries. In this study it's the Gemma-on-Android path. Repo: https://github.com/google-ai-edge/LiteRT-LM
- **AMD NPU path is now Lemonade + FastFlowLM.**
  - Lemonade ships llama.cpp, FastFlowLM, and ORT GenAI, and it's the one of the three that targets the XDNA2 NPU. Its OpenAI-compatible API is at `localhost:13305/v1`; FLM's own server listens on port 52625.
  - FLM moved to the ROCm org (https://github.com/ROCm/FastFlowLM) and supports XDNA2 only.
  - Linux NPU support needs Lemonade ≥10.0 and Linux 7.0 or backported AMDXDNA drivers.
  - **Design change:** replace `backends/ortgenai.py` with `backends/lemonade.py`, one adapter over its API that selects the engine.
- **FLM tool-call bug** (ROCm/FastFlowLM issue #649, v0.9.46): truncated or invalid tool calls come back as HTTP 200 with `finish_reason: "tool_calls"`. **The harness must parse and validate every tool call against the schema itself and never trust finish_reason.** This applies to all runtimes.
- **LEAP Edge SDK** is an Android (Kotlin) and iOS (Swift) app SDK with downloading, generation, constrained generation, and function calling. Bundles appear to be GGUF quants (slugs like `Q5_K_M`), e.g. `ai.liquid.leap:leap-sdk-android:0.9.2`. Keep it optional. The primary Android LFM backend is llama.cpp pushed via adb (`llama-server` on the device).
- **llama.cpp quantize flags** (confirmed in the README):
  - `--tensor-type <regex>=<type>` for per-tensor overrides (repeatable).
  - `--output-tensor-type` and `--token-embedding-type`.
  - `--imatrix` with `--include-weights` / `--exclude-weights`.
  - `--pure` and `--prune-layers`.
  - **`--dry-run`**, which reports the final size without quantizing. Use it for iso-memory sizing in the knapsack allocator.
- **MLX:** `mlx_lm.convert -q --q-bits N --q-group-size G --quant-predicate {mixed_2_6,mixed_3_4,mixed_3_6,mixed_4_6}`. For custom per-tensor allocation, use a Python predicate returning `{"bits", "group_size"}` per path.
- **Energy probes** (not verified this session; verify in Phase 1):
  - macOS: `powermetrics`, which needs sudo, reports CPU/GPU/ANE rails, is model-estimated, and has no DRAM or display rail.
  - Android: Perfetto `android.power` rails (ODPM) on Pixels, otherwise BatteryManager / sysfs current and voltage. The phone must be on battery with wireless adb, and the Wi-Fi radio cost should be held constant and recorded.
  - AMD Linux: RAPL package energy via powercap; it can't isolate the NPU. Windows: HWiNFO or AMD tools. The external meter validation matters most here.
- **Mac peak memory:** RSS undercounts Metal/GPU buffers. Use the process physical footprint (task_vm_info `phys_footprint`, or the `footprint` CLI) and verify it covers MLX and llama.cpp Metal allocations.

### B4. Benchmarks
- **BFCL v4:** pin a `bfcl-eval` version (the leaderboard's reproduction package is pinned; check the current one).
  - Use the AST (non-live and live), multi-turn, and memory categories.
  - **Drop web search**, which needs SerpAPI and is live and nondeterministic.
  - Published small-model reference points exist, e.g. LFM2.5-8B-A1B ≈ 49.7 and LFM2.5-230M ≈ 21.0 per BenchLM's July snapshot.
- **τ²-bench** (`sierra-research/tau2-bench`; airline, retail, telecom) needs an **LLM user simulator**, which breaks determinism and on-device purity. **τ³-bench v1.0.0** also exists (adds banking_knowledge and 75+ task fixes), and it can't be installed in the same env as τ².
  - Proposal: a host-side pinned user simulator, excluded from energy, with τ reported as a reference slice only, never the headline metric.
- **AndroidWorld** (116 tasks, 20 apps) is emulator-bound: it needs an AVD with `-grpc 8554`. Emulator energy is meaningless here. Port a subset of the task logic and checkers to adb/uiautomator on the physical phone.
- **ScreenSpot-v2:** use as planned, for static grounding. Verify the dataset location and license.

### B5. Proposed extra training-free tricks (need user approval; each is a labelled config)
1. **Tool-schema pruning:** only relevant tool schemas per step. Cuts prefill energy, probably more than prompt caching does for sub-2B models.
2. **Accessibility-tree + screenshot hybrid** for GUI agents: element IDs rather than raw pixel coordinates. Likely a big success lever, but it changes what's tested, so keep it separate.
3. **Power-mode and core-affinity sweep:** macOS Low Power Mode, and Android big vs. little core pinning.
4. **Qwen3.5 built-in MTP** as speculative decoding, only if llama.cpp or MLX supports it (unverified).

### B6. Draft DECISIONS.md entries (pending approval)
1. Replace LFM2-8B-A1B with LFM2.5-8B-A1B; add LFM2.5-230M.
2. LFM2-24B-A2B is excluded from the 12 GB deployment track (smallest official quant is 13.5 GB).
3. Qwen3.5 small is the Qwen comparator for both the LLM and VLM tracks; run thinking and non-thinking separately.
4. Gemma 4 on MLX is labelled "QAT-derived," not vendor QAT; llama.cpp uses the official Q4_0 QAT GGUF.
5. The AMD NPU goes through Lemonade/FastFlowLM (XDNA2 only); the ORT GenAI adapter is folded into `lemonade.py`.
6. The harness validates all tool calls and GUI actions against the schema itself; runtime `finish_reason` is never trusted.
7. BFCL v4 runs without the web-search category; τ-bench is reference-only with a host-side user simulator.
8. Peak memory on Mac uses physical footprint, not RSS.
9. The Android primary backend is llama.cpp on-device; LEAP is optional; LiteRT-LM is for Gemma.

---

## Part C — Original master prompt (verbatim, governing spec)

# Master Prompt: Edge Agent Energy Benchmark Harness

> Paste this into Claude Code (Opus, max effort) at the root of an empty repo.
> Fill in the `<<...>>` placeholders first.

---

## 0. Your role and how to work

You are a senior ML systems engineer building a research-grade benchmark harness. You will work in phases, and **you must stop at the end of each phase gate, show me evidence (logs, tables, plots), and wait for my approval** before continuing.

Rules for how you work:
- **Before writing code, ask me any clarifying questions** you need about my hardware and setup (see Section 2). Batch them into one message.
- **Verify, don't assume.** Model names, versions, quantized checkpoints, runtime flags and tool APIs change monthly. Before using any model or library, check its current Hugging Face page / docs / repo. If something I name no longer exists or has a newer version, tell me and propose the replacement.
- **Never fabricate results.** Every number in any report must come from a logged run. If a run fails, record the failure; don't smooth it over.
- Build incrementally: the smallest end-to-end slice first (1 model, 1 task, 1 energy reading), then widen.
- Write tests for the checkers, the energy integration math, and the config loader.
- Keep a `DECISIONS.md` log of every design choice and why.

---

## 1. Project goal

Find the **best model to host within fixed memory budgets (4 GB, 8 GB, 12 GB)** on consumer hardware — Apple silicon Macs, Android phones, and AMD APU laptops — for **agentic workloads**, measured as **task success vs. energy**.

Headline metric: **energy per successfully completed task (J/success)**, reported alongside success rate, latency, and peak memory. Results are presented as a **Pareto frontier (success rate vs. J/task) per (device, budget)**, not as a single winner.

Two benchmark tracks:
- **LLM agents** — text-only tool-using agents.
- **VLM agents** — vision-language agents, including agents that **control the laptop / phone and its apps** from screenshots.

---

## 2. My hardware (placeholders — ask me to confirm)

- Mac: `<<model, chip, unified memory, macOS version>>`
- Android phone: `<<model, SoC, RAM, Android version, rooted? y/n>>`
- AMD APU laptop: `<<model, APU (e.g. Ryzen AI), RAM, OS: Windows/Linux>>`
- External power meter: `<<USB-C inline meter / wall meter model, or none>>`

---

## 3. Fairness and quantization rules (non-negotiable)

1. **Memory budget = measured peak resident memory** of the inference process: weights + KV cache + runtime overhead + any loaded vision encoder/projector. Measure it; never trust file size. On phones, also record whether the OS killed or throttled the process.
2. **Fixed context**: default 8K tokens (configurable). Fixed KV precision per runtime, recorded in results.
3. **Deployment track (primary):** each model uses its **best official low-bit release** — vendor QAT / QAD checkpoints where they exist (e.g. Gemma 4 QAT), otherwise the best available PTQ (official GPTQ/AWQ/GGUF, or reputable community GGUF/MLX). Record provenance (repo, revision hash, quant method) for every checkpoint.
4. **Control track (secondary):** for 2–3 models, also run a **uniform PTQ recipe** at the same bit-width, so we can quantify the "QAT dividend".
5. **No fine-tuning of any model.** Off-the-shelf weights only. Calibration-based quantization (imatrix, GPTQ, AWQ) is allowed; anything gradient-trained (QAT, LoRA, learned rotations, distillation) done by us is not — see Section 3B.
6. For each (model, device, budget): pick the **largest precision that fits with ≥10% headroom**; also run one lower precision to show the trade-off.
7. Decoding: temperature 0 (or the vendor-recommended setting if the model degrades at 0 — document it), fixed max steps per task, fixed max tokens per step.
8. Speculative decoding / draft models (e.g. LFM DSpark drafters, Gemma MTP drafters) are a **separate labelled configuration**, and the drafter's memory counts toward the budget.

---

## 3B. Training-free quantization study (for models without QAT/QAD)

Many models (including most LFMs) have no vendor QAT/QAD release. For these, run a study of **pure weight compression without any gradient-based training**: calibration-based methods (imatrix, GPTQ, AWQ) are allowed; fine-tuning, LoRA, QAT, learned rotations, and distillation are not. The question: **how much quality can smart bit allocation and inference-side tricks recover at a fixed memory budget, compared with uniform quantization and with vendor QAT?**

### Core rule: compare at iso-memory
A mixed-precision recipe must be compared against uniform quantization **at the same total bytes** (e.g. "middle layers Q3_K + first/last 3 layers Q6_K" vs. "all layers Q4_K" at matching file size and measured peak memory). Also report the iso-bit comparison (same average bits per weight) as a secondary view. A recipe that wins only by using more memory doesn't count as a win.

### Step 1 — Sensitivity profiling (cheap proxies first)
For each studied model, quantize **one layer or tensor group at a time** to a low bit-width while everything else stays high precision, and measure against the BF16 reference on a fixed calibration + held-out text set:
- KL divergence of next-token distributions vs. BF16 (primary proxy)
- top-1 token agreement vs. BF16
- perplexity only as a within-model sanity check (never across models or tokenizers)

Produce a per-layer sensitivity heatmap. Groupings to profile:
- position: first N / middle / last N blocks
- tensor type: attention (q/k/v/o), MLP/FFN (gate/up/down), norms, token embeddings, output head (lm_head)
- **LFM-specific:** LFM2/2.5 are hybrids of short-convolution blocks and attention blocks — profile **conv blocks vs. attention blocks** separately; this may be a novel finding
- MoE models (e.g. LFM2-8B-A1B): router, shared experts, routed experts
- VLMs: vision encoder, projector/connector, language decoder separately

Validate that the cheap proxies predict task success on a small task subset before relying on them.

### Step 2 — Recipes to compare (per budget)
1. **Uniform baselines:** Q4 / Q5 / Q6 / Q8 (llama.cpp k-quants and MLX affine quants), group sizes 32/64/128.
2. **Edge-layer protection:** first N and last N blocks at higher precision (N ∈ {1, 2, 4}), rest lower, at iso-memory.
3. **Embedding/head protection:** token embeddings and lm_head at Q6/Q8, rest lower.
4. **Tensor-type allocation:** e.g. attention at higher precision, FFN lower (FFN holds most bytes); and the reverse, as a control.
5. **Sensitivity-guided allocation:** a greedy/knapsack bit allocator that assigns bits per tensor to minimise summed sensitivity (from Step 1) under the exact byte budget. This is the main "smart" recipe.
6. **Calibration-aware quantization:** llama.cpp importance matrix (imatrix) vs. none; GPTQ and AWQ where the runtime supports them; community dynamic quants (e.g. Unsloth dynamic GGUFs) as a reference point. Calibration data: a general mix **plus** an agentic/tool-call mix — test whether agentic calibration data improves tool-call success (likely an interesting result).
7. **Training-free outlier handling where supported:** Hadamard/random-rotation methods (QuaRot-style, no learned rotations) and calibration-free methods like HQQ, only if a runtime on our devices can execute the result; otherwise document as out of scope.
8. **VLM-specific:** keep vision encoder + projector at higher precision while quantizing the decoder harder, at iso-memory.
9. **Reference points:** BF16 (where it fits) and vendor QAT/QAD for the models that have it (e.g. Gemma 4), so we can state "smart PTQ recovers X% of the QAT gain".

Use the runtimes' native per-tensor controls (e.g. llama.cpp `llama-quantize` per-tensor type overrides, imatrix, output/embedding type flags; MLX `mlx_lm.convert` quantization predicates/mixed recipes). **Verify current flags in the docs** — don't assume.

### Step 3 — Inference-side tricks (training-free, labelled as separate configs)
These don't change the weights but can change success rate, energy, or memory. Each is an **ablation toggled on top of the best quant recipe**, never silently mixed into model comparisons:
- **KV cache quantization** (FP16 vs Q8 vs Q4 KV, per runtime) — frees memory for a bigger model or longer context within the budget; measure the accuracy cost.
- **Grammar/schema-constrained decoding for tool calls and GUI actions** (llama.cpp GBNF/JSON schema, llguidance, Outlines-style) — often a large success boost for small models by eliminating malformed calls.
- **Prefix/prompt caching** of the system prompt + tool schemas across agent steps — can cut prefill energy substantially in multi-step tasks.
- **Speculative decoding** with official drafters (LFM DSpark, Gemma MTP) — drafter memory counts toward the budget.
- **VLM image-token budget:** screenshot resolution / tiling limits / cropping to the active window — major energy lever for GUI agents; find the accuracy knee.
- **Thinking vs. non-thinking modes** (e.g. LFM2.5-1.2B Thinking vs Instruct) and step/token caps — report success per joule, since thinking costs tokens.

If you know of other training-free techniques that plausibly improve success/joule under a memory cap and are runnable on our devices, propose them in Phase 0 with expected impact and cost; add them only with my approval.

### Scope control
Run the full study on **Mac only**, for 2–3 LFMs (one small text, one MoE, one VLM) plus one comparator. Then **transfer only the top 2–3 recipes and tricks** to Android and AMD to check whether the ranking holds across hardware (quantized-kernel speed differs per backend, so a recipe that wins on accuracy may lose on energy).

---

## 4. Model roster — Liquid AI LFMs first

Use **LFM models wherever possible**; they are the primary subject. Other families are comparators. Verify current names/versions on Hugging Face (`LiquidAI/*`) before starting.

### LLM track
- **Primary (LFM):** LFM2.5 text models (350M, 1.2B Instruct & Thinking, 2.6B), LFM2-8B-A1B (MoE), and any newer LFM text/tool-calling variants. Check whether LFM2-24B-A2B can fit 12 GB at any reasonable quant; if not, exclude it and log why.
- **Comparators:** Gemma 4 E2B / E4B / 12B (official QAT), latest small Qwen, Llama 3.2 1B/3B (Meta's official quantized builds), Phi-4-mini or SmolLM3. Keep comparators to ≤5 models.

### VLM track
- **Primary (LFM):** LFM2.5-VL-450M, LFM2.5-VL-1.6B, LFM2.5-VL-3B (+ its DSpark drafter as a separate config).
- **Comparators:** Gemma 4 E2B/E4B (multimodal, QAT), latest small Qwen-VL, SmolVLM2. Keep to ≤4.

Budget mapping (fill in from measurements, don't guess): a table of which (model, quant) fits 4 / 8 / 12 GB on each device.

---

## 5. Harness architecture

Design for portability from day one: the **Mac build is phase 1, but the same core must drive Android and AMD later** with only new adapters.

```
harness/
  core/            # orchestrator, run loop, config, results schema, scheduling
  agents/          # agent loop: prompt building, tool-call parsing, step limits, retries
  backends/        # inference adapters (one interface)
    mlx.py         # MLX / MLX-VLM (Mac)
    llamacpp.py    # llama.cpp server (Mac Metal, Android, AMD Vulkan/ROCm)
    litert.py      # LiteRT-LM (Android; needed for Gemma mobile QAT format)
    leap.py        # Liquid LEAP SDK (Android/iOS) if it helps LFM on-device
    ortgenai.py    # ONNX Runtime GenAI / Lemonade (AMD Ryzen AI NPU)
  envs/            # environments the agent acts in
    sandbox_fs.py  # sandboxed filesystem + mock tool servers
    macos_gui.py   # screenshots + mouse/keyboard via macOS accessibility APIs
    android_gui.py # adb screencap + input / uiautomator2
    windows_gui.py # (AMD, if Windows) UI Automation + screenshots
    linux_gui.py   # (AMD, if Linux) xdotool/ydotool + screenshots
  probes/
    energy_mac.py      # powermetrics (CPU/GPU/ANE rails + package)
    energy_android.py  # Perfetto power rails if available, else battery current/voltage sampling
    energy_amd.py      # RAPL / amd_energy (Linux) or HWiNFO/Ryzen Master logs (Windows)
    energy_external.py # manual/serial import from external USB-C or wall meter
    memory.py          # peak RSS / unified memory / GPU memory per platform
    thermal.py         # temps, throttle state, clock frequencies
  tasks/
    llm/           # LLM agent tasks + deterministic checkers
    vlm/           # VLM agent tasks + deterministic checkers
  analysis/        # aggregation, Pareto frontiers, plots, HTML report
  configs/         # YAML: models, devices, budgets, suites, runs
  results/         # JSONL per run + parquet rollups
```

Key design requirements:
- **One backend interface**: `load(model_cfg) → handle`, `generate(messages, images?, tools?) → tokens + timings`, `unload()`. Every backend reports prefill tokens, decode tokens, TTFT, tokens/s.
- **Energy is measured around inference only** where possible, with timestamps aligned to each agent step. Always also record whole-task energy (inference + environment actions + screenshot capture), because that's what a user pays.
- **Idle baseline subtraction**: measure 60 s idle before each batch; report both raw and idle-subtracted energy.
- **Orchestrator placement**: on Mac and AMD the orchestrator runs on the same machine. On Android, the **model must run on the phone**; the orchestrator may run on the host over **wireless adb** — USB charging would corrupt battery-based energy readings. Document this setup.
- **Results schema** (one JSON object per task attempt): run_id, git commit, device, OS, runtime + version, model repo + revision, quant method, budget, context length, KV precision, task_id, success, steps, per-step timings/tokens, energy (raw, idle-subtracted, per rail), peak memory, thermal state, error info.
- **Reproducibility**: pinned dependencies, config-driven runs, `make`/`just` targets, a single command to reproduce any table.

---

## 6. Benchmarks — make them genuinely useful and presentable

All tasks need **deterministic, programmatic success checkers** (state checks, JSON comparisons, file hashes) — no LLM-as-judge for the headline metric. Each suite: ~20–40 tasks for development, a frozen held-out set for final runs. Tasks should read like things a real user would want an on-device assistant to do.

### 6A. LLM agent suite (text + tools)

Tools are exposed via a standard JSON function-calling schema; mock servers are deterministic and seeded.

1. **Personal files assistant** (sandboxed directory): "Find all invoices from March, rename them `YYYY-MM-DD_vendor.pdf`, move them into `/Taxes/2026`." Checker: final filesystem state.
2. **Calendar & email triage** (mock calendar + inbox): "Find a 30-min slot next week that works for Priya and me, avoid lunch, and draft (don't send) an invite." Checker: event object + draft fields.
3. **Local data analyst** (CSV + sandboxed Python/SQL tool): "Which product category had the biggest month-over-month drop in September, and by how much?" Checker: exact numeric answer within tolerance.
4. **Structured extraction** (messy text → JSON): parse bank SMS / receipts / order confirmations into a given schema. Checker: field-level exact match.
5. **Multi-step workflow with recovery** (mock APIs that sometimes return errors): e.g. expense report — look up transactions, categorize, total, submit to a mock endpoint; one API call fails transiently. Checker: final submitted payload + no duplicate submissions.
6. **Standard reference slice**: a small subset of BFCL (function-calling accuracy) and a τ-bench-style multi-turn tool task, so results can be compared to published numbers.

### 6B. VLM agent suite

Three tiers, from cheap-and-controlled to realistic:

1. **Grounding (static, cheap):** a ScreenSpot-v2 subset (desktop + mobile + web) — "click the element described by X" on screenshots. Checker: predicted point inside target bbox. Great for fast energy/accuracy sweeps.
2. **Visual understanding tasks (static):** receipt/invoice photo → JSON, chart screenshot → answer a numeric question, form screenshot → extract fields. Checker: field match / numeric tolerance.
3. **Live device control (the showcase):** the VLM sees screenshots and emits actions (`tap(x,y)`, `type(text)`, `scroll`, `key`, `open_app`, `done`) through a strict action schema.
   - **macOS** (dedicated test user account, no personal data): create a note in Notes with given text; rename and move files in Finder; set a timer/alarm in Clock; find a value in a local spreadsheet in Numbers and type it into TextEdit; toggle a harmless app-level preference (e.g. in a test app, not system security settings).
   - **Android** (test phone state / test profile): set an alarm for 6:45 AM on weekdays; create a contact from details shown in an image; add a calendar event; toggle Wi-Fi off and back on; find a setting and report its value. Consider a subset of AndroidWorld tasks where they run on a physical device.
   - **AMD laptop**: port the macOS tasks to the equivalent Windows/Linux apps.
   - Checkers read app state directly (AppleScript / accessibility tree / adb `content` queries / uiautomator dumps / files on disk), never the model's own claim of success.

### Safety for GUI control (mandatory)
- Run only in a dedicated test user account / test profile with dummy data.
- **Action allowlist** per task; block anything touching real accounts, messaging, payments, passwords, system security settings, or deletion outside the sandbox.
- Global kill switch (hotkey + max step count + wall-clock timeout).
- Every task resets state before and after (snapshot/restore scripts).

---

## 7. Measurement protocol

- ≥3 repetitions per (model, config, task), different seeds where sampling applies; report mean ± CI.
- **Burst vs. sustained**: in addition to per-task runs, a 15-minute continuous run per device to capture thermal throttling (report success/J and tokens/s over time).
- Same ambient conditions, screen brightness fixed (phones/laptops), background apps closed, power profile recorded, devices on battery where the energy source is the battery.
- **Validate every energy probe** against the external meter on a fixed workload before the real runs. Report the error; if a software probe disagrees by >15%, prefer the external meter and document it.
- Record failures by type: OOM, runtime crash, malformed tool call, step limit, wrong answer, unsafe action blocked.

---

## 8. Phases and gates

**Phase 0 — Recon (no code yet).** Confirm current versions of all models, runtimes (MLX, MLX-VLM, llama.cpp, LiteRT-LM, LEAP, ORT GenAI/Lemonade), and energy tools. Produce a table: model × runtime × device support, with checkpoints and formats. Flag gaps. **Gate: my approval of the roster and design.**

**Phase 1 — Mac vertical slice.** One LFM text model, one LLM task, MLX + llama.cpp backends, powermetrics + memory probes, results JSONL, one plot. **Gate: working end-to-end demo + energy validation vs. external meter.**

**Phase 2 — Mac full.** All LLM tasks, VLM static tiers, then macOS live-control tasks. Full roster at 4/8/12 GB. Pareto plots + HTML report. **Gate: Mac report review.**

**Phase 2B — Quantization study on Mac (Section 3B).** Sensitivity profiling → recipe comparison at iso-memory → inference-side ablations. **Gate: pick the top 2–3 recipes/tricks to carry to other devices.**

**Phase 3 — Android.** Add llama.cpp-on-device, LiteRT-LM (and LEAP if useful) backends, Android GUI env, Android energy probe. Re-run LLM + VLM suites within budgets (note effective available RAM on the phone), including the selected quant recipes and tricks from Phase 2B. **Gate: Android report + cross-device comparison.**

**Phase 4 — AMD APU.** Add llama.cpp Vulkan/ROCm and ORT GenAI/Lemonade (NPU) backends, Windows or Linux GUI env, AMD energy probe. Include an iGPU vs. NPU vs. CPU comparison for at least two models. **Gate: final cross-platform report.**

---

## 9. Deliverables

1. The harness repo, with README (setup per platform), configs, tests, and one-command reproduction.
2. `results/` with raw JSONL + rollups.
3. **HTML report**: per-device, per-budget Pareto frontiers; best-model table per (device, budget); QAT-vs-PTQ dividend; per-layer sensitivity heatmaps (incl. LFM conv-vs-attention); mixed-precision vs. uniform at iso-memory; gain from each inference-side trick; burst-vs-sustained curves; runtime/accelerator comparison; failure breakdown.
4. **Presentation assets**: 8–10 key charts as PNG/SVG, and a scripted **live demo** — an LFM VLM agent completing a phone task and a laptop task on-device, with a live energy/memory overlay — plus instructions to record it.
5. `DECISIONS.md` and a short `LIMITATIONS.md` (runtime maturity confounds, probe accuracy, task coverage).

Start with Phase 0: ask me your clarifying questions, then do the recon.
