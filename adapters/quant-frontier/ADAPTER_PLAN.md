# Quantization, Energy, Accuracy, and Latency Adapter Plan

Prepared 2026-10-16. The first remote GPU session is expected on 2026-10-17 and lasts two hours, including setup and transfers. The exact RTX 5000 variant and permitted VRAM are currently unknown. There is no server preparation access before the session.

## 1. Deliverable and scope

Build a fresh package under `src/quant_frontier/`. Given a device, model, recipe, workload, and memory allowance, it detects capabilities, prepares a supported quantized artifact, measures energy and latency, evaluates quality, and produces feasible Pareto frontiers. Quantization format is an annotation on a measured point; accuracy, joules, and latency are optimization axes.

The primary roster remains the proposal's five models:

| Proposal name | Registry candidate |
| --- | --- |
| Qwen3-4B | `Qwen/Qwen3-4B` |
| Phi-4-mini | `microsoft/Phi-4-mini-instruct` |
| SmolLM3-3B | `HuggingFaceTB/SmolLM3-3B` |
| Falcon3-3B | `tiiuae/Falcon3-3B-Instruct` |
| Granite-4-micro | `ibm-granite/granite-4.0-micro` |

Freeze exact checkpoint variants, revisions, tokenizer revisions, and hashes before runs. Falcon's instruction variant is a proposed default because the PDF does not specify the variant; use the original harness's variant if it becomes available. Registry updates must create new experiment identities.

Gemma is an additional comparison. Start with text-only Gemma 3 1B for the constrained session, then consider 4B for comparison at the proposal's model scale. This supplements the five-model roster.

An RTX result is a new hardware panel. The proposal's M4-versus-GB10 question remains open until a GB10 run is collected.

## 2. Adapter boundaries

| Component | Contract and responsibility |
| --- | --- |
| `DeviceAdapter` | Detect OS, CPU architecture, accelerator UUID/model, compute capability, runtime/driver, total and free memory, energy domains, and usable recipe kernels. Distinguish Apple Metal from generic ARM CPUs. |
| `QuantRecipe` | Prepare/load real packed weights; describe bit width, group size, scales, zero points/codebooks, excluded tensors, calibration data, compute dtype, and effective bits per weight. |
| `InferenceBackend` | Load/unload, tokenize, synchronize, prefill, decode, score token log-likelihoods, and report resident weights, KV/state bytes, timings, and peak allocations. |
| `EnergyProbe` | Read cumulative energy with monotonic timestamps, domain labels, units, update resolution, and reset detection; declare unsupported telemetry explicitly. |
| `Evaluator` | Compute WikiText-2 NLL/PPL and a pinned task probe from the same loaded artifact and evaluation protocol. |
| `Runner` | Enforce the workload specification, collect idle/warmup/measurement phases, record failures, checkpoint progress, and respect the session deadline. |
| `Analysis` | Join matching configurations, calculate confidence intervals and quality constraints, identify nondominated points, and export plots/tables. |

Implement PyTorch/Transformers plus bitsandbytes and NVML first for NVIDIA. Add MLX-LM and IOReport for M4. Add a llama.cpp backend for matched GGUF formats, including Gemma's Q4_0 target, on CUDA and Metal. A common file format still does not make different hardware kernels identical.

The core must depend on these interfaces rather than constructing platform-specific implementations directly. Optional dependencies load only for the selected backend. Unsupported model/recipe/backend combinations produce explicit result statuses.

An immutable configuration ID hashes device identity, model and tokenizer revisions, checkpoint lineage, complete recipe, runtime/build, workload, cache policy, and evaluation protocol. Every raw measurement and quality record references this ID. Resuming validates that identity before skipping completed work.

Suggested layout:

```text
src/quant_frontier/{devices,backends,quantization,probes,evaluation,analysis}/
src/quant_frontier/{config,runner,cli}.py
configs/{models,recipes,experiments}/
scripts/remote/
tests/
results/<run_id>/{manifest.json,measurements.jsonl,quality.jsonl,raw,plots}/
README.md
pyproject.toml
```

Add Ruff formatting/linting and meaningful tests for metric arithmetic, token masking, baseline/configuration pairing, Pareto dominance, counter units/resets, memory feasibility, and resumability. Use toy models and fake counters locally; validate real GPU behavior during the allocation.

## 3. Quantization and hardware constraints

Preserve the proposal's native recipes: bf16, MLX affine 8/6/4-bit, and NVIDIA NF4 and dynamic FP8 where their actual kernels work. Additional common GGUF recipes can include Q4_0, Q4_K_M, Q6_K, and Q8_0. Store nominal and effective weight bits separately, including scales and tensors retained at higher precision. Keep KV precision fixed for the initial weight-quantization study.

RTX 5000 can refer to different GPU generations. Probe support rather than assuming bf16, FP8, or an energy accumulator from the name. Native bf16 requires a supported GPU and runtime; an FP16 fallback is a separately labelled baseline and cannot be reported as bf16. FP8 is eligible only after a real kernel smoke test. NF4 is a reasonable first NVIDIA candidate, subject to that test. See [bitsandbytes hardware support](https://huggingface.co/docs/transformers/quantization/bitsandbytes) and [NVIDIA device capability detection](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html).

The user/lab must supply the allowed VRAM cap: detected free memory does not reveal that policy. Estimate weights + KV/state + activations/logits + workspace before each job, retain headroom, reset framework peak counters, and monitor process GPU memory. Allocator limits do not cover every CUDA allocation; a strict hard cap needs a suitable allocation/partition or sufficiently conservative jobs. Do not silently enable CPU offload, shrink context, or change dtype to make a measured configuration fit. Record infeasible cells.

NVML energy is device-wide, so check other compute processes and whether the GPU is shared. Under concurrent workloads, record contamination and avoid attributing total GPU joules to this experiment. If the energy counter is unavailable, preserve accuracy/latency results and optionally collect long-window power estimates with a different telemetry label; exclude those estimates from the proposal's counter-based headline. [NVML counter semantics](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html).

## 4. PTQ versus QAT study

Keep two independent fields: checkpoint lineage (`original`, `vendor_qat`, later `controlled_qat`) and deployment recipe (`bf16`, `Q4_0`, `NF4`, etc.). QAT adjusts weights during training; a released unquantized QAT checkpoint still needs a real deployment quantizer. Re-quantizing QAT weights to another format tests whether the training benefit transfers to that format.

Use these official Gemma candidates:

- Original: [`google/gemma-3-1b-it`](https://huggingface.co/google/gemma-3-1b-it).
- QAT weights: [`google/gemma-3-1b-it-qat-q4_0-unquantized`](https://huggingface.co/google/gemma-3-1b-it-qat-q4_0-unquantized).
- Vendor deployment reference: [`google/gemma-3-1b-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-3-1b-it-qat-q4_0-gguf).

Confirm required Hugging Face access before the slot. Prepare both original and QAT-derived artifacts ourselves with a pinned converter and identical tensor policies. Keep the vendor packed artifact as an additional reference if its exact conversion policy differs.

The minimum comparison is:

| Checkpoint lineage | High precision | Identical target recipe r |
| --- | --- | --- |
| Original | A: reference | B: PTQ |
| QAT-trained | C: training-adjusted reference | D: QAT-derived deployment |

For the vendor target, r is Q4_0. Later apply the same NF4, 8-bit, and mixed precision recipes to both rows. Keep tokenizer, prompts, runtime, group size, tensor exceptions, compute dtype, and workloads matched within each recipe comparison. Q4_0-trained weights quantized to NF4 are labelled as a transfer experiment, rather than assumed to retain the vendor's Q4_0 result.

Report all four quality values. Use the original same-model high-precision run as the common reference for quality budgets, and also report each lineage's quantization loss against its own high-precision run. This distinguishes a change caused by additional training from robustness to the final quantizer. If matched runtime/recipe/shape are identical, a quality gain may move the frontier without materially changing energy or latency; do not expect QAT alone to make inference faster.

The public pair supports a comparison of released checkpoints from the same model lineage. It does not establish identical training examples and training compute: Google describes additional QAT fine-tuning using the original checkpoint as a teacher and data matching training distributions. [Gemma 3 technical report, section 2.3](https://storage.googleapis.com/deepmind-media/gemma/Gemma3Report.pdf).

For a strict same-data experiment later, start from one checkpoint and run two continuation branches on the exact same data/order, steps, optimizer, teacher/loss, and seeds: ordinary floating-point continuation versus QAT continuation. Apply the same deployment quantizers to both. Retain the original uncontinued PTQ baseline too. Measure training cost separately if we perform this training; vendor training energy remains unknown. Training these controls is outside tomorrow's inference session.

## 5. Measurements and frontier

Full workload grid: batch `{1,4,16}`, input context `{512,2048}`, and 128 generated tokens with a 64-token sensitivity check. Start the pilot at batch 1, context 512, and 64 tokens. Batch denotes simultaneous sequences, not an internal prefill chunk size. Disable prefix-cache reuse between repeated requests; preserve each request's normal decode cache.

- Energy: cumulative-counter differences for prefill and decode separately; prefill J/input-token, decode J/emitted-decode-token, total request J, and tok/J. Record raw and idle-subtracted figures and the measurement domain. Synchronize execution at phase boundaries. Account explicitly for the first token produced by prefill so token denominators agree with phase boundaries. Amplify short phases with repeated independent requests to exceed counter update resolution.
- Latency: execution TTFT, inter-token latency p50/p95, request latency, and aggregate throughput. Measure on the remote host using monotonic time/device events, keeping instrumentation overhead visible. WAN latency is a separate observation.
- Memory: resident tensor bytes, allocator peak allocated/reserved, measured process/device peak, and KV or recurrent state bytes. File size is not a substitute for resident weights or DRAM traffic.
- Quality: pinned WikiText-2 raw text, fixed whitespace/BOS rules, strided windows, correctly shifted/masked labels, token-weighted NLL, PPL, and same-model Delta-PPL. Also report Delta-NLL and relative PPL. Add fixed ARC-Easy item IDs, likelihood scoring, accuracy and uncertainty. [Perplexity protocol](https://huggingface.co/docs/transformers/perplexity).

For tomorrow, freeze a 32k-token WikiText-2 subset per model and 128 ARC items before examining results. Use the same token IDs for original/QAT/recipe pairs. Label subset results as pilot measurements; the final study uses the full test split and a larger task evaluation. Quality is evaluated at each context setting; check batch-related numerical changes before reusing quality across batches.

Use three repeats initially and five for final measurements, with warmup, temperature/background-load records, and randomized or interleaved configuration blocks. Bootstrap energy at session/request-block level and quality differences over paired corpus blocks/items. Never bootstrap correlated individual tokens as independent energy trials.

Compute frontiers per model, device, workload, and measurement boundary: minimize quality loss, energy, and latency subject to the memory cap. Plot quality versus J/token with latency shown by color, and quality versus latency with energy shown by color. Return the minimum-energy eligible point under an explicit quality budget and optional latency requirement. The J/token and tok/J frontiers are reciprocal presentations of the same tradeoff. Compare model families using a common task metric rather than raw PPL or Delta-PPL alone.

For RQ4, use effective tensor bytes and profiler memory traffic if available. Energy-derived bytes are an inferred proxy, not an independent traffic measurement. Do not treat GGUF file size as bytes read per decode token. Absolute M4/NVIDIA energy comparisons require compatible measurement domains.

## 6. Preparation before the slot

Work locally because remote preparation is unavailable:

1. Implement and test the runner, configuration schema, NVIDIA probe, quality metrics, exports, deadline handling, and first backend. Build the M4 adapter afterward using the same contracts.
2. Checkpoints and evaluation inputs are frozen: all seven model snapshots, WikiText-2, and ARC-Easy are downloaded and hash verified. Gemma access is confirmed. The source bundle includes the proposal and server handoff.
3. Offline CUDA 11.8/12.6/12.8 wheelhouses and portable Python are prepared. Reuse an existing matching runtime when available; otherwise overlap offline installation with the first model transfer.
4. Matched Gemma Q4_0 artifacts are not prepared. Today's QAT comparison uses NF4 conversion in the first backend, explicitly labelled as format transfer; native Q4_0 deployment remains future work.
5. Queue each baseline plus quantized partner as a complete unit, including quality, so the deadline does not leave an attractive but unpaired energy result. Measure actual load/evaluation time after the first unit and prune the remaining queue accordingly.

## 7. Two-hour remote session

The confirmed booking is **16 October 2026, 18:00–20:00 IST**. Installation, transfer speed, and actual runtime determine how many complete comparisons fit. The implementation in `scripts/execute_slot.py` and commands in `SLOT_RUNBOOK.md` follow this streaming policy.

| Time (IST) | Work |
| --- | --- |
| From 18:00 | Connect, poll server time, identify GPU/driver, confirm allowed VRAM, reuse a matching runtime or send offline dependencies. |
| First model ready | Start Gemma original reference/NF4; initialization and warmup validate actual hardware while later checkpoints copy. |
| Until 19:50 | Run Gemma QAT, then proposal models by checkpoint size, one GPU consumer with overlapping uploads. Maximum 15 minutes/model and 7 minutes/configuration; admit only a full budget that fits. |
| 19:50–19:58 target | Stop GPU work, recover incomplete records, consolidate JSONL/JSON/CSV summaries, ZIP metrics/logs/manifests, return and verify locally. Generate plots locally. |
| 20:00 | Allocation ends. |

Transfer each model into an incoming directory and publish its immutable manifest only after completion. Start the first ready checkpoint without waiting for later models. Skip transfers whose estimated completion leaves insufficient execution time. Record unavailable baselines and incomplete cases explicitly. If bf16 is unsupported, use labelled FP16 pilot controls while leaving the proposal's bf16 comparison pending. Keep the quality protocol fixed; the larger workload/recipe grid remains for later sessions.

## 8. SSH execution and result transport

Use SSH key authentication or an interactive authenticated control socket. The coordinator sends code/data and then model checkpoints over SCP while one remote consumer measures on the GPU host. GNU timeout independently bounds its process group at 19:50, including setup, if SSH disconnects. JSONL and checkpoints retain raw measurements, JSON retains identities, and CSV/JSON contain summaries. The coordinator automatically ZIPs and returns metrics with SHA-256 verification before 20:00. Overlapping-transfer mode and timestamps are recorded separately from static-artifact runs.

An SSH tunnel is only necessary for an optional dashboard or localhost inference endpoint. Keep measured inference calls on the server; sending every token through the network would contaminate model latency measurements. SSH keys authenticate the login, while any gated model downloads require the appropriate model-access token independently.

Before execution, obtain SSH host/user/port or alias, allocation start/end, GPU selection/scheduler requirements, the permitted VRAM cap, and whether other users share the device. Keys should be configured in the user's SSH agent rather than committed or embedded in scripts.

## 9. Reuse from the previous implementation

Extract the IOReport reader and unit conversion in `edge-agent-energy-bench/tools/energy_calib/calib.mm` into a small macOS helper exposing timestamped counter snapshots. Validate channel identities, overlap, units, resolution, and resets on the actual M4/OS. ARM architecture alone does not imply Apple IOReport support.

Retain SMC PSTR as a secondary long-window cross-check with its domain and calibration status. The recorded calibration results document instability for short prefill PSTR windows; they are useful validation fixtures rather than universal constants. Replace power-threshold window selection with explicit inference phase boundaries.

Reuse the llama.cpp process lifecycle/logging code and hashing approach selectively. Add streaming or native timing support, token likelihood scoring, explicit recipe/runtime settings, relocatable artifact paths, and reliable cleanup. Replace its direct backend construction and weak resume identity through the new core. The agent tool loop, ten-file-task suite, RSS-only memory probe, and model roster are outside this adapter's initial scope.

## 10. Completion criteria

The first release succeeds when supported hardware/model/recipe pairs produce quality, energy, latency, memory, provenance, and frontier entries through the common contracts; unsupported configurations remain visible. Today's target is the Gemma pilot followed by as many complete proposal-model comparisons as fit the fixed allocation. The larger deliverable adds the full grid, M4/GB10 panels, native format ladders, and controlled same-data QAT training.
