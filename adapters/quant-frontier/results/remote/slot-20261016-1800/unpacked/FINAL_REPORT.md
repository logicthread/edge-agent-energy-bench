# GPU slot results — 16 October 2026

## Completed work

The 18:00–20:00 IST allocation produced **17 complete configurations** on an NVIDIA RTX PRO 5000 Blackwell (SM 12.0, 48,935 MiB), using Torch 2.8.0+cu128 and Transformers 4.57.1. A self-imposed 12 GiB process cap was enforced; the administrative cap was unknown. The account has no sudo access. All GPU work finished before 19:50 IST.

Main: bf16 and NF4 for Qwen3-4B, Phi-4-mini, SmolLM3-3B, Falcon3-3B-Instruct, Granite-4-micro, Gemma3-1B original, and Gemma3-1B vendor QAT. Supplemental: a quiet SmolLM3 bf16/NF4/dynamic-FP8 comparison. Each configuration has GPU energy, TTFT/ITL/request latency, WikiText perplexity, ARC accuracy, and memory measurements.

The protocol is batch 1, context 512, 64 output tokens, two 64-token warmups and three performance repeats. Quality uses 32,768 WikiText tokens and the same 128 seed-fixed ARC-Easy items. Original/QAT Gemma share the original tokenizer. Energy comes from NVML cumulative device counters; it is not whole-machine or externally calibrated energy.

## Main NF4 results

Energy and latency changes below compare each checkpoint to its own bf16 execution. ΔPPL uses the original family bf16 baseline, including for vendor QAT.

| Checkpoint | ΔPPL | Decode J/token change | Request p50 change | Peak allocator GiB |
|---|---:|---:|---:|---:|
| falcon3-3b | +0.374 | -9.8% | +58.0% | 3.30 |
| gemma3-1b | +6.749 | +16.8% | +33.3% | 2.16 |
| gemma3-1b-qat | +7.767 | +30.0% | +46.6% | 2.16 |
| granite4-micro | +0.558 | +4.2% | +92.3% | 3.17 |
| phi4-mini | +1.210 | -7.3% | +45.1% | 3.65 |
| qwen3-4b | +1.130 | -13.2% | +53.1% | 3.75 |
| smollm3-3b | +0.643 | -17.3% | +67.2% | 2.86 |

NF4 reduces resident memory for every checkpoint. Energy and latency do not improve together here: all NF4 requests are slower; Gemma and Granite also use more decode energy. Of the five original proposal models, Falcon alone stays within the illustrative +0.5 PPL budget with NF4. These are pilot estimates under the recorded kernels and workload.

## Quiet SmolLM3 comparison

| Recipe | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 ms |
|---|---:|---:|---:|---:|---:|
| bf16 | 9.7827 | +0.0000 | 79.69% | 1.869 | 526.4 |
| nf4 | 10.4254 | +0.6427 | 71.88% | 1.554 | 893.6 |
| fp8_dynamic | 9.8109 | +0.0283 | 81.25% | 2.091 | 1416.3 |

FP8 preserves perplexity much better than NF4 in this comparison, but costs more energy and latency than bf16, so it is dominated on the quality/energy/latency frontier. NF4 saves approximately 17% decode energy while increasing request latency approximately 70%. ARC changes of one or two answers in 128 questions are not evidence of a reliable accuracy improvement; paired uncertainty is retained in points.json.

## Nsight diagnostics

**17/17 Systems captures and 10/17 Compute captures** completed. Native reports, CSV summaries, hashes, tool versions, methods, original failures, and recovery sidecars are retained. Seven main Compute captures timed out: Falcon NF4 and both precisions of Granite, Phi and Qwen. Their unprofiled benchmark measurements remain complete.

All three supplemental Compute captures used the corrected automatic collector with independent deadlines and verified descendant/GPU-context cleanup. Their first cached decode step transferred approximately 6.223 GB (bf16), 2.097 GB (NF4), and 3.464 GB (FP8) through DRAM. Counter traffic reductions do not establish an energy or speed improvement. Profiled byte/time rates include instrumentation and interkernel gaps; they are diagnostic rates, not production bandwidth. Profiler passes do not supply frontier energy or latency.

## Files and reproducibility

Local raw archive: `results/remote/slot-20261016-1800/metrics.zip`. Its SHA256 is `f48e3d698161fbf3d2b48bd3b17907d5d89a30443ed9657a41e47dc2790ef48b`; transport hash, ZIP CRC, and all 502 member hashes passed verification. `metrics-with-reports.zip` adds final reports and plots and has its own checksum sidecar.

The extracted main results are under `results/remote/slot-20261016-1800/unpacked/`; analyze `extra-fp8/` separately. JSONL preserves raw measurements, JSON stores identities/checkpoints/uncertainty/frontiers, CSV supplies tables, PNG supplies plots, and native Nsight reports enable inspection. The ZIP excludes weights and credentials.

Main source digest: `326a40288a43fc1c23ab30c455e1cfd0bb0f009ce287de91910a2b5371bbfb45`, archived in `dist/slot-20261016-measured-code.tar.gz`. Supplemental digest: `29d1711ffe184d58f57ac61a1ede43e691b331c54e9a22ecc414c0388c903fc0`, archived in `dist/slot-20261016-fp8-measured-code.tar.gz`. Main runs overlapped later model transfers; supplemental runs used static artifacts. Source versions and modes remain separate comparison groups.

Local verification: **85 tests passed**, with 14 dependency warnings; Ruff formatting and lint passed. Original AGENTS.md remains unchanged. Final packaging also includes the latest handoff files; it does not replace the measured source archives.

## Remaining research and next allocation

This is a single-device pilot. M4/GB10 execution, larger batches/contexts, more quantization strategies, longer repeats, larger accuracy sets and external energy calibration remain. Vendor QAT does not prove matching continuation data or compute; NF4 on Q4_0-trained Gemma is a format-transfer study. A controlled same-data float/PTQ/QAT experiment and matching Q4_0 kernels are still required.

All seven snapshots, fixed evaluation data and the cu128 runtime remain on the server in `/data/cs3406/team05/quant-frontier/`; cached artifacts are under `artifacts/slot-20261016-1800/`. Start a future allocated session by reading LIVE_SESSION.md, SERVER_HANDOFF.md, this report and the saved audit. Inspect the allocation and GPU before use; create a fresh result directory with a fresh deadline. Do not restart today's dated controller or overwrite completed profiles.
