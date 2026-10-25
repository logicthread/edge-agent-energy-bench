# Live GPU session — 16 October 2026

## Allocation and access

- Team: `team05@10.4.25.63`, exclusive booking 18:00–20:00 IST.
- GPU: index 0, NVIDIA RTX PRO 5000 Blackwell, SM 12.0, 48,935 MiB; driver 595.84.
- Runtime: Python 3.12.12, Torch 2.8.0+cu128, CUDA 12.8, Transformers 4.57.1.
- Account cannot use sudo. Administrative VRAM quota is unknown; benchmark enforces a self-imposed 12 GiB cap.
- GPU deadline 19:50 IST; return ZIP before 20:00. Server kills team processes at allocation end.

## Completed measurements

All fourteen main configurations completed: bf16 and NF4 for the five proposal models plus original Gemma and vendor QAT Gemma. Each has GPU-device energy, latency, WikiText perplexity, ARC accuracy, and memory measurements. The main coordinator exited successfully; its first results ZIP was returned and checksum verified at 19:30 IST.

A separate quiet SmolLM3 comparison completed bf16, NF4, and dynamic FP8. All three automatic Nsight Compute captures succeeded, including verified descendant and GPU-context cleanup. The two experiments have separate source versions and execution modes; analyze `extra-fp8/` separately from the main results. Final diagnostic coverage is recorded in `FINAL_REPORT.md` and `run-audit.json`.

## Controller and saved artifacts

Local launcher: `scripts/execute_slot.py`; execution log: `dist/slot-execution-running.log`.
Remote working directory: `/data/cs3406/team05/quant-frontier`.
Session: `results/slot-20261016-1800`; artifacts: `artifacts/slot-20261016-1800`.
Read `controller.pid`, `status.json`, `model-state.json`, and `controller-events.jsonl` before any continuation. Do not launch a second benchmark consumer. All seven model snapshots and evaluation data are cached under the artifact directory; the consolidated manifest passed file-size and evaluation-data hash validation. Receiver hash checks were performed before each model was loaded. Future allocated sessions can reuse this cache.

## Measurements and profiler status

The fixed protocol is 32,768 WikiText tokens, 128 ARC-Easy questions, B1/C512/64 output tokens, three performance repeats and two 64-token warmups. Main measurements overlapped later model transfers; supplemental measurements used static artifacts. These modes remain separate in the results.

Nsight Systems works without sudo. Separate traces export CUDA kernel, GPU transfer, and NVTX phase summaries. Nsight Compute's short profiling budget can expire during two 64-token warmups; this does not invalidate the earlier unprofiled benchmark. Successful native reports may hide CSV metrics when `--export` is used; import them with `--page raw --csv --print-units base`. Raw CSV can use a wide schema with metric names as columns and a units row. Recovered counter metadata must preserve original failure logs.

Initial Gemma attempts were preserved in `attempts/`; both Gemma pairs were rerun so all fourteen main records share source digest `326a40288a43fc1c23ab30c455e1cfd0bb0f009ce287de91910a2b5371bbfb45`. The main measured code is preserved as `dist/slot-20261016-measured-code.tar.gz`. Supplemental measurements and corrected automatic profiling use digest `29d1711ffe184d58f57ac61a1ede43e691b331c54e9a22ecc414c0388c903fc0`, archived as `dist/slot-20261016-fp8-measured-code.tar.gz`. Diagnostic retries have separate directories and never supply frontier energy or latency.

## Continuation and export

The canonical local raw-results ZIP is `results/remote/slot-20261016-1800/metrics.zip`; the final presentation archive is `metrics-with-reports.zip` in that directory. Verify transport SHA256, CRC, and member hashes before extraction. Raw records are JSONL; identities, checkpoints and recommendations are JSON; analysis and profiler tables are CSV; plots are PNG. Native `.nsys-rep` and `.ncu-rep` files are retained. Model weights and credentials are excluded.

Generate each experiment independently: `python -m quant_frontier analyze <run-dir> --plots`, then `python scripts/report_nsight.py <run-dir>`. Main: the unpacked session root. Supplemental: its `extra-fp8/` subdirectory.

For a fresh server Codex session, read this file, `SERVER_HANDOFF.md`, `SLOT_RUNBOOK.md`, and the current session logs first. Check the allocation clock and active controller before any GPU action. Credentials are not stored in project files. Scope: hardware-aware quantization/energy/latency/accuracy adapter; M4 and matched-data QAT training remain future work. Vendor Q4_0-trained Gemma weights evaluated with NF4 are a format-transfer pilot.
