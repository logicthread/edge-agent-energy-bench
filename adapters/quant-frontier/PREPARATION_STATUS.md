# Preparation handoff

The original `AGENTS.md` is preserved. The fresh adapter is in `src/quant_frontier/`; the old `edge-agent-energy-bench/` is untouched. See `README.md` for commands and `ADAPTER_PLAN.md` for the experiment plan.

## Current state

- Hugging Face DNS and HTTPS work in the current network-enabled session.
- The locally stored Hugging Face login successfully accessed both `google/gemma-3-1b-it` and `google/gemma-3-1b-it-qat-q4_0-unquantized` on 2026-10-16. Credentials are not included in deployment archives.
- All seven model snapshots and the WikiText-2/ARC-Easy evaluation data are downloaded and SHA-256 verified. Model weights total 39.13 GB; the priority Qwen/Gemma selection is 12.04 GB.
- CUDA 11.8, 12.6, and 12.8 offline wheelhouses are complete and SHA-256 verified, including pytest/Ruff for server verification. All three resolve without internet. A clean CUDA 12.6 dependency installation from portable Python succeeded locally.
- Code checks pass with 43 tests, including real tiny Llama/Gemma likelihood/cache tests, first-upload execution, deadline admission, interrupted-record recovery, runtime reuse checks, and ZIP integrity checks. Actual NVIDIA execution and energy counters still need validation on the assigned GPU.
- The added CUDA 12.8 wheelhouse covers supported Blackwell hardware. Its preparation completed successfully; `dist/prepare-cu128.log` and `dist/wheels/cu128/manifest.json` record the result. The exact GPU and driver still determine which flavor to deploy.
- `SERVER_HANDOFF.md` and `SLOT_RUNBOOK.md` carry the experiment decisions and timed commands. `VERIFICATION_REPORT.json` records the local check evidence. The source archive includes these files and the original proposal/instructions.

## Resume or inspect

The original preparation queue and the added CUDA 12.8 preparation finished successfully. No downloads remain active. `scripts/finish_preparation.sh` can resume preparation after changes; existing manifests and the verification report describe the current completed artifacts. Inspect with:

```bash
tail -n 30 dist/preparation.log
cat dist/preparation-phases.tsv
tail -n 15 dist/prepare-cu128.log
PYTHONPATH=src python3 -m quant_frontier status
```

Completed model revisions and hashes are in `artifacts/manifest.json` and `artifacts/registry.lock.json`. Wheel manifests are in `dist/wheels/{cu126,cu118,cu128}/manifest.json` when complete. Missing assets are not ready for offline deployment. The source archive is `dist/quant-frontier-code.tar.gz`.

## Allocation prerequisites

Target: `team05@10.4.25.63`, port 22. No remote execution has been started. Confirm the assigned GPU, driver, permitted VRAM cap, and allocation end before launching. All remote copying, installation, and measurement must fit the two-hour allocation. Use actual remaining time for `SLOT_SECONDS` after copying, or set `ALLOCATION_END_UTC`.

The allocation is confirmed for **16 October 2026, 18:00–20:00 IST**. A read-only SSH clock attempt reached the booking gate and was denied until 18:00 because team03 held the current booking. No remote preparation or GPU work occurred. The preferred launcher is now `scripts/execute_slot.py`: runtime first, installation overlapping Gemma's first transfer, then one GPU consumer and continued uploads. GPU cutoff is 19:50, followed by automatic verified metrics ZIP return. Do not wait for all model files before executing the first ready model.

The Gemma NF4 experiment is a transfer from Q4_0-trained weights. It does not reproduce the vendor Q4_0 kernel or establish identical continuation training data. M4 MLX/IOReport execution remains a planned extension.
