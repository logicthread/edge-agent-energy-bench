# Repository Guidelines

## Project Structure

The M4 agent harness lives in `harness/`, native energy probes in
`tools/energy_calib/`, and the five-model reproduction in `repro/`. The imported
CUDA project is self-contained in `adapters/quant-frontier/`: reusable code under
`src/`, frozen campaign implementations under `campaign-code/`, and scripts/tests
alongside them. Shared hardware selection is `harness/hardware_adapter.py`.

## Setup and Commands

The active campaign is **Mac-only** (operator, 20 November 2026). NVIDIA
benchmarking is complete. Preserve its code/results as historical work; do not
seek RTX bookings, poll remote GPUs or run NVIDIA validation for this campaign.

Read `docs/integration/INSTALL.md`. Run `python3 scripts/adapter.py detect`, then
`configure`, before choosing dependencies. Installation and model downloads are
user-run actions. Keep CUDA, MPS and MLX environments separate. Never commit
weights, wheelhouses, virtual environments, credentials or caches.

## Style and Verification

Use four-space Python indentation, `snake_case` functions/modules and `PascalCase`
classes. Format new integration code with Ruff using `ruff.toml`; avoid reformatting
historical measurement sources. For current Mac work, run
`python3 -m unittest discover -s tests -v` from the root and the relevant local
dataset/collector checks. Run `python -m pytest -q` from `adapters/quant-frontier/`
only when changing that component or explicitly working on Linux/NVIDIA again.
Its Linux-only process tests are not a Mac benchmark admission requirement.
Tests should check measurement math, device selection and resource guards using
known inputs; CPU checks do not establish GPU or sensor compatibility.

## Measurement Integrity

Preserve raw records, source hashes, exclusion flags and frozen implementations.
Use new output directories. Read `docs/integration/COMPARABILITY.md` before grouping
results. Match checkpoint, tokenizer, evaluation protocol, workload, memory scope
and energy boundary; compare perplexity against the same checkpoint's appropriate
BF16 baseline. Keep independent acquisitions separate from within-load requests.
Do not reinterpret discarded or quarantined measurements as valid points.

## Commits and Reviews

Use concise imperative commit subjects. Describe the resulting behavior, validation
and hardware limitations. Measurement changes should include provenance and
representative outputs. Do not launch remote benchmarks or GPU polling without an
active user-authorized allocation. Preserve historical guides as historical context.
