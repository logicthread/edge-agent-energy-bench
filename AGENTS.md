# Repository Guidelines

## Project Structure

The M4 agent harness lives in `harness/`, native energy probes in
`tools/energy_calib/`, and the five-model reproduction in `repro/`. The imported
CUDA project is self-contained in `adapters/quant-frontier/`: reusable code under
`src/`, frozen campaign implementations under `campaign-code/`, and scripts/tests
alongside them. Shared hardware selection is `harness/hardware_adapter.py`.

## Setup and Commands

Read `docs/integration/INSTALL.md`. Run `python3 scripts/adapter.py detect`, then
`configure`, before choosing dependencies. Installation and model downloads are
user-run actions. Keep CUDA, MPS and MLX environments separate. Never commit
weights, wheelhouses, virtual environments, credentials or caches.

## Style and Verification

Use four-space Python indentation, `snake_case` functions/modules and `PascalCase`
classes. Format new integration code with Ruff using `ruff.toml`; avoid reformatting
historical measurement sources. Run `python3 -m unittest discover -s tests -v`
from the root and `python -m pytest -q` from `adapters/quant-frontier/`.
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
