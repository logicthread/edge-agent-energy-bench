# Repository Guidelines

## Project Structure & Module Organization

This directory currently contains `proposal-1.pdf`, a three-page proposal for measuring the energy–accuracy tradeoff of LLM quantization across Apple M4 and NVIDIA GB10. The `aiaccel` harness mentioned in the proposal is not checked in here. There is no source tree, test suite, or asset directory yet. If implementation is added, keep reusable code in `src/`, tests in `tests/`, and generated tables and plots in `results/`; document any new layout here.

## Build, Test, and Development Commands

There is no build system or application entry point. To inspect the current artifact, run `pdfinfo proposal-1.pdf` for metadata or `pdftotext -layout proposal-1.pdf -` for searchable text. When adding code, include a README with exact setup, data acquisition, benchmark, and test commands. Record accelerator model, software versions, quantization recipe, batch size, context length, and energy-counter source with each run.

## Coding Style & Naming Conventions

No formatter or linter is configured. For new Python code, use four-space indentation, `snake_case` for modules and functions, and `PascalCase` for classes. Add a formatter and lint configuration alongside the first code contribution, then run it before opening a pull request. Name result files so the model, device, precision, and workload can be identified without opening them.

## Testing Guidelines

No automated tests or coverage target exists. Add tests under `tests/` as measurement code appears; use `test_*.py` for Python tests. Check metric calculations against small known inputs and verify that energy and accuracy are paired from the same configuration. Report perplexity change against the **same model's bf16 baseline**, as the proposal specifies. Keep raw measurements available so plots and Pareto frontiers can be reproduced.

## Commit & Pull Request Guidelines

The `.git` directory has no repository history, so no commit convention can be inferred. Use short imperative subjects, such as `Add WikiText-2 accuracy probe`. Pull requests should state the experiment or document change, how it was checked, and any hardware or dataset requirements. For measurement changes, include representative results or plots and explain limitations, especially when comparing different quantization kernels across devices.
