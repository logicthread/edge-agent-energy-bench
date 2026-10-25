# Install on the machine that will run the experiment

The repository contains code, measurements and reports. Model weights, wheelhouses,
virtual environments and installed dependencies are deliberately excluded. No setup
or download command runs automatically after cloning. Python 3.12 and Git must be
installed by the user; macOS additionally needs the Xcode command-line tools for
`clang++` and the Metal/Foundation/IOKit SDK frameworks.

## Detect and configure

Run from the repository root, before installing GPU packages:

```bash
python3 scripts/adapter.py detect
python3 scripts/adapter.py configure --models smollm3-3b \
  --output work/adapter/selection.json
```

The second command detects this host and writes `selection.json` plus
`selection.setup.sh`. It does not install packages, download models, or start a
benchmark. Reconfigure on each new machine: the generated paths are local to that
checkout. Use a new selection filename to change an existing immutable selection.

For NVIDIA, supply the **granted** memory allowance and physical GPU index. Example
only: use `--device-index 0 --memory-budget-gib 6` if GPU 0 and 6 GiB are allocated.
Free VRAM is not a quota. Scheduler `CUDA_VISIBLE_DEVICES` restrictions are respected;
unresolved UUID/MIG assignments are rejected rather than guessed.

On Apple Silicon, automatic selection uses native MLX BF16/8-bit/4-bit affine,
group size 64. Use `--backend mps` for the separate PyTorch BF16/NF4 reproduction.
NF4 on MPS uses a different kernel implementation than CUDA; it is not assumed fast.
The Apple reproduction currently supports the five proposal checkpoints, not Gemma 3.

## User-run dependency installation

Inspect and run the generated setup file:

```bash
cat work/adapter/selection.setup.sh
bash work/adapter/selection.setup.sh
```

NVIDIA setup selects the preserved Torch wheel pin from the detected architecture
and driver: CUDA 12.8 for Blackwell, 12.6 for newer compatible drivers on earlier
devices, or the historical Torch 2.7.1/CUDA 11.8 option. This is a conservative
installation choice, not proof of kernel support. The actual worker verifies
CUDA, BF16, quantization and energy-counter capabilities at runtime. Linux x86_64
is the packaged CUDA platform; GB10/Linux ARM needs its own tested runtime profile.

CUDA uses `adapters/quant-frontier/.venv`. Apple uses `.venv-repro` for the Torch
reproduction and staging, with `.venv-mlx` for MLX's different Transformers pin.
The setup file builds `tools/energy_calib/calib` from source on macOS. Keep these
environments separate; a single combined dependency lock would conflict.

## User-run model and data downloads

The stager seeds the imported revision lock before downloading. It hashes the
downloaded files, preserves the original tokenizer dependency for Gemma QAT, and
downloads pinned WikiText-2 and ARC-Easy data. Downloads can resume. To use another
revision, deliberately create a separate artifact directory and protocol; do not
silently update the imported lock.

NVIDIA:

```bash
adapters/quant-frontier/.venv/bin/python scripts/stage_selected.py \
  --selection work/adapter/selection.json
```

Apple:

```bash
.venv-repro/bin/python scripts/stage_selected.py \
  --selection work/adapter/selection.json
```

Apple staging writes a small `models/repro/manifest.json` referencing the same
downloaded checkpoints. It bridges dataset file representations without copying
weights or changing the M4 evaluator's historical scoring convention. MLX conversion
creates derived quantized weights locally during the benchmark preparation step.

Use `--models proposal` for five proposal models; CUDA also supports `--models qat`
or `--models all`. Gemma requires accepting access terms for `google/gemma-3-1b-it`
and `google/gemma-3-1b-it-qat-q4_0-unquantized`, then authenticating with a read token
in the Hugging Face credential store or `HF_TOKEN`. Public ungated models need no
token. Never put tokens in tracked files or command arguments.

## Preview and run during an allocation

```bash
python3 scripts/benchmark_selected.py --selection work/adapter/selection.json \
  --run-dir results/adapter-pilot-YYYYMMDD --budget-seconds 1800
```

The default prints commands only. Add `--execute` inside the assigned time slot.
Supply a budget that leaves time for export; there is no automatic SSH connection
or scheduled start. The launcher rechecks hardware, requires a new output directory,
logs its identity, runs serially, and terminates its own child process group on
timeout. CUDA selects the frozen native-B1 fork for Qwen/Phi/Granite and the other
frozen fork for Falcon/Smol/Gemma. CUDA workers retain artifact checks, VRAM admission,
counter checks and isolation checks. Unsupported cells remain unsupported results.

The automatic pilot covers uniform precision controls. Existing TRAIN-selected
mixed-layer policies and the next-run campaign draft are retained under
`adapters/quant-frontier/results/plans/unified-next-run-v1/`; review and freeze them
for the next booking rather than treating this pilot as the mixed-policy search.

Apple records allocator and process-footprint memory; a requested budget is
**observed-only**, not an enforced process-memory limit. Measure the actual peak,
exclude cells exceeding the declared scope/budget, and avoid claiming hard isolation.
Sensor access, cooldown and counter validity must be checked on the Mac itself.

## Analyze and export

```bash
python3 scripts/catalog_results.py --output work/unified-catalog
python3 -m unittest discover -s tests -v
```

For a fresh CUDA model run, use the installed package's `analyze` and `export`
commands from `adapters/quant-frontier/`, providing the actual run directory.
The imported historical analysis/report builders remain alongside their datasets.
Native Nsight tools are optional separate diagnostics; profiler timings are never
substituted for clean benchmark timings. See `COMPARABILITY.md` before plotting
the combined catalog. No hardware benchmark has been run to validate this integration.
