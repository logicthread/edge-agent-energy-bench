# Edge Agent Energy Bench

## Unified M4 and NVIDIA adapter

The active [Edge BFCL 300 benchmark](benchmarks/edge_bfcl_300/README.md) contains
**200 short single-turn tasks and 100 multi-turn scenarios**, plus 40 separate
development tasks. It supports the next configuration study of model, weight
quantization, runtime and decoding/cache settings. Mixed-layer policy search is
deferred. The new workload has its own loader, pinned source hashes and scoring
checks; the historical Phase 1 runner must be adapted before collecting new data.
The [previous Phase 1 benchmark](benchmarks/phase1/README.md),
[earlier 200 short tasks](benchmarks/edge_tasks/README.md) and their measurements
remain historical records and are not inputs to the new study. Run official gold
replays in each grading environment before collecting model results.

The active team roster is MiniCPM5-2B, LFM2.5-2.6B, Granite 4.2 3B, Nemotron 3 Nano
4B and Qwen3-8B. Exact publisher revisions are pinned in
[`configs/agentic-models.json`](configs/agentic-models.json). Follow the
[current study instructions](docs/integration/CURRENT_STUDY.md) for the new task
benchmark. Cached earlier models are labelled supplementary and are not substitutes
for these checkpoints. The adapter-pilot commands below describe the imported study.

Local checkpoint preparation and clean SCP paths are documented in
[`LOCAL_MODEL_STAGING.md`](docs/integration/LOCAL_MODEL_STAGING.md). Model weights
and resumable download chunks stay outside Git.

This branch combines the M4 harness, the latest five-model reproduction, and the
CUDA quantization/energy study. Our imported implementation, reports, figures and
canonical raw measurements are under [`adapters/quant-frontier/`](adapters/quant-frontier/README.md).
No model weights, dependency bundles or installed environments are included.

Start by detecting hardware and selecting its configuration; these commands need
only Python and do not install packages or start a benchmark:

```bash
python3 scripts/adapter.py detect
python3 scripts/adapter.py configure --models smollm3-3b \
  --output work/adapter/selection.json
```

On NVIDIA, add the granted `--memory-budget-gib` and physical `--device-index`.
Apple Silicon selects native MLX; `--backend mps` selects the separate Torch/NF4
reproduction. The generated setup file installs the selected dependencies when
the user runs it. Models and data are downloaded separately at pinned revisions.

Follow **[installation, model downloads and bounded execution](docs/integration/INSTALL.md)**.
See **[measurement comparability](docs/integration/COMPARABILITY.md)** before combining
plots: historical ARC scoring, energy windows and memory scopes differ.
The hardware selector cannot repair those differences in existing observations.

- Latest CUDA academic report: [`report.pdf`](adapters/quant-frontier/results/studies/2026-10-24-memory-budgets/report/report.pdf).
- Earlier CUDA reports and LaTeX: [`reports/`](adapters/quant-frontier/reports/quantization-energy-study/).
- M4 reproduction: [`repro/`](repro/PLAN.md), with results under [`results/2026-10-17_repro_quant_tradeoffs/`](results/2026-10-17_repro_quant_tradeoffs/summary.md).
- Import provenance and verification: [`docs/integration/`](docs/integration/).
- Common historical CSV: `python3 scripts/catalog_results.py --output work/unified-catalog`.
- Tests: `python3 -m unittest discover -s tests -v`; CUDA tests run separately from `adapters/quant-frontier/` with `python -m pytest -q`.

Large native Nsight reports and metric ZIP backups are copied locally but ignored
by Git; their hashes are recorded in the integration manifests. JSON/CSV measurements,
report sources, PDFs and plots are tracked. New runtime outputs remain local until
reviewed. Integration validation is CPU-only; real hardware validation remains pending.

## Original M4 project context

The question: which small model is the best agent to host on consumer hardware under a fixed memory budget, measured as **task success vs. energy** (J per successful task)?

The course scope is a **MacBook Air M4, 16 GB** (fanless), with four models: LFM2.5-2.6B, Gemma 4 E2B, Qwen3.5-4B and Granite-4.0-H-Micro, all on llama.cpp Metal. The full spec is in [`CLAUDE.md`](CLAUDE.md) Part C, and every design choice is in [`DECISIONS.md`](DECISIONS.md).

This repo is the team's shared place for code, raw results, decisions and status.

## Status (2026-10-16 morning)

| Step | State | Where |
|---|---|---|
| Phase 0: recon, roster, scope | done (gate answered 2026-10-04) | `docs/phase0-recon.md`, `DECISIONS.md` §J |
| First task scores (no energy) | done: LFM2.5 7/10, Qwen3.5 7/10, Gemma 4 6/10, Granite 4/10 | `results/2026-10-04_scores/summary.md` |
| M4 energy calibration | done on battery, 2 runs that agree | `results/2026-10-15_energy_calib_battery*/summary.md` |
| Energy calibration, on charger at 100% | done (3 cool + 1 hot runs, agree with battery runs) | `results/2026-10-15_ac_campaign/report.md` |
| Agent tasks with energy (cool and heat-soaked) | done: 10 tasks × 4 models × 3 repeats × 2 thermal states | `results/2026-10-15_ac_campaign/report.md` |
| Thermal soak / throttling profile | done | same, "Sustained load" + figs |
| Re-run at brightness 0 (no display confound) | done: thermal result reproduces; an unexplained slow-clock window was found (D-062) | `results/2026-10-16_ac_campaign_bright0/notes.md` |
| Headline energy boundary (D-054 → D-058: PSTR above a common cool-idle floor) | **pending approval** | `DECISIONS.md` §L, §M |
| Display policy (brightness 0), clock-state run check (D-061, D-062) | **pending approval** | `DECISIONS.md` §N |
| External power meter (D-036) | **open** | `DECISIONS.md` §J |
| Thinking-mode policy across models (D-029a) | **open** | `DECISIONS.md` §K |

### Energy calibration so far
- The M4 IOReport `DRAM` counter tracks DRAM traffic: checks C1–C4 pass in both runs. Moving one byte from DRAM costs ≈ 31 pJ on the DRAM counter and ≈ 69 pJ including the memory controller and fabric. One fp32 FLOP costs ≈ 2.7 pJ on the GPU.
- In decode, the memory subsystem accounts for ≈ 1/3 of SoC energy per token and the GPU for ≈ 53–63%.
- For Gemma 4 E2B, "bytes read per token = file size" is wrong (measured/predicted = 0.46).
- Prefill PSTR numbers for the fast models aren't repeatable yet, because the measurement windows are too short.

Details, caveats and the plain-language interpretation are in each run's `summary.md`, section 3.

### Dashboard
**[`docs/dashboard/index.html`](docs/dashboard/index.html)**: all progress and charts in one offline page. It's a single file with data and d3 embedded, so open it in a browser straight from the repo. Rebuild it after new runs with `.venv/bin/python tools/energy_calib/build_dashboard.py`, then commit. Sources:
- `results/*_ac_campaign*`: the campaign results;
- `docs/dashboard/progress.json` and `docs/dashboard/decisions.json`: hand-maintained status tables;
- `docs/dashboard/page.html`: chart code.

### AC campaign (2026-10-15): start with [`results/2026-10-15_ac_campaign/report.md`](results/2026-10-15_ac_campaign/report.md)
- **Throttling saves energy on sustained decode.** On the fanless Air, sustained decode drops from ~58 to ~38–42 tok/s while energy per token falls ~40%. Decode is memory-bound, so lower GPU clocks cost little speed.
- **For agent tasks the effect is smaller.** Heat-soaked runs did *identical* work (120/120 identical outputs). Total task energy fell 16–20% (Granite 35%), concentrated in the long tasks; the median task barely changed. Latency rose 2–8% (Granite 25%).
- **The display toggled during the unattended run** (≈ 1 W). Energy is corrected per sample, and a display-off-only check agrees.
- **Accuracy vs. energy (cool):** LFM2.5 70% at ~670 J per success; Qwen3.5 70% at ~770 J; Gemma 4 E2B 60% at ~1250 J; Granite 40% at ~340 J (10 distinct tasks × 3 repeats). The confidence intervals are wide.
- **Method:** run order matters on a fanless machine. Cool down per model (D-059).
- Charts: `results/2026-10-15_ac_campaign/figs/`.

### Re-run at brightness 0 (2026-10-16): [`results/2026-10-16_ac_campaign_bright0/notes.md`](results/2026-10-16_ac_campaign_bright0/notes.md)
- **No display confound:** the display drew ≈ 0 W all night.
- **Thermal result reproduces.** On the clean repeats, heat-soaked runs did identical work for 11–19% less total task energy (Granite 25%), vs. 14–20% (Granite 34%) the night before. The median task still barely changes.
- **Accuracy and J/success reproduce** within ±5%: LFM2.5 ~695 J, Qwen3.5 ~800 J, Gemma 4 ~1310 J, Granite ~345 J per success (same 7/4/7/6 outcomes).
- **New method issue (D-062):** for about 90 minutes, the same work ran 20–25% slower at lower GPU power, with no thermal or power event logged. The cause is unknown. That clock state also cut energy per task by 13–20%. Energy numbers need the measured tok/s next to them.
- **Analyzer fix (D-063):** throttled bench rows were measured 10–25% too high before; both reports are regenerated. Bench throttling savings are now 0–35% per decoded token.

## Layout

```
harness/            agent testbench (stdlib Python): backends, tasks + checkers, probes
tools/energy_calib/ M4 energy calibration (calib.mm, run_calib.sh, analyze.py, DIRECTIVE.md)
results/<run>/      raw outputs + summary.md per run (never edited after the fact)
configs/            model configs
scripts/            setup + one-command runs
docs/               recon, measurement strategy, team onboarding
recon/              raw Phase 0 evidence
DECISIONS.md        every design decision, with status (PROPOSED / ACCEPTED / OPEN)
```

## Reproduce (on an Apple-silicon Mac)

```bash
bash scripts/go.sh                    # setup, model download (sha256-verified), self-tests, task scores
zsh tools/energy_calib/run_calib.sh   # energy calibration + llama.cpp decode/prefill energy (~12 min)
```

`models/` (≈ 9 GB of GGUF) and `third_party/` (the llama.cpp build) are not in git. `scripts/setup_mac.sh` and `scripts/fetch_models.py` recreate them. Checkpoint provenance (repo, revision, sha256) is in `models/manifest.json`.

## Team rules
- **Keep results traceable and complete.** Every number must come from a logged run in `results/`. Keep failed runs in the record, e.g. `*_FAILED_*`.
- **Write decisions down.** Propose a change in `DECISIONS.md` as PROPOSED; it becomes ACCEPTED once agreed.
- **Don't change thresholds after seeing the data.**
- **Use one folder per run** under `results/`, named `YYYY-MM-DD_<what>`, with conditions recorded (power source, brightness, background load).
