# Phase 1 on the second M4 Air (D-087): Nemotron 3 Nano 4B + Qwen3-8B

**Active m4b override (D-090, operator 2026-10-28):** use the existing local
FP8 checkpoint to build a separately labelled
`m4-gguf-nemotron3-q8_0-from-fp8` GGUF instead of the D-087 BF16-derived Q8_0.
The pinned converter dequantizes ModelOpt FP8 to BF16 GGUF before Q8_0
requantization. Source FP8 KV settings are not used: runtime KV remains f16.
No model downloads. Omit LFM and the LFM heat soak; no cross-unit thermal anchor
is established. Setup and dev smoke must still pass before the operator's
separate measured-run go-ahead. References below to the BF16-derived Q8_0 and
the original heat soak describe the earlier D-087 procedure.

This unit ("m4b") runs Nemotron and Qwen. Unit 1 runs MiniCPM5, LFM2.5 and Granite.

Both units follow the same protocol (D-085/D-086):
- thinking on, one pass, the frozen `subset_150` (100 single-turn + 30 BFCL multi-turn + 20 telecom);
- 16K context, greedy decoding, prefix cache on, heat-soaked.

Results go to `results/2026-10-27_phase1_m4b/` on branch `phase1/m4b`, so the two units never write the same files.

## 0. Before you start
- 16 GB M4 Air, AC power with the battery at 100%, brightness 0 (D-061/D-068), other apps closed.
- `uv`, `git` and the Xcode command line tools are installed (`brew install uv`, `xcode-select --install`).
- About 45 GB free disk: ~27 GB of weights plus ~16 GB transient while Nemotron Q8_0 is built.

## 1. Get the code
```bash
git clone <repo-url> edge-agent-energy-bench   # or: git fetch && git checkout integration/m4-rtx-unified
cd edge-agent-energy-bench
git checkout -b phase1/m4b origin/integration/m4-rtx-unified
```

## 2. Set up (network; ~1–2 h, mostly downloads)
```bash
bash scripts/setup_phase1_m4.sh
```
The script is idempotent: re-run it after any failure. To run part of it: `STEPS="weights verify" bash scripts/setup_phase1_m4.sh`.

It ends with:
- the unit tests;
- BFCL gold replay 345/345 and tau2 gold replay 60/60 (these prove the checkers and envs are installed right);
- the queue listing for this unit:
  - `p1__m4-gguf-nemotron3-q4_k_m__think-on`
  - `p1__m4-gguf-qwen3-8b-q4_k_m__think-on`
  - `p1__m4-gguf-nemotron3-q8_0-from-fp8__think-on` (D-090)
  - `p1__m4-gguf-qwen3-8b-q8_0__think-on`

  Each shows 150 tasks remaining.

## 3. Dev smoke (not measured; output in `work/`, not `results/`)
```bash
PHASE1_TASK_IDS=p1-dst-001,p1-dst-017,p1-dmt-006,p1-dmt-013 python3 -m harness.phase1.runner run \
  --out work/phase1_dev_m4b --sets dev --modes on --passes 1 \
  --configs m4-gguf-nemotron3-q4_k_m,m4-gguf-qwen3-8b-q4_k_m,m4-gguf-nemotron3-q8_0-from-fp8,m4-gguf-qwen3-8b-q8_0
```

Check each `work/phase1_dev_m4b/p1__*/attempts.jsonl`:
- `parse_source` in the steps is `server` or `text:*`;
- no worker errors in `*_worker.log`;
- peak footprint is in `meta.json`.

Qwen3-8B Q8_0 may not fit in the 10.67 GiB Metal working set at 16K. If it fails to load, that is a recorded result (D-087). Do not quantize the KV cache to make it fit.

## 4. Measured runs (no downloads, no git push while running)
Run only after the operator explicitly approves the dev smoke. D-090 omits the
original LFM soak; record this limitation with any eventual measurements.
```bash
export PHASE1_OUT=results/2026-10-27_phase1_m4b
nohup sh -c 'python3 -m harness.phase1.runner run --subset subset_150 --modes on --passes 1 \
  --configs m4-gguf-nemotron3-q4_k_m,m4-gguf-qwen3-8b-q4_k_m,m4-gguf-nemotron3-q8_0-from-fp8,m4-gguf-qwen3-8b-q8_0' \
  > work/phase1_m4b.nohup.log 2>&1 &
```

The original D-087 LFM soak was intended to establish throttled steady state and
a cross-unit energy anchor. It is omitted under D-090; those conditions are not
established by this procedure.

- Pause: `touch work/phase1/PAUSE`. The current task finishes, then the run stops.
- Resume: `rm work/phase1/PAUSE`, then the same `run` command (finished tasks are skipped).
- Progress: `PHASE1_OUT=results/2026-10-27_phase1_m4b python3 -m harness.phase1.runner status --subset subset_150`.
- Report: `PHASE1_OUT=results/2026-10-27_phase1_m4b .venv/bin/python -m harness.phase1.runner report --subset subset_150`. `.venv` (matplotlib) is made by the setup script.

## 5. Commit results (between runs, or after pausing)
```bash
git add results/2026-10-27_phase1_m4b && git commit -m "Phase 1 m4b: <run key> (<n>/150)" && git push -u origin phase1/m4b
```
Energy traces, transcripts and server logs are git-ignored; keep them on the machine.
