# Notes: reproduction of "Energy, Accuracy, and Latency Tradeoffs of LLM Quantization" on the M4 Air

Read this first. Plan: `repro/PLAN.md`. Deviations: `repro/DEVIATIONS.md` (R-001..R-013). Full table:
`summary.md` / `summary.json` (regenerate with `.venv-repro/bin/python repro/analyze.py`). Raw: `quality/*.json`
(one per model x format), `perf/*.json` + `perf/*_energy.txt` (tracer) + `perf/*_pre.json` (cooldown, pmset).

Status 2026-10-26: **all 13 slots done** (`repro/slots.py status`). Five models (SmolLM3-3B, Falcon3-3B-Instruct,
Granite-4.0-micro, Phi-4-mini-instruct, Qwen3-4B) x three groups, quality and energy for every cell:

- **T** (paper stack): PyTorch 2.8 MPS + transformers 4.57.1 + bitsandbytes 0.50.2: bf16, NF4. FP8 not runnable (R-004).
- **X** (MLX 0.32.4 / mlx-lm 0.32.2): bf16, 8-bit, 4-bit affine, group 64.
- **L** (llama.cpp b11146): BF16, Q8_0, Q4_K_M (no imatrix), through llama-server.

Gemma-3-1B pair deferred (gated, R-003). All energy runs on AC, battery 100 %, brightness 0, machine idle.

## Findings

Decode GPU energy per token (IOReport "GPU" channel, J). ΔPPL is within group (vs T bf16 for T and X, vs gguf-BF16
for L; L's PPL protocol differs, R-011).

| model | T bf16 → NF4 | X bf16 / q8 / q4 | L BF16 / Q8_0 / Q4_K_M |
|---|---|---|---|
| SmolLM3 | 0.586 → 1.900 (ΔPPL +0.63) | 0.428 / 0.272 / 0.191 (q4 +1.92) | 0.510 / 0.342 / 0.245 (Q4 +0.31) |
| Falcon3 | 0.554 → 1.717 (+0.36) | 0.411 / 0.253 / 0.161 (+0.23) | 0.458 / 0.307 / 0.226 (+0.35) |
| Granite | 0.479 → 1.979 (+0.55) | 0.493 / 0.315 / 0.207 (+1.51) | 0.572 / 0.384 / 0.292 (+0.40) |
| Phi-4-mini | 0.771 → 2.323 (+1.18) | 0.559 / 0.351 / 0.231 (+11.68) | 0.615 / 0.416 / 0.325 (+0.72) |
| Qwen3 | 0.918 → 2.712 (+1.11) | 0.585 / 0.372 / 0.243 (+0.88) | 0.672 / 0.459 / 0.344 (+0.33) |

1. **Quality reproduces.** T-group NF4 ΔPPL matches the paper within 0.03 for all five models; SmolLM3 bf16 PPL
   9.7823 vs paper 9.7827, ARC 79.69 % both.
2. **Energy does not reproduce on the paper's stack.** NF4 on MPS costs +195 % to +313 % decode energy vs bf16
   (paper on RTX PRO 5000: −17 % to +4 %). Request latency +96–128 % (paper +45–92 %), peak memory −17–40 % (paper
   ~−54 %). Under q* = argmin e_dec s.t. ΔPPL ≤ 0.5, T picks bf16 for every model.
3. **The penalty is bitsandbytes-on-MPS, not quantization.** On M4-native runtimes, 8-bit cuts decode energy
   32–38 % at ΔPPL ≤ 0.06 (Phi MLX excepted, see 5), and 4-bit cuts 47–61 % (MLX 55–61, llama.cpp 47–52).
4. **Best per model (all M4 options, ΔPPL ≤ 0.5):** SmolLM3, Granite, Qwen3 → llama.cpp Q4_K_M; Falcon3 → MLX 4-bit;
   Phi-4-mini → MLX 8-bit (+0.36, mostly the MLX bf16 gap). Decode energy vs T bf16: 2.4x (SmolLM3), 3.4x (Falcon3),
   1.6x (Granite), 2.2x (Phi), 2.7x (Qwen3) lower; request p50 and peak memory roughly halved or better.
5. **4-bit quality differs a lot by runtime.** llama.cpp Q4_K_M loses +0.31..+0.40 (Phi +0.72); MLX 4-bit g64 loses
   +0.23..+1.9, and Phi-4-mini collapses (PPL 22.0). MLX bf16 Phi is already +0.28 vs torch bf16 (suspected LongRoPE
   handling in mlx-lm; unexplained).
6. llama.cpp is not uniformly cheaper than MLX at equal bits: MLX q8/q4 beat Q8_0/Q4_K_M on decode energy for every
   model; llama.cpp wins on 4-bit quality.

## Learnings (methodology / tooling)

- `mx.set_wired_limit(max_recommended_working_set_size)` is required for MLX eval loops; without it macOS pages out
  mmapped weights and a 3-min WikiText pass took > 55 min.
- llama-perplexity strided mode: n_ctx = c * max(1, b // c) + stride/2. Use `-c 384 -b 384 --ppl-stride 256` for
  512 windows; plain `-c 512` yields a 3072 window that fails to decode. Its PPL is not comparable to the HF loop.
- `convert_hf_to_gguf.py` needs sentencepiece + protobuf even for BPE models (pinned in `repro/requirements.txt`).
- `slots.py run N` runs the next N unfinished slots, not slot N.
- Jobs count as done when their output file exists; MLX converts also count done once all MLX results exist, so
  `work/repro/mlx` (59 GB) could be deleted for GGUF space. Regenerate with `mlx_group.py convert <model>`.
- SMC thermal sensors sometimes freeze (constant max 58.3 / 64.72 / 68.03 C while mean is normal) or report a
  near-zero mean. The cooldown gate then times out (15 min) or passes on a bad reading. 14 runs flagged (R-012).
- Energy jobs ran ~3 min each, far below the 7–9 min estimates; quality jobs for llama.cpp ran ~2x estimates.
- Downloads/network transfer must not overlap energy runs (one contaminated run in the main study was redone).

## Open issues / next steps

1. Re-run the 14 flagged energy runs with a cooldown rule that ignores a frozen max sensor (use mean, or require the
   max to change). Flagged (`perf/*_pre.json`, `reached` false or `tmean` < 5): falcon3 bf16, nf4; granite4micro
   bf16, nf4; phi4mini bf16, nf4, gguf-BF16, gguf-Q8_0; qwen3 bf16, nf4; smollm3 nf4, mlx-q8, gguf-BF16, gguf-Q8_0.
   To re-run one: move its `perf/<m>__<fmt>*` files aside, then `repro/slots.py run 1` (or `run_perf.py <m>:<fmt>`).
2. NF4 bits/param comes out 9.5–11.4 vs paper 5.0–7.7: audit `common.weight_bytes` (likely counts tied
   embedding/head twice or a bf16 copy).
3. Confirm the bitsandbytes MPS path (dequantize-then-matmul fallback?) to explain the 3x energy.
4. Phi-4-mini MLX bf16 +0.28 PPL gap.
5. Gemma-3-1B original vs QAT pair needs an HF token (gated).
6. Randomized run order not implemented (R-008); repeats per configuration = 1 job (3 requests).
7. Update the comparison doc (https://claude.ai/artifact/Xg6ditdQfKQ5VXzSYzme7N) and the docx report with groups X/L.

## Local environment (not in git)

All in this worktree (`.claude/worktrees/energy-accuracy-and-latency-tradeoffs-of-llm-quantization`):
- `.venv-repro` (python 3.12, `repro/requirements.txt`: torch 2.8.0, transformers 4.57.1, bnb 0.50.2) — groups T, L.
- `.venv-mlx` (mlx 0.32.4, mlx-lm 0.32.2, transformers 5.20.1) — group X.
- `models/repro/` 33 GB bf16 checkpoints (revisions in `models/repro/manifest.json`, fetch with `repro/fetch_models.py`).
- `work/repro/gguf/` 60 GB GGUFs (delete if disk is needed; recreate with `llamacpp_group.py convert`). Disk free 35 GB.
- llama.cpp binaries: main checkout `third_party/llama-b11146/`; source for the converter in `work/repro/llama.cpp-b11146`.
- Energy tracer: `tools/energy_calib/calib run` (this worktree). Logs per job: `work/repro/<job>.log`, `slots.log`, `overnight.log`.
- Runner: `repro/overnight.sh` (one slot per iteration, analyze + commit + push after each).

## Reports

- `docs/reports/2026-10-19_progress_report.docx` (built by `repro/report/build.js`, `chart.py`): state before
  slots 7–13 (groups T + X quality only).
- Claude Doc "Paper vs M4: Quantization Tradeoffs Reproduction":
  https://claude.ai/artifact/Xg6ditdQfKQ5VXzSYzme7N (also pre-slot-7 numbers).
