# M4 repository review — 25 October 2026

## Retrieved source

`edge-agent-energy-bench` was clean and updated by fast-forward from `a1d857b` to **`e7ca5c1`**, the latest fetched `main` commit (17 October). The reproduction work is on **`origin/energy-accuracy-and-latency-tradeoffs-of-llm-quantization`**, commit **`1f135b4`** (19 October). It is checked out separately at `/home/doink/pai/.cache/m4-reproduction-1f135b4`; the main checkout remains on `main`. Both worktrees are clean.

The review reads code and raw JSON and checks derived arithmetic. It does not rerun Mac experiments, independently validate calibration, or modify the teammate's code/results.

## Context and available data

- `CLAUDE.md` contains the original brief and handoff updates; `DECISIONS.md` records subsequent choices and findings. Parts of the introductory status are historical. No dedicated full Claude conversation export was found.
- The reproduction branch's `repro/PLAN.md`, `repro/DEVIATIONS.md`, `repro/slots.py` and raw files provide the more specific reproduction context.
- Reproduction: **25 successful quality records** (10 PyTorch BF16/NF4 and 15 MLX), one unsupported FP8 record, and **10 timed PyTorch configurations with 30 request traces**. MLX timed energy and llama.cpp results are not yet present in this snapshot.
- Mixed precision: **304 KL records**, **156 recipe manifests**, measured footprint files, allocation code, energy traces and task outcomes. The AC energy directory has 13 configurations not explicitly marked contaminated, plus a retained download-contaminated configuration. The 13 configurations contain 130 task attempts over the same ten tasks; they are not 130 distinct tasks. Thermal/sensor flags still need filtering.
- All five overlapping proposal models have checkpoint revisions matching our CUDA records. The Word report is no longer our only source: most requested raw material is now available directly in Git.

## Findings affecting the unified report

### ARC requires protocol alignment

The two 128-question subsets share **only two IDs**. M4 sorts by `sha256("0:" + id)`; our staging sorts the canonical JSON object containing `selection_seed` and `id`.

There is also a scoring difference: M4 `repro/quality.py` normalizes continuation log-likelihood by **UTF-8 byte length**; our evaluator uses **continuation token count**. M4 tokenizes prompt-plus-choice together and checks the prompt prefix; ours encodes the space-prefixed continuation separately. The same column name `acc_norm` therefore does not identify the same metric. M4's saved per-item results contain correctness indicators but not the per-choice log-likelihoods needed to recompute a different normalization.

Do not interpret current absolute ARC differences as hardware effects. Next-run quality should use the shared exact item/token fixtures and save raw choice likelihoods plus token/byte lengths, allowing explicitly named metrics for both conventions.

### Effective-bit denominator needs correction

`repro/analyze.py` divides NF4 weight bytes by `n_params` obtained after quantization. Packed parameter entries are fewer than logical model weights. Reusing the BF16 logical count changes the reported range from **9.34–11.35** to **5.02–7.09 bits per logical parameter**. See `nf4_bpw_recomputed.csv` for the arithmetic and original counts.

This identifies a denominator issue; it does not independently validate the numerator's storage deduplication or prove that runtime embedding duplication is absent. It also does not invalidate the measured NF4 energy/latency penalties.

### Repetition and workloads differ

The visible M4 timing files contain three requests within one model load per configuration, rather than three independent process/load acquisitions. CUDA uses ten varying offset prompts per acquisition, and some policies have repeated loads. M4 uses the same first-512-token prompt for all three requests. New paired experiments need the same prompt bank, request count and explicit acquisition IDs; historical request-level intervals should not be presented as across-acquisition intervals.

M4's published energy table is decode-only IOReport GPU energy; our current headline is whole-request NVML GPU-device energy. M4 system/PSTR-above-idle and process lifetime footprint remain additional, separately scoped measurements. Reproduction raw timestamps/traces permit further reconciliation, but that reanalysis has not been performed here.

The prefill implementations also differ: CUDA requests only the final-position logits when the model supports `logits_to_keep`/`num_logits_to_keep`, while M4 `repro/perf.py` calls the model with its default full-logits output and then selects the final position. Align that optimization or label the implementation difference before attributing TTFT or prefill-memory differences to hardware alone.

### Allocation results need an independent final evaluation

`tools/quant/allocate.py` consumes KL probes from both `wiki` and `agent` sets. `evalsets.py` defines those as WikiText test text and transcripts rebuilt from the ten evaluation tasks. Although imatrix calibration uses TRAIN, allocation selection also uses the evaluation proxies. The reported KL gains are therefore in-sample with respect to policy selection. Present them as exploratory workload adaptation; use new disjoint evaluation data for generalization claims.

The implemented allocator is a sensitivity-guided greedy upgrade sequence with exact-size checks, not a proof of the globally optimal knapsack solution. Combined recipes are measured, which remains useful evidence.

## Remaining source material and next steps

The ignored `models/repro/manifest.json` and `models/repro/data/data_manifest.json` are absent. Per-run records provide repository/revision identities, but those two small manifests and a tokenizer/input-hash verification would complete provenance more efficiently than requesting a large new export. Model weights and private Claude history are not needed.

Tomorrow: align ARC and prompt fixtures, map energy/memory scopes, preserve thermal and contamination flags, and freeze the joint matrix before collecting more data. Keep current native M4 case studies and the shared five-model reproduction as separate report panels. No GPU/SSH benchmark work was started by this review.

Inventory and file hashes: `inventory.json`, `source-manifest.json`, `shared_model_protocol_audit.csv` and `nf4_bpw_recomputed.csv`.
