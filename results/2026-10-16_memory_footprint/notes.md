## Peak memory footprint per model (2026-10-16)

`tools/energy_calib/footprint.py`, llama.cpp b11146, `-c 8192 -np 1 -ngl 99`. Workload: two different ~7.2–7.3K-token prompts, each followed by 256 generated tokens. Metric (D-033): `ri_lifetime_max_phys_footprint` from `proc_pid_rusage` V6, the kernel's lifetime maximum for the server process. Raw rows are in `footprint.json`, server logs are `server-*.log`.

| model | file | footprint, D-034 flags | footprint, as run (mmap) | RSS peak in the task runs |
|---|---|---|---|---|
| LFM2.5-2.6B | 1.59 GB | **2.12 GB** (1.97 GiB) | 0.43 GB | 2.09 GB |
| Granite-4.0-H-Micro | 1.86 GB | **2.48 GB** (2.31 GiB) | 0.72 GB | 5.30 GB |
| Qwen3.5-4B | 2.74 GB | **3.92 GB** (3.65 GiB) | 1.01 GB | 6.04 GB |
| Gemma 4 E2B | 3.35 GB | **4.00 GB** (3.73 GiB) | 0.30 GB | 4.82 GB |

- **D-034 flags:** `--load-mode none --cache-ram 0 --fit off -fa on -ctk f16 -ctv f16 --cache-reuse 0`.
- **File size underestimates the footprint by 0.5–1.2 GB.** The extra is the KV cache, compute buffers and runtime. Qwen3.5 adds the most (+1.17 GB), Gemma the least relative to its file (+0.65 GB).
- **mmap hides the weights.** With the campaigns' default loading, mmap'd weights aren't charged to `phys_footprint`, so it reads 0.3–1.0 GB. This confirms D-033: footprint must be measured with `--load-mode none`.
- **The campaign task runs held much more memory than needed.** Their RSS reached up to 6.0 GB (Qwen3.5) and 5.3 GB (Granite), because the server's default host prompt cache (`--cache-ram`, 8 GiB) grows across tasks. That extra is a runtime default, not the model. D-034's `--cache-ram 0` removes it; note that task energy was measured with the cache on.
- **4 GB budget.** Taking GB as 10⁹ bytes and Part C rule 6 (≥10% headroom, so ≤3.6 GB):
  - LFM2.5 (2.12) and Granite (2.48) fit;
  - Qwen3.5 (3.92) fits without headroom;
  - Gemma (4.00) sits on the limit.
  - With GiB, all four are under 4 GiB, but only LFM2.5 and Granite have 10% headroom. The budget unit is undecided (D-064).
- Not yet measured: the agent-task workload under the D-034 flags (energy may change without the prompt cache), and ANE/neural footprint (not used by llama.cpp Metal).
