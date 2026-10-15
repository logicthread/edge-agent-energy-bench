# Phase 0 gate: open questions (first asked 2026-09-28; updated 2026-10-03 after the scope change)

> **Answered 2026-10-04:** Q0 = MacBook Air M4, 16 GB. Q1 = deferred. Q2 = deferred. Q3 = the four-model roster (D-026) instead of the full panel. Q4 = M4 Air only (D-027). Q5–6 = deferred with their hardware. Q7 (meter) is still open. Q8 = probe on the host. Q10–13 = decide before Phase 2. See `DECISIONS.md` §J.

Phase 1 starts once these are answered and the PROPOSED entries in `DECISIONS.md` are approved. Recommendations are in [brackets].

**Settled by the user on 2026-10-03:** the testbench must be hardware-portable: consumer laptops and phones → gaming laptops → server GPUs later (D-003). The roster must span architectures (D-018).

## New (2026-10-03)
0. **Benchmark Mac:** the repo now lives on a MacBook Air. Is that the Phase 1 host, or the MacBook Pro M5 from the 09-28 session (D-001)? Give the chip, unified memory, macOS version and free disk. With 8 GiB unified memory only the 4 GiB budget is testable.
1. **Gaming laptop:** model, GPU (and its VRAM), CPU, RAM, and Windows or Linux? Can it run Linux (dual-boot or live USB) for vLLM and RAPL? (D-003b, D-006)
2. **Server GPUs (later):** is there access in sight (e.g. a university cluster)? Which cards? Is there root or a power reading from a PDU/BMC? This only changes the interface design now (D-005).
3. **Architecture roster** (D-019): approve the iso-size panel D-019b? [Yes]. Include the optional families? F5b Falcon-H1 [extended only]; F6 RWKV-7 [yes, after a 10-task tool-call screen]; F7 BitNet at 4K context [yes, labelled]; F9 Nemotron-Diffusion [optional / exploratory]; F10 Nemotron-3-Nano [server tier only].
4. **Scope for the course:** OK to target Phases 0 → 1 → 1B → part of 2 within the course and treat Phases 3–6 as follow-on? [Yes] (D-006)

## Carried over (09-28)
5. **Android phone:** model, SoC, RAM, Android version, rooted? AndroidWorld checkers need `adb root`; without it they must be rewritten (D-052).
6. **AMD laptop:** exact APU, and Windows or Linux? XDNA1 (Ryzen 7040/8040) has no NPU LLM path (D-024).
7. **External meter:** model, and does it log to a PC? For a Mac: USB-C or MagSafe charging? (An inline USB-C meter misses MagSafe.) A wall meter is needed for the gaming laptop anyway, because laptop dGPUs draw beyond USB-C PD limits. (D-036, D-003c)
8. **Disk:** check free space on the benchmark host. Phase 1 needs about 6–10 GB, Phase 2 another 60–100 GB (more with the D-019 panel).
9. **Mac energy probe:** IOReport + SMC as primary (no sudo), powermetrics as a sudo cross-check? [Yes] (D-035)
10. **Remaining roster items:** a Phi-4-mini/SmolLM3 slot [no; F2 covers dense]; LFM2-8B-A1B as a non-reasoning MoE control [optional]; Qwen VL slot Qwen3.5-4B [yes]; LFM2-24B curiosity [skip].
11. **τ-bench airline user simulator:** [skip for now; telecom solo mode] (D-051)
12. **Extra tricks T-1…T-7** (`DECISIONS.md` §F): [T-1, T-4, T-5, T-7 now; T-2 separate track in Phase 2; T-3 in Phase 3; T-6 optional].
13. **`mlx_lm.dynamic_quant`** as a labelled reference recipe? [Yes; DWQ stays banned] (D-039)

Approving the remaining PROPOSED decisions as a block (GiB units, pinned versions, greedy baseline, harness-rendered prompts, plug-in interfaces, budget ladders) unblocks Phase 1.
