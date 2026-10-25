# Server session log

## Allocation (operator fills before GPU work)

- Start UTC: 2026-10-16 12:30 (18:00 IST), confirmed booking
- End UTC: 2026-10-16 14:30 (20:00 IST), confirmed booking
- GPU controller cutoff: 19:50 IST; ZIP return target before 19:58 IST
- Assigned physical GPU index: 0 (only GPU; UUID recorded in device.json)
- VRAM: 48,935 MiB physical; enforce a self-imposed 12 GiB cap. Administrative cap unknown; no quota advertised in readable server policy/environment.
- Scheduler: team05 booked exclusively until 20:00 IST; all team processes killed at slot end. No other GPU compute processes at initial probe.
- Selected wheel flavor: cu128
- Host: team05@10.4.25.63; x86_64; glibc 2.39; driver 595.84; RTX PRO 5000 Blackwell, compute capability 12.0
- Sudo: password checked; account is not allowed to run sudo. User-space deployment only.
- Nsight: Systems 2026.1.3 and Compute 2026.2.1 installed. RmProfilingAdminOnly=0; process-tree CPU profiling available, system-wide CPU profiling unavailable.

## Execution

Authenticated during the authorized allocation. Deployed portable Python, CUDA 12.8 wheels, code, evaluation data, and all seven model snapshots. Streaming transfers overlapped one GPU consumer. All fourteen main bf16/NF4 configurations completed. The coordinator exited normally and returned a verified 64 MB primary ZIP at 19:30 IST.

With the controller stopped and GPU empty, deployed the corrected profiler with independent deadlines, owned-process cleanup and NVML cleanup verification. Completed a separate quiet SmolLM3 bf16/NF4/dynamic-FP8 comparison and all three automatic Compute captures. Final Systems repairs were bounded and serialized after supplemental profiling. Final coverage, checksums and gaps are recorded in `FINAL_REPORT.md` and `run-audit.json`.

Local checks: 83 tests passed before final reporting refinements; Ruff formatting and lint passed. Original AGENTS.md retained unchanged. Measured source snapshots are preserved separately for the main and supplemental experiments.

Record deployment selection and timestamps, exact smoke/pilot commands and run directories, observed counter availability/resolution/isolation, actual memory, failures, and any retry decisions here. Copy this file with raw results before the allocation ends.

## Next session

Read `LIVE_SESSION.md`, `FINAL_REPORT.md`, `SERVER_HANDOFF.md`, and `SLOT_RUNBOOK.md`. Verify a new allocation before GPU work. Existing session measurements are complete: use a fresh result directory and reuse `artifacts/slot-20261016-1800/manifest.json`. Do not restart today's dated launcher in another allocation or overwrite existing profiles.
