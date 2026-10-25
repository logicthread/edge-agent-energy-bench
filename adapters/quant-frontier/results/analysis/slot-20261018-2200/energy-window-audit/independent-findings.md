# Independent whole-request validation findings

The archive contains eight complete configurations and 24 eligible blocks. Its 66 payload files and manifest pass CRC, archive SHA256, member SHA256, extraction equality, and no-extra-file checks. Original job specifications, source-run signature, and deployed helper hash also match their frozen provenance.

## Measurement checks

- All 270 requests produced exactly the original generated-token hashes: 17,280 output tokens in total.
- Blocks lasted 5.315–22.265 seconds. Falcon bf16 required two complete ten-prompt cycles per block; every other configuration required one.
- All blocks and loaded configurations retained process isolation. Recorded peaks were 3.25–6.56 GiB, below 12 GiB; temperatures ranged from 37–70°C.
- Guardian cleanup, worker exit, and the CPU parent's subsequent strict GPU-idle check succeeded.
- Outer energy exceeded summed inner whole-request energy by 0–2.953% per block. These differences include counter boundaries and the outer window's additional host/I/O/idle gaps.

## Whole-request recipe comparisons

Ratios below compare descriptive means of the three blocks from each loaded configuration with that model's bf16 mean.

| Recipe | Smol whole-request energy change | Falcon whole-request energy change |
|---|---:|---:|
| NF4 | −8.95% | −16.12% |
| FP8 dynamic | +13.72% | +0.71% |
| INT8 | +58.69% | +55.56% |

The NF4 whole-request savings persist in these longer windows. Falcon's FP8 difference is small and does not establish an energy advantage. Configuration mean outer rates differ from the original primary whole-request rates by −3.09% to +2.88%; individual blocks range from −3.35% to +4.03%. For Falcon NF4 specifically, the outer rate changes +1.80%, and the summed inner whole-request rate changes +0.79%.

These measurements support whole-request stability while the separate audit shows that prefill/decode allocation can move substantially. They do **not** validate phase-separated decode energy, calibrate NVML externally, or replace the decode frontier. Three adjacent blocks share one model load; reported ranges describe that load and do not estimate independent reload uncertainty. Fixed recipe order, temperatures, separate execution times, and outer-window I/O remain limitations.

Machine-readable checks and full block measurements are in `independent-verification.json` and `whole-request-audit.json`. `whole-request-audit.csv` and `whole-request-audit.md` provide tabular views.
