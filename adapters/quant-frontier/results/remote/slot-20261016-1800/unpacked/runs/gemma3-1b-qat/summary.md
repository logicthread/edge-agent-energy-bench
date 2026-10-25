# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| gemma3-1b-qat | bf16 | — | 37.091 | — | 0.67188 | 1.0954 | 0.69709 | False |
| gemma3-1b-qat | nf4 | — | 40.059 | — | 0.64062 | 1.424 | 1.022 | False |

## Incomplete and unsupported configurations

