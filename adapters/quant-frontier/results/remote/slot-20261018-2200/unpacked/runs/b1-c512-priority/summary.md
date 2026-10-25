# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | bf16 | bf16 | 9.7827 | 0 | 0.79688 | 1.922 | 0.52634 | True |
| smollm3-3b | nf4 | bf16 | 10.425 | 0.64274 | 0.71875 | 1.7231 | 0.88892 | True |
| smollm3-3b | int8 | bf16 | 9.8219 | 0.039232 | 0.80469 | 3.0911 | 2.1964 | False |
| smollm3-3b | fp8_dynamic | bf16 | 9.8109 | 0.028293 | 0.8125 | 2.2013 | 1.4159 | False |
| falcon3-3b | bf16 | bf16 | 10.644 | 0 | 0.75 | 1.8671 | 0.44982 | True |
| falcon3-3b | nf4 | bf16 | 11.019 | 0.37446 | 0.75781 | 1.6361 | 0.5942 | True |
| falcon3-3b | int8 | bf16 | 10.816 | 0.17173 | 0.75 | 3.0454 | 1.8345 | False |
| falcon3-3b | fp8_dynamic | bf16 | 10.817 | 0.17231 | 0.75781 | 1.8412 | 0.96552 | True |

## Incomplete and unsupported configurations

