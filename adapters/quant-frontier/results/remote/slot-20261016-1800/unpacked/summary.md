# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| falcon3-3b | bf16 | bf16 | 10.644 | 0 | 0.75 | 1.6575 | 0.45277 | True |
| falcon3-3b | nf4 | bf16 | 11.019 | 0.37446 | 0.75781 | 1.4944 | 0.71553 | True |
| gemma3-1b | bf16 | bf16 | 32.292 | 0 | 0.71875 | 1.1718 | 0.77581 | True |
| gemma3-1b | nf4 | bf16 | 39.041 | 6.7492 | 0.65625 | 1.3683 | 1.0345 | False |
| gemma3-1b-qat | bf16 | bf16 | 37.091 | 4.7991 | 0.67188 | 1.0954 | 0.69709 | True |
| gemma3-1b-qat | nf4 | bf16 | 40.059 | 7.7669 | 0.64062 | 1.424 | 1.022 | False |
| granite4-micro | bf16 | bf16 | 11.97 | 0 | 0.79688 | 1.971 | 0.57904 | True |
| granite4-micro | nf4 | bf16 | 12.527 | 0.55751 | 0.77344 | 2.0534 | 1.1135 | False |
| phi4-mini | bf16 | bf16 | 10.341 | 0 | 0.85938 | 2.1992 | 0.59723 | True |
| phi4-mini | nf4 | bf16 | 11.551 | 1.2096 | 0.82812 | 2.0382 | 0.86652 | True |
| qwen3-4b | bf16 | bf16 | 14.507 | 0 | 0.8125 | 2.5956 | 0.70891 | True |
| qwen3-4b | nf4 | bf16 | 15.636 | 1.1296 | 0.75 | 2.2542 | 1.0855 | True |
| smollm3-3b | bf16 | bf16 | 9.7827 | 0 | 0.79688 | 1.9594 | 0.53864 | True |
| smollm3-3b | nf4 | bf16 | 10.425 | 0.64274 | 0.71875 | 1.6211 | 0.90082 | True |

## Incomplete and unsupported configurations

