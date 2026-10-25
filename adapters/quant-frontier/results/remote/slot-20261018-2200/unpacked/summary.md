# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | bf16 | bf16 | 8.0254 | 0 | 0.79688 | 2.2197 | 0.59315 | True |
| smollm3-3b | nf4 | bf16 | 8.5111 | 0.48567 | 0.71875 | 2.2498 | 0.93562 | False |
| smollm3-3b | fp8_dynamic | bf16 | 8.0498 | 0.024373 | 0.8125 | 2.702 | 1.5054 | False |
| falcon3-3b | bf16 | bf16 | 7.7614 | 0 | 0.75 | 2.153 | 0.51976 | True |
| falcon3-3b | nf4 | bf16 | 8.079 | 0.3176 | 0.75781 | 1.8493 | 0.63843 | True |
| falcon3-3b | fp8_dynamic | bf16 | 7.8087 | 0.047352 | 0.75781 | 2.1109 | 1.044 | True |
| smollm3-3b | bf16 | bf16 | 9.7827 | 0 | 0.79688 | 1.922 | 0.52634 | True |
| smollm3-3b | nf4 | bf16 | 10.425 | 0.64274 | 0.71875 | 1.7231 | 0.88892 | True |
| smollm3-3b | int8 | bf16 | 9.8219 | 0.039232 | 0.80469 | 3.0911 | 2.1964 | False |
| smollm3-3b | fp8_dynamic | bf16 | 9.8109 | 0.028293 | 0.8125 | 2.2013 | 1.4159 | False |
| falcon3-3b | bf16 | bf16 | 10.644 | 0 | 0.75 | 1.8671 | 0.44982 | True |
| falcon3-3b | nf4 | bf16 | 11.019 | 0.37446 | 0.75781 | 1.6361 | 0.5942 | True |
| falcon3-3b | int8 | bf16 | 10.816 | 0.17173 | 0.75 | 3.0454 | 1.8345 | False |
| falcon3-3b | fp8_dynamic | bf16 | 10.817 | 0.17231 | 0.75781 | 1.8412 | 0.96552 | True |
| qwen3-4b | bf16 | bf16 | 14.507 | 0 | 0.8125 | 3.035 | 0.71543 | True |
| qwen3-4b | nf4 | bf16 | 15.636 | 1.1296 | 0.75 | 2.7903 | 1.0838 | True |
| qwen3-4b | int8 | bf16 | 14.686 | 0.17909 | 0.8125 | 4.9935 | 3.0526 | False |
| qwen3-4b | fp8_dynamic | bf16 | 14.69 | 0.18296 | 0.82031 | 2.9835 | 1.6723 | True |
| phi4-mini | bf16 | bf16 | 10.341 | 0 | 0.85938 | 2.7026 | 0.59732 | True |
| phi4-mini | nf4 | bf16 | 11.551 | 1.2096 | 0.82812 | 2.1973 | 0.76874 | True |
| phi4-mini | int8 | bf16 | 10.557 | 0.21621 | 0.84375 | 3.0061 | 1.511 | False |
| phi4-mini | fp8_dynamic | bf16 | 10.412 | 0.070842 | 0.85156 | 2.2994 | 1.1446 | True |
| granite4-micro | bf16 | bf16 | 11.97 | 0 | 0.79688 | 2.3654 | 0.57045 | True |
| granite4-micro | nf4 | bf16 | 12.527 | 0.55751 | 0.77344 | 2.2323 | 0.92922 | True |
| granite4-micro | int8 | bf16 | 11.885 | -0.084542 | 0.79688 | 4.7154 | 3.0183 | False |
| granite4-micro | fp8_dynamic | bf16 | 11.832 | -0.13769 | 0.80469 | 2.5141 | 1.4478 | True |
| gemma3-1b | bf16 | bf16 | 32.292 | 0 | 0.71875 | 1.3297 | 0.67509 | True |
| gemma3-1b | nf4 | bf16 | 39.041 | 6.7492 | 0.65625 | 1.6474 | 1.0135 | False |
| gemma3-1b | int8 | bf16 | 33.091 | 0.79908 | 0.67969 | 3.413 | 2.568 | False |
| gemma3-1b | fp8_dynamic | bf16 | 32.58 | 0.2886 | 0.71094 | 1.8181 | 1.3176 | False |
| gemma3-1b-qat | bf16 | bf16 | 37.091 | 4.7991 | 0.67188 | 1.2592 | 0.67943 | True |
| gemma3-1b-qat | nf4 | bf16 | 40.059 | 7.7669 | 0.64062 | 1.6186 | 1.0205 | False |
| gemma3-1b-qat | int8 | bf16 | 37.547 | 5.255 | 0.65625 | 3.4628 | 2.6428 | False |
| gemma3-1b-qat | fp8_dynamic | bf16 | 37.301 | 5.0095 | 0.66406 | 1.8287 | 1.3122 | False |
| smollm3-3b | bf16 | bf16 | 9.7827 | 0 | 0.79688 | 0.17668 | 0.99622 | False |
| smollm3-3b | nf4 | bf16 | 10.425 | 0.64274 | 0.71875 | 0.29143 | 1.4888 | False |
| falcon3-3b | bf16 | bf16 | 10.644 | 0 | 0.75 | 0.16207 | 0.85356 | False |
| falcon3-3b | nf4 | bf16 | 11.019 | 0.37446 | 0.75781 | 0.22733 | 1.0398 | False |
| smollm3-3b | bf16 | bf16 | 9.7827 | 0 | 0.79688 | 0.53717 | 0.68191 | False |
| smollm3-3b | nf4 | bf16 | 10.425 | 0.64274 | 0.71875 | 0.99412 | 1.2489 | False |
| falcon3-3b | bf16 | bf16 | 10.644 | 0 | 0.75 | 0.49744 | 0.54416 | False |
| falcon3-3b | nf4 | bf16 | 11.019 | 0.37446 | 0.75781 | 0.79264 | 0.83247 | False |

## Incomplete and unsupported configurations

