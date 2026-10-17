# Scores: run 2026-10-17_mixed_precision_4gb/energy/gemma__ple_q3k

Device: Mac16,12 / Apple M4 / macOS-15.5-arm64-arm-64bit-Mach-O. Runtime: llama.cpp 0.5.0-dev (build 11146, commit 7fe450e19). Temperature 0.0, max 20 steps per task. No energy measured.

| Model | Track | Score | Easy | Medium | Hard | Failures | Avg steps | Decode tok/s (median) | Tokens in / out | Time (s) | Peak RSS (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma__ple_q3k | study | **7/10** | 3/3 | 3/5 | 1/2 | wrong_outcome 3 | 7.1 | 43.7 | 57374 / 29489 | 672 | 2.793 |

## Per task

| Task | gemma__ple_q3k |
|---|---|
| T01_march_invoices | fail: wrong_outcome |
| T02_sort_by_type | pass |
| T03_bill_amount | pass |
| T04_make_structure | pass |
| T05_photo_rename | pass |
| T06_action_items | pass |
| T07_latest_resume | pass |
| T08_count_invoices | fail: wrong_outcome |
| T09_cafe_receipts | fail: wrong_outcome |
| T10_dedupe_photos | pass |

## Failure details

- **gemma__ple_q3k / T01_march_invoices** (wrong_outcome, end=finish, steps=9, malformed=0, tool errors=0): missing=['/Taxes/2026/2026-03-12_bluefin-telecom.pdf', '/Taxes/2026/2026-03-29_kite-cloud.pdf']; unexpected=['/Downloads/doc_88.pdf', '/Downloads/scan_0012.pdf']
- **gemma__ple_q3k / T08_count_invoices** (wrong_outcome, end=finish, steps=5, malformed=0, tool errors=0): answer=1.0 expected=3
- **gemma__ple_q3k / T09_cafe_receipts** (wrong_outcome, end=finish, steps=12, malformed=0, tool errors=0): missing=['/Downloads/brew_cafe_invoice.pdf']; unexpected=['/Expenses/Food/brew_cafe_invoice.pdf']
