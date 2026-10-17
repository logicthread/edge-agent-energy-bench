# Scores: run 2026-10-17_mixed_precision_4gb/energy/gemma__ple_q4k

Device: Mac16,12 / Apple M4 / macOS-15.5-arm64-arm-64bit-Mach-O. Runtime: llama.cpp 0.5.0-dev (build 11146, commit 7fe450e19). Temperature 0.0, max 20 steps per task. No energy measured.

| Model | Track | Score | Easy | Medium | Hard | Failures | Avg steps | Decode tok/s (median) | Tokens in / out | Time (s) | Peak RSS (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma__ple_q4k | study | **7/10** | 3/3 | 4/5 | 0/2 | wrong_outcome 3 | 7.0 | 43.5 | 55641 / 27227 | 631 | 2.426 |

## Per task

| Task | gemma__ple_q4k |
|---|---|
| T01_march_invoices | fail: wrong_outcome |
| T02_sort_by_type | pass |
| T03_bill_amount | pass |
| T04_make_structure | pass |
| T05_photo_rename | pass |
| T06_action_items | pass |
| T07_latest_resume | pass |
| T08_count_invoices | pass |
| T09_cafe_receipts | fail: wrong_outcome |
| T10_dedupe_photos | fail: wrong_outcome |

## Failure details

- **gemma__ple_q4k / T01_march_invoices** (wrong_outcome, end=finish, steps=9, malformed=0, tool errors=0): missing=['/Taxes/2026/2026-03-12_bluefin-telecom.pdf']; unexpected=['/Downloads/scan_0012.pdf']
- **gemma__ple_q4k / T09_cafe_receipts** (wrong_outcome, end=finish, steps=10, malformed=0, tool errors=0): missing=['/Downloads/brew_cafe_invoice.pdf', '/Expenses/Food/r_0925.pdf']; unexpected=['/Downloads/r_0925.pdf', '/Expenses/Food/brew_cafe_invoice.pdf']
- **gemma__ple_q4k / T10_dedupe_photos** (wrong_outcome, end=finish, steps=10, malformed=0, tool errors=0): missing=['/Pictures/Duplicates/goa_sunset (1).jpg']; unexpected=['/Pictures/goa_sunset (1).jpg']
