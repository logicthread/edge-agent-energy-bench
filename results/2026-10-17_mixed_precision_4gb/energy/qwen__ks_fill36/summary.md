# Scores: run 2026-10-17_mixed_precision_4gb/energy/qwen__ks_fill36

Device: Mac16,12 / Apple M4 / macOS-15.5-arm64-arm-64bit-Mach-O. Runtime: llama.cpp 0.5.0-dev (build 11146, commit 7fe450e19). Temperature 0.0, max 20 steps per task. No energy measured.

| Model | Track | Score | Easy | Medium | Hard | Failures | Avg steps | Decode tok/s (median) | Tokens in / out | Time (s) | Peak RSS (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen__ks_fill36 | study | **8/10** | 3/3 | 3/5 | 2/2 | wrong_outcome 2 | 4.5 | 17.8 | 54146 / 6783 | 405 | 3.822 |

## Per task

| Task | qwen__ks_fill36 |
|---|---|
| T01_march_invoices | pass |
| T02_sort_by_type | pass |
| T03_bill_amount | pass |
| T04_make_structure | pass |
| T05_photo_rename | pass |
| T06_action_items | pass |
| T07_latest_resume | fail: wrong_outcome |
| T08_count_invoices | fail: wrong_outcome |
| T09_cafe_receipts | pass |
| T10_dedupe_photos | pass |

## Failure details

- **qwen__ks_fill36 / T07_latest_resume** (wrong_outcome, end=stopped_without_finish, steps=7, malformed=0, tool errors=0): missing=['/Resume/resume_v4.docx']; unexpected=['/Resume/Archive/resume_v4.docx']
- **qwen__ks_fill36 / T08_count_invoices** (wrong_outcome, end=finish, steps=4, malformed=0, tool errors=0): answer=2.0 expected=3
