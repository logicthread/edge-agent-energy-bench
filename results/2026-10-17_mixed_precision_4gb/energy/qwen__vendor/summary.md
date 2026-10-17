# Scores: run 2026-10-17_mixed_precision_4gb/energy/qwen__vendor

Device: Mac16,12 / Apple M4 / macOS-15.5-arm64-arm-64bit-Mach-O. Runtime: llama.cpp 0.5.0-dev (build 11146, commit 7fe450e19). Temperature 0.0, max 20 steps per task. No energy measured.

| Model | Track | Score | Easy | Medium | Hard | Failures | Avg steps | Decode tok/s (median) | Tokens in / out | Time (s) | Peak RSS (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen__vendor | community-PTQ | **7/10** | 3/3 | 2/5 | 2/2 | wrong_outcome 2, step_limit 1 | 5.5 | 19.5 | 77686 / 7640 | 427 | 4.518 |

## Per task

| Task | qwen__vendor |
|---|---|
| T01_march_invoices | pass |
| T02_sort_by_type | pass |
| T03_bill_amount | pass |
| T04_make_structure | pass |
| T05_photo_rename | pass |
| T06_action_items | pass |
| T07_latest_resume | fail: step_limit |
| T08_count_invoices | fail: wrong_outcome |
| T09_cafe_receipts | fail: wrong_outcome |
| T10_dedupe_photos | pass |

## Failure details

- **qwen__vendor / T07_latest_resume** (step_limit, end=step_limit, steps=20, malformed=0, tool errors=8): missing=['/Resume/cover_letter.docx', '/Resume/resume_v4.docx']; unexpected=['/Resume/Archive/cover_letter.docx', '/Resume/Archive/resume_v4.docx']
- **qwen__vendor / T08_count_invoices** (wrong_outcome, end=finish, steps=4, malformed=0, tool errors=0): answer=2.0 expected=3
- **qwen__vendor / T09_cafe_receipts** (wrong_outcome, end=stopped_without_finish, steps=6, malformed=0, tool errors=0): missing=['/Downloads/r_0918.pdf']; unexpected=['/Expenses/Food/r_0918.pdf']
