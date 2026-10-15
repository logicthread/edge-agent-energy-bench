# Scores: run 2026-10-16_ac_campaign_bright0/A2_cool_tasks

Device: Mac16,12 / Apple M4 / macOS-15.5-arm64-arm-64bit-Mach-O. Runtime: llama.cpp 0.5.0-dev (build 11146, commit 7fe450e19). Temperature 0.0, max 20 steps per task. No energy measured.

| Model | Track | Score | Easy | Medium | Hard | Failures | Avg steps | Decode tok/s (median) | Tokens in / out | Time (s) | Peak RSS (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lfm2.5-2.6b-qad-q4_0 | vendor-QAT/QAD | **21/30** | 9/9 | 9/15 | 3/6 | wrong_outcome 9 | 4.8 | 43.8 | 130752 / 41982 | 1046 | 1.941 |
| granite-4.0-h-micro-q4_0 | vendor-PTQ | **12/30** | 9/9 | 3/15 | 0/6 | wrong_outcome 18 | 4.3 | 32.3 | 116283 / 5415 | 209 | 4.898 |
| qwen3.5-4b-q4_k_m | community-PTQ | **21/30** | 9/9 | 6/15 | 6/6 | wrong_outcome 6, step_limit 3 | 5.5 | 20.2 | 233058 / 22920 | 1271 | 5.626 |
| gemma-4-e2b-it-qat-q4_0 | vendor-QAT/QAD | **18/30** | 9/9 | 9/15 | 0/6 | wrong_outcome 12 | 6.9 | 44.0 | 161841 / 80757 | 1982 | 4.436 |

## Per task

| Task | lfm2.5-2.6b-qad-q4_0 | granite-4.0-h-micro-q4_0 | qwen3.5-4b-q4_k_m | gemma-4-e2b-it-qat-q4_0 |
|---|---|---|---|---|
| T01_march_invoices | 0/3 | 0/3 | 3/3 | 0/3 |
| T02_sort_by_type | 3/3 | 3/3 | 3/3 | 3/3 |
| T03_bill_amount | 3/3 | 3/3 | 3/3 | 3/3 |
| T04_make_structure | 3/3 | 3/3 | 3/3 | 3/3 |
| T05_photo_rename | 0/3 | 0/3 | 3/3 | 3/3 |
| T06_action_items | 3/3 | 3/3 | 3/3 | 3/3 |
| T07_latest_resume | 3/3 | 0/3 | 0/3 | 3/3 |
| T08_count_invoices | 0/3 | 0/3 | 0/3 | 0/3 |
| T09_cafe_receipts | 3/3 | 0/3 | 0/3 | 0/3 |
| T10_dedupe_photos | 3/3 | 0/3 | 3/3 | 0/3 |

## Failure details

- **lfm2.5-2.6b-qad-q4_0 / T01_march_invoices** (wrong_outcome, end=stopped_without_finish, steps=9, malformed=0, tool errors=3): missing=['/Taxes/2026/2026-03-12_bluefin-telecom.pdf']; unexpected=['/Downloads/scan_0012.pdf']
- **lfm2.5-2.6b-qad-q4_0 / T05_photo_rename** (wrong_outcome, end=stopped_without_finish, steps=6, malformed=0, tool errors=0): missing=['/Camera/2025-12-31_235959.jpg', '/Camera/2026-03-14_101500.jpg', '/Camera/2026-04-02_183012.jpg']; unexpected=['/Camera/20251231_235959.jpg', '/Camera/20260314_101500.jpg', '/Camera/20260402_183012.jpg']
- **lfm2.5-2.6b-qad-q4_0 / T08_count_invoices** (wrong_outcome, end=stopped_without_finish, steps=4, malformed=0, tool errors=0): answer=2.0 expected=3
- **lfm2.5-2.6b-qad-q4_0 / T01_march_invoices** (wrong_outcome, end=stopped_without_finish, steps=9, malformed=0, tool errors=3): missing=['/Taxes/2026/2026-03-12_bluefin-telecom.pdf']; unexpected=['/Downloads/scan_0012.pdf']
- **lfm2.5-2.6b-qad-q4_0 / T05_photo_rename** (wrong_outcome, end=stopped_without_finish, steps=6, malformed=0, tool errors=0): missing=['/Camera/2025-12-31_235959.jpg', '/Camera/2026-03-14_101500.jpg', '/Camera/2026-04-02_183012.jpg']; unexpected=['/Camera/20251231_235959.jpg', '/Camera/20260314_101500.jpg', '/Camera/20260402_183012.jpg']
- **lfm2.5-2.6b-qad-q4_0 / T08_count_invoices** (wrong_outcome, end=stopped_without_finish, steps=4, malformed=0, tool errors=0): answer=2.0 expected=3
- **lfm2.5-2.6b-qad-q4_0 / T01_march_invoices** (wrong_outcome, end=stopped_without_finish, steps=9, malformed=0, tool errors=3): missing=['/Taxes/2026/2026-03-12_bluefin-telecom.pdf']; unexpected=['/Downloads/scan_0012.pdf']
- **lfm2.5-2.6b-qad-q4_0 / T05_photo_rename** (wrong_outcome, end=stopped_without_finish, steps=6, malformed=0, tool errors=0): missing=['/Camera/2025-12-31_235959.jpg', '/Camera/2026-03-14_101500.jpg', '/Camera/2026-04-02_183012.jpg']; unexpected=['/Camera/20251231_235959.jpg', '/Camera/20260314_101500.jpg', '/Camera/20260402_183012.jpg']
- **lfm2.5-2.6b-qad-q4_0 / T08_count_invoices** (wrong_outcome, end=stopped_without_finish, steps=4, malformed=0, tool errors=0): answer=2.0 expected=3
- **granite-4.0-h-micro-q4_0 / T01_march_invoices** (wrong_outcome, end=stopped_without_finish, steps=4, malformed=0, tool errors=3): missing=['/Downloads/invoice_acme_2026-02-11.pdf', '/Downloads/receipt_brew_2026-03-15.pdf', '/Taxes/2026/2026-03-04_acme-corp.pdf', '/Taxes/2026/2026-03-12_bluefin-telecom.pdf', '/Taxes/2026/2026-03-21_zenith-office-supplies.pdf', '/Taxes/2026/2026-03-29_kite-cloud.pdf']; unexpected=['/Downloads/In
- **granite-4.0-h-micro-q4_0 / T05_photo_rename** (wrong_outcome, end=stopped_without_finish, steps=3, malformed=0, tool errors=0): missing=['/Camera/2025-12-31_235959.jpg', '/Camera/2026-04-02_183012.jpg']; unexpected=['/Camera/IMG_20251231_235959.jpg', '/Camera/IMG_20260314_101500.jpg', '/Camera/IMG_20260402_183012.jpg']; changed=['/Camera/2026-03-14_101500.jpg']
- **granite-4.0-h-micro-q4_0 / T07_latest_resume** (wrong_outcome, end=finish, steps=7, malformed=0, tool errors=0): missing=['/Resume/resume_v4.docx']; unexpected=['/Resume/Archive/resume_v4.docx']
- **granite-4.0-h-micro-q4_0 / T08_count_invoices** (wrong_outcome, end=finish, steps=3, malformed=0, tool errors=0): answer=1.0 expected=3
- **granite-4.0-h-micro-q4_0 / T09_cafe_receipts** (wrong_outcome, end=stopped_without_finish, steps=7, malformed=0, tool errors=0): missing=['/Downloads/r_0918.pdf']; unexpected=['/Expenses/Food/r_0918.pdf']
- **granite-4.0-h-micro-q4_0 / T10_dedupe_photos** (wrong_outcome, end=stopped_without_finish, steps=9, malformed=0, tool errors=0): missing=['/Pictures/Duplicates/IMG_fort_backup.jpg', '/Pictures/Duplicates/goa_sunset (1).jpg', '/Pictures/Duplicates/goa_sunset copy.jpg']; unexpected=['/Pictures/IMG_fort_backup.jpg', '/Pictures/goa_sunset (1).jpg', '/Pictures/goa_sunset copy.jpg']
- **granite-4.0-h-micro-q4_0 / T01_march_invoices** (wrong_outcome, end=stopped_without_finish, steps=4, malformed=0, tool errors=3): missing=['/Downloads/invoice_acme_2026-02-11.pdf', '/Downloads/receipt_brew_2026-03-15.pdf', '/Taxes/2026/2026-03-04_acme-corp.pdf', '/Taxes/2026/2026-03-12_bluefin-telecom.pdf', '/Taxes/2026/2026-03-21_zenith-office-supplies.pdf', '/Taxes/2026/2026-03-29_kite-cloud.pdf']; unexpected=['/Downloads/In
- **granite-4.0-h-micro-q4_0 / T05_photo_rename** (wrong_outcome, end=stopped_without_finish, steps=3, malformed=0, tool errors=0): missing=['/Camera/2025-12-31_235959.jpg', '/Camera/2026-04-02_183012.jpg']; unexpected=['/Camera/IMG_20251231_235959.jpg', '/Camera/IMG_20260314_101500.jpg', '/Camera/IMG_20260402_183012.jpg']; changed=['/Camera/2026-03-14_101500.jpg']
- **granite-4.0-h-micro-q4_0 / T07_latest_resume** (wrong_outcome, end=finish, steps=7, malformed=0, tool errors=0): missing=['/Resume/resume_v4.docx']; unexpected=['/Resume/Archive/resume_v4.docx']
- **granite-4.0-h-micro-q4_0 / T08_count_invoices** (wrong_outcome, end=finish, steps=3, malformed=0, tool errors=0): answer=1.0 expected=3
- **granite-4.0-h-micro-q4_0 / T09_cafe_receipts** (wrong_outcome, end=stopped_without_finish, steps=7, malformed=0, tool errors=0): missing=['/Downloads/r_0918.pdf']; unexpected=['/Expenses/Food/r_0918.pdf']
- **granite-4.0-h-micro-q4_0 / T10_dedupe_photos** (wrong_outcome, end=stopped_without_finish, steps=9, malformed=0, tool errors=0): missing=['/Pictures/Duplicates/IMG_fort_backup.jpg', '/Pictures/Duplicates/goa_sunset (1).jpg', '/Pictures/Duplicates/goa_sunset copy.jpg']; unexpected=['/Pictures/IMG_fort_backup.jpg', '/Pictures/goa_sunset (1).jpg', '/Pictures/goa_sunset copy.jpg']
- **granite-4.0-h-micro-q4_0 / T01_march_invoices** (wrong_outcome, end=stopped_without_finish, steps=4, malformed=0, tool errors=3): missing=['/Downloads/invoice_acme_2026-02-11.pdf', '/Downloads/receipt_brew_2026-03-15.pdf', '/Taxes/2026/2026-03-04_acme-corp.pdf', '/Taxes/2026/2026-03-12_bluefin-telecom.pdf', '/Taxes/2026/2026-03-21_zenith-office-supplies.pdf', '/Taxes/2026/2026-03-29_kite-cloud.pdf']; unexpected=['/Downloads/In
- **granite-4.0-h-micro-q4_0 / T05_photo_rename** (wrong_outcome, end=stopped_without_finish, steps=3, malformed=0, tool errors=0): missing=['/Camera/2025-12-31_235959.jpg', '/Camera/2026-04-02_183012.jpg']; unexpected=['/Camera/IMG_20251231_235959.jpg', '/Camera/IMG_20260314_101500.jpg', '/Camera/IMG_20260402_183012.jpg']; changed=['/Camera/2026-03-14_101500.jpg']
- **granite-4.0-h-micro-q4_0 / T07_latest_resume** (wrong_outcome, end=finish, steps=7, malformed=0, tool errors=0): missing=['/Resume/resume_v4.docx']; unexpected=['/Resume/Archive/resume_v4.docx']
- **granite-4.0-h-micro-q4_0 / T08_count_invoices** (wrong_outcome, end=finish, steps=3, malformed=0, tool errors=0): answer=1.0 expected=3
- **granite-4.0-h-micro-q4_0 / T09_cafe_receipts** (wrong_outcome, end=stopped_without_finish, steps=7, malformed=0, tool errors=0): missing=['/Downloads/r_0918.pdf']; unexpected=['/Expenses/Food/r_0918.pdf']
- **granite-4.0-h-micro-q4_0 / T10_dedupe_photos** (wrong_outcome, end=stopped_without_finish, steps=9, malformed=0, tool errors=0): missing=['/Pictures/Duplicates/IMG_fort_backup.jpg', '/Pictures/Duplicates/goa_sunset (1).jpg', '/Pictures/Duplicates/goa_sunset copy.jpg']; unexpected=['/Pictures/IMG_fort_backup.jpg', '/Pictures/goa_sunset (1).jpg', '/Pictures/goa_sunset copy.jpg']
- **qwen3.5-4b-q4_k_m / T07_latest_resume** (step_limit, end=step_limit, steps=20, malformed=0, tool errors=8): missing=['/Resume/cover_letter.docx', '/Resume/resume_v4.docx']; unexpected=['/Resume/Archive/cover_letter.docx', '/Resume/Archive/resume_v4.docx']
- **qwen3.5-4b-q4_k_m / T08_count_invoices** (wrong_outcome, end=finish, steps=4, malformed=0, tool errors=0): answer=2.0 expected=3
- **qwen3.5-4b-q4_k_m / T09_cafe_receipts** (wrong_outcome, end=stopped_without_finish, steps=6, malformed=0, tool errors=0): missing=['/Downloads/r_0918.pdf']; unexpected=['/Expenses/Food/r_0918.pdf']
- **qwen3.5-4b-q4_k_m / T07_latest_resume** (step_limit, end=step_limit, steps=20, malformed=0, tool errors=8): missing=['/Resume/cover_letter.docx', '/Resume/resume_v4.docx']; unexpected=['/Resume/Archive/cover_letter.docx', '/Resume/Archive/resume_v4.docx']
- **qwen3.5-4b-q4_k_m / T08_count_invoices** (wrong_outcome, end=finish, steps=4, malformed=0, tool errors=0): answer=2.0 expected=3
- **qwen3.5-4b-q4_k_m / T09_cafe_receipts** (wrong_outcome, end=stopped_without_finish, steps=6, malformed=0, tool errors=0): missing=['/Downloads/r_0918.pdf']; unexpected=['/Expenses/Food/r_0918.pdf']
- **qwen3.5-4b-q4_k_m / T07_latest_resume** (step_limit, end=step_limit, steps=20, malformed=0, tool errors=8): missing=['/Resume/cover_letter.docx', '/Resume/resume_v4.docx']; unexpected=['/Resume/Archive/cover_letter.docx', '/Resume/Archive/resume_v4.docx']
- **qwen3.5-4b-q4_k_m / T08_count_invoices** (wrong_outcome, end=finish, steps=4, malformed=0, tool errors=0): answer=2.0 expected=3
- **qwen3.5-4b-q4_k_m / T09_cafe_receipts** (wrong_outcome, end=stopped_without_finish, steps=6, malformed=0, tool errors=0): missing=['/Downloads/r_0918.pdf']; unexpected=['/Expenses/Food/r_0918.pdf']
- **gemma-4-e2b-it-qat-q4_0 / T01_march_invoices** (wrong_outcome, end=finish, steps=6, malformed=0, tool errors=0): missing=['/Taxes/2026/2026-03-04_acme-corp.pdf', '/Taxes/2026/2026-03-12_bluefin-telecom.pdf', '/Taxes/2026/2026-03-29_kite-cloud.pdf']; unexpected=['/Downloads/doc_88.pdf', '/Downloads/invoice_acme_2026-03-04.pdf', '/Downloads/scan_0012.pdf']
- **gemma-4-e2b-it-qat-q4_0 / T08_count_invoices** (wrong_outcome, end=finish, steps=8, malformed=0, tool errors=0): answer=2.0 expected=3
- **gemma-4-e2b-it-qat-q4_0 / T09_cafe_receipts** (wrong_outcome, end=finish, steps=11, malformed=0, tool errors=0): missing=['/Downloads/brew_cafe_invoice.pdf', '/Expenses/Food/r_0925.pdf']; unexpected=['/Downloads/r_0925.pdf', '/Expenses/Food/brew_cafe_invoice.pdf']
- **gemma-4-e2b-it-qat-q4_0 / T10_dedupe_photos** (wrong_outcome, end=finish, steps=10, malformed=0, tool errors=0): missing=['/Pictures/Duplicates/goa_sunset (1).jpg']; unexpected=['/Pictures/goa_sunset (1).jpg']
- **gemma-4-e2b-it-qat-q4_0 / T01_march_invoices** (wrong_outcome, end=finish, steps=6, malformed=0, tool errors=0): missing=['/Taxes/2026/2026-03-04_acme-corp.pdf', '/Taxes/2026/2026-03-12_bluefin-telecom.pdf', '/Taxes/2026/2026-03-29_kite-cloud.pdf']; unexpected=['/Downloads/doc_88.pdf', '/Downloads/invoice_acme_2026-03-04.pdf', '/Downloads/scan_0012.pdf']
- **gemma-4-e2b-it-qat-q4_0 / T08_count_invoices** (wrong_outcome, end=finish, steps=8, malformed=0, tool errors=0): answer=2.0 expected=3
- **gemma-4-e2b-it-qat-q4_0 / T09_cafe_receipts** (wrong_outcome, end=finish, steps=11, malformed=0, tool errors=0): missing=['/Downloads/brew_cafe_invoice.pdf', '/Expenses/Food/r_0925.pdf']; unexpected=['/Downloads/r_0925.pdf', '/Expenses/Food/brew_cafe_invoice.pdf']
- **gemma-4-e2b-it-qat-q4_0 / T10_dedupe_photos** (wrong_outcome, end=finish, steps=10, malformed=0, tool errors=0): missing=['/Pictures/Duplicates/goa_sunset (1).jpg']; unexpected=['/Pictures/goa_sunset (1).jpg']
- **gemma-4-e2b-it-qat-q4_0 / T01_march_invoices** (wrong_outcome, end=finish, steps=6, malformed=0, tool errors=0): missing=['/Taxes/2026/2026-03-04_acme-corp.pdf', '/Taxes/2026/2026-03-12_bluefin-telecom.pdf', '/Taxes/2026/2026-03-29_kite-cloud.pdf']; unexpected=['/Downloads/doc_88.pdf', '/Downloads/invoice_acme_2026-03-04.pdf', '/Downloads/scan_0012.pdf']
- **gemma-4-e2b-it-qat-q4_0 / T08_count_invoices** (wrong_outcome, end=finish, steps=8, malformed=0, tool errors=0): answer=2.0 expected=3
- **gemma-4-e2b-it-qat-q4_0 / T09_cafe_receipts** (wrong_outcome, end=finish, steps=11, malformed=0, tool errors=0): missing=['/Downloads/brew_cafe_invoice.pdf', '/Expenses/Food/r_0925.pdf']; unexpected=['/Downloads/r_0925.pdf', '/Expenses/Food/brew_cafe_invoice.pdf']
- **gemma-4-e2b-it-qat-q4_0 / T10_dedupe_photos** (wrong_outcome, end=finish, steps=10, malformed=0, tool errors=0): missing=['/Pictures/Duplicates/goa_sunset (1).jpg']; unexpected=['/Pictures/goa_sunset (1).jpg']
