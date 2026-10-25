# Frozen measurement and analysis code

`scripts/` contains the exact final postprocessing scripts. `source-archives/` preserves both code versions used by the measurement campaigns; `manifest.json` records source paths and SHA256 digests. These archives contain code, not model weights.

The report itself rebuilds from its parent directory with `latexmk -pdf report.tex`, independently of this folder or raw data. To rerun analysis, create a separate workspace, extract `slot-20261018-measured-code.tar.gz` there, copy these final scripts into its `scripts/`, install the included analysis requirements and the archived project, and point `analyze_next_session.py --session` at the unchanged raw archive extraction. The original acquisition sources are frozen evidence; replacing them is unnecessary for postprocessing. The matched-batch archive is a distinct source version, not an interchangeable quality baseline. Raw measurements, model weights and credentials are not included here.
