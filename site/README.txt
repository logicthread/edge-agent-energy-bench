PROJECT BLOG — GITHUB PAGES

This is a buildless static site. The article and charts require no dependencies
or external fonts/CDNs. Embedded presentations are hosted on Google Drive.

PREVIEW
From the unified repository root:
  python3 -m http.server 8765 --bind 127.0.0.1 --directory site
Open http://127.0.0.1:8765/ in your browser. Opening site/index.html directly
also works because the chart data is included as a local JavaScript file.

PRESENTATION LINKS
All three presentations are embedded in expandable viewers, with direct links
for fallback. The user-supplied sharing URLs and derived preview URLs live in:
  site/assets/data/project.json -> presentations -> url / embedUrl
Regeneration preserves both URL fields. The Drive files should be shared with
"Anyone with the link" if anonymous readers need access. The site cannot change
Google Drive file permissions.

SOURCE AND DATA
The page follows Final.pptx. A note-free copy is provided under
assets/slides/Final.pptx. Main tables are transcribed into project.json and CSVs.
The committed LFM analysis and Qwen reference supply supplementary task-level
median and p90 values. Historical energy protocols are not pooled.
The supplied final results are treated as measurements, per the operator's
clarification; removed presenter notes are not used to classify them.

REBUILD DATA
Use a Python environment with python-pptx, e.g. the existing parent .venv:
  /home/doink/pai/.venv/bin/python scripts/build_project_blog.py
This uses site/assets/slides/Final.pptx and committed result files. It does not
run benchmarks, download models or install dependencies.

HOST ON GITHUB PAGES
1. Open https://github.com/logicthread/edge-agent-energy-bench/settings/pages
2. Under Build and deployment, set Source to GitHub Actions.
3. If the github-pages environment restricts branches, allow
   integration/m4-rtx-unified under Settings -> Environments -> github-pages.
4. Open Actions, select the latest "Publish project blog to GitHub Pages" run,
   and choose Re-run all jobs if the first attempt ran before Pages was enabled.
5. Once the deployment succeeds, GitHub displays the live URL in Settings ->
   Pages and in the deployment job. It is expected to be:
   https://logicthread.github.io/edge-agent-energy-bench/

The workflow deploys ONLY site/, from integration/m4-rtx-unified when site files
change. GitHub Actions must be enabled. workflow_dispatch is also provided; the
manual Run workflow button requires the workflow to exist on the default branch.
If that button is absent, re-run the push-triggered run instead.

GitHub Free supports Pages in public repositories; private-repository Pages
requires a supported paid plan. Do not make the repository public merely to
resolve a plan limitation without reviewing that decision.

Official setup guide:
https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages
