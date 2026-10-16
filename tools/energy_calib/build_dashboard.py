#!/usr/bin/env python3
"""Build the team dashboard: one self-contained HTML file, openable offline from the repo.

usage: .venv/bin/python tools/energy_calib/build_dashboard.py      -> docs/dashboard/index.html

Inputs:
  results/2026-10-15_ac_campaign, results/2026-10-16_ac_campaign_bright0   (via dashboard_data.build())
  docs/dashboard/progress.json, docs/dashboard/decisions.json             (hand-maintained status tables)
  docs/dashboard/page.html                                                (markup, styles, chart code)
  docs/dashboard/vendor/d3.v7.9.0.min.js                                  (d3, vendored)
The page code was written against a small `dash` API (data, calc, onData, colors, setLink); a local shim
below provides it from the embedded datasets. Re-run after any new campaign and commit the output.
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DASH = os.path.join(ROOT, "docs", "dashboard")
sys.path.insert(0, HERE)
import dashboard_data  # noqa: E402

TOKENS = """
:root {
  --color-bg: #f4f4f1; --color-panel: #fcfcfb; --color-fg: #0b0b0b; --color-fg-muted: #52514e;
  --color-border-line: #e2e1dc; --color-ok: #0a7a0a; --color-warn: #8f5f00; --color-bad: #b8302e;
  --cds-chart-grid: #ecebe6; --cds-chart-axis: #bab8b0; --cds-chart-reference: #858379; --cds-chart-muted: #b3b1a9;
  --cds-surface-popover: #ffffff; --cds-border: #d6d4cd; --cds-shadow-popover: 0 4px 16px rgba(20, 20, 10, .12);
  --cds-text-secondary: #52514e;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #4a3aa7; --s5: #eda100; --s6: #e87ba4; --s7: #008300; --s8: #e34948;
  --font-anthropic-sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
  --font-anthropic-serif: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
  --cds-font-size-caption: .8125rem; --cds-font-size-body: .9375rem; --cds-font-size-heading: 1.125rem; --cds-font-size-title: 2rem;
  --cds-font-weight-medium: 600;
  --cds-gap-xs: .25rem; --cds-gap-sm: .5rem; --cds-gap-md: 1rem; --cds-gap-lg: 1.5rem; --cds-gap-xl: 2.5rem;
  --cds-pad-xs: .25rem; --cds-pad-sm: .5rem; --cds-pad-md: .75rem; --cds-pad-lg: 1rem;
  --cds-radius: 8px; --cds-dur-slow: 300ms;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { DARK } }
:root[data-theme="dark"] { DARK }
html, body { margin: 0; }
body { background: var(--color-bg); color: var(--color-fg); font-family: var(--font-anthropic-sans); font-size: var(--cds-font-size-body); }
#dash-root { padding-block: 2rem 3rem; padding-inline: clamp(16px, 4vw, 48px); }
.eb-foot { max-width: 82rem; margin: var(--cds-gap-xl) auto 0; color: var(--color-fg-muted); font-size: var(--cds-font-size-caption); line-height: 1.5; }
.eb-foot code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
"""
DARK = """--color-bg: #121211; --color-panel: #1a1a19; --color-fg: #f5f5f3; --color-fg-muted: #b9b8ae;
  --color-border-line: #33332f; --color-ok: #5cc95c; --color-warn: #e6ad3a; --color-bad: #f07272;
  --cds-chart-grid: #2a2a27; --cds-chart-axis: #55544e; --cds-chart-reference: #8e8d84; --cds-chart-muted: #5f5e58;
  --cds-surface-popover: #232321; --cds-border: #3d3d38; --cds-shadow-popover: 0 4px 16px rgba(0, 0, 0, .5);
  --cds-text-secondary: #b9b8ae;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #9085e9; --s5: #c98500; --s6: #d55181; --s7: #008300; --s8: #e66767;
  color-scheme: dark;"""

SHIM = """
window.dash = (function () {
  const DATA = JSON.parse(document.getElementById('eb-data').textContent);
  const calcs = {}, cache = {};
  const data = id => {
    if (Object.prototype.hasOwnProperty.call(DATA, id)) return { status: 'ok', data: DATA[id] };
    const c = calcs[id];
    if (!c) return { status: 'missing', data: [] };
    if (!(id in cache)) cache[id] = c.fn(...c.inputs.map(i => data(i).data));
    return { status: 'ok', data: cache[id] };
  };
  return {
    data,
    colors: [1, 2, 3, 4, 5, 6, 7, 8].map(i => 'var(--s' + i + ')'),
    calc(id, spec) { calcs[id] = spec; },
    onData(fn) {
      const run = () => fn();
      if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', run); else run();
      let t; window.addEventListener('resize', () => { clearTimeout(t); t = setTimeout(run, 150); });
    },
    setLink(id) { try { history.replaceState(null, '', '#' + id); } catch (e) { /* file:// may refuse */ } },
    refresh() {}, params() { return {}; }, setParams() {}, resetParams() {}
  };
})();
"""


def main():
    data = dashboard_data.build()
    data["progress"] = json.load(open(os.path.join(DASH, "progress.json")))
    data["decisions"] = json.load(open(os.path.join(DASH, "decisions.json")))
    page = open(os.path.join(DASH, "page.html")).read()
    d3 = open(os.path.join(DASH, "vendor", "d3.v7.9.0.min.js")).read()
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    style, rest = page.split("</style>", 1)
    markup, script = rest.rsplit("<script>", 1)
    foot = (f'<footer class="eb-foot">Built {time.strftime("%Y-%m-%d %H:%M %Z")} at commit <code>{sha}</code> by '
            "<code>tools/energy_calib/build_dashboard.py</code> from <code>results/2026-10-15_ac_campaign</code>, "
            "<code>results/2026-10-16_ac_campaign_bright0</code> and <code>docs/dashboard/progress.json</code> / "
            "<code>decisions.json</code>. Every number comes from a logged run in those folders.</footer>")
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Edge Agent Energy Bench</title>
<style>{TOKENS.replace("DARK", DARK)}</style>
{style}</style>
</head>
<body>
<div id="dash-root">
{markup.strip()}
{foot}
</div>
<script>{d3}</script>
<script type="application/json" id="eb-data">{blob}</script>
<script>{SHIM}</script>
<script>{script}
</body>
</html>
"""
    out = os.path.join(DASH, "index.html")
    open(out, "w").write(html)
    print(f"{out}: {len(html) / 1024:.0f} KB, " + ", ".join(f"{k} {len(v)}" for k, v in data.items()))


if __name__ == "__main__":
    main()
