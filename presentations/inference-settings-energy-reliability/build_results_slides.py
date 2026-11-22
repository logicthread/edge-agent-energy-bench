"""Insert audited LFM M4 evidence into the existing self-contained HTML deck."""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import re
from pathlib import Path

from deck_revisions import apply_revisions

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ANALYSIS = ROOT / "results/analysis-lfm-m4-20261121"
PATTERN = re.compile(r"(<script\b[^>]*\bid=[\"\']present-deck[\"\'][^>]*>)(.*?)(</script>)", re.S)
CSS = """
.lfm-slide .p-header{margin-bottom:22px}.lfm-slide .p-h{font-size:54px}
.lfm-kicker{color:var(--accent);font:600 17px var(--font-mono);letter-spacing:.08em;text-transform:uppercase;margin-bottom:12px}
.lfm-sub{font-size:25px;color:var(--muted);margin:0 0 24px;line-height:1.35}
.lfm-table{width:100%;border-collapse:collapse;font-size:23px;font-variant-numeric:tabular-nums}
.lfm-table th{text-align:left;background:var(--canvas);font-size:18px;line-height:1.35;color:var(--muted);padding:15px 13px;border-bottom:2px solid var(--rule)}
.lfm-table td{padding:17px 13px;border-bottom:1px solid var(--rule);white-space:nowrap}
.lfm-table td:first-child{font-weight:600;white-space:normal}.lfm-table tr.highlight td{background:var(--tint)}
.lfm-table.compact td{padding-top:11px;padding-bottom:11px}.lfm-foot{font-size:19px;color:var(--muted);line-height:1.4;margin:16px 0 0}
.lfm-source{font:14px var(--font-mono);color:var(--muted);margin-top:16px;line-height:1.4}
.lfm-callout{margin-top:22px;padding:20px 24px;background:var(--tint);border-left:4px solid var(--accent);font-size:25px;line-height:1.4}
.lfm-warn{background:var(--warn-muted);border-color:var(--warn)}
.lfm-two{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-top:20px}
.lfm-card{padding:24px;border:1px solid var(--rule);border-radius:12px;background:white}
.lfm-card h3{font-size:29px;margin:0 0 10px}.lfm-card p{font-size:24px;margin:0;line-height:1.4}
.lfm-plot{display:block;width:100%;height:310px;object-fit:contain;background:white}
.lfm-pill{display:inline-block;font-size:19px;padding:8px 14px;margin:0 12px 18px 0;border:1px solid var(--rule);border-radius:24px}
.lfm-big{font-size:48px;font-weight:650;color:var(--accent)}
"""


def table(headers, rows, compact=False):
    return (
        '<table class="lfm-table'
        + (" compact" if compact else "")
        + '"><thead><tr>'
        + "".join("<th>" + html.escape(h).replace("\n", "<br>") + "</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + html.escape(str(c)) + "</td>" for c in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table>"
    )


def plot(name, alt):
    raw = (ANALYSIS / "figures" / name).read_bytes()
    return f'<img class="lfm-plot" alt="{html.escape(alt)}" src="data:image/svg+xml;base64,{base64.b64encode(raw).decode()}">'


def triplet(row, prefix, suffix, digits):
    return " / ".join(
        f"{row[f'{prefix}_{stat}_{suffix}']:.{digits}f}" for stat in ["mean", "median", "p90"]
    )


def slide(slug, title, subtitle, body, notes, source):
    return {
        "id": "lfm-" + slug,
        "title": title,
        "brief": subtitle,
        "notes": notes + "\n\n[Evidence source]\n" + source,
        "html": '<div class="lfm-slide"><div class="lfm-kicker">Measured results · LFM2.5-2.6B · MacBook Air M4</div><div class="p-header"><h2 class="p-h">'
        + html.escape(title)
        + '</h2></div><p class="lfm-sub">'
        + html.escape(subtitle)
        + "</p>"
        + body
        + '<p class="lfm-source">'
        + html.escape(source)
        + "</p></div>",
        "phases": [{"name": "Measured evidence", "tracks": [], "loops": [], "end": 0}],
        "spots": [],
        "rest": 60000,
        "align": "top",
        "depth": 0,
    }


def make_slides(data):
    r = {row["label"]: row for row in data["single_turn"]}
    pair = {row["changed"]: row for row in data["paired_contrasts"]}
    source = "Source: BENCHMARK_HANDOFF.md; canonical compact exports; analysis-lfm-m4-20261121/findings.json."
    headers = [
        "Setting",
        "Pass / 200 (%)",
        "Raw task energy J\nmean / median / p90",
        "Latency s\nmean / median / p90",
        "Raw J / success",
        "Peak GiB†",
    ]

    def metric_rows(labels):
        return [
            [
                label,
                f"{r[label]['success']} ({r[label]['accuracy_percent']:.1f}%)",
                triplet(r[label], "energy", "j", 1),
                triplet(r[label], "latency", "s", 2),
                f"{r[label]['j_per_success']:.1f}",
                f"{r[label]['peak_process_gib']:.3f}",
            ]
            for label in labels
        ]

    standalone = slide(
        "standalone",
        "What actually ran: six reference / single-change settings",
        "LFM QAD Q4_0 · 200 single-turn tasks per row · failures included · all 200 energy windows valid.",
        table(headers, metric_rows(["S0", "S4", "KVq8+FA", "KVq4+FA", "S1 lookup", "8K screen"]))
        + '<p class="lfm-foot">S0: 16K, f16 KV, FA off. S4: FA on. KV rows quantize both K and V with FA on. S1: target-verified prompt/history lookup. 8K is a supplementary context screen.</p>'
        + '<div class="lfm-callout"><strong>S4 versus S0:</strong> identical 200 task outcomes; observed mean energy −5.3%, latency −2.9%. No independent repeats.</div>'
        + '<p class="lfm-foot">† Acquisition/load process phys_footprint peak, not GPU-only memory. S0/S4 cover ST+MT; other peaks cover ST only. Raw PSTR system energy; no idle subtraction.</p>',
        "[Scope]\nThese six rows are references and single-change/control settings, not proof that all five originally proposed knobs were evaluated. LFM has no native thinking-off switch, and no hesitation weight transform was defined. Ten LFM ST200 configurations completed overall, with four further mixture/control rows on the next slide. No new model execution was performed for this analysis.\n\n[Read the metrics]\nAll rows use the same 200 task IDs and frozen dataset hash. Energy and latency summaries include failures. Triplets are arithmetic mean, median and linearly interpolated p90 across tasks, not repeat-run uncertainty. J/success includes energy spent on failed tasks. Each row is one independent load/acquisition.\n\n[Reference contrast]\nS4 and S0 have identical pass/fail outcomes on every task, both 152/200. S4 used 5.335% less mean raw task energy and 2.881% less mean task latency. This is a promising descriptive contrast, not a demonstrated causal saving: the full stability gate was waived and measurements lack independent repeats.\n\n[Memory boundary]\nReport process physical footprint, not weight-file size or isolated GPU memory. S0/S4 peaks include the subsequent MT workload; the other rows are ST-only. Never infer an exact cache saving by subtracting these differently scoped maxima.",
        source,
    )
    hybrids = slide(
        "hybrids",
        "Combining the knobs did not produce a free win",
        "Four additional completed ST200 settings; later runs explicitly permitted AC charging.",
        table(headers, metric_rows(["H1", "H2", "C1", "H4"]))
        + '<div class="lfm-two"><div class="lfm-card"><h3>Configurations</h3><p>H1: lookup + FA, f16 / 16K<br>H2: lookup + q8/q8 KV + FA, 16K<br>C1: 8K + FA, no lookup<br>H4: lookup + 8K + FA, f16</p></div><div class="lfm-card"><h3>Use the right control</h3><p>H1 ↔ S4; H2 ↔ KVq8+FA; H4 ↔ C1.<br>H3 (lookup + q4 KV + FA) failed development equivalence and was not evaluated.</p></div></div>'
        + '<div class="lfm-callout lfm-warn">H1/S4 and H2/KVq8 cross charging-policy groups. Their energy differences are exploratory, not isolated knob effects.</div>',
        "[Mixtures]\nAll four displayed rows have 200 recorded tasks, 200 valid-energy tasks and one completed acquisition. C1 is a matched context-plus-Flash-Attention control without speculation, not an additional speculative variant. All use the same LFM QAD weight artifact.\n\n[What the rows say]\nH1 preserves 152 successes. H2 reaches 156 successes, compared with 157 for its q8+FA control; paired evaluation shows one lost success and no gains. H4 preserves the same 152 outcomes as C1. None of these lookups improves the observed end-to-end latency relative to its matching no-lookup control. Preserve the full failure energy in J/success.\n\n[Important confound]\nThese later runs allowed charging, whereas earlier S4 and KVq8 rows required a full battery. PSTR covers system energy and charging/thermal differences may contaminate clean attribution. H4/C1 shares the charging-allowed policy, but still has no independent repeat or common verified steady state. Same policy does not guarantee identical actual charging power.\n\n[Rejected candidate]\nThe q4-cache speculative mixture failed the finite development output-equivalence admission on dev003. It was not run on evaluation. This is an admission failure, not a measured ST200 accuracy or energy result; do not manufacture a row for it.",
        source,
    )
    kv = slide(
        "kv",
        "Quantized KV changes the answer path—not just storage",
        "Match against S4: Flash Attention on in all three rows; both K and V precision change together.",
        plot(
            "kv-tradeoff.svg",
            "S4, q8 KV and q4 KV strict accuracy, raw joules per success, and post-load process footprint",
        )
        + '<div class="lfm-two"><div class="lfm-card"><h3>q8: +5 gains / 0 losses</h3><p>157/200 (78.5%); +2.5 percentage points.<br>Paired exact McNemar p = 0.0625.</p></div><div class="lfm-card"><h3>q4: +12 gains / 9 losses</h3><p>155/200 (77.5%); +1.5 percentage points.<br>21 outcomes change; paired p = 0.664.</p></div></div>'
        + '<div class="lfm-callout">Neither cache row lowered raw J/success versus S4 (146.3 J): q8 = 152.1 J; q4 = 153.2 J.</div>'
        + '<p class="lfm-foot">Accuracy whiskers: 95% Wilson intervals over tasks, not repeated-run uncertainty. Memory: current process footprint immediately after load, not acquisition peak. Tests are exploratory and unadjusted; no quality improvement is established.</p>',
        "[Matched kernel control]\nIn this pinned runtime quantized V requires Flash Attention. Compare q8/q8 and q4/q4 to S4, not to the FA-off S0 if attempting to interpret cache precision. Both K and V are changed; this does not isolate K from V quantization. Numerical changes can alter the generated trajectory and therefore task success.\n\n[Pairing reveals what totals hide]\nCompared with the same 200 S4 tasks, q8 gains five successful outcomes without losing a previously successful task. The unadjusted two-sided exact McNemar p-value is 0.0625, so do not claim a statistically established improvement. q4 gains twelve but loses nine, for a net three-pass gain. Its p-value is about 0.6636. A slightly better aggregate score does not mean the same tasks remain reliable. Multiple exploratory contrasts also preclude treating one near-threshold value as confirmatory.\n\n[Cost and memory]\nRaw J/success rises from 146.28 for S4 to 152.11 for q8 and 153.21 for q4. The matched post-load current-footprint snapshots in this chart avoid mixing ST+MT lifetime peaks with ST-only peaks. These are measured whole-process footprints, not isolated KV allocations. Lower cache precision can help fit, but is not automatically a better energy-per-success choice.\n\n[Limits]\nAll are single acquisitions without a full thermal stability gate; task-level significance does not quantify sensor or independent-run repeatability.",
        source,
    )
    spec_rows = []
    for label, control in [("S1 lookup", "S0"), ("H1", "S4"), ("H2", "KVq8+FA"), ("H4", "C1")]:
        row = r[label]
        spec_rows.append(
            [
                f"{label} vs {control}",
                f"{int(row['accepted_tokens']):,} / {int(row['proposed_tokens']):,}",
                f"{row['acceptance_percent']:.1f}%",
                f"{pair[label]['accuracy_change_pp']:+.1f} pp",
                "different" if not pair[label]["charge_policy_matches"] else "same policy",
            ]
        )
    speculation = slide(
        "lookup",
        "Accepted proposals did not translate into cheaper tasks",
        "Prompt/history lookup (ngram-simple, N=3 / M=4), verified by the target; no neural draft model.",
        plot(
            "lookup-overhead.svg",
            "All four tested lookup configurations increase observed mean latency and raw task energy against their controls",
        )
        + table(
            [
                "Paired contrast",
                "Accepted / proposed tokens",
                "Acceptance",
                "Accuracy Δ",
                "AC protocol",
            ],
            spec_rows,
            compact=True,
        )
        + '<p class="lfm-foot">Blue bars: same AC policy; amber bars: different AC policies. All four contrasts pair the same 200 task IDs. Same policy still permits thermal and actual charging differences.</p>'
        + '<div class="lfm-callout">S1 vs S0: identical 200 task outcomes, but +26.4% mean latency and +31.9% mean raw energy.</div>',
        "[Mechanism]\nThese results concern prompt/history lookup, not a separate small neural draft model and not every speculative-decoding algorithm. The runtime proposes repeated sequences using ngram-simple with N=3, M=4 and minimum hits one; the target verifies proposals. Accepted/proposed token totals are actual run.json counters. Across these settings acceptance is approximately 38%, which is not an end-to-end speedup metric or a fraction of total task energy saved.\n\n[Observed costs]\nS1/S0 has identical task outcomes but mean latency rises 26.43% and mean raw energy rises 31.94%. H1/S4 rises 27.07% in latency and 47.12% in raw energy; H2/KVq8 rises 34.40% and 29.01%; H4/C1 rises 31.07% and 33.23%. H2 loses one success relative to its no-lookup cache control; the other three pairs preserve all pass/fail outcomes.\n\n[Interpretation]\nThe measurements are consistent with lookup/verification costs failing to amortize in these trajectories, but we have not isolated those overhead components to prove a unique mechanism. Acceptance alone cannot justify enabling the setting. H1 and H2 cross charging-policy groups, so their energy ratios are especially confounded; H4/C1 shares a policy, not a verified identical thermal/charging state. Finite development output equivalence is not a universal bitwise-equivalence proof.\n\n[Practical conclusion]\nKeep this specific lookup recipe off as the current reference candidate for this LFM workload, pending independent matched repeats. Do not generalize the result into a claim that all speculation is inefficient.",
        source,
    )
    mt_rows = []
    for m in data["multi_turn"]:
        energy, latency = m["raw_task_energy_j"], m["latency_s"]
        mt_rows.append(
            [
                m["label"],
                "9 / 50 (18.0%)",
                " / ".join(f"{energy[k]:,.1f}" for k in ["mean", "median", "p90"]),
                " / ".join(f"{latency[k]:.2f}" for k in ["mean", "median", "p90"]),
                f"{m['raw_j_per_success']:,.0f}",
                str(m["failures"].get("timeout", 0)) + " / 50",
            ]
        )
    multi = slide(
        "multi-turn",
        "Long-horizon reliability is still the bottleneck",
        "Only S0 and S4 completed MT50. Each row is 50 whole scenarios, not 50 individual user turns.",
        table(
            [
                "Setting",
                "Strict passes",
                "Raw energy J / scenario\nmean / median / p90",
                "Latency s / scenario\nmean / median / p90",
                "Raw J / success",
                "Timeouts",
            ],
            mt_rows,
        )
        + '<div class="lfm-two"><div class="lfm-card"><h3>Same 9 successful scenarios</h3><p>18.0% strict success in both settings.<br>95% Wilson interval: 9.8%–30.8%.<br>Flash Attention did not rescue failed scenarios.</p></div><div class="lfm-card"><h3>Failure structure matters</h3><p>Base: 6 / 17 passes<br>Missing function: 0 / 17<br>Missing parameter: 3 / 16<br>Both settings have the same category totals.</p></div></div>'
        + '<div class="lfm-callout lfm-warn"><strong>20% of scenarios consume ≈80% of task-window energy.</strong> MT50 accounts for 80.1% (S0) / 80.4% (S4) across the measured ST200 + MT50 workloads.</div>'
        + '<p class="lfm-foot">Most scenarios time out at 150 s; median latency ≈150.33 s includes termination overhead. No MT data for the other eight settings. Energy includes failures; the 80% share describes this workload mix, not all agents.</p>',
        "[Different workload]\nDo not extrapolate the 76–78.5% single-turn scores to stateful multi-turn tasks. This campaign physically sampled 200 single-turn and 50 multi-turn tasks, not the earlier proposed 100 multi-turn set. S0 and S4 are the only complete multi-turn configurations. Each has all 50 valid-energy windows.\n\n[Reliability]\nBoth settings pass the exact same nine scenario IDs, not merely the same aggregate count. The strict success estimate is 18%; the Wilson 95% interval is about 9.77–30.80%. Success is awarded only when the complete scenario passes state, response and abstention checks. The category results are 6/17 base, 0/17 missing-function and 3/16 missing-parameter. These identify areas to inspect, not a definitive proof that one parser or model behavior caused every failure.\n\n[Failure cost]\nS0 records 33 timeouts, seven wrong-state/response failures and one generation-limit failure. S4 records 29 timeouts and twelve wrong-state/response failures. Both have 41 failures total. Their approximately 150.33-second median reflects many capped scenarios plus collector/termination overhead, not a reliable estimate of uncapped completion time. J/success exceeds ten thousand joules because costly failed scenarios remain in the numerator.\n\n[Energy concentration]\nSum all valid scenario-window energies within each complete S0/S4 load, including failures. Divide the MT50 sum by the ST200 plus MT50 sum. The shares are 80.1268% for S0 and 80.3736% for S4. Thus 50/250 scheduled scenarios account for about 80% of measured task-window energy. This excludes inter-task gaps, warmup and loading, and describes the chosen task mix rather than a universal property of agents. It motivates investigating expensive failed multi-turn trajectories while preserving separate ST and MT headline metrics.\n\n[Exposure and limits]\nAmong the 20 historically unused underlying scenarios, both pass 6/20; the remaining group passes 3/30. The small, differently composed groups do not establish an exposure effect. There are no independent repeats and no multi-turn measurements for the other eight LFM configurations; leave those cells missing.",
        source,
    )
    inference = slide(
        "inferences",
        "What these runs support—and what they do not",
        "Descriptive deployment guidance from ten complete LFM ST200 settings and two MT50 settings.",
        '<div class="lfm-two"><div class="lfm-card"><h3>Use S4 as a candidate reference</h3><p>152/200 passes; lowest observed ST J/success, 146.3 J. Same task outcomes as S0; repeat under matched power/thermal conditions before claiming a saving.</p></div><div class="lfm-card"><h3>Keep q8 as a quality/fit candidate</h3><p>157/200, the highest observed ST score. It costs more J/success than S4; five additional passes do not establish a confirmed quality gain.</p></div><div class="lfm-card"><h3>Do not enable lookup by acceptance alone</h3><p>Every tested lookup contrast had higher observed mean latency. About 38% accepted proposals did not deliver a useful-work energy win here.</p></div><div class="lfm-card"><h3>Prioritize multi-turn failure analysis</h3><p>Both MT runs pass 9/50; timeout and recovery failures dominate. Faster kernels alone did not change the successful scenario set.</p></div></div>'
        + '<div class="lfm-callout lfm-warn"><strong>Publication limits:</strong> one acquisition per setting; stability gate waived; changing charge policy; raw PSTR system energy; no neural draft; thinking-off unsupported; hesitation transform undefined. No global optimum or hardware-only causal claim.</div>'
        + '<p class="lfm-foot">Next, if authorized: independent paired repeats, matched charging/thermal state, and inspection of failed MT traces. Existing stop/PAUSE instructions remain in force; no benchmarking was restarted for this report.</p>',
        "[Answer the project question]\nThe study is about useful completed tasks under energy, latency and memory constraints, not simply faster tokens or smaller weights. S4 is a candidate reference because it has the lowest observed raw energy per successful single-turn task among these ten settings. q8+FA has the highest observed single-turn score and smaller measured post-load footprint, but a higher raw J/success than S4. Selection therefore depends on the deployment accuracy floor and budget, which have not been fixed here.\n\n[Do not overclaim]\nThis is not an independently repeated, causally isolated factorial experiment. Temperatures were logged but the full steady-state gate was waived. Later mixtures and their 8K control permitted charging; PSTR can include system/charging effects and is neither GPU-only nor wall-plug energy. The sensor-lag assumption was not revalidated in this analysis. Per-task p90 is workload spread, not an error bar on the mean of repeated acquisitions.\n\n[Incomplete intervention coverage]\nNo native LFM thinking-off experiment or hesitation weight-space transform was completed. The speculation evidence is for target-verified ngram lookup and must not be presented as neural draft-model results. We exclude failed acquisitions, duplicate snapshots, development runs and Qwen from these LFM conclusions.\n\n[Next evidence]\nIf the operator authorizes new work, independently repeat promising candidates under matched conditions and examine failed multi-turn traces. Current PAUSE and stop instructions stay in force. The present task only reanalyzes committed compact exports, verifies their hashes and derives plots; it does not re-integrate original raw PSTR traces or restart any model process.",
        source,
    )
    return [standalone, hybrids, kv, speculation, multi, inference]


def build(sync=None):
    original = (HERE / "source-deck.html").read_text()
    match = PATTERN.search(original)
    if match is None:
        raise ValueError("Embedded present-deck JSON not found")
    owner_snapshot = HERE / "owner-deck.json"
    deck = (
        json.loads(owner_snapshot.read_text())
        if owner_snapshot.exists()
        else json.loads(match.group(2))
    )
    data = json.loads((ANALYSIS / "findings.json").read_text())
    new = (
        [s for s in deck["slides"] if s["id"].startswith("lfm-")]
        if owner_snapshot.exists()
        else make_slides(data)
    )
    deck["slides"] = [s for s in deck["slides"] if not s["id"].startswith("lfm-")]
    # Remove stale claims that no measured results exist; retain the original scope.
    for item in [] if owner_snapshot.exists() else deck["slides"]:
        if item["id"] == "01-title":
            item["notes"] = item["notes"].replace(
                "The results section remains pending until the measured runs are available.",
                "Measured LFM M4 results are now appended before the closing slide. They cover ST200 in ten settings and MT50 in two settings; six evidence slides include their sources and limitations.",
            )
        if item["id"] == "07-workload":
            item["html"] = (
                item["html"]
                .replace('id="multi-v">100<', 'id="multi-v">50<')
                .replace("proposed tasks", "campaign tasks")
                .replace(
                    "Edge BFCL is our proposed subset. Publish task IDs, sampling rules and evaluator version.",
                    "Measured campaign: Edge BFCL 250 (ST200 + MT50); the earlier plan proposed MT100. Task IDs and the pinned evaluator are frozen.",
                )
            )
            item["brief"] = (
                "Actual measured workload: Edge BFCL 250, 200 single-turn and 50 multi-turn scenarios."
            )
            item["notes"] = (
                item["notes"]
                .replace("proposed project workload", "measured campaign workload")
                .replace(
                    "proposed multi-turn sample contains one hundred tasks",
                    "actual multi-turn sample contains fifty scenarios; the earlier plan proposed one hundred",
                )
                .replace(
                    "These counts define our planned Edge BFCL subset",
                    "These actual counts define the Edge BFCL 250 campaign subset",
                )
            )
        if item["id"] == "13-results":
            item["title"] = "Measured LFM evidence is now available"
            item["brief"] = (
                "The tables below map prior hypotheses to the completed LFM campaign; detailed metrics follow before the conclusion."
            )
            item["html"] = item["html"].replace("Results pending", "LFM M4 evidence available")
            replacements = [
                "Unsupported: no native LFM off switch",
                "q8 157/200; q4 155/200, FA on",
                "Lookup increased observed task costs",
                "152/200; −5.3% observed mean energy vs S0",
            ]
            for replacement in replacements:
                item["html"] = item["html"].replace("Pending runs", replacement, 1)
            item["html"] = item["html"].replace(
                "Next: separate single-turn and multi-turn plots, with uncertainty and failure categories.",
                "Detailed ST200 tables, paired outcomes, memory, lookup costs and MT50 findings follow before the closing slide. Single-acquisition limitations apply.",
            )
            item["notes"] = (
                "[Measured evidence update]\nThe earlier deck was a results template. The committed M4 campaign now supplies ten completed LFM ST200 settings and two MT50 settings. Read the appended six evidence slides before the closing slide for measured tables, paired checks, uncertainty and exclusions. Thinking off is unsupported for the pinned LFM template. KV comparisons use the FA-on control; lookup here means ngram-simple, not a neural draft model. S4 has identical task outcomes to S0 and 5.335% lower observed mean raw task energy, without proving a causal saving. Each setting has one acquisition, no common verified steady state, and later hybrids changed the charging policy. The earlier optional claims audit remains historical; do not treat its unverified source figures as these newly audited results."
            )
    close = next(i for i, s in enumerate(deck["slides"]) if s["id"] == "16-close")
    deck["slides"][close:close] = new
    deck["css"] = deck.get("css", "") + CSS
    revisions = apply_revisions(deck)
    new = [item for item in new if item in deck["slides"]]
    encoded = json.dumps(deck, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    updated = original[: match.start(2)] + encoded + original[match.end(2) :]
    updated = updated.replace(
        "</head>", '<style id="lfm-results-style">' + deck["css"] + "</style></head>", 1
    )
    target = HERE / "inference-settings-energy-reliability.html"
    target.write_text(updated)
    if sync:
        Path(sync).write_text(updated)
    notes = [
        "# LFM M4 additions — presenter notes",
        f"Press **P** in the HTML presentation for presenter view. These {len(new)} slides appear immediately before the original closing slide.",
    ]
    for item in new:
        position = sum(
            not s.get("parent") for s in deck["slides"][: deck["slides"].index(item) + 1]
        )
        notes.extend([f"## {position}. {item['title']}", item["notes"]])
    (HERE / "lfm-presenter-notes.md").write_text("\n\n".join(notes) + "\n")
    all_notes = [
        "# Presenter notes — revised presentation",
        "Numbering follows the revised top-level deck. Original slides 10–13 now appear as 11–14; their scripts and attached deep dives are shortened per build.",
    ]
    number = 0
    for item in deck["slides"]:
        if not item.get("parent"):
            number += 1
        label = f"{number}" + (" · optional deep dive" if item.get("parent") else "")
        all_notes.extend([f"## {label}. {item['title']}", item["notes"]])
    (HERE / "presenter-notes.md").write_text("\n\n".join(all_notes) + "\n")
    ids = [s["id"] for s in deck["slides"]]
    assert len(ids) == len(set(ids)) and ids[-1] == "16-close"
    assert all(item["notes"].strip() for item in new)
    provenance = {
        "input_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "owner_snapshot_sha256": hashlib.sha256(owner_snapshot.read_bytes()).hexdigest()
        if owner_snapshot.exists()
        else None,
        "output_sha256": hashlib.sha256(updated.encode()).hexdigest(),
        "analysis_sha256": hashlib.sha256((ANALYSIS / "findings.json").read_bytes()).hexdigest(),
        "added_slide_ids": [s["id"] for s in new],
        "added_slides": len(new),
        "total_slide_objects": len(ids),
        "top_level_slides": sum(not s.get("parent") for s in deck["slides"]),
        "closing_slide_last": True,
        "all_added_slides_have_presenter_notes": True,
        "offline_figures_embedded": True,
        "new_benchmark_execution": False,
        "owner_revisions": revisions,
    }
    (HERE / "validation.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sync", type=Path, help="Also update the user's original HTML presentation"
    )
    build(parser.parse_args().sync)
