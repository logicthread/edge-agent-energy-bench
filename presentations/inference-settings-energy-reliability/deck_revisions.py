"""Apply the owner's slide edits using original stable IDs, before renumbering."""

from __future__ import annotations

import html
import re


def phase(name, target):
    return {
        "name": name,
        "tracks": [
            {"k": "rise", "n": target, "s": 0, "d": 450, "e": "out", "a": {"x": 0, "y": 12}}
        ],
        "loops": [],
        "end": 450,
    }


def card(title, body, target=None):
    numbered = f' data-n="{target}"' if target else ""
    return f'<div class="p-card"{numbered}><h3 class="p-card-title">{html.escape(title)}</h3><p class="p-text">{body}</p></div>'


def heading(title):
    return (
        '<div class="p-header"><h2 class="p-h" style="font-size:52px">'
        + html.escape(title)
        + "</h2></div>"
    )


def rename(item, title):
    item["title"] = title
    item["html"] = re.sub(
        r'<h2 class="p-h"[^>]*>.*?</h2>',
        '<h2 class="p-h">' + html.escape(title) + "</h2>",
        item["html"],
        count=1,
        flags=re.S,
    )
    for build in item["phases"]:
        build["tracks"] = [t for t in build["tracks"] if t.get("k") != "word"]


def intro_slide(identifier, title, sub, cards, footer, notes):
    return {
        "id": identifier,
        "title": title,
        "brief": sub,
        "html": '<div class="revision-slide">'
        + heading(title)
        + '<p class="p-sub" style="max-width:none;font-size:27px;margin-bottom:24px">'
        + sub
        + '</p><div class="p-grid" style="--cols:2;--gap:24px;--text-size:25px">'
        + "".join(card(t, body, i + 1) for i, (t, body) in enumerate(cards))
        + '</div><p class="p-text" style="font-size:18px;color:var(--muted);margin-top:20px">'
        + footer
        + "</p></div>",
        "notes": notes,
        "phases": [phase(name, i + 1) for i, (name, _) in enumerate(cards)],
        "spots": [],
        "rest": 6000,
        "align": "top",
        "depth": 0,
    }


def apply_revisions(deck):
    by_id = {s["id"]: s for s in deck["slides"]}
    members = [
        ("Osama Bilal", "2025201015"),
        ("Chaitanaya Kadupukutla", "2025201077"),
        ("Dipesh Bhatia", "2025201033"),
    ]
    names = (
        '<div id="team-members" style="display:grid;grid-template-columns:repeat(3,1fr);gap:48px;width:100%;max-width:1500px;margin-top:36px">'
        + "".join(
            '<div style="font-size:27px;font-weight:600">'
            + html.escape(name)
            + '<div style="font-size:23px;font-weight:400;color:var(--muted);margin-top:8px">'
            + identifier
            + "</div></div>"
            for name, identifier in members
        )
        + "</div>"
    )
    by_id["01-title"]["html"] = by_id["01-title"]["html"].replace("</h1>", "</h1>" + names, 1)
    # Original slide 2: maximum KV allocation in the capacity formula.
    energy = by_id["02-agent-cost"]
    energy["html"] = energy["html"].replace(r"M_{\mathrm{KV}}", r"M_{\mathrm{max\_KV\_size}}")
    energy["html"] = energy["html"].replace(">KV</span>", ">max_KV_size</span>")
    memory_start = re.compile(r'(<div id="memory"[^>]*>)')
    energy["html"] = memory_start.sub(
        r'\1<h3 style="grid-column:1/-1;font-size:30px;margin:0">Memory breakdown</h3>',
        energy["html"],
        count=1,
    )
    energy["notes"] += (
        "\n\n[Maximum cache capacity]\nM_max_KV_size denotes the configured maximum KV-cache allocation, rather than the occupied cache at one instant. The capacity estimate is weights plus maximum KV capacity plus runtime memory; actual process peaks remain measured separately."
    )

    # Original slide 3: identify the training and response-simplification method.
    research = by_id["03-prior-work"]
    method = '<div id="method" class="p-card" style="--text-size:24px;--tone:var(--accent);padding:22px" data-tone="accent" data-n="11"><h3 class="p-card-title">Method: SimPO · FCS + Verification</h3><p class="p-text">Prefer concise, correct traces with SimPO; retain the first correct solution plus a further correct solution for reflection.</p><p class="p-text" style="font-size:19px;color:var(--muted)">Exact paper name: FCS + Reflection. Training-time response simplification, not an inference-time answer oracle.</p></div>'
    research["html"] = research["html"].replace('<p id="message"', method + '<p id="message"', 1)
    research["phases"].insert(2, phase("Method: SimPO and FCS + Verification", 11))
    research["notes"] = research["notes"].replace(
        "[Next: takeaway]",
        "[Next: method]\nSimPO is Simple Preference Optimization. The paper forms preferred responses from First-Correct Solutions plus one additional correct solution, and trains the model to prefer efficient reasoning traces. Your verification wording refers to this retained reflection; the published name is FCS+Reflection. This is post-training, not access to test answers during inference.\n\n[Next: takeaway]",
    )
    research["notes"] += (
        "\n\nMethod sources: https://arxiv.org/html/2412.21187v2 (sections 3.1–3.3); https://arxiv.org/abs/2405.14734."
    )

    rename(by_id["05-knobs"], "High Impact Energy Levers")
    rename(by_id["06-hypotheses"], "Target the Savings, Watch the Failure Mode")

    # Original slide 6 and its attached deep dive are removed as one slide family.
    removed = {"07-workload", "a-benchmarks", "lfm-multi-turn"}
    deck["slides"] = [s for s in deck["slides"] if s["id"] not in removed]

    protocol = by_id["08-protocol"]
    protocol["title"] = "Change One setting at a time, hold the rest fixed"
    protocol["brief"] = (
        "Pin all other knobs first, change exactly one intervention, then compare the same tasks."
    )
    protocol["html"] = (
        '<div class="revision-slide">'
        + heading(protocol["title"])
        + '<p class="p-sub" style="max-width:none;margin-bottom:26px">Pin all other knobs first. Change exactly one setting. Test combinations in a separate matched block.</p><div class="p-grid" style="--cols:3;--gap:24px;--text-size:25px">'
        + card(
            "1 · Pin the complete baseline",
            "Model, weight format, runtime and template.<br>Task IDs, tool environment, decoding and limits.<br><strong>All other knobs:</strong> thinking, lookup, KV precision/capacity, Flash Attention and weight edits.",
            1,
        )
        + card(
            "2 · Change one knob",
            "Change only the selected setting.<br>Keep every other value identical.<br>Verify the effective runtime flags.<br>Example: FA off → on with the same f16 KV and 16K context.",
            2,
        )
        + card(
            "3 · Pair the measurements",
            "Use identical task IDs and strict scoring.<br>Retain failed attempts and their energy.<br>Compare success, latency, memory and energy.<br>Use independent matched repeats for confirmation.",
            3,
        )
        + '</div><div class="lfm-callout" data-n="4">Dependency rule: quantized V requires FA in this runtime. Compare KV precision against the FA-on control, not the FA-off baseline.</div><p class="lfm-foot">This is the comparison rule. The campaign’s single-acquisition, charging and thermal limitations remain attached to the measured results.</p></div>'
    )
    protocol["phases"] = [
        phase("Pin all other knobs", 1),
        phase("Change one knob", 2),
        phase("Pair the same tasks", 3),
        phase("Handle dependent settings", 4),
    ]
    protocol["notes"] = (
        "[Pin all other knobs]\nFirst lock the model, weights, runtime, template, workload and limits, plus every other inference knob.\n\n[Change one knob]\nChange exactly one setting and verify that the runtime actually applies it. Everything else stays fixed.\n\n[Pair the tasks]\nCompare the same task IDs and keep failure energy. Independently repeated, matched runs are the confirmation step; this campaign did not supply those repeats.\n\n[Dependency]\nQuantized V requires Flash Attention here. To study KV precision, hold FA on and use S4 as the control. Separate later combinations from the one-factor study."
    )

    interactions = by_id["09-interactions"]
    interactions["title"] = "Knob crossings: measured configurations and untried ideas"
    interactions["brief"] = (
        "Completed LFM crossings, one rejected admission, and explicitly untested combinations."
    )
    rows = [
        ("Lookup + FA, f16 / 16K", "H1 · 152/200", "S4: FA, no lookup"),
        ("KV q8/q8 or q4/q4 + FA", "157/200 · 155/200", "S4: FA + f16 KV"),
        ("Lookup + KV q8/q8 + FA", "H2 · 156/200", "KVq8+FA, no lookup"),
        ("8K + FA / lookup + 8K + FA", "C1 / H4 · 152/200 each", "C1 is H4’s no-lookup control"),
        (
            "Lookup + KV q4/q4 + FA",
            "Admission rejected · not evaluated",
            "Development equivalence failed",
        ),
    ]
    table = (
        '<table class="lfm-table compact"><thead><tr><th>Crossing actually attempted</th><th>Evidence / status</th><th>Matched control</th></tr></thead><tbody>'
        + "".join(
            "<tr>" + "".join("<td>" + html.escape(c) + "</td>" for c in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table>"
    )
    proposals = (
        '<div class="p-grid" style="--cols:3;--gap:22px;--text-size:23px;margin-top:20px" data-n="2">'
        + card(
            "Not tried · schema + cache",
            "Tool-schema pruning + KVq8 + FA.<br>Reduce prefill while checking that required tools remain available.",
        )
        + card(
            "Not tried · history + context",
            "Tool-output compaction + 8K + FA on MT.<br>Reduce stored history without losing recovery state.",
        )
        + card(
            "Not tried · thinking + lookup",
            "Native thinking off + prompt lookup on a model with an off switch.<br>Does shorter reasoning leave enough work to amortize lookup?",
        )
        + "</div>"
    )
    interactions["html"] = (
        '<div class="revision-slide">'
        + heading(interactions["title"])
        + '<p class="lfm-sub">Measured LFM ST200 crossings are distinct from future combinations. H3 did not pass admission.</p><div data-n="1">'
        + table
        + "</div>"
        + proposals
        + '<p class="lfm-foot" data-n="3">H1/S4 and H2/KVq8 cross charging-policy groups. The three proposed combinations have no measured result; thinking off is unsupported on this LFM checkpoint.</p></div>'
    )
    interactions["phases"] = [
        phase("Crossings actually tested", 1),
        phase("Untried combinations", 2),
        phase("Comparison boundaries", 3),
    ]
    interactions["notes"] = (
        "[Measured crossings]\nWe completed lookup plus FA, quantized KV plus FA, lookup plus q8 KV plus FA, and lookup plus 8K context plus FA, with its no-lookup 8K control. Read the table as measured scores, not an assertion that the combinations saved energy.\n\n[Rejected admission]\nThe lookup-plus-q4 combination failed development equivalence and has no ST200 evaluation result.\n\n[Untried combinations]\nThree interesting next questions are schema pruning with q8+FA, history compaction with 8K+FA for multi-turn tasks, and thinking off with lookup on a model supporting a native off switch. All are proposals, not measurements.\n\n[Controls]\nKeep the constituent controls and the original strict checker. Charging-policy differences confound two of the measured mixture energy contrasts. New evaluation needs separate authorization; nothing is launched by this presentation update."
    )

    # Only original main slides 10–13 and their deep dives receive shortened scripts.
    short_notes = {
        "11-scorecard": "[Build 1 · Reliability]\nStart with strict task success and failure types.\n\n[Build 2 · Energy]\nCount energy for all attempts, including failures.\n\n[Build 3 · Latency]\nShow mean, median and p90 end-to-end latency.\n\n[Build 4 · Memory]\nUse measured process footprint, not file size.\n\n[Build 5 · Mechanism]\nTokens and proposal acceptance help explain cost.\n\n[Build 6 · Feasibility]\nSelect within the required accuracy, latency and memory limits.",
        "12-measurement": "[Build 1 · Scope]\nWe measure raw PSTR system energy over task windows.\n\n[Build 2 · Baseline]\nNo idle subtraction; AC power and brightness zero.\n\n[Build 3 · Stability]\nThe stability gate was waived; temperatures were logged.\n\n[Build 4 · Uncertainty]\nIndependent repeats are still needed for causal confidence.\n\n[Build 5 · Setup]\nmmap is off. These energy values are neither GPU-only nor wall-plug measurements.",
        "13-results": "[Build 1 · Observation table]\nThinking off is unsupported on LFM. KV is compared at fixed FA. Lookup raised observed cost; FA lowered it.\n\n[Build 2 · Transition]\nThe following tables give ST200 and MT50 separately, with the paired task outcomes.",
        "a-open-claims": "[Build 1 · Historical claims]\nThese draft token and accuracy claims are not the current campaign’s evidence.\n\n[Build 2 · Audit requirement]\nThey need their own task logs and definitions.\n\n[Build 3 · Literature]\nThe overthinking example has a cited source.\n\n[Build 4 · Return]\nUse the audited LFM tables for our measured findings.",
        "14-decision": "[Build 1 · Match the model]\nCompare identical weights, prompts, decoding and scoring.\n\n[Build 2 · Deployment cost]\nCheck quality, latency and memory first; then compare energy per success.\n\n[Build 3 · Next experiments]\nPrioritize matched repeats and multi-turn failures before expanding the matrix.\n\n[Build 4 · Takeaway]\nShared mathematics does not guarantee the same energy ranking.",
        "a-weights": "[Build 1 · Changed intervention]\nEditing weights changes the model, so evaluate it separately.\n\n[Build 2 · Evaluation]\nRecheck task success and include adapter or checkpoint switching costs. Return to the roadmap.",
    }
    for identifier, notes in short_notes.items():
        by_id[identifier]["notes"] = notes
    by_id["13-results"]["html"] = by_id["13-results"]["html"].replace(
        " Single-acquisition limitations apply.", ""
    )
    by_id["12-measurement"]["html"] = by_id["12-measurement"]["html"].replace(
        "Proposed Apple setup: PSTR + mmap off. Confirm rail semantics and log the setting.",
        "Mac campaign: raw PSTR system energy + mmap off. No idle subtraction.",
    )

    edge = intro_slide(
        "edge-motivation",
        "Why Edge Models?",
        "Frontier LLMs can be over-parameterized for bounded local tool-use, spending bandwidth and battery on broad world knowledge an edge agent may not need.",
        [
            (
                "Parameter Efficiency",
                "3B–8B models can move <strong>10×–50× fewer weight bytes per token</strong> than much larger dense models at matched precision. Quantization helps fit 8–16 GB devices with KV headroom.",
            ),
            (
                "Energy & Thermals",
                "Less RAM/VRAM movement per pass makes repeated agent loops more practical on battery power. Measure whole-task energy and sustained thermal behavior.",
            ),
            (
                "Real-Time Multi-Turn Loops",
                "Local tool dispatch can be sub-second and avoids cloud round-trip latency or cloud-model API drift. End-to-end model reasoning can still take much longer.",
            ),
            (
                "Data Locality & Right-Sized Reasoning",
                "Sensitive device context stays local. Spend test-time reasoning on the narrow tool-calling decisions that need it, instead of assuming more reasoning is always better.",
            ),
        ],
        "The 10×–50× range is an illustrative parameter/weight-traffic comparison, not a campaign measurement. Fit and traffic depend on precision, architecture, KV state and runtime. Local tools/runtimes still need version pinning.",
        "[Parameter efficiency]\nFor bounded local tools, a smaller, suitably capable model can be a better fit than a much larger general model. The 10–50 times comparison is conditional on an equivalently larger active dense parameter count and matched weight precision, not a measurement of undisclosed frontier architectures. Quantization and KV/runtime headroom determine whether a particular configuration fits an 8–16 GB device.\n\n[Energy and thermals]\nAt low batch sizes, weight and cache traffic can matter greatly. Smaller stored weights motivate an energy hypothesis; whole-task measurements must still establish the actual benefit.\n\n[Local loops]\nSub-second here refers to local tool dispatch, not our measured model task latency. LFM whole-task means are several seconds, and MT timeouts are much longer. Local execution removes cloud round trips but does not freeze local tool APIs unless we pin them.\n\n[Data and reasoning]\nKeeping data and tools on-device supports locality. Extra reasoning should be justified by a task-quality gain.\n\nSource: Pope et al., Efficiently Scaling Transformer Inference, https://arxiv.org/abs/2211.05102. The numeric weight-traffic ratio is a size-based illustration, not a result quoted from that paper.",
    )
    effectiveness = intro_slide(
        "edge-effectiveness",
        "What Can Help Make Edge Agents More Effective?",
        "Complementary training, adaptation and serving directions—separate from the inference knobs measured in this campaign.",
        [
            (
                "Token-Aware RL · GRPO / Verifiable Rewards",
                "Train SLMs in tool sandboxes with a proposed reward that penalizes failed API calls and excess reasoning tokens, while protecting successful task completion.",
            ),
            (
                "Weight-Space Programming & LoRA Swapping",
                "Hot-swap lightweight adapters—targeting &lt;50 MB where the recipe allows—or patch a sparse fraction of weights in memory to change behavior without reloading the full base model.",
            ),
            (
                "Constrained Decoding & Schema Pruning",
                "Use XGrammar/Outlines to enforce supported JSON syntax; inject only relevant tool schemas to reduce prefill and KV overhead. Valid syntax still needs correct arguments and complete generation.",
            ),
            (
                "Uncertainty Escalation & KV Compression",
                "Handle routine turns locally, escalate only uncertain/high-entropy turns, and prune stale tool outputs to reduce 16K overflow risk. Verify that useful recovery state is retained.",
            ),
        ],
        "These are research directions, not completed experiments. Adapter size depends on rank/layers/dtype; routing needs calibration; syntax constraints do not guarantee task success.",
        "[Token-aware RL]\nGRPO is a training approach; the tool-sandbox reward with correctness and token penalties is our proposed adaptation, not a measured result of this project. Keep training and inference energy accounted for separately. Source: DeepSeekMath, https://arxiv.org/abs/2402.03300.\n\n[Adapters and weight space]\nLoRA can change behavior with a compact delta while preserving the loaded base. Less than 50 MB is a recipe target, not a universal adapter size. Weight patching remains a separate changed-model intervention and switching costs must be measured. Sources: LoRA, https://arxiv.org/abs/2106.09685; S-LoRA, https://arxiv.org/abs/2311.03285.\n\n[Grammar and schemas]\nGrammar engines constrain supported output syntax. They do not guarantee the right function, semantically correct arguments, or successful completion when a token limit interrupts generation. Pruning schemas also risks hiding a required tool. Sources: https://github.com/mlc-ai/xgrammar and https://github.com/dottxt-ai/outlines.\n\n[Escalation and history]\nA local-to-larger-model cascade needs calibrated uncertainty, including missed failures and routing costs. Pruning/compression can reduce context growth but must preserve task state and account for off-device data if escalation leaves the device. Source for cascades: FrugalGPT, https://arxiv.org/abs/2305.05176. These four directions were not evaluated in the LFM campaign.",
    )
    for item in deck["slides"]:
        item["html"] = re.sub(r'<p class="lfm-source">.*?</p>', "", item["html"], flags=re.S)
        if item["id"] == "lfm-kv":
            item["html"] = re.sub(
                r'<p class="lfm-foot">Accuracy whiskers:.*?</p>', "", item["html"], flags=re.S
            )
    first = next(i for i, s in enumerate(deck["slides"]) if s["id"] == "01-title")
    deck["slides"][first + 1 : first + 1] = [edge, effectiveness]
    deck["css"] += (
        "\n.revision-slide .p-card-title{font-size:29px;line-height:1.2}.revision-slide .p-card{padding:25px}.revision-slide .lfm-table{font-size:22px}\n"
    )
    return {
        "numbering_basis": "Original top-level numbers before edits; stable slide IDs retained",
        "inserted_after_title": [edge["id"], effectiveness["id"]],
        "removed_slide_ids": sorted(removed),
        "shortened_original_main_slides": [10, 11, 12, 13],
        "shortened_note_ids": list(short_notes),
        "revised_slide_ids": [
            "02-agent-cost",
            "03-prior-work",
            "05-knobs",
            "06-hypotheses",
            "08-protocol",
            "09-interactions",
            "11-scorecard",
            "12-measurement",
            "13-results",
            "14-decision",
        ],
        "paper_method_label": "FCS + Verification (owner wording); exact publication name FCS+Reflection",
    }
