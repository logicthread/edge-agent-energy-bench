"""Analyze the 18 October slot locally, including incomplete staged datasets.

Usage: .venv/bin/python scripts/analyze_next_session.py [--session PATH] [--output PATH]
Raw inputs are read only. No GPU libraries, remote operations, or model loading are used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SESSION = ROOT / "results/remote/slot-20261018-2200/unpacked"
DEFAULT_OUTPUT = ROOT / "results/analysis/slot-20261018-2200"
PREVIOUS_QUIET = ROOT / "results/remote/slot-20261016-1800/unpacked/extra-fp8"
RECIPE_ORDER = {"bf16": 0, "fp16": 1, "int8": 2, "fp8_dynamic": 3, "nf4": 4}
COLORS = {
    "bf16": "#3565a8",
    "fp16": "#6488b5",
    "int8": "#8654a3",
    "fp8_dynamic": "#25857a",
    "nf4": "#d8832e",
}
BUDGETS = (0.0, 0.1, 0.5, 1.0, 2.0)
CONFIG_COLUMNS = [
    "acquisition_id",
    "campaign",
    "comparison_block",
    "task_id",
    "configuration_id",
    "group_id",
    "model_id",
    "family",
    "lineage",
    "recipe",
    "batch_size",
    "context_length",
    "new_tokens",
    "ppl",
    "delta_ppl",
    "delta_nll",
    "task_acc_norm",
    "quality_paired",
    "quality_batch_matches_workload",
    "frontier_eligible",
    "frontier_member",
    "decode_j_per_token",
    "request_gpu_j_per_output_token",
    "request_energy_ci_low",
    "request_energy_ci_high",
    "request_frontier_eligible",
    "request_frontier_member",
    "energy_ci_low",
    "energy_ci_high",
    "repeat_count",
    "valid_energy_repeats",
    "request_p50_ms",
    "ttft_p50_ms",
    "itl_p95_ms",
    "request_throughput_tok_s",
    "decode_throughput_tok_s",
    "peak_gib",
    "source_digest",
    "execution_mode",
    "phase",
    "performance_key",
    "context_key",
    "history_key",
]
REPEAT_COLUMNS = [
    "acquisition_id",
    "campaign",
    "comparison_block",
    "task_id",
    "configuration_id",
    "model_id",
    "recipe",
    "batch_size",
    "context_length",
    "new_tokens",
    "acquisition_order",
    "repeat",
    "energy_valid",
    "source_digest",
    "prefill_energy_valid",
    "prefill_raw_j",
    "prefill_reason",
    "total_energy_valid",
    "total_raw_j",
    "total_reason",
    "request_gpu_j_per_output_token",
    "decode_j_per_token",
    "decode_j",
    "decode_tokens",
    "request_ms",
    "ttft_ms",
    "decode_s",
    "request_throughput_tok_s",
    "temperature_c",
    "started_server_epoch",
]
BAD_COLUMNS = [
    "acquisition_id",
    "campaign",
    "task_id",
    "configuration_id",
    "status",
    "reason",
    "model_id",
    "recipe",
    "batch_size",
    "context_length",
    "source",
]


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def read_jsonl(path, issues):
    rows = []
    for index, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("JSON row is not an object")
            rows.append(row)
        except (ValueError, TypeError) as error:
            issues.append(
                {"status": "invalid_json", "reason": str(error), "source": f"{path}:{index}"}
            )
    return rows


def energy_interval(measurements, energy_key="decode_energy", tokens_key="decode_tokens"):
    """Bootstrap matched (joules, tokens) repeats; intervals describe this job only."""
    if not measurements:
        return None, None
    joules = np.asarray([row[energy_key]["raw_j"] for row in measurements], dtype=float)
    tokens = np.asarray([row[tokens_key] for row in measurements], dtype=float)
    if len(joules) < 2:
        return None, None
    draws = np.random.default_rng(0).integers(0, len(joules), size=(2000, len(joules)))
    ratios = joules[draws].sum(axis=1) / tokens[draws].sum(axis=1)
    low, high = np.quantile(ratios, [0.025, 0.975])
    return float(low), float(high)


def validation_error(row):
    try:
        config = row["configuration"]
        for key in (
            "device",
            "runtime",
            "model",
            "recipe",
            "workload",
            "quality_protocol",
            "data_sha256",
            "source_digest",
        ):
            config[key]
        for key in (
            "task_id",
            "configuration_id",
            "energy_probe",
            "energy_isolated",
            "memory",
            "weights",
            "amplified_prefill",
        ):
            row[key]
        model = config["model"]
        for key in ("id", "family", "lineage", "tokenizer_sha256"):
            model[key]
        measurements = row["measurements"]
        if not measurements:
            return "complete row has no performance repeats"
        for measurement in measurements:
            if (
                not finite(measurement["request_s"])
                or measurement["request_s"] <= 0
                or measurement["decode_tokens"] <= 0
            ):
                return "nonpositive request duration or decode token count"
            for key in ("ttft_s", "itl_s", "decode_energy"):
                measurement[key]
            energy = measurement["decode_energy"]
            if energy.get("valid") and (not finite(energy.get("raw_j")) or energy["raw_j"] <= 0):
                return "energy marked valid without positive finite joules"
        ppl, arc = row["quality"]["ppl"], row["quality"]["arc"]
        if not finite(ppl["ppl"]) or ppl["ppl"] <= 0 or not finite(ppl["nll"]):
            return "invalid perplexity or NLL"
        ppl["token_ids_sha256"]
        arc["item_ids_sha256"]
        if not finite(arc["acc_norm"]) or not 0 <= arc["acc_norm"] <= 1:
            return "invalid normalized ARC accuracy"
        if ppl.get("scored_tokens") and ppl.get("nll_sum") is not None:
            if not math.isclose(
                math.exp(ppl["nll_sum"] / ppl["scored_tokens"]), ppl["ppl"], rel_tol=1e-7
            ):
                return "perplexity does not match token-weighted NLL"
        if arc.get("items") and not math.isclose(
            float(np.mean([item["correct_norm"] for item in arc["items"]])),
            arc["acc_norm"],
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            return "ARC accuracy does not match recorded item outcomes"
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        return f"incomplete metric schema: {error}"
    return None


def comparison_signatures(row):
    """Vary only the named workload axis; retain model, software and data identity."""
    config = row["configuration"]
    common = {
        key: config.get(key)
        for key in (
            "model",
            "device",
            "runtime",
            "recipe",
            "source_digest",
            "data_sha256",
            "quality_protocol",
            "cache_policy",
        )
    }
    common["energy_probe"] = {key: row["energy_probe"].get(key) for key in ("source", "domain")}
    common["campaign"] = row.get("_analysis_campaign", "primary")
    mode_round = re.search(r"round[_-]\d+", config.get("execution_mode", ""))
    common["counterbalanced_round"] = mode_round.group(0) if mode_round else None
    workload = config["workload"]
    # B1 and exploratory batches have different explicit labels but use the same quiet policy.
    mode = config.get("execution_mode", "unknown")
    common["execution_policy"] = "quiet_cached" if mode.startswith("quiet_cached") else mode
    performance_common = dict(common)
    performance_common["quality_protocol"] = {
        key: value for key, value in config["quality_protocol"].items() if key != "batch_size"
    }
    batch = digest(
        performance_common
        | {"context_length": workload["context_length"], "new_tokens": workload["new_tokens"]}
    )
    context = digest(
        common | {"batch_size": workload["batch_size"], "new_tokens": workload["new_tokens"]}
    )
    model = config["model"]
    history = digest(
        {
            "model_id": model["id"],
            "weights_sha256": model.get("weights_sha256"),
            "tokenizer_sha256": model["tokenizer_sha256"],
            "recipe": config["recipe"],
            "workload": workload,
            "quality_protocol": config["quality_protocol"],
            "data_sha256": config["data_sha256"],
            "gpu_model": config["device"].get("name"),
            "ppl_tokens": row["quality"]["ppl"]["token_ids_sha256"],
            "arc_items": row["quality"]["arc"]["item_ids_sha256"],
        }
    )
    return batch, context, history


def discover_rows(session):
    """Choose each campaign's canonical file, excluding diagnostic/per-model copies."""
    issues, sources, origins, rows, seen = [], [], {}, [], set()
    roots = [("primary", session)]
    roots.extend(
        (f"campaigns/{path.name}", path)
        for path in sorted((session / "campaigns").glob("*"))
        if path.is_dir()
    )
    for campaign, directory in roots:
        canonical = directory / "results.jsonl"
        phase_paths = sorted(directory.glob("runs/*/results.jsonl"))
        phase_for_record = defaultdict(list)
        for phase_path in phase_paths:
            for row in read_jsonl(phase_path, []):
                if phase_path.parent.name not in phase_for_record[digest(row)]:
                    phase_for_record[digest(row)].append(phase_path.parent.name)
        paths = [canonical] if canonical.is_file() else phase_paths
        # Phase files establish acquisition/round provenance even when canonical data exists.
        sources.extend(phase_paths)
        canonical_occurrences = Counter()
        for path in paths:
            sources.append(path)
            for original in read_jsonl(path, issues):
                task = original.get("task_id")
                if not task:
                    issues.append(
                        {
                            "campaign": campaign,
                            "status": "invalid_identity",
                            "reason": "task_id missing",
                            "source": str(path),
                        }
                    )
                    continue
                record_hash = digest(original)
                candidates = phase_for_record.get(record_hash, [])
                if path != canonical:
                    phase = path.parent.name
                elif candidates:
                    occurrence = canonical_occurrences[record_hash]
                    canonical_occurrences[record_hash] += 1
                    phase = candidates[min(occurrence, len(candidates) - 1)]
                else:
                    phase = "canonical"
                copy_key = (campaign, phase, record_hash)
                if copy_key in seen:
                    continue  # Identical consolidation copies are not new acquisitions.
                seen.add(copy_key)
                acquisition = digest(
                    {"campaign": campaign, "phase": phase, "task_id": task, "record": record_hash}
                )
                row = dict(original)
                row.update(
                    _analysis_campaign=campaign,
                    _analysis_phase=phase,
                    _analysis_acquisition_id=acquisition,
                    _analysis_original_configuration_id=original.get("configuration_id"),
                )
                rows.append(row)
                origins[acquisition] = (path, directory)
    return rows, origins, issues, sources


def load_frames(session):
    session = Path(session).resolve()
    rows, origins, issues, sources = discover_rows(session)
    valid = []
    for row in rows:
        task, acquisition = row["task_id"], row["_analysis_acquisition_id"]
        status = row.get("status", "unknown")
        error = validation_error(row) if status == "complete" else None
        if status != "complete" or error:
            config = row.get("configuration", {})
            model, recipe, workload = (
                config.get("model", {}),
                config.get("recipe", {}),
                config.get("workload", {}),
            )
            source_path, campaign_root = origins[acquisition]
            if not model:
                matches = list(campaign_root.glob(f"runs/*/jobs/{task}.json")) + list(
                    campaign_root.glob(f"jobs/{task}.json")
                )
                if matches:
                    spec = json.loads(matches[0].read_text())
                    sources.append(matches[0])
                    model, recipe, workload = (
                        spec.get("artifact", {}).get("spec", {}),
                        {"id": spec.get("recipe")},
                        spec.get("workload", {}),
                    )
            issues.append(
                {
                    "acquisition_id": acquisition,
                    "campaign": row["_analysis_campaign"],
                    "task_id": task,
                    "configuration_id": row.get("configuration_id"),
                    "status": "invalid_complete" if error else status,
                    "reason": error or row.get("reason", ""),
                    "model_id": model.get("id"),
                    "recipe": recipe.get("id"),
                    "batch_size": workload.get("batch_size"),
                    "context_length": workload.get("context_length"),
                    "source": str(source_path),
                }
            )
        else:
            valid.append(row)
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from quant_frontier.analysis import aggregate, comparison_key

    blocks = defaultdict(list)
    for row in valid:
        blocks[(row["_analysis_campaign"], row["_analysis_phase"], comparison_key(row))].append(row)
    points, by_configuration = [], {}
    for (campaign, phase, raw_group), members in blocks.items():
        # Two loads of one configuration without a round label cannot select an arbitrary float reference.
        ambiguous = any(
            count > 1 for count in Counter(row["configuration_id"] for row in members).values()
        )
        partitions = [[row] for row in members] if ambiguous else [members]
        for partition in partitions:
            cloned = []
            block_id = digest(
                {
                    "campaign": campaign,
                    "phase": phase,
                    "group": raw_group,
                    "unpaired_acquisition": partition[0]["_analysis_acquisition_id"]
                    if ambiguous
                    else None,
                }
            )
            for row in partition:
                row["_analysis_comparison_block"] = block_id
                row["_analysis_pairing_status"] = (
                    "ambiguous_repeated_configuration_unpaired"
                    if ambiguous
                    else "within_campaign_phase"
                )
                acquisition = row["_analysis_acquisition_id"]
                by_configuration[acquisition] = row
                cloned.append(dict(row, configuration_id=acquisition))
            for point in aggregate(cloned):
                point["group_id"] = block_id
                points.append(point)
    configs, repeats, items, windows = [], [], [], []
    for point in points:
        row = by_configuration[point["configuration_id"]]
        config, measurements = row["configuration"], row["measurements"]
        identity = {
            key: point[key]
            for key in (
                "configuration_id",
                "model_id",
                "recipe",
                "batch_size",
                "context_length",
                "new_tokens",
            )
        }
        identity.update(
            task_id=row["task_id"],
            configuration_id=row["_analysis_original_configuration_id"],
            acquisition_id=row["_analysis_acquisition_id"],
            campaign=row["_analysis_campaign"],
            comparison_block=row["_analysis_comparison_block"],
        )
        energy_ok = point["decode_j_per_token"] is not None
        low, high = energy_interval(measurements) if energy_ok else (None, None)
        request_energy_ok = bool(
            row["energy_isolated"] and row["energy_probe"].get("available")
        ) and all(
            measurement.get("total_energy", {}).get("valid")
            and finite(measurement.get("total_energy", {}).get("raw_j"))
            and measurement["total_energy"]["raw_j"] > 0
            and finite(measurement.get("output_tokens"))
            and measurement["output_tokens"] > 0
            for measurement in measurements
        )
        request_low, request_high = (
            energy_interval(measurements, "total_energy", "output_tokens")
            if request_energy_ok
            else (None, None)
        )
        request_energy = (
            sum(m["total_energy"]["raw_j"] for m in measurements)
            / sum(m["output_tokens"] for m in measurements)
            if request_energy_ok
            else None
        )
        batch_key, context_key, history_key = comparison_signatures(row)
        entry = dict(point)
        accuracy_delta = point.get("task_accuracy_delta", {})
        accuracy_ci = accuracy_delta.get("ci95")
        entry.update(
            identity,
            source_digest=config["source_digest"],
            execution_mode=config.get("execution_mode", "unknown"),
            phase=row["_analysis_phase"],
            baseline_pairing_status=row["_analysis_pairing_status"],
            protocol_digest=digest(config["quality_protocol"]),
            hardware_runtime_digest=digest(
                {"device": config["device"], "runtime": config["runtime"]}
            ),
            model_artifact_digest=digest(config["model"]),
            scaling_stratum=digest(
                {
                    "campaign": row["_analysis_campaign"],
                    "source": config["source_digest"],
                    "protocol": config["quality_protocol"],
                    "device": config["device"],
                    "runtime": config["runtime"],
                    "data": config["data_sha256"],
                    "round": re.search(r"round[_-]\d+", config.get("execution_mode", "")).group(0)
                    if re.search(r"round[_-]\d+", config.get("execution_mode", ""))
                    else None,
                }
            ),
            performance_scaling_stratum=digest(
                {
                    "campaign": row["_analysis_campaign"],
                    "source": config["source_digest"],
                    "protocol": {
                        key: value
                        for key, value in config["quality_protocol"].items()
                        if key != "batch_size"
                    },
                    "device": config["device"],
                    "runtime": config["runtime"],
                    "data": config["data_sha256"],
                    "round": re.search(r"round[_-]\d+", config.get("execution_mode", "")).group(0)
                    if re.search(r"round[_-]\d+", config.get("execution_mode", ""))
                    else None,
                }
            ),
            performance_repeat_ids=json.dumps(
                sorted(item.get("repeat", index) for index, item in enumerate(measurements))
            ),
            gpu_name=config["device"].get("name"),
            gpu_uuid=config["device"].get("uuid"),
            data_sha256=config["data_sha256"],
            weights_sha256=config["model"].get("weights_sha256"),
            tokenizer_sha256=config["model"]["tokenizer_sha256"],
            repeat_count=len(measurements),
            valid_energy_repeats=sum(
                bool(item["decode_energy"].get("valid")) for item in measurements
            ),
            amplified_prefill_energy_valid=row.get("amplified_prefill", {})
            .get("energy", {})
            .get("valid"),
            amplified_prefill_raw_j=row.get("amplified_prefill", {}).get("energy", {}).get("raw_j"),
            energy_ci_low=low,
            energy_ci_high=high,
            request_gpu_j_per_output_token=request_energy,
            request_energy_ci_low=request_low,
            request_energy_ci_high=request_high,
            request_energy_valid=request_energy_ok,
            request_energy_window="backend generation request: prefill+decode; excludes outer host/H2D/service overhead",
            request_frontier_eligible=bool(
                point["quality_paired"]
                and point["quality_batch_matches_workload"]
                and request_energy_ok
            ),
            request_frontier_member=False,
            energy_sd=float(
                np.std(
                    [
                        item["decode_energy"]["raw_j"] / item["decode_tokens"]
                        for item in measurements
                    ],
                    ddof=1,
                )
            )
            if energy_ok and len(measurements) > 1
            else None,
            energy_cv_pct=None,
            performance_key=batch_key,
            context_key=context_key,
            history_key=history_key,
            scored_tokens=row["quality"]["ppl"].get("scored_tokens"),
            arc_n=len(row["quality"]["arc"].get("items", [])),
            frontier_eligible=bool(
                point["quality_paired"] and point["quality_batch_matches_workload"] and energy_ok
            ),
            request_p50_ms=point["request_p50_s"] * 1000,
            ttft_p50_ms=point["ttft_p50_s"] * 1000,
            itl_p95_ms=point["itl_p95_s"] * 1000 if point["itl_p95_s"] is not None else None,
            peak_gib=point["peak_bytes"] / 2**30,
            observed_peak_gib=max(point["peak_bytes"], point["sampled_process_peak_bytes"]) / 2**30,
            weight_accounting_status="lower_bound_incomplete_INT8_state_SCB"
            if point["recipe"] == "int8"
            else "as_recorded",
            compute_precision_note="LLM.int8 mixed precision; BF16 inputs may be cast to FP16 internally"
            if point["recipe"] == "int8"
            else config["recipe"].get("compute_dtype", "as_recorded"),
            resident_weight_gib=row["weights"].get("resident_weight_and_quant_metadata_bytes", 0)
            / 2**30
            if row["weights"].get("resident_weight_and_quant_metadata_bytes") is not None
            else None,
            task_accuracy_delta_pp=accuracy_delta.get("mean", 0) * 100 if accuracy_delta else None,
            task_accuracy_ci_low_pp=accuracy_ci[0] * 100 if accuracy_ci else None,
            task_accuracy_ci_high_pp=accuracy_ci[1] * 100 if accuracy_ci else None,
        )
        if entry["energy_sd"] is not None:
            entry["energy_cv_pct"] = entry["energy_sd"] / point["decode_j_per_token"] * 100
        entry["request_throughput_tok_s"] = sum(
            item.get("output_tokens", point["new_tokens"] * point["batch_size"])
            for item in measurements
        ) / sum(item["request_s"] for item in measurements)
        decode_seconds = sum(
            item.get("decode_s", max(item["request_s"] - item["ttft_s"], 0))
            for item in measurements
        )
        entry["decode_throughput_tok_s"] = (
            sum(item["decode_tokens"] for item in measurements) / decode_seconds
            if decode_seconds > 0
            else None
        )
        configs.append(entry)
        for index, measurement in enumerate(measurements):
            energy = measurement["decode_energy"]
            valid_energy = energy_ok and energy.get("valid", False)
            repeats.append(
                identity
                | {
                    "acquisition_order": index + 1,
                    "repeat": measurement.get("repeat", index),
                    "energy_valid": valid_energy,
                    "source_digest": config["source_digest"],
                    "prefill_energy_valid": measurement.get("prefill_energy", {}).get("valid"),
                    "prefill_raw_j": measurement.get("prefill_energy", {}).get("raw_j"),
                    "prefill_reason": measurement.get("prefill_energy", {}).get("reason"),
                    "total_energy_valid": measurement.get("total_energy", {}).get("valid"),
                    "total_raw_j": measurement.get("total_energy", {}).get("raw_j"),
                    "total_reason": measurement.get("total_energy", {}).get("reason"),
                    "request_gpu_j_per_output_token": measurement["total_energy"]["raw_j"]
                    / measurement["output_tokens"]
                    if request_energy_ok
                    else None,
                    "decode_j_per_token": energy["raw_j"] / measurement["decode_tokens"]
                    if valid_energy
                    else None,
                    "decode_j": energy.get("raw_j"),
                    "decode_tokens": measurement["decode_tokens"],
                    "request_ms": measurement["request_s"] * 1000,
                    "ttft_ms": measurement["ttft_s"] * 1000,
                    "decode_s": measurement.get("decode_s"),
                    "request_throughput_tok_s": measurement.get(
                        "output_tokens", point["new_tokens"] * point["batch_size"]
                    )
                    / measurement["request_s"],
                    "temperature_c": measurement.get("temperature_c"),
                    "started_server_epoch": measurement.get("started_server_epoch"),
                }
            )
        for item in row["quality"]["arc"].get("items", []):
            items.append(
                identity
                | {key: value for key, value in item.items() if not isinstance(value, (dict, list))}
            )
        for index, window in enumerate(row["quality"]["ppl"].get("blocks", [])):
            windows.append(identity | {"window": index, **window})
    configurations = pd.DataFrame(configs) if configs else pd.DataFrame(columns=CONFIG_COLUMNS)
    if not configurations.empty:
        baseline_keys = ["group_id", "model_id"]
        refs = configurations[configurations.recipe.isin(["bf16", "fp16"])].sort_values("recipe")
        refs = refs.drop_duplicates(baseline_keys)
        metrics = [
            "ppl",
            "decode_j_per_token",
            "request_gpu_j_per_output_token",
            "request_p50_ms",
            "peak_gib",
            "request_throughput_tok_s",
        ]
        refs = refs[baseline_keys + metrics].rename(
            columns={key: "own_baseline_" + key for key in metrics}
        )
        configurations = configurations.merge(
            refs, on=baseline_keys, how="left", validate="many_to_one"
        )
        for metric in metrics:
            configurations[metric + "_change_pct"] = (
                configurations[metric] / configurations["own_baseline_" + metric] - 1
            ) * 100
        configurations["own_checkpoint_delta_ppl"] = (
            configurations.ppl - configurations.own_baseline_ppl
        )
        primary_sources = set(
            configurations.loc[configurations.campaign == "primary", "source_digest"]
        )
        configurations["source_changed_from_primary"] = ~configurations.source_digest.isin(
            primary_sources
        )
        from quant_frontier.metrics import pareto

        for _group, members in configurations.groupby("group_id"):
            candidates = members[members.request_frontier_eligible].to_dict("records")
            frontier = {
                row["acquisition_id"]
                for row in pareto(
                    candidates, ["delta_ppl", "request_gpu_j_per_output_token", "request_p50_ms"]
                )
            }
            configurations.loc[members.index, "request_frontier_member"] = (
                members.acquisition_id.isin(frontier)
            )
    return (
        {
            "configurations": configurations,
            "repeats": pd.DataFrame(repeats, columns=REPEAT_COLUMNS),
            "arc_items": pd.DataFrame(items),
            "ppl_windows": pd.DataFrame(windows),
            "bad_cases": pd.DataFrame(issues).reindex(columns=BAD_COLUMNS),
        },
        sorted(set(sources)),
        rows,
    )


def quality_choices(
    configs,
    budgets=BUDGETS,
    *,
    energy_field="decode_j_per_token",
    eligible_field="frontier_eligible",
):
    rows = []
    for group_id, members in configs.groupby("group_id", sort=True):
        eligible = members[members[eligible_field]]
        for budget in budgets:
            candidates = eligible[eligible.delta_ppl <= budget]
            if candidates.empty:
                rows.append(
                    {
                        "group_id": group_id,
                        "family": members.iloc[0].family,
                        "context_length": members.iloc[0].context_length,
                        "batch_size": members.iloc[0].batch_size,
                        "max_delta_ppl": budget,
                        "eligible_count": 0,
                        "min_energy_model": None,
                        "min_energy_recipe": None,
                        "min_energy_j_per_token": None,
                        "min_latency_recipe": None,
                        "min_latency_ms": None,
                    }
                )
                continue
            energy = candidates.sort_values([energy_field, "request_p50_ms"]).iloc[0]
            latency = candidates.sort_values(["request_p50_ms", energy_field]).iloc[0]
            rows.append(
                {
                    "group_id": group_id,
                    "family": energy.family,
                    "context_length": energy.context_length,
                    "batch_size": energy.batch_size,
                    "max_delta_ppl": budget,
                    "eligible_count": len(candidates),
                    "min_energy_model": energy.model_id,
                    "min_energy_recipe": energy.recipe,
                    "min_energy_j_per_token": energy[energy_field],
                    "energy_metric": energy_field,
                    "min_energy_latency_ms": energy.request_p50_ms,
                    "min_latency_model": latency.model_id,
                    "min_latency_recipe": latency.recipe,
                    "min_latency_ms": latency.request_p50_ms,
                    "min_latency_j_per_token": latency[energy_field],
                }
            )
    return pd.DataFrame(rows)


def matched_scaling(configs, key, varying, *, energy_field="decode_j_per_token"):
    rows = []
    for _, members in configs.groupby(key, sort=True):
        if members[varying].nunique() < 2:
            continue
        members = members.sort_values(varying)
        reference = members.iloc[0]
        for _, row in members.iterrows():
            rows.append(
                row.to_dict()
                | {
                    "reference_configuration_id": reference.configuration_id,
                    "reference_value": reference[varying],
                    "energy_ratio": row[energy_field] / reference[energy_field]
                    if pd.notna(reference[energy_field]) and pd.notna(row[energy_field])
                    else None,
                    "energy_metric": energy_field,
                    "latency_ratio": row.request_p50_ms / reference.request_p50_ms,
                    "throughput_speedup": row.request_throughput_tok_s
                    / reference.request_throughput_tok_s,
                }
            )
    return pd.DataFrame(rows)


def observed_memory_choices(configs):
    """Posthoc observed-peak filtering; these are not new runs under lower caps."""
    rows = []
    if configs.empty:
        return pd.DataFrame()
    selected = configs[
        configs.request_frontier_eligible
        & configs.execution_mode.str.contains("matched_batch_quality", regex=False)
    ]
    for group_id, group in selected.groupby("group_id"):
        first = group.iloc[0]
        for cap in (4, 6, 8, 12):
            for budget in BUDGETS:
                candidates = group[(group.observed_peak_gib <= cap) & (group.delta_ppl <= budget)]
                best = (
                    candidates.sort_values(
                        ["request_gpu_j_per_output_token", "request_p50_ms"]
                    ).iloc[0]
                    if not candidates.empty
                    else None
                )
                rows.append(
                    {
                        "campaign": first.campaign,
                        "group_id": group_id,
                        "source_digest": first.source_digest,
                        "family": first.family,
                        "batch_size": first.batch_size,
                        "context_length": first.context_length,
                        "observed_peak_cap_gib": cap,
                        "max_delta_ppl": budget,
                        "feasible_measured_candidates": len(candidates),
                        "min_energy_recipe": best.recipe if best is not None else None,
                        "min_request_gpu_j_per_output_token": best.request_gpu_j_per_output_token
                        if best is not None
                        else None,
                        "request_p50_ms": best.request_p50_ms if best is not None else None,
                        "observed_peak_gib": best.observed_peak_gib if best is not None else None,
                        "interpretation": "Posthoc MAX(allocator peak, NVML process peak) filter on runs admitted under 12 GiB; not validation of execution under the lower hypothetical cap.",
                    }
                )
    return pd.DataFrame(rows)


def paired_recipe_changes(
    configs,
    raw_rows,
    *,
    energy_field="decode_j_per_token",
    energy_key="decode_energy",
    tokens_key="decode_tokens",
):
    """Compare matching repeat IDs within one workload; never pair across contexts."""
    rows = []
    records = {
        row.get("_analysis_acquisition_id"): row
        for row in raw_rows
        if row.get("status") == "complete"
    }
    for (_group, _model), members in configs.groupby(["group_id", "model_id"], sort=True):
        references = members[members.recipe.isin(["bf16", "fp16"])].sort_values("recipe")
        if references.empty:
            continue
        baseline = references.iloc[0]
        for current in members.itertuples():
            if (
                current.recipe in ("bf16", "fp16")
                or pd.isna(getattr(current, energy_field))
                or pd.isna(baseline[energy_field])
            ):
                continue
            raw_baseline = records[baseline.acquisition_id]["measurements"]
            raw_current = records[current.acquisition_id]["measurements"]
            left = {item.get("repeat"): item for item in raw_baseline}
            right = {item.get("repeat"): item for item in raw_current}
            if (
                None in left
                or None in right
                or set(left) != set(right)
                or len(left) != len(raw_baseline)
                or len(right) != len(raw_current)
            ):
                continue
            ids = sorted(left)
            if len(ids) < 2:
                continue
            draws = np.random.default_rng(0).integers(0, len(ids), size=(10000, len(ids)))
            base_j, current_j = [
                np.asarray([side[key][energy_key]["raw_j"] for key in ids])
                for side in (left, right)
            ]
            base_t, current_t = [
                np.asarray([side[key][tokens_key] for key in ids]) for side in (left, right)
            ]
            base_rates = base_j[draws].sum(axis=1) / base_t[draws].sum(axis=1)
            current_rates = current_j[draws].sum(axis=1) / current_t[draws].sum(axis=1)
            changes = (current_rates / base_rates - 1) * 100
            low, high = np.quantile(changes, [0.025, 0.975])
            temperatures = [
                [
                    side[key].get("temperature_c")
                    for key in ids
                    if finite(side[key].get("temperature_c"))
                ]
                for side in (left, right)
            ]
            rows.append(
                {
                    "configuration_id": current.configuration_id,
                    "acquisition_id": current.acquisition_id,
                    "baseline_acquisition_id": baseline.acquisition_id,
                    "campaign": current.campaign,
                    "phase": current.phase,
                    "comparison_block": current.comparison_block,
                    "source_digest": current.source_digest,
                    "protocol_digest": current.protocol_digest,
                    "hardware_runtime_digest": current.hardware_runtime_digest,
                    "model_artifact_digest": current.model_artifact_digest,
                    "data_sha256": current.data_sha256,
                    "baseline_configuration_id": baseline.configuration_id,
                    "group_id": current.group_id,
                    "model_id": current.model_id,
                    "recipe": current.recipe,
                    "batch_size": current.batch_size,
                    "context_length": current.context_length,
                    "paired_repeats": len(ids),
                    "repeat_ids": json.dumps(ids),
                    "energy_change_pct": (
                        getattr(current, energy_field) / baseline[energy_field] - 1
                    )
                    * 100,
                    "energy_change_ci_low_pct": float(low),
                    "energy_change_ci_high_pct": float(high),
                    "energy_change_ci_contains_zero": bool(low <= 0 <= high),
                    "request_p50_change_pct": (current.request_p50_ms / baseline.request_p50_ms - 1)
                    * 100,
                    "baseline_temperature_min_c": min(temperatures[0]) if temperatures[0] else None,
                    "baseline_temperature_max_c": max(temperatures[0]) if temperatures[0] else None,
                    "current_temperature_min_c": min(temperatures[1]) if temperatures[1] else None,
                    "current_temperature_max_c": max(temperatures[1]) if temperatures[1] else None,
                    "pairing_basis": "same workload/corpus/tokenizer/source and repeat IDs under frozen prompt_rows protocol; performance prompt hashes not recorded",
                    "interval_caveat": "10000-resample paired-repeat bootstrap; sequential separate jobs; excludes thermal history, reload and session uncertainty",
                    "energy_metric": energy_field,
                }
            )
    return pd.DataFrame(rows)


def historical_comparison(current, previous_directory):
    if (
        previous_directory is None
        or not (Path(previous_directory) / "results.jsonl").is_file()
        or current.empty
    ):
        return pd.DataFrame(), []
    old_frames, sources, _ = load_frames(previous_directory)
    previous = old_frames["configurations"]
    previous = previous[
        (previous.model_id == "smollm3-3b")
        & (previous.batch_size == 1)
        & (previous.context_length == 512)
        & ~previous.execution_mode.str.contains("counterbalanced", regex=False)
    ]
    present = current[
        (current.campaign == "primary")
        & (current.model_id == "smollm3-3b")
        & (current.batch_size == 1)
        & (current.context_length == 512)
        & ~current.execution_mode.str.contains("counterbalanced", regex=False)
    ]
    excluded_present = present.history_key.duplicated(keep=False)
    excluded_previous = previous.history_key.duplicated(keep=False)
    present = present[~excluded_present]
    previous = previous[~excluded_previous]
    merged = present.merge(
        previous, on="history_key", suffixes=("_oct18", "_oct16"), validate="one_to_one"
    )
    merged["comparison_warning"] = (
        "Separate sessions, sources, execution labels and prompt-repeat coverage; descriptive comparison only; repeats are never pooled"
    )
    merged.attrs["ambiguous_history_acquisitions_excluded"] = int(
        excluded_present.sum() + excluded_previous.sum()
    )
    merged.attrs["counterbalanced_current_acquisitions_excluded"] = int(
        current.execution_mode.str.contains("counterbalanced", regex=False).sum()
    )
    return merged, sources


def independent_load_summary(changes):
    """The observation is a load pair, not each request from that pair."""
    if changes.empty:
        return pd.DataFrame()
    keys = [
        "campaign",
        "model_id",
        "recipe",
        "batch_size",
        "context_length",
        "source_digest",
        "protocol_digest",
        "hardware_runtime_digest",
        "model_artifact_digest",
        "data_sha256",
    ]
    rows = []
    for identity, members in changes.groupby(keys, sort=True):
        unique_pairs = members.drop_duplicates(["acquisition_id", "baseline_acquisition_id"])
        baseline_reused = unique_pairs.baseline_acquisition_id.nunique() != len(unique_pairs)
        values = unique_pairs.energy_change_pct.to_numpy(dtype=float)
        low = high = None
        # Few load pairs justify a descriptive range, not a precise-looking inferential interval.
        if len(values) >= 5 and not baseline_reused:
            draws = np.random.default_rng(0).choice(values, size=(2000, len(values)), replace=True)
            low, high = (float(value) for value in np.quantile(draws.mean(axis=1), [0.025, 0.975]))
        rows.append(
            dict(zip(keys, identity, strict=True))
            | {
                "load_pairs": len(unique_pairs),
                "baseline_loads": unique_pairs.baseline_acquisition_id.nunique(),
                "request_repeats_total": int(unique_pairs.paired_repeats.sum()),
                "mean_energy_change_pct": float(values.mean()),
                "min_energy_change_pct": float(values.min()),
                "max_energy_change_pct": float(values.max()),
                "load_pair_ci_low_pct": low,
                "load_pair_ci_high_pct": high,
                "baseline_reused": bool(baseline_reused),
                "uncertainty_note": "Model-load pairs within one allocation; requests are nested, never independent load replicates. Fewer than five pairs are descriptive only.",
            }
        )
    return pd.DataFrame(rows)


def stage_nsight(session, output, raw_rows, *, plots=True):
    """Build a writable local view; verified raw diagnostic files remain untouched."""
    measured = [
        row for row in raw_rows if row.get("status") == "complete" and validation_error(row) is None
    ]
    by_task, by_configuration = defaultdict(list), defaultdict(list)
    for row in measured:
        by_task[row["task_id"]].append(row)
        by_configuration[row["configuration_id"]].append(row)
    selected, join_issues, spec_sources = {}, [], []
    for path in sorted((session / "diagnostics").glob("*/nsight/*/profile.json")):
        record = json.loads(path.read_text())
        task = record.get("task_id")
        candidates = by_task.get(task, [])
        reason = None
        if not candidates:
            reason = "missing_completed_measurement"
        elif len(candidates) != 1:
            reason = "ambiguous_task_acquisitions"
        elif len(by_configuration[candidates[0]["configuration_id"]]) != 1:
            reason = "ambiguous_configuration_acquisitions"
        elif record.get("configuration_id") != candidates[0]["configuration_id"]:
            reason = "profile_configuration_mismatch"
        row = candidates[0] if len(candidates) == 1 else None
        spec_path = path.parent.parent.parent / "jobs" / f"{task}.json"
        spec = json.loads(spec_path.read_text()) if spec_path.is_file() else {}
        if spec:
            spec_sources.append(spec_path)
            if (
                record.get("job_spec_sha256")
                and hashlib.sha256(spec_path.read_bytes()).hexdigest() != record["job_spec_sha256"]
            ):
                reason = reason or "profile_job_spec_hash_mismatch"
        elif record.get("job_spec_sha256"):
            reason = reason or "profile_job_spec_missing"
        if row is not None:
            config = row["configuration"]
            if (
                record.get("model") != config["model"]["id"]
                or record.get("recipe") != config["recipe"]["id"]
            ):
                reason = reason or "profile_model_recipe_mismatch"
            profile_source = record.get("source_digest", spec.get("source_digest"))
            if profile_source and profile_source != config["source_digest"]:
                reason = reason or "profile_source_mismatch"
            if spec.get("workload") and spec["workload"] != config["workload"]:
                reason = reason or "profile_workload_mismatch"
        if reason:
            join_issues.append(
                {
                    "task_id": task,
                    "profile": str(path),
                    "join_status": reason,
                    "candidate_acquisition_ids": json.dumps(
                        [item["_analysis_acquisition_id"] for item in candidates]
                    ),
                }
            )
            continue
        rank = (
            bool(record.get("complete")),
            record.get("nsys", {}).get("returncode") == 0,
            record.get("nsys_stats", {}).get("returncode") == 0,
            "precision-followup" in path.parts,
            path.stat().st_mtime_ns,
        )
        if task not in selected or rank > selected[task][0]:
            selected[task] = (rank, path, row)
    if not selected:
        empty = pd.DataFrame()
        empty.attrs["join_issues"] = join_issues
        return empty, spec_sources
    view = output / "nsight"
    task_root = view / "nsight"
    if task_root.is_symlink():
        task_root.unlink()
    elif task_root.exists():
        shutil.rmtree(task_root)
    task_root.mkdir(parents=True)
    staged, sources = [], []
    suffixes = {".json", ".csv", ".log", ".txt", ".nsys-rep", ".ncu-rep"}
    for task, (_, profile, measured_row) in sorted(selected.items()):
        target = task_root / task
        for original in profile.parent.rglob("*"):
            relative = original.relative_to(profile.parent)
            if (
                original.is_file()
                and not original.is_symlink()
                and original.suffix in suffixes
                and "tmp" not in relative.parts
            ):
                copied = target / relative
                copied.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original, copied)
                sources.append(original)
        staged.append(
            {
                "task_id": task,
                "source_profile": str(profile),
                "source_profile_sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
                "acquisition_id": measured_row["_analysis_acquisition_id"],
                "campaign": measured_row["_analysis_campaign"],
                "source_digest": measured_row["configuration"]["source_digest"],
                "quality_protocol_digest": digest(
                    measured_row["configuration"]["quality_protocol"]
                ),
            }
        )
    clean_rows = [
        {key: value for key, value in row.items() if not key.startswith("_analysis_")}
        | {
            "analysis_acquisition_id": row["_analysis_acquisition_id"],
            "analysis_campaign": row["_analysis_campaign"],
            "analysis_phase": row["_analysis_phase"],
        }
        for row in measured
        if len(by_task[row["task_id"]]) == 1 and len(by_configuration[row["configuration_id"]]) == 1
    ]
    (view / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in clean_rows))
    from quant_frontier.analysis import aggregate

    points = aggregate(
        [
            row
            for row in clean_rows
            if row.get("status") == "complete" and validation_error(row) is None
        ]
    )
    (view / "points.json").write_text(json.dumps(points, indent=2) + "\n")
    (view / "staging-manifest.json").write_text(
        json.dumps(
            {
                "source_session": str(session),
                "selected_profiles": staged,
                "join_issues": join_issues,
                "raw_files_unchanged": True,
                "native_files_copied_locally_for_safe_provenance_validation": True,
            },
            indent=2,
        )
        + "\n"
    )
    spec = spec_from_file_location(
        "next_session_nsight_reporting", ROOT / "scripts/report_nsight.py"
    )
    reporter = module_from_spec(spec)
    spec.loader.exec_module(reporter)
    # The analyzer renders its own PNG/SVG overview in the dedicated figures/ folder.
    reported = reporter.report(view, plots=False)
    frame = pd.DataFrame(reported)
    frame.attrs["join_issues"] = join_issues
    return frame, sorted(set(sources + spec_sources))


def label(row):
    prefix = "QAT " if row.lineage == "vendor_qat" else ""
    return prefix + row.recipe


def slug(value):
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", str(value))


def save_figure(figure, output, name, caption, figures):
    figure.text(0.02, 0.01, caption, fontsize=8, color="#475569", va="bottom", wrap=True)
    figure.tight_layout(rect=(0, 0.06, 1, 0.94))
    for extension in ("png", "svg"):
        figure.savefig(
            output / f"{name}.{extension}", dpi=180, bbox_inches="tight", facecolor="white"
        )
    plt.close(figure)
    figures.append(name)


def draw_plots(frames, output):
    configs, repeats, figures = frames["configurations"], frames["repeats"], []
    if configs.empty:
        return figures
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    quality_plots = configs[(configs.batch_size == 1) | configs.quality_batch_matches_workload]
    for group_id, members in quality_plots.groupby("group_id", sort=True):
        members = members.assign(_order=members.recipe.map(RECIPE_ORDER).fillna(99)).sort_values(
            ["model_id", "_order"]
        )
        first = members.iloc[0]
        names = [label(row) for row in members.itertuples()]
        colors = [COLORS.get(row.recipe, "#64748b") for row in members.itertuples()]
        base = f"{slug(first.family)}_b{int(first.batch_size)}_c{int(first.context_length)}_{group_id[:8]}"
        if first.context_length == 512:
            fig, axes = plt.subplots(1, 3, figsize=(13, 5))
            for axis, field, title in zip(
                axes,
                ["delta_ppl", "decode_j_per_token", "request_p50_ms"],
                [
                    "ΔPPL vs original family float",
                    "Exploratory split-decode GPU energy (J/token)",
                    "Request p50 (ms)",
                ],
                strict=True,
            ):
                values = members[field].to_numpy(dtype=float)
                axis.bar(names, values, color=colors)
                if field == "decode_j_per_token":
                    for i, row in enumerate(members.itertuples()):
                        if pd.notna(row.energy_ci_low):
                            axis.errorbar(
                                i,
                                row.decode_j_per_token,
                                yerr=[
                                    [max(0, row.decode_j_per_token - row.energy_ci_low)],
                                    [max(0, row.energy_ci_high - row.decode_j_per_token)],
                                ],
                                fmt="none",
                                color="#111827",
                                capsize=3,
                            )
                axis.set_title(title)
                axis.tick_params(axis="x", rotation=35)
                axis.grid(axis="y", alpha=0.2)
            fig.suptitle(f"{first.family} · B{int(first.batch_size)}/C512 · precision ladder")
            save_figure(
                fig,
                output,
                "precision_ladder_" + base,
                "Same device/software/data group. Error bars: within-job 95% bootstrap energy intervals; missing baselines leave ΔPPL unavailable.",
                figures,
            )
        eligible = members[members.frontier_eligible]
        if not eligible.empty:
            fig, axis = plt.subplots(figsize=(7.5, 5.5))
            scatter = axis.scatter(
                eligible.delta_ppl,
                eligible.decode_j_per_token,
                c=eligible.request_p50_ms,
                cmap="viridis",
                s=100,
                edgecolors=[
                    "#111827" if row.frontier_member else "#cbd5e1" for row in eligible.itertuples()
                ],
                linewidths=[2.5 if row.frontier_member else 1 for row in eligible.itertuples()],
            )
            for row in eligible.itertuples():
                axis.annotate(
                    label(row),
                    (row.delta_ppl, row.decode_j_per_token),
                    xytext=(5, 6),
                    textcoords="offset points",
                )
                if pd.notna(row.energy_ci_low):
                    axis.errorbar(
                        row.delta_ppl,
                        row.decode_j_per_token,
                        yerr=[
                            [max(0, row.decode_j_per_token - row.energy_ci_low)],
                            [max(0, row.energy_ci_high - row.decode_j_per_token)],
                        ],
                        color="#64748b",
                        fmt="none",
                        capsize=3,
                        zorder=0,
                    )
            axis.set(
                xlabel="ΔPPL vs matching original family float",
                ylabel="Exploratory split-decode GPU energy (J/token)",
            )
            axis.grid(alpha=0.2)
            fig.colorbar(scatter, ax=axis, label="Request p50 (ms)")
            fig.suptitle(
                f"{first.family} · B{int(first.batch_size)}/C{int(first.context_length)} · conditional frontier"
            )
            save_figure(
                fig,
                output,
                "frontier_" + base,
                "Dark outlines: point-estimate frontier, not confidence-qualified dominance. Each plot retains one family/context; energy intervals describe within-job repeats.",
                figures,
            )
        selected = repeats[repeats.acquisition_id.isin(members.acquisition_id)]
        if not selected.empty and first.context_length == 512:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            for i, row in enumerate(members.itertuples()):
                samples = selected[
                    (selected.acquisition_id == row.acquisition_id) & selected.energy_valid
                ]
                if samples.empty:
                    continue
                color = COLORS.get(row.recipe, "#64748b")
                axes[0].scatter(
                    np.full(len(samples), i),
                    samples.decode_j_per_token,
                    color=color,
                    alpha=0.55,
                    s=24,
                )
                if pd.notna(row.energy_ci_low):
                    axes[0].errorbar(
                        i,
                        row.decode_j_per_token,
                        yerr=[
                            [max(0, row.decode_j_per_token - row.energy_ci_low)],
                            [max(0, row.energy_ci_high - row.decode_j_per_token)],
                        ],
                        fmt="o",
                        color="#111827",
                        capsize=5,
                    )
                axes[1].plot(
                    samples.acquisition_order,
                    samples.decode_j_per_token,
                    marker="o",
                    markersize=3,
                    label=label(row),
                    color=color,
                )
            axes[0].set(
                xticks=range(len(names)),
                xticklabels=names,
                ylabel="Decode J/token",
                title="Raw repeats and energy interval",
            )
            axes[0].tick_params(axis="x", rotation=35)
            axes[1].set(
                xlabel="Acquisition order within each separate job",
                ylabel="Decode J/token",
                title="Within-job variation",
            )
            axes[1].legend(fontsize=8)
            for axis in axes:
                axis.grid(alpha=0.2)
            fig.suptitle(f"{first.family} · C512 · repeat variation")
            save_figure(
                fig,
                output,
                "repeat_variation_" + base,
                "Repeats within one model load are not independent server allocations. Intervals omit between-load, thermal-history and between-session uncertainty.",
                figures,
            )
    for name, key, varying, columns, titles in [
        (
            "context_scaling",
            "context_key",
            "context_length",
            ["decode_j_per_token", "request_p50_ms", "peak_gib"],
            ["Decode J/token", "Request p50 (ms)", "Peak allocator (GiB)"],
        ),
        (
            "batch_scaling_performance_only",
            "performance_key",
            "batch_size",
            ["request_throughput_tok_s", "decode_j_per_token", "peak_gib"],
            ["Request output throughput (token/s)", "Decode J/token", "Peak allocator (GiB)"],
        ),
    ]:
        matched = matched_scaling(configs, key, varying)
        if matched.empty:
            continue
        model_groups = matched.groupby(
            ["performance_scaling_stratum", "model_id", "context_length"]
            if varying == "batch_size"
            else ["scaling_stratum", "model_id", "batch_size"],
            sort=True,
        )
        for (stratum, model, fixed), members in model_groups:
            fig, axes = plt.subplots(1, 3, figsize=(13, 5))
            for _comparison_id, part in members.groupby(key, sort=True):
                part = part.sort_values(varying)
                recipe = part.iloc[0].recipe
                for axis, field, title in zip(axes, columns, titles, strict=True):
                    axis.plot(
                        part[varying],
                        part[field],
                        marker="o",
                        color=COLORS.get(recipe, "#64748b"),
                        label=recipe,
                    )
                    if field == "decode_j_per_token":
                        for measurement in part.itertuples():
                            if pd.notna(measurement.energy_ci_low):
                                axis.errorbar(
                                    getattr(measurement, varying),
                                    measurement.decode_j_per_token,
                                    yerr=[
                                        [
                                            max(
                                                0,
                                                measurement.decode_j_per_token
                                                - measurement.energy_ci_low,
                                            )
                                        ],
                                        [
                                            max(
                                                0,
                                                measurement.energy_ci_high
                                                - measurement.decode_j_per_token,
                                            )
                                        ],
                                    ],
                                    color=COLORS.get(recipe, "#64748b"),
                                    fmt="none",
                                    capsize=3,
                                )
                    axis.set(
                        xlabel="Batch size" if varying == "batch_size" else "Context tokens",
                        ylabel=title,
                    )
                    axis.grid(alpha=0.2)
                    axis.set_xticks(sorted(members[varying].unique()))
            axes[0].legend(fontsize=8)
            fig.suptitle(
                f"{model} · {name.replace('_', ' ')} · {'C' if varying == 'batch_size' else 'B'}{int(fixed)}"
            )
            save_figure(
                fig,
                output,
                f"{name}_{slug(model)}_{fixed}_{stratum[:8]}",
                "Performance only: same model/source/device/data; evaluation batch may vary. Quality frontiers retain exact batch-specific protocols and exclude mismatched quality."
                if varying == "batch_size"
                else "Workload comparison: prompt endpoints and thermal history differ. Energy intervals describe within-job repeats; quality baselines remain specific to each context.",
                figures,
            )
    history = frames["between_sessions_smol_quiet"]
    if not history.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        for i, row in enumerate(history.itertuples()):
            for axis, field, title in zip(
                axes,
                ["decode_j_per_token", "request_p50_ms"],
                ["Decode J/token", "Request p50 (ms)"],
                strict=True,
            ):
                axis.bar(
                    i - 0.18,
                    getattr(row, field + "_oct16"),
                    width=0.36,
                    color="#94a3b8",
                    label="16 Oct (separate source)" if i == 0 else None,
                )
                axis.bar(
                    i + 0.18,
                    getattr(row, field + "_oct18"),
                    width=0.36,
                    color=COLORS.get(row.recipe_oct18, "#64748b"),
                    label="18 Oct (separate source)" if i == 0 else None,
                )
                axis.set(xticks=range(len(history)), xticklabels=history.recipe_oct18, ylabel=title)
                axis.tick_params(axis="x", rotation=25)
                axis.grid(axis="y", alpha=0.2)
        axes[0].legend(fontsize=8)
        fig.suptitle("SmolLM3 quiet B1/C512 · separate-session comparison")
        save_figure(
            fig,
            output,
            "between_sessions_smol_quiet",
            "Matched weights/tokenizer/data/workload; source versions, sessions and repeat counts differ. Descriptive only; measurements and uncertainty are never pooled.",
            figures,
        )
    changes = frames["paired_recipe_changes"]
    if not changes.empty:
        counterbalanced = changes[changes.campaign.str.contains("counterbalanced", regex=False)]
        keys = [
            "model_id",
            "recipe",
            "batch_size",
            "context_length",
            "source_digest",
            "protocol_digest",
            "hardware_runtime_digest",
        ]
        for identity, members in counterbalanced.groupby(keys, sort=True):
            if len(members) < 2:
                continue
            members = members.sort_values("phase")
            fig, axis = plt.subplots(figsize=(9, 5))
            positions = np.arange(len(members))
            axis.errorbar(
                positions,
                members.energy_change_pct,
                yerr=[
                    members.energy_change_pct - members.energy_change_ci_low_pct,
                    members.energy_change_ci_high_pct - members.energy_change_pct,
                ],
                fmt="o",
                capsize=4,
                color=COLORS.get(identity[1], "#64748b"),
            )
            axis.set(
                xticks=positions,
                xticklabels=members.phase,
                ylabel="Energy change vs float within the same round (%)",
            )
            axis.tick_params(axis="x", rotation=25)
            axis.axhline(0, color="#64748b", linestyle="--")
            axis.grid(axis="y", alpha=0.2)
            fig.suptitle(
                f"{identity[0]} · {identity[1]} · B{identity[2]}/C{identity[3]} · load-pair robustness"
            )
            save_figure(
                fig,
                output,
                f"counterbalanced_{slug(identity[0])}_{identity[1]}_b{identity[2]}_c{identity[3]}_{digest([str(value) for value in identity])[:8]}",
                "Each point is a separate model-load pair. Error bars describe requests within that pair; the number of independent load pairs is the number of points.",
                figures,
            )
    diagnostics = frames["nsight"]
    if not diagnostics.empty:
        fig, axes = plt.subplots(1, 3, figsize=(14, max(5, len(diagnostics) * 0.45)), sharey=True)
        positions = np.arange(len(diagnostics))
        names = [
            f"{row.model} / {row.recipe} B{row.batch_size}/C{row.context_length}"
            for row in diagnostics.itertuples()
        ]
        for axis, field, factor, title in zip(
            axes,
            [
                "decode_dram_bytes_per_token",
                "kernel_gpu_total_ms",
                "unprofiled_request_gpu_j_per_output_token",
            ],
            [1e-9, 1, 1],
            [
                "Diagnostic first-step DRAM (GB/token)",
                "Systems cumulative GPU kernels (ms)",
                "Unprofiled generation-request GPU J/output token",
            ],
            strict=True,
        ):
            values = pd.to_numeric(diagnostics[field], errors="coerce") * factor
            valid = values.notna()
            axis.barh(
                positions[valid],
                values[valid],
                color=[
                    COLORS.get(recipe, "#64748b") for recipe in diagnostics.loc[valid, "recipe"]
                ],
            )
            for position in positions[~valid]:
                axis.text(
                    0.02,
                    position,
                    "unavailable",
                    transform=axis.get_yaxis_transform(),
                    va="center",
                    fontsize=8,
                )
            axis.set_title(title, fontsize=10)
            axis.set_yticks(positions, names)
            axis.set_ylim(len(diagnostics) - 0.5, -0.5)
            axis.set_xlim(left=0)
            axis.grid(axis="x", alpha=0.2)
        fig.suptitle("Separate Nsight diagnostics and measured benchmark energy")
        save_figure(
            fig,
            output,
            "nsight_overview",
            "Compute profiles the first cached decode step with uncontrolled caches; profiler timing/rates include overhead and never replace unprofiled frontier timing or energy.",
            figures,
        )
    return figures


def draw_request_plots(frames, output):
    """Preferred full backend generation-window energy, with separate phase plots retained."""
    configs, figures = frames["configurations"], []
    if configs.empty:
        return figures
    eligible = configs[
        configs.request_frontier_eligible
        & ~configs.campaign.str.contains("counterbalanced", regex=False)
    ]
    for group_id, members in eligible.groupby("group_id", sort=True):
        if len(members) < 2:
            continue
        first = members.iloc[0]
        fig, axis = plt.subplots(figsize=(7.5, 5.5))
        scatter = axis.scatter(
            members.delta_ppl,
            members.request_gpu_j_per_output_token,
            c=members.request_p50_ms,
            cmap="viridis",
            s=90,
            edgecolors=[
                "#111827" if row.request_frontier_member else "#cbd5e1"
                for row in members.itertuples()
            ],
            linewidths=[2.5 if row.request_frontier_member else 1 for row in members.itertuples()],
        )
        for row in members.itertuples():
            axis.annotate(
                label(row),
                (row.delta_ppl, row.request_gpu_j_per_output_token),
                xytext=(5, 6),
                textcoords="offset points",
            )
            if pd.notna(row.request_energy_ci_low):
                axis.errorbar(
                    row.delta_ppl,
                    row.request_gpu_j_per_output_token,
                    yerr=[
                        [max(0, row.request_gpu_j_per_output_token - row.request_energy_ci_low)],
                        [max(0, row.request_energy_ci_high - row.request_gpu_j_per_output_token)],
                    ],
                    color="#64748b",
                    fmt="none",
                    capsize=3,
                    zorder=0,
                )
        axis.set(
            xlabel="ΔPPL vs matching original family float",
            ylabel="Generation-request GPU energy (J/output token)",
        )
        axis.grid(alpha=0.2)
        fig.colorbar(scatter, ax=axis, label="Request p50 (ms)")
        fig.suptitle(
            f"{first.family} · B{int(first.batch_size)}/C{int(first.context_length)} · generation-request frontier"
        )
        save_figure(
            fig,
            output,
            f"request_frontier_{slug(first.family)}_b{int(first.batch_size)}_c{int(first.context_length)}_{group_id[:8]}",
            "Prefill+decode backend window; excludes outer host/H2D/service overhead. Within-load intervals omit counter cadence/bias. Dark outlines: conditional point frontier, not statistical dominance.",
            figures,
        )
    scaling = frames["request_batch_scaling"]
    if not scaling.empty:
        for stratum, selected in scaling.groupby(
            ["campaign", "source_digest", "context_length", "hardware_runtime_digest"], sort=True
        ):
            models = sorted(selected.model_id.unique())
            fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4.5), squeeze=False)
            for axis, model in zip(axes[0], models, strict=True):
                for _, group in selected[selected.model_id == model].groupby("performance_key"):
                    group = group.sort_values("batch_size")
                    recipe = group.iloc[0].recipe
                    axis.plot(
                        group.batch_size,
                        group.request_gpu_j_per_output_token,
                        "o-",
                        label=recipe,
                        color=COLORS.get(recipe),
                    )
                axis.set(
                    title=model, xlabel="Batch size", ylabel="Generation-request GPU J/output token"
                )
                axis.set_xticks([1, 4, 16])
                axis.grid(alpha=0.2)
                axis.legend(fontsize=8)
            save_figure(
                fig,
                output,
                "request_batch_energy_" + digest(stratum)[:10],
                "Source-specific performance scaling. Batch-matched quality is required separately for quality frontiers. Backend request window excludes outer host/service overhead; no external calibration.",
                figures,
            )
    return figures


def planned_coverage(session, raw_rows):
    """Keep unobserved planned candidates separate from failed or measured runs."""
    records, sources = [], []
    paths = [("primary", session / "plan.json")]
    paths.extend(
        (f"campaigns/{path.parent.name}", path)
        for path in sorted((session / "campaigns").glob("*/plan.json"))
    )
    for campaign, path in paths:
        if not path.is_file():
            continue
        plan = json.loads(path.read_text())
        if not isinstance(plan, dict):
            continue
        sources.append(path)
        for phase in plan.get("phases", []):
            if not all(key in phase for key in ("name", "models", "recipes", "batch", "context")):
                continue
            for model in phase["models"]:
                for recipe in phase["recipes"]:
                    matches = [
                        row
                        for row in raw_rows
                        if row.get("_analysis_campaign") == campaign
                        and row.get("_analysis_phase") == phase["name"]
                        and row.get("configuration", {}).get("model", {}).get("id") == model
                        and row.get("configuration", {}).get("recipe", {}).get("id") == recipe
                        and row.get("configuration", {}).get("workload", {}).get("batch_size")
                        == phase["batch"]
                        and row.get("configuration", {}).get("workload", {}).get("context_length")
                        == phase["context"]
                    ]
                    records.append(
                        {
                            "campaign": campaign,
                            "phase": phase["name"],
                            "model_id": model,
                            "recipe": recipe,
                            "batch_size": phase["batch"],
                            "context_length": phase["context"],
                            "observed_acquisitions": len(matches),
                            "status": "not_observed_in_results"
                            if not matches
                            else ";".join(
                                sorted(set(row.get("status", "unknown") for row in matches))
                            ),
                        }
                    )
    return pd.DataFrame(records), sources


def analyze(
    session=DEFAULT_SESSION, output=DEFAULT_OUTPUT, previous_quiet=PREVIOUS_QUIET, *, plots=True
):
    session, output = Path(session).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    previous_summary = output / "analysis.json"
    if previous_summary.is_file():
        previous = json.loads(previous_summary.read_text())
        previous_figure_root = (
            output / "figures" if previous.get("figure_directory") == "figures" else output
        )
        for name in previous.get("figures", []):
            if Path(name).name == name:
                for suffix in (".png", ".svg"):
                    (previous_figure_root / (name + suffix)).unlink(missing_ok=True)
    frames, sources, raw_rows = load_frames(session)
    frames["planned_coverage"], plan_sources = planned_coverage(session, raw_rows)
    sources.extend(plan_sources)
    configs = frames["configurations"]
    frames["quality_budget_choices"] = quality_choices(configs)
    frames["request_quality_budget_choices"] = quality_choices(
        configs,
        energy_field="request_gpu_j_per_output_token",
        eligible_field="request_frontier_eligible",
    )
    frames["request_frontier"] = configs[configs.request_frontier_eligible].copy()
    frames["observed-memory-feasible-choices"] = observed_memory_choices(configs)
    frames["context_scaling"] = matched_scaling(configs, "context_key", "context_length")
    frames["batch_scaling_performance_only"] = matched_scaling(
        configs, "performance_key", "batch_size"
    )
    frames["paired_recipe_changes"] = paired_recipe_changes(configs, raw_rows)
    frames["request_paired_recipe_changes"] = paired_recipe_changes(
        configs,
        raw_rows,
        energy_field="request_gpu_j_per_output_token",
        energy_key="total_energy",
        tokens_key="output_tokens",
    )
    frames["request_context_scaling"] = matched_scaling(
        configs, "context_key", "context_length", energy_field="request_gpu_j_per_output_token"
    )
    frames["request_batch_scaling"] = matched_scaling(
        configs, "performance_key", "batch_size", energy_field="request_gpu_j_per_output_token"
    )
    frames["request_independent_load_summary"] = independent_load_summary(
        frames["request_paired_recipe_changes"]
    )
    frames["independent_load_summary"] = independent_load_summary(frames["paired_recipe_changes"])
    frames["source_strata"] = (
        configs.groupby(
            ["campaign", "source_digest", "protocol_digest", "hardware_runtime_digest"],
            dropna=False,
        )
        .agg(
            acquisitions=("acquisition_id", "size"), configurations=("configuration_id", "nunique")
        )
        .reset_index()
        if not configs.empty
        else pd.DataFrame()
    )
    audit_rows = []
    for (campaign, source), group in configs.groupby(["campaign", "source_digest"]):
        measured = frames["repeats"][frames["repeats"].acquisition_id.isin(group.acquisition_id)]
        audit_rows.append(
            {
                "campaign": campaign,
                "source_digest": source,
                "acquisitions": len(group),
                "request_windows": len(measured),
                "short_prefill_valid": int(measured.prefill_energy_valid.eq(True).sum()),
                "short_prefill_unavailable": int(measured.prefill_energy_valid.ne(True).sum()),
                "short_prefill_zero_raw_j": int(measured.prefill_raw_j.eq(0).sum()),
                "decode_valid": int(measured.energy_valid.eq(True).sum()),
                "total_valid": int(measured.total_energy_valid.eq(True).sum()),
                "amplified_prefill_valid_loads": int(
                    group.amplified_prefill_energy_valid.eq(True).sum()
                ),
            }
        )
    frames["phase_energy_audit"] = pd.DataFrame(audit_rows)
    frames["between_sessions_smol_quiet"], historical_sources = historical_comparison(
        configs, previous_quiet
    )
    frames["nsight"], diagnostic_sources = stage_nsight(session, output, raw_rows, plots=plots)
    frames["nsight_join_issues"] = pd.DataFrame(frames["nsight"].attrs.get("join_issues", []))
    if not frames["nsight"].empty:
        request_join = []
        for profile in frames["nsight"].itertuples():
            match = configs[
                (configs.task_id == profile.task_id)
                & (configs.configuration_id == profile.configuration_id)
            ]
            request_join.append(
                match.iloc[0].request_gpu_j_per_output_token if len(match) == 1 else None
            )
        frames["nsight"]["unprofiled_request_gpu_j_per_output_token"] = request_join
    figure_root = output / "figures"
    figure_root.mkdir(exist_ok=True)
    figures = (
        draw_plots(frames, figure_root) + draw_request_plots(frames, figure_root) if plots else []
    )
    for name, frame in frames.items():
        exported = frame if len(frame.columns) else pd.DataFrame(columns=["status"])
        exported.to_csv(output / f"{name}.csv", index=False)
    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "session": str(session),
        "raw_rows": len(raw_rows),
        "status_counts": dict(Counter(row.get("status", "unknown") for row in raw_rows)),
        "valid_configurations": len(configs),
        "configuration_acquisitions": len(configs),
        "distinct_configurations": int(configs.configuration_id.nunique())
        if not configs.empty
        else 0,
        "campaign_acquisitions": dict(Counter(configs.campaign)) if not configs.empty else {},
        "source_digests": sorted(configs.source_digest.unique()) if not configs.empty else [],
        "unpaired_repeated_acquisitions": int(
            (configs.baseline_pairing_status == "ambiguous_repeated_configuration_unpaired").sum()
        )
        if not configs.empty
        else 0,
        "bad_cases": len(frames["bad_cases"]),
        "planned_candidates_without_recorded_result": int(
            frames["planned_coverage"].status.eq("not_observed_in_results").sum()
        )
        if not frames["planned_coverage"].empty
        else 0,
        "quality_frontier_eligible": int(configs.frontier_eligible.sum())
        if not configs.empty
        else 0,
        "batched_quality_excluded": int((~configs.quality_batch_matches_workload).sum())
        if not configs.empty
        else 0,
        "missing_quality_baseline": int((~configs.quality_paired).sum())
        if not configs.empty
        else 0,
        "missing_energy": int(configs.decode_j_per_token.isna().sum()) if not configs.empty else 0,
        "generation_request_energy_available": int(
            configs.request_gpu_j_per_output_token.notna().sum()
        ),
        "generation_request_frontier_eligible": int(configs.request_frontier_eligible.sum()),
        "preferred_energy_metric": "request_gpu_j_per_output_token",
        "energy_window": "generation-request GPU counter window, prefill+decode; excludes outer host/H2D/service overhead; not externally calibrated",
        "decode_energy_interpretation": "exploratory split-phase counter estimate; positive valid delta does not establish accurate phase allocation",
        "repeat_counts": dict(Counter(int(n) for n in configs.repeat_count))
        if not configs.empty
        else {},
        "figures": figures,
        "figure_directory": "figures",
        "quality_budgets": list(BUDGETS),
        "not_ten_repeat_configurations": int((configs.repeat_count != 10).sum())
        if not configs.empty
        else 0,
        "energy_ci_method": "2000-resample bootstrap ratio of summed repeat joules to summed repeat tokens; within-job only",
        "energy_uncertainty_limits": "Within-job intervals omit energy-counter cadence, phase-boundary aliasing, calibration error and between-load/session systematic effects.",
        "historical_policy": "16 Oct quiet Smol only, descriptive and never pooled",
        "historical_ambiguous_acquisitions_excluded": frames[
            "between_sessions_smol_quiet"
        ].attrs.get("ambiguous_history_acquisitions_excluded", 0),
        "historical_counterbalanced_acquisitions_excluded": frames[
            "between_sessions_smol_quiet"
        ].attrs.get("counterbalanced_current_acquisitions_excluded", 0),
        "nsight_profiles": len(frames["nsight"]),
        "nsight_ambiguous_or_unmatched_profiles": len(frames["nsight_join_issues"]),
        "nsight_systems_complete": int(frames["nsight"].nsys_complete.sum())
        if not frames["nsight"].empty
        else 0,
        "nsight_compute_complete": int(frames["nsight"].counters_complete.sum())
        if not frames["nsight"].empty
        else 0,
    }
    (output / "analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
    all_sources = sorted(set(sources + historical_sources + diagnostic_sources))
    (output / "input-manifest.json").write_text(
        json.dumps(
            {
                "inputs": [
                    {
                        "path": str(path),
                        "bytes": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                    for path in all_sources
                ],
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    lines = [
        "# Quantization analysis — 18 October 2026",
        "",
        f"Validated configurations: **{len(configs)}**. Raw statuses: `{json.dumps(summary['status_counts'], sort_keys=True)}`. Bad/incomplete/unsupported cases: **{summary['bad_cases']}**.",
        "",
        f"Quality-frontier eligible: **{summary['quality_frontier_eligible']}**; batched quality mismatches excluded: **{summary['batched_quality_excluded']}**; missing matching baselines: **{summary['missing_quality_baseline']}**; unavailable energy: **{summary['missing_energy']}**.",
        "",
        "## Reading the results",
        "",
        "- Preferred energy: request_gpu_j_per_output_token = summed total_energy.raw_j / summed output_tokens. It includes backend generation prefill+decode but excludes outer host/H2D/service overhead. It is GPU-device energy, not end-to-end service energy, and long-window validation is separate.",
        "- request_frontier.csv, request_quality_budget_choices.csv, request_paired_recipe_changes.csv, request_context_scaling.csv and request_batch_scaling.csv use generation-request energy. Existing decode/frontier/choice exports are retained as exploratory split-phase analyses; a positive counter delta does not prove accurate prefill/decode allocation.",
        "- Precision and frontiers compare one family within a context, device, software, data and workload group. ΔPPL uses that context's original family float baseline; it is never a ranking across unrelated models.",
        "- Primary and campaigns/* data are discovered separately; diagnostics/ copies are excluded. Campaign, phase, source/protocol and acquisition IDs remain explicit. Exact copied records are deduplicated; distinct measured acquisitions survive even when task/configuration IDs repeat.",
        "- B4/B16 points whose quality was evaluated at B1 describe performance only and cannot enter quality frontiers/budget choices. A separate campaign with matching batch-specific quality remains eligible only within its own source/protocol group.",
        "- Request repeats are nested within model loads. Counterbalanced rounds retain one outcome per load pair; independent_load_summary.csv reports load-pair counts and descriptive ranges. Fewer than five pairs receive no load-level confidence interval; ten requests never become ten independent loads.",
        "- Energy intervals use 2,000 bootstrap resamples of matched repeat joules and token counts. They describe repeated requests within a job, not independent loads or allocations. Raw acquisition order, temperature and request latency remain in repeats.csv.",
        "- Energy is GPU-device counter energy, not whole-server energy or an externally calibrated measurement. Unisolated or unresolved energy is retained as unavailable and excluded from frontiers.",
        "- phase_energy_audit.csv counts measured short-prefill/decode/total windows and amplified-prefill acquisitions separately. A zero/unresolved short-prefill reading is unavailable, not zero energy. Within-job intervals omit counter cadence and phase-boundary aliasing; amplified prefill is a separate longer-window measurement.",
        "- Matching quality batch to generation batch controls the loaded precision and batch dimension. Teacher-forced PPL/ARC forwards can still select different kernels from cached decode, so this does not establish bitwise-identical kernel numerics.",
        "- Source changes involving explicit attention masks, position IDs and likelihood gather layout produced unresolved quality sensitivity on fixed inputs. Fresh source-specific baselines are retained; these differences are not treated as quality improvements or assumed harmless roundoff.",
        "- Paired recipe changes match repeat IDs within each workload and retain temperature ranges. Their intervals omit systematic changes between sequential model loads; a frontier or quality-budget choice is a point estimate, not evidence of statistical dominance.",
        "- Different contexts change the prompt and prediction endpoint under the frozen prompt_rows schedule. Context scaling describes these workloads; it does not isolate a causal length effect with identical prediction endpoints.",
        "- ARC uses the fixed pilot item subset; ten performance repeats do not create ten independent accuracy evaluations. Paired item uncertainty is exported with each configuration.",
        "- Quality budgets (0, 0.1, 0.5, 1, 2 PPL) are illustrative per-family constraints. Choices minimize energy or latency among eligible measured points; a partial ladder can change the choice as later jobs arrive.",
        "- observed-memory-feasible-choices.csv applies hypothetical 4/6/8/12 GiB limits to MAX(allocator peak, NVML process peak) observed in fresh matching-batch runs admitted under 12 GiB. This is a posthoc filter, not a new execution/admission validation under each smaller cap.",
        "- Historical comparisons use only the 16 October quiet Smol subset and show both sessions/sources separately. Measurements are never pooled; source and session differences prevent causal attribution.",
        "- Vendor Gemma QAT weights trained for Q4_0 and deployed as NF4 remain a format-transfer pilot. Matching continuation data/compute has not been established.",
        "- INT8 uses LLM.int8 mixed precision; BF16 inputs can be cast to FP16 internally. INT8 resident weights/effective bits omit module.state.SCB scale storage and are lower bounds with incomplete accounting. Allocator peak, energy, latency and accuracy remain separately measured.",
        "- When diagnostics are present, nsight/ is a local writable view copied from verified raw reports and joined by exact task/configuration IDs across primary and campaign measurements. Saved replay job specs validate source/workload identities when available; ambiguous task/configuration acquisitions are excluded and listed in nsight_join_issues.csv. Systems timing and first-step app-range Compute diagnostics never replace unprofiled frontier metrics. Diagnostic byte/time rates include overhead and are not production memory bandwidth.",
        "",
        "## Tables",
        "",
    ]
    lines.extend(f"- [{name}.csv]({name}.csv): {len(frame)} rows" for name, frame in frames.items())
    lines += ["", "## Figures", ""]
    lines.extend(
        f"- [{name}](<figures/{name}.png>) · [SVG](<figures/{name}.svg>)" for name in figures
    )
    if not figures:
        lines.append("No eligible figures yet; rerun after complete measurements arrive.")
    lines += [
        "",
        "Input hashes and script version are recorded in input-manifest.json; summary counts are in analysis.json. Raw source files are unchanged.",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n")
    return frames, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, default=DEFAULT_SESSION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--previous-quiet", type=Path, default=PREVIOUS_QUIET)
    parser.add_argument("--no-previous", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    _, summary = analyze(
        args.session,
        args.output,
        None if args.no_previous else args.previous_quiet,
        plots=not args.no_plots,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
