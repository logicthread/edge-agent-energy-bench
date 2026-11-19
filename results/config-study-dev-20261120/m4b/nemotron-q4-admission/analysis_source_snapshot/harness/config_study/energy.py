"""Integrate original PSTR sample intervals without filling missing samples."""

from __future__ import annotations

import json
import math
from pathlib import Path


def load_samples(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("TS "):
            rows.append(json.loads(line[3:]))
    return rows


def task_energy(
    samples,
    start,
    end,
    lag=2.7,
    minimum_coverage=0.995,
    max_gap=0.05,
    overlap_tolerance_s=0.005,
    max_clipped_fraction=0.001,
):
    invalid = {
        "valid": False,
        "raw_j": None,
        "scope": "SMC PSTR system energy",
        "lag_s": lag,
        "above_idle_j": None,
        "above_idle_reason": "No matching hot idle floor measured; cool charging baseline is not automatically subtracted",
        "integration": "interval union; earlier sample owns tiny overlaps; gaps remain missing",
        "timestamp_overlap_tolerance_s": overlap_tolerance_s,
        "maximum_clipped_fraction": max_clipped_fraction,
    }
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        return dict(invalid, reason="invalid task window")
    a, b = start + lag, end + lag
    joules, covered, cursor, largest_gap = 0.0, 0.0, a, 0.0
    clipped, largest_overlap = 0.0, 0.0
    for sample in samples:
        t, dt, power = sample.get("_epoch"), sample.get("_dt"), sample.get("_pstr")
        if (
            not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (t, dt, power))
            or dt <= 0
            or power <= 0
        ):
            if isinstance(t, (int, float)) and a <= t <= b:
                return dict(invalid, reason="invalid PSTR sample")
            continue
        lo, hi = max(a, t - dt), min(b, t)
        if hi <= lo:
            continue
        overlap = max(0.0, cursor - lo)
        if hi < cursor - 1e-6 or overlap > overlap_tolerance_s:
            return dict(invalid, reason="nonmonotonic or overlapping sample intervals")
        clipped += overlap
        largest_overlap = max(largest_overlap, overlap)
        lo = max(lo, cursor)
        largest_gap = max(largest_gap, lo - cursor)
        covered += hi - lo
        joules += power * (hi - lo)
        cursor = hi
    largest_gap = max(largest_gap, b - cursor)
    fraction = covered / (end - start)
    evidence = {
        "temporal_coverage_fraction": fraction,
        "largest_gap_s": largest_gap,
        "minimum_coverage": minimum_coverage,
        "max_gap_s": max_gap,
        "overlap_clipped_s": clipped,
        "largest_overlap_s": largest_overlap,
        "clipped_fraction": clipped / (end - start),
    }
    if clipped / (end - start) > max_clipped_fraction:
        return dict(invalid, reason="excessive timestamp overlap adjustment", **evidence)
    if fraction < minimum_coverage or largest_gap > max_gap:
        return dict(invalid, reason="incomplete trace coverage", **evidence)
    return dict(invalid, valid=True, raw_j=joules, reason=None, **evidence)
