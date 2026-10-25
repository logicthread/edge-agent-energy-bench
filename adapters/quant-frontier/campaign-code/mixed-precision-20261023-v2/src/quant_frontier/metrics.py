"""Framework-independent metric calculations and comparison rules."""

from __future__ import annotations

import math
import random
import statistics


def scoring_windows(length, context, stride):
    """Yield (begin, end, first_target) with each predictable token scored once.

    Targets are positions in the full token sequence. Token zero has no preceding
    context and is excluded. Overlapping windows mask earlier targets before shift.
    """
    if context < 2 or not 1 <= stride < context:
        raise ValueError("Require context >= 2 and 1 <= stride < context")
    previous_end = 1
    for begin in range(0, length, stride):
        end = min(begin + context, length)
        first = max(previous_end, begin + 1)
        if first < end:
            yield begin, end, first
        previous_end = end
        if end == length:
            break


def perplexity(nll_sum, count):
    if count <= 0 or not math.isfinite(nll_sum):
        raise ValueError("PPL requires finite NLL and at least one scored token")
    nll = nll_sum / count
    return {"nll_sum": nll_sum, "scored_tokens": count, "nll": nll, "ppl": math.exp(nll)}


def energy_delta(start, end, duration, idle_watts=None):
    if start is None or end is None:
        return {"raw_j": None, "dynamic_j": None, "valid": False, "reason": "counter_unavailable"}
    if end < start:
        return {"raw_j": None, "dynamic_j": None, "valid": False, "reason": "counter_reset"}
    if duration <= 0:
        raise ValueError("Duration must be positive")
    raw = end - start
    dynamic = None if idle_watts is None else raw - idle_watts * duration
    return {
        "raw_j": raw,
        "dynamic_j": dynamic,
        "valid": raw > 0,
        "reason": None if raw > 0 else "unresolved_counter",
    }


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def bootstrap_mean(values, seed=0, samples=1000):
    if not values:
        return None
    if len(values) == 1:
        return {"mean": values[0], "ci95": None, "n": 1}
    rng = random.Random(seed)
    estimates = [statistics.mean(rng.choices(values, k=len(values))) for _ in range(samples)]
    return {
        "mean": statistics.mean(values),
        "ci95": [percentile(estimates, 0.025), percentile(estimates, 0.975)],
        "n": len(values),
    }


def paired_delta_ci(current, baseline, seed=0, samples=1000):
    """Paired bootstrap over matched item IDs (or corpus blocks), never tokens."""
    if set(current) != set(baseline) or not current:
        raise ValueError("Paired comparisons require identical nonempty item IDs")
    return bootstrap_mean([current[k] - baseline[k] for k in sorted(current)], seed, samples)


def dominates(a, b, axes):
    """All axes are minimized; require one strict improvement."""
    return all(a[k] <= b[k] for k in axes) and any(a[k] < b[k] for k in axes)


def pareto(points, axes):
    usable = [p for p in points if all(p.get(k) is not None and math.isfinite(p[k]) for k in axes)]
    return [p for p in usable if not any(dominates(other, p, axes) for other in usable)]
