"""Per-call latency/token metrics from a streamed response, and small stats helpers (stdlib only)."""
from __future__ import annotations

import math
from typing import List, Optional


def pct(xs: List[float], q: float) -> Optional[float]:
    """Linear-interpolated percentile (q in [0, 100]); None for an empty list."""
    if not xs:
        return None
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def per_token_latencies(tok_times: List[float], tok_counts: List[int]) -> List[float]:
    """Inter-token latency samples (s). The gap before a chunk is shared equally by the tokens it carries;
    the first chunk (TTFT) is excluded."""
    out = []
    for (a, b, n) in zip(tok_times, tok_times[1:], tok_counts[1:]):
        if n > 0:
            out += [(b - a) / n] * n
    return out


def r(x, nd=4):
    return None if x is None else round(x, nd)


def call_metrics(res: dict, ctx: int) -> dict:
    """Flatten one streamed response (backends.Server.chat) into metric fields."""
    usage, tim = res.get("usage") or {}, res.get("timings") or {}
    itl = per_token_latencies(res["tok_times"], res["tok_counts"])
    n_stream = sum(res["tok_counts"])
    n_reason = sum(n for n, k in zip(res["tok_counts"], res.get("tok_kinds") or []) if k == "r")
    prompt = usage.get("prompt_tokens", tim.get("prompt_n"))
    completion = usage.get("completion_tokens", tim.get("predicted_n"))
    details = usage.get("completion_tokens_details") or {}
    # server-reported reasoning count when available (mlx_serve), else counted from reasoning-delta chunks
    reasoning = details["reasoning_tokens"] if details.get("reasoning_tokens") is not None else n_reason
    p_ms, g_ms = tim.get("prompt_ms"), tim.get("predicted_ms")
    t_first = res.get("t_first_token")
    decode_span = (res["tok_times"][-1] - res["tok_times"][0]) if len(res["tok_times"]) > 1 else None
    return {
        "t_send": res["t_send"], "t_end": res["t_end"], "latency_s": r(res["t_end"] - res["t_send"]),
        "ttft_s": r(t_first - res["t_send"]) if t_first else None,
        "ttfa_s": r(res["t_first_answer"] - res["t_send"]) if res.get("t_first_answer") else None,
        "prompt_tokens": prompt, "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", tim.get("cache_n")),
        "completion_tokens": completion, "streamed_tokens": n_stream,
        "reasoning_tokens": reasoning,
        "answer_tokens": (completion - reasoning) if completion is not None else None,
        "prefill_ms": r(p_ms, 2), "decode_ms": r(g_ms, 2),
        "prompt_processed_tokens": tim.get("prompt_n"),  # excludes prefix-cache hits
        "prefill_tok_s": r(1e3 * tim["prompt_n"] / p_ms, 2) if p_ms and tim.get("prompt_n") else None,
        "decode_tok_s": r(1e3 * completion / g_ms, 2) if g_ms and completion else None,
        "client_decode_tok_s": r((n_stream - res["tok_counts"][0]) / decode_span, 2) if decode_span else None,
        "itl_mean_ms": r(1e3 * sum(itl) / len(itl), 3) if itl else None,
        "itl_p50_ms": r(1e3 * pct(itl, 50), 3) if itl else None, "itl_p90_ms": r(1e3 * pct(itl, 90), 3) if itl else None,
        "itl_p99_ms": r(1e3 * pct(itl, 99), 3) if itl else None, "itl_max_ms": r(1e3 * max(itl), 3) if itl else None,
        "n_chunks": len(res["tok_times"]), "finish_reason": res.get("finish_reason"),
        "context_used": (prompt or 0) + (completion or 0), "context_frac": r(((prompt or 0) + (completion or 0)) / ctx),
        "truncated": res.get("finish_reason") == "length",
    }


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)
