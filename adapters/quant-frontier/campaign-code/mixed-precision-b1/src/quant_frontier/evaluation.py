"""Pinned corpus and item evaluation without downloads during GPU runs."""

from __future__ import annotations

from .common import Unsupported, canonical_hash
from .metrics import perplexity, scoring_windows


def corpus_tokens(backend, text, limit):
    tokens = backend.encode(text)
    return tokens if limit is None else tokens[:limit]


QUALITY_BATCH_PROTOCOL = (
    "fixed_batch_right_padding_explicit_positions_unscored_duplicate_fillers_v2"
    "_or_allowlisted_native_no_padding_b1_v1"
)


def validate_batch_size(batch_size):
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("Quality batch size must be a positive integer")


def evaluate_ppl(backend, tokens, context, stride, deadline, batch_size=1):
    validate_batch_size(batch_size)
    if batch_size > 1 and not hasattr(backend, "score_windows_batched"):
        raise Unsupported("Backend does not implement true batched quality")
    nll = 0.0
    count = 0
    blocks = []
    forwards = []
    windows = list(scoring_windows(len(tokens), context, stride))
    for offset in range(0, len(windows), batch_size):
        deadline.check()
        selected = windows[offset : offset + batch_size]
        inputs = [(tokens[begin:end], first - begin) for begin, end, first in selected]
        if hasattr(backend, "score_windows_batched"):
            scores, metadata = backend.score_windows_batched(inputs, batch_size)
            forwards.append(metadata)
        else:
            scores = [backend.score_window(*inputs[0])]
        if len(scores) != len(selected):
            raise ValueError("Backend returned a different number of scored windows")
        for (begin, end, first), (value, n) in zip(selected, scores, strict=True):
            if n != end - first:
                raise ValueError("Batched quality target count changed")
            nll += value
            count += n
            blocks.append(
                {"begin": begin, "end": end, "first_target": first, "nll_sum": value, "tokens": n}
            )
    if count != len(tokens) - 1:
        raise ValueError("PPL did not score each predictable token exactly once")
    return {
        **perplexity(nll, count),
        "blocks": blocks,
        "token_ids_sha256": canonical_hash(tokens),
        "forward_batches": forwards,
        "actual_forward_batch_sizes": [item["actual_batch_size"] for item in forwards],
        "batching_protocol": QUALITY_BATCH_PROTOCOL
        if forwards
        else "legacy_single_example_backend",
    }


def evaluate_arc(backend, items, context, limit, deadline, batch_size=1):
    validate_batch_size(batch_size)
    selected = items if limit is None else items[:limit]
    if not selected:
        raise ValueError("ARC evaluation has no items")
    batched = hasattr(backend, "score_windows_batched") and hasattr(backend, "choice_window")
    if batch_size > 1 and not batched:
        raise Unsupported("Backend does not implement true batched ARC likelihoods")
    all_scores = []
    forwards = []
    encoded = []
    if batched:
        for item in selected:
            prompt = f"Question: {item['question']}\nAnswer:"
            encoded.extend(backend.choice_window(prompt, text, context) for text in item["choices"])
        for offset in range(0, len(encoded), batch_size):
            deadline.check()
            inputs = encoded[offset : offset + batch_size]
            scores, metadata = backend.score_windows_batched(inputs, batch_size)
            if len(scores) != len(inputs) or any(
                n != len(tokens) - first
                for (tokens, first), (_, n) in zip(inputs, scores, strict=True)
            ):
                raise ValueError("Batched ARC continuation target count changed")
            forwards.append(metadata)
            all_scores.extend([(-nll, n) for nll, n in scores])
    results = []
    offset = 0
    for item in selected:
        deadline.check()
        prompt = f"Question: {item['question']}\nAnswer:"
        scores = (
            all_scores[offset : offset + len(item["choices"])]
            if batched
            else [backend.score_choice(prompt, text, context) for text in item["choices"]]
        )
        offset += len(item["choices"])
        raw = [s for s, _ in scores]
        normalized = [s / n for s, n in scores]
        pred = max(range(len(raw)), key=raw.__getitem__)
        pred_norm = max(range(len(normalized)), key=normalized.__getitem__)
        results.append(
            {
                "id": item["id"],
                "target": item["target"],
                "prediction": pred,
                "prediction_norm": pred_norm,
                "correct": pred == item["target"],
                "correct_norm": pred_norm == item["target"],
                "choice_log_likelihoods": raw,
                "choice_token_counts": [n for _, n in scores],
            }
        )
    return {
        "acc": sum(r["correct"] for r in results) / len(results),
        "acc_norm": sum(r["correct_norm"] for r in results) / len(results),
        "items": results,
        "item_ids_sha256": canonical_hash([r["id"] for r in results]),
        "protocol": "plain_question_answer_separately_encoded_space_prefixed_choices_v1",
        "forward_batches": forwards,
        "actual_forward_batch_sizes": [item["actual_batch_size"] for item in forwards],
        "batching_protocol": QUALITY_BATCH_PROTOCOL
        if forwards
        else "legacy_single_example_backend",
        "choice_token_ids_sha256": canonical_hash([tokens for tokens, _ in encoded])
        if batched
        else None,
    }


def prompt_rows(tokens, batch, context, repeat):
    if len(tokens) < context:
        raise ValueError("Corpus is shorter than requested benchmark context")
    span = len(tokens) - context + 1
    return [
        tokens[((repeat * batch + i) * 997) % span : ((repeat * batch + i) * 997) % span + context]
        for i in range(batch)
    ]
