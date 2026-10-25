"""Pinned corpus and item evaluation without downloads during GPU runs."""

from __future__ import annotations

from .common import canonical_hash
from .metrics import perplexity, scoring_windows


def corpus_tokens(backend, text, limit):
    tokens = backend.encode(text)
    return tokens if limit is None else tokens[:limit]


def evaluate_ppl(backend, tokens, context, stride, deadline):
    nll = 0.0
    count = 0
    blocks = []
    for begin, end, first in scoring_windows(len(tokens), context, stride):
        deadline.check()
        value, n = backend.score_window(tokens[begin:end], first - begin)
        nll += value
        count += n
        blocks.append(
            {"begin": begin, "end": end, "first_target": first, "nll_sum": value, "tokens": n}
        )
    return {**perplexity(nll, count), "blocks": blocks, "token_ids_sha256": canonical_hash(tokens)}


def evaluate_arc(backend, items, context, limit, deadline):
    selected = items if limit is None else items[:limit]
    if not selected:
        raise ValueError("ARC evaluation has no items")
    results = []
    for item in selected:
        deadline.check()
        prompt = f"Question: {item['question']}\nAnswer:"
        scores = [backend.score_choice(prompt, text, context) for text in item["choices"]]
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
    }


def prompt_rows(tokens, batch, context, repeat):
    if len(tokens) < context:
        raise ValueError("Corpus is shorter than requested benchmark context")
    span = len(tokens) - context + 1
    return [
        tokens[((repeat * batch + i) * 997) % span : ((repeat * batch + i) * 997) % span + context]
        for i in range(batch)
    ]
