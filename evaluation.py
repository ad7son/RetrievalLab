"""Ranking metrics, lexical overlap groups and paired bootstrap intervals."""
import math

import numpy as np

from retrieval import tokenize


def ranking_metrics(ranking, relevance, k):
    """Binary/graded nDCG with exponential gain; positive labels are relevant."""
    if not relevance or not any(v > 0 for v in relevance.values()):
        raise ValueError("Query has no positively judged document")
    ranking = ranking[:k]
    if len(set(ranking)) != len(ranking):
        raise ValueError("Duplicate ranked document")
    relevant = {doc: score for doc, score in relevance.items() if score > 0}
    gains = [relevant.get(doc, 0) for doc in ranking]

    def dcg(values):
        return sum((2 ** value - 1) / math.log2(i + 2)
                   for i, value in enumerate(values))

    ideal = sorted(relevant.values(), reverse=True)[:k]
    return {
        "ndcg": dcg(gains) / dcg(ideal),
        "recall": sum(gain > 0 for gain in gains) / len(relevant),
        "mrr": next((1 / (i + 1) for i, gain in enumerate(gains) if gain > 0), 0.0),
    }


def lexical_overlap(query, relevant_documents):
    query_terms = set(tokenize(query))
    if not query_terms:
        raise ValueError("Cannot calculate overlap for an empty query")
    return max(len(query_terms & set(tokenize(doc))) / len(query_terms)
               for doc in relevant_documents)


def overlap_groups(overlaps):
    ordered = sorted(overlaps, key=lambda key: (overlaps[key], key))
    return {key: label for label, keys in zip(
        ("low", "medium", "high"), np.array_split(ordered, 3)
    ) for key in keys.tolist()}


def bootstrap_interval(deltas, samples, seed):
    values = np.asarray(deltas, dtype=float)
    if not len(values):
        raise ValueError("Empty bootstrap sample")
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    lower, upper = np.percentile(draws, [2.5, 97.5])
    return {"difference": float(values.mean()), "ci_low": float(lower),
            "ci_high": float(upper)}


def summarize(rows, config):
    summaries = []
    for group in ("all", "low", "medium", "high"):
        items = rows if group == "all" else [r for r in rows if r["group"] == group]
        summary = {
            "group": group,
            "queries": len(items),
            "overlap_min": min(r["overlap"] for r in items),
            "overlap_max": max(r["overlap"] for r in items),
        }
        for method in ("bm25", "dense"):
            for metric in ("ndcg", "recall", "mrr"):
                key = f"{method}_{metric}"
                summary[key] = float(np.mean([r[key] for r in items]))
        summary.update(bootstrap_interval(
            [r["ndcg_difference"] for r in items], config["bootstrap_samples"],
            config["seed"]
        ))
        summaries.append(summary)
    # H2: positive low-group delta and larger delta than high group.
    low = [r["ndcg_difference"] for r in rows if r["group"] == "low"]
    high = [r["ndcg_difference"] for r in rows if r["group"] == "high"]
    rng = np.random.default_rng(config["seed"])
    n = config["bootstrap_samples"]
    draws = (rng.choice(low, size=(n, len(low))).mean(axis=1)
             - rng.choice(high, size=(n, len(high))).mean(axis=1))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    contrast = {"difference": float(np.mean(low) - np.mean(high)),
                "ci_low": float(lo), "ci_high": float(hi)}
    return summaries, contrast
