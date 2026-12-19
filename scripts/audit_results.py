"""Verify archived RetrievalLab rankings, metrics and statistics against SciFact.

No model inference or GPU is needed. Recomputes BM25 by default; dense rankings
are checked against qrels and their cached scores, not independently inferred.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from data import download_dataset, load_dataset
from evaluation import lexical_overlap, overlap_groups, ranking_metrics, summarize
from retrieval import BM25


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, context):
    require(math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-10),
            f"{context}: expected {expected}, found {actual}")


def unique_rows(rows, key, label):
    indexed = {key(row): row for row in rows}
    require(len(indexed) == len(rows), f"Duplicate {label}")
    return indexed


def group_records(rows, fields):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[f] for f in fields)].append(row)
    return grouped


def audit(results, data_dir, allow_download=False, rerank_bm25=True):
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    metadata = json.loads((results / "metadata.json").read_text(encoding="utf-8"))
    require(metadata["config"] == config, "Recorded configuration differs from config.json")
    require(allow_download or (data_dir / "scifact.zip").is_file(),
            "Dataset archive missing. Put the verified archive in data/ or use --download.")
    documents, queries, qrels = load_dataset(download_dataset(data_dir, config), config)
    require(metadata["documents"] == len(documents) and metadata["queries"] == len(queries),
            "Metadata dataset sizes differ")

    methods = ("bm25", "dense")
    keys = {(m, q) for m in methods for q in queries}
    ranking = group_records(read_csv(results / "rankings.csv"), ("method", "query_id"))
    timing = group_records(read_csv(results / "timing_samples.csv"), ("method", "query_id"))
    observed = unique_rows(read_csv(results / "per_query.csv"), lambda r: r["query_id"], "query")
    require(set(ranking) == keys == set(timing), "Missing or extra method/query keys")
    require(set(observed) == set(queries), "Missing or extra query metrics")

    overlap = {q: lexical_overlap(text, [documents[d] for d in qrels[q]])
               for q, text in queries.items()}
    groups = overlap_groups(overlap)
    bm25 = BM25(documents, config["bm25_k1"], config["bm25_b"]) if rerank_bm25 else None
    rows, raw_times = [], defaultdict(list)
    k, repeats = config["top_k"], config["timing_repeats"]
    for q, text in queries.items():
        row = {"query_id": q, "overlap": overlap[q], "group": groups[q]}
        for method in methods:
            context = f"{method}/{q}"
            ranked = sorted(ranking[method, q], key=lambda r: int(r["rank"]))
            require([int(r["rank"]) for r in ranked] == list(range(1, k + 1)),
                    f"{context}: invalid ranks")
            ids = [r["document_id"] for r in ranked]
            scores = [float(r["score"]) for r in ranked]
            require(len(set(ids)) == k and all(d in documents for d in ids),
                    f"{context}: duplicate or unknown document")
            require(all(math.isfinite(s) for s in scores), f"{context}: nonfinite scores")
            require(list(zip(scores, ids)) ==
                    sorted(zip(scores, ids), key=lambda p: (-p[0], p[1])),
                    f"{context}: invalid rank ordering")
            for r in ranked:
                require(int(r["judged_relevance"]) == qrels[q].get(r["document_id"], 0),
                        f"{context}: relevance label mismatch")
            if method == "bm25" and bm25 is not None:
                reranked = bm25.search(text, k)
                require([d for d, _ in reranked] == ids, f"{context}: BM25 rank mismatch")
                for recorded, (_, computed) in zip(scores, reranked):
                    close(recorded, computed, f"{context}: BM25 score")
            for metric, score in ranking_metrics(ids, qrels[q], k).items():
                row[f"{method}_{metric}"] = score
            samples = sorted(timing[method, q], key=lambda r: int(r["repeat"]))
            require([int(r["repeat"]) for r in samples] == list(range(1, repeats + 1)),
                    f"{context}: invalid timing repeat indices")
            values = [float(r["latency_ms"]) for r in samples]
            require(all(math.isfinite(v) and v >= 0 for v in values),
                    f"{context}: invalid latency")
            raw_times[method].extend(values)
            row[f"{method}_mean_ms"] = float(np.mean(values))
        row["ndcg_difference"] = row["dense_ndcg"] - row["bm25_ndcg"]
        for key, val in row.items():
            if isinstance(val, str):
                require(observed[q][key] == val, f"{q}: {key} mismatch")
            else:
                close(observed[q][key], val, f"{q}: {key}")
        rows.append(row)

    summary, contrast = summarize(rows, config)
    saved_summary = unique_rows(read_csv(results / "summary.csv"), lambda r: r["group"], "group")
    require(set(saved_summary) == {r["group"] for r in summary}, "Summary group mismatch")
    for row in summary:
        for key, value in row.items():
            if key != "group":
                close(saved_summary[row["group"]][key], value, f"{row['group']}: {key}")
    for key, value in contrast.items():
        close(metadata["h2_low_minus_high"][key], value, f"H2 contrast: {key}")
    saved_latency = unique_rows(read_csv(results / "latency.csv"), lambda r: r["method"], "method")
    require(set(saved_latency) == set(methods), "Latency method mismatch")
    for m, values in raw_times.items():
        entry = saved_latency[m]
        require(entry["device"] == ("cpu" if m == "bm25" else metadata["dense_device"]),
                f"{m}: latency device mismatch")
        close(entry["query_samples"], len(values), f"{m}: sample count")
        close(entry["mean_ms"], np.mean(values), f"{m}: mean latency")
        close(entry["p95_ms"], np.percentile(values, 95), f"{m}: P95 latency")
        require(math.isfinite(float(entry["setup_seconds"])) and float(entry["setup_seconds"]) >= 0,
                f"{m}: invalid setup time")

    print(f"PASS: {len(documents)} documents, {len(queries)} queries, "
          f"{sum(map(len, ranking.values()))} ranked rows, "
          f"{sum(map(len, timing.values()))} timing samples")
    print("PASS: qrels, per-query metrics, overlap groups, all summary values, "
          "bootstrap intervals, H2 contrast, and timing aggregates")
    print("PASS: all BM25 ranks and scores reproduced" if bm25 is not None
          else "SKIPPED: BM25 rank reproduction")
    print("LIMIT: dense inference and new latency measurements were not rerun.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=ROOT / "reference_results" / "scifact")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--download", action="store_true", help="Allow downloading the official archive")
    p.add_argument("--skip-bm25-rerank", action="store_true", help="Only audit stored rankings")
    args = p.parse_args()
    try:
        audit(args.results_dir, args.data_dir, args.download, not args.skip_bm25_rerank)
    except (ValueError, OSError, KeyError, TypeError, ZeroDivisionError) as exc:
        p.exit(1, f"AUDIT FAILED: {exc}\n")


if __name__ == "__main__":
    main()
