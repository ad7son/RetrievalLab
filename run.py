"""Run the complete experiment and save the evidence used in the paper."""
import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import time

import numpy as np

from data import download_dataset, load_dataset
from evaluation import lexical_overlap, overlap_groups, ranking_metrics, summarize
from retrieval import BM25, Dense, benchmark


ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "scifact")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory is not empty. Choose a new --output-dir.")
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

    import torch

    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Install a compatible PyTorch build or use --device cpu.")
    if device == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    # Avoid reduced-precision TF32 matrix multiplication for the exact baseline.
    torch.set_float32_matmul_precision("highest")
    dataset = download_dataset(args.data_dir, config)
    documents, queries, qrels = load_dataset(dataset, config)
    print(f"Loaded {len(documents)} documents and {len(queries)} test queries.")
    print(f"Dense device: {device}")

    k = config["top_k"]
    per_method = {}
    setup_times = {}
    for method in ("bm25", "dense"):
        print(f"Building {method} index...")
        start = time.perf_counter()
        retriever = (
            BM25(documents, config["bm25_k1"], config["bm25_b"])
            if method == "bm25" else Dense(documents, config, device)
        )
        retriever.synchronize()
        setup_times[method] = time.perf_counter() - start
        if method == "dense":
            max_length = retriever.model.max_seq_length
            embedding_dim = retriever.model.get_sentence_embedding_dimension()
        print(f"Benchmarking {method}...")
        per_method[method] = benchmark(
            retriever, queries, k, config["warmup_queries"], config["timing_repeats"]
        )
        del retriever

    overlaps = {
        key: lexical_overlap(text, [documents[doc] for doc in qrels[key]])
        for key, text in queries.items()
    }
    groups = overlap_groups(overlaps)
    rows, ranked_rows, timing_rows = [], [], []
    for key, query in queries.items():
        row = {"query_id": key, "overlap": overlaps[key], "group": groups[key]}
        for method, (rankings, latencies) in per_method.items():
            ranking = rankings[key]
            scores = ranking_metrics([doc for doc, _ in ranking], qrels[key], k)
            row.update({f"{method}_{name}": value for name, value in scores.items()})
            row[f"{method}_mean_ms"] = float(np.mean(latencies[key]))
            for rank, (doc, score) in enumerate(ranking, 1):
                ranked_rows.append({
                    "method": method, "query_id": key, "rank": rank,
                    "document_id": doc, "score": score,
                    "judged_relevance": qrels[key].get(doc, 0)
                })
            for repeat, duration in enumerate(latencies[key], 1):
                timing_rows.append({"method": method, "query_id": key,
                                    "repeat": repeat, "latency_ms": duration})
        row["ndcg_difference"] = row["dense_ndcg"] - row["bm25_ndcg"]
        rows.append(row)

    summary, contrast = summarize(rows, config)
    timing = []
    for method, (_, latencies) in per_method.items():
        values = [value for durations in latencies.values() for value in durations]
        timing.append({
            "method": method, "device": "cpu" if method == "bm25" else device,
            "query_samples": len(values),
            "mean_ms": float(np.mean(values)),
            "p95_ms": float(np.percentile(values, 95)),
            "setup_seconds": setup_times[method]
        })
    metadata = {
        "config": config, "documents": len(documents), "queries": len(queries),
        "python": platform.python_version(), "platform": platform.platform(),
        "processor": platform.processor(), "machine": platform.machine(),
        "torch_version": torch.__version__, "torch_cuda": torch.version.cuda,
        "torch_cpu_threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "dense_device": device, "dense_max_sequence_length": max_length,
        "dense_embedding_dimension": embedding_dim,
        "packages": {x: importlib.metadata.version(x) for x in (
            "numpy", "sentence-transformers", "transformers", "huggingface-hub",
            "scikit-learn"
        )},
        "h2_low_minus_high": contrast,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_query.csv", rows)
    write_csv(args.output_dir / "rankings.csv", ranked_rows)
    write_csv(args.output_dir / "timing_samples.csv", timing_rows)
    write_csv(args.output_dir / "summary.csv", summary)
    write_csv(args.output_dir / "latency.csv", timing)
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("\nRQ1: overall; RQ2: lexical overlap groups")
    for line in summary:
        print(f"{line['group']:>6}: n={line['queries']:3} "
              f"BM25={line['bm25_ndcg']:.4f} Dense={line['dense_ndcg']:.4f} "
              f"delta={line['difference']:+.4f} "
              f"95% CI [{line['ci_low']:+.4f}, {line['ci_high']:+.4f}]")
    print("H2 low-minus-high contrast:", contrast)
    for entry in timing:
        print(f"{entry['method']}: mean={entry['mean_ms']:.2f} ms, "
              f"P95={entry['p95_ms']:.2f} ms")
    print(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
