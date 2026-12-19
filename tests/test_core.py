"""Offline unit tests. No model or dataset downloads."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data import load_dataset
from evaluation import (
    bootstrap_interval, lexical_overlap, overlap_groups, ranking_metrics, summarize
)
from retrieval import BM25, benchmark, tokenize, top_k


class CoreTests(unittest.TestCase):
    def test_tokenization(self):
        self.assertEqual(tokenize("Gene-ABC, 42!"), ["gene", "abc", "42"])

    def test_ranking_tie(self):
        self.assertEqual(top_k(["a", "b", "c"], np.array([1, 2, 2]), 2),
                         [("b", 2.0), ("c", 2.0)])

    def test_bm25(self):
        index = BM25({"z": "banana banana", "a": "apple", "b": "banana"})
        self.assertEqual(index.search("apple", 1)[0][0], "a")
        self.assertEqual(index.search("absent", 1), [("a", 0.0)])

    def test_bm25_formula(self):
        index = BM25({"a": "cat cat", "b": "dog"}, k1=1.2, b=0.75)
        score = index.search("cat", 1)[0][1]
        expected = math.log(2) * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 2 / 1.5))
        self.assertAlmostEqual(score, expected)

    def test_metrics(self):
        score = ranking_metrics(["miss", "a"], {"a": 1, "b": 1}, 2)
        self.assertAlmostEqual(score["ndcg"], (1 / math.log2(3)) / (1 + 1 / math.log2(3)))
        self.assertEqual(score["recall"], 0.5)
        self.assertEqual(score["mrr"], 0.5)

    def test_perfect_and_missing(self):
        self.assertEqual(ranking_metrics(["a"], {"a": 1}, 1),
                         {"ndcg": 1.0, "recall": 1.0, "mrr": 1.0})
        self.assertEqual(ranking_metrics(["b"], {"a": 1}, 1),
                         {"ndcg": 0.0, "recall": 0.0, "mrr": 0.0})

    def test_graded_and_cutoff(self):
        result = ranking_metrics(["b", "a"], {"a": 2, "b": 1}, 1)
        self.assertAlmostEqual(result["ndcg"], 1 / 3)
        self.assertAlmostEqual(result["recall"], 0.5)

    def test_overlap(self):
        self.assertEqual(lexical_overlap("cat cat dog", ["cat bird", "cat dog"]), 1.0)
        self.assertEqual(lexical_overlap("cat bird", ["cat mouse", "fish"]), 0.5)

    def test_groups(self):
        self.assertEqual(overlap_groups({"b": 0, "a": 0, "c": 1}),
                         {"a": "low", "b": "medium", "c": "high"})

    def test_bootstrap(self):
        actual = bootstrap_interval([0.25] * 10, 2000, 42)
        self.assertEqual(actual, {"difference": 0.25, "ci_low": 0.25, "ci_high": 0.25})
        self.assertEqual(bootstrap_interval([0, 1], 2000, 42),
                         bootstrap_interval([0, 1], 2000, 42))

    def test_summary(self):
        rows = []
        for group, delta in zip(("low", "medium", "high"), (0.5, 0.0, -0.5)):
            rows.append({"group": group, "overlap": 0.5, "ndcg_difference": delta,
                         "bm25_ndcg": 0.5, "dense_ndcg": 0.5 + delta,
                         "bm25_recall": 0.5, "dense_recall": 0.5,
                         "bm25_mrr": 0.5, "dense_mrr": 0.5})
        summary, contrast = summarize(rows, {"bootstrap_samples": 20, "seed": 42})
        self.assertEqual(summary[0]["difference"], 0.0)
        self.assertEqual(contrast["difference"], 1.0)

    def test_benchmark(self):
        ranks, times = benchmark(BM25({"a": "test", "b": "other"}),
                                 {"q": "test"}, 1, 1, 3)
        self.assertEqual(ranks["q"][0][0], "a")
        self.assertEqual(len(times["q"]), 3)
        self.assertTrue(all(t >= 0 for t in times["q"]))

    def test_dataset_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "qrels").mkdir()
            (root / "corpus.jsonl").write_text(
                json.dumps({"_id": "d", "title": "Title", "text": "Text"}) + "\n",
                encoding="utf-8"
            )
            (root / "queries.jsonl").write_text("\n".join(
                json.dumps({"_id": q, "text": q}) for q in ("train", "test")
            ), encoding="utf-8")
            (root / "qrels/test.tsv").write_text(
                "query-id\tcorpus-id\tscore\ntest\td\t1\n", encoding="utf-8")
            docs, queries, qrels = load_dataset(root, {
                "split": "test", "expected_documents": 1, "expected_queries": 1
            })
            self.assertEqual(docs, {"d": "Title Text"})
            self.assertEqual(queries, {"test": "test"})
            self.assertEqual(qrels, {"test": {"d": 1}})


if __name__ == "__main__":
    unittest.main()
