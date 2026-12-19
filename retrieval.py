"""Two retrieval methods with the same search(query, k) interface."""
from collections import Counter, defaultdict
import re
import time

import numpy as np


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def top_k(doc_ids, scores, k):
    # Documents have sorted IDs; stable sort resolves equal scores by ID.
    order = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return [(doc_ids[i], float(scores[i])) for i in order]


class BM25:
    """Okapi BM25 with positive (Lucene-style) IDF and an inverted index."""

    def __init__(self, documents, k1=1.2, b=0.75):
        self.doc_ids = sorted(documents)
        self.k1, self.b = k1, b
        tokens = [tokenize(documents[key]) for key in self.doc_ids]
        lengths = np.array([len(words) for words in tokens], dtype=float)
        avg_length = max(float(lengths.mean()), 1e-12)
        norms = k1 * (1 - b + b * lengths / avg_length)
        postings = defaultdict(list)
        for index, words in enumerate(tokens):
            for word, count in Counter(words).items():
                postings[word].append((index, count))
        self.index = {}
        for word, pairs in postings.items():
            indices, counts = map(np.asarray, zip(*pairs))
            df = len(indices)
            idf = np.log1p((len(tokens) - df + 0.5) / (df + 0.5))
            weights = idf * counts * (k1 + 1) / (counts + norms[indices])
            self.index[word] = (indices, weights)

    def search(self, query, k):
        scores = np.zeros(len(self.doc_ids))
        for word, count in Counter(tokenize(query)).items():
            if word in self.index:
                indices, weights = self.index[word]
                scores[indices] += count * weights
        return top_k(self.doc_ids, scores, k)

    def synchronize(self):
        pass


class Dense:
    """Pretrained MiniLM + exact cosine similarity, with no ANN or reranking."""

    def __init__(self, documents, config, device):
        import torch
        from sentence_transformers import SentenceTransformer

        self.torch = torch
        self.device = device
        self.doc_ids = sorted(documents)
        self.model = SentenceTransformer(
            config["dense_model"], revision=config["model_revision"], device=device
        )
        self.model.eval()
        self.model.float()
        self.embeddings = self.model.encode(
            [documents[key] for key in self.doc_ids],
            batch_size=config["batch_size"],
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=True,
        ).to(device=device, dtype=torch.float32)

    def synchronize(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()

    def search(self, query, k):
        vector = self.model.encode(
            query, normalize_embeddings=True, convert_to_tensor=True,
            show_progress_bar=False
        ).to(device=self.device, dtype=self.torch.float32)
        # Unit vectors: inner product equals cosine similarity.
        scores = (self.embeddings @ vector).detach().cpu().numpy()
        return top_k(self.doc_ids, scores, k)


def benchmark(retriever, queries, k, warmup, repeats):
    """Full single-query time, excluding construction and initial warm-up."""
    for query in list(queries.values())[:warmup]:
        retriever.search(query, k)
    rankings, latency = {}, {}
    for key, query in queries.items():
        durations = []
        for repeat in range(repeats):
            retriever.synchronize()
            start = time.perf_counter()
            ranking = retriever.search(query, k)
            retriever.synchronize()
            durations.append((time.perf_counter() - start) * 1000)
            if repeat == 0:
                rankings[key] = ranking
        latency[key] = durations
    return rankings, latency
