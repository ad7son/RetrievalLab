# RetrievalLab — v0.1 research benchmark

A small, reproducible benchmark for information retrieval and future RAG evaluation.
This version evaluates retrieval only; it does not generate answers or claim to
measure end-to-end RAG quality.

## Research paper (HW3)

The six-page manuscript, compiled PDF, references and reproducible figure are in
[paper/](paper/). Read the [paper PDF](paper/main.pdf) or see the
[build instructions](paper/README.md).

## HW3 deliverables and agent workflows

See [HW3.md](HW3.md) for the submission overview, and
[Agent Skills](.agents/skills/README.md) for the four reusable workflows.
The independent archive audit can run without GPU inference:

```sh
python scripts/audit_results.py
```

## Research questions

- RQ1: How do BM25 and dense retrieval compare on the SciFact test set?
- RQ2: How is lexical overlap associated with their relative nDCG@10 performance?

H1: the overall paired delta (dense minus BM25) differs from zero.
H2: the low-overlap group's delta is positive and larger than the high-overlap
group's delta. The grouped analysis is exploratory and not causal.

## Setup (Windows PowerShell)

Use Python 3.11 or 3.12. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

For RTX 5080, install the CUDA 12.8 PyTorch wheel first (compatible NVIDIA driver
required), then install the remaining pinned dependencies:

```powershell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

For CPU-only execution, skip the CUDA wheel step and install requirements;
a CPU PyTorch wheel can be selected from https://pytorch.org/get-started/locally/.
On Linux/macOS use `source .venv/bin/activate` instead of PowerShell activation.

### Offline unit tests

Only NumPy is required by the tests; no GPU, network or downloaded data.

```powershell
python -m unittest discover -s tests -v
```

### Full experiment

```powershell
python run.py --device cuda
```

Use `--device cpu` for a CPU run, or omit the option for automatic selection.
The script downloads the official BEIR SciFact archive and verifies its published
MD5; it retrieves a pinned Hugging Face model revision on the first run.
Network access to both hosts and sufficient disk space are required. If the
dataset download is blocked, obtain the original scifact.zip using the link in
config.json and place it in data/. The archive is still verified before extraction.

The default results location is results/scifact/. To avoid silently replacing
prior results, use `--output-dir results/scifact-repeat` on subsequent runs.
Paths can also be specified with `--data-dir`.

## Method

- Corpus: 5,183 SciFact scientific documents using title + text; all 300 test
  queries selected by test.tsv. Positive qrels are relevance labels.
- BM25: k1=1.2, b=0.75, lowercase ASCII alphanumeric tokenization, no stemming
  or stopword removal. Positive IDF = log(1 + (N - df + 0.5)/(df + 0.5)).
  Repeated query terms contribute repeatedly. This is a specified BM25
  implementation, not a claim of reproducing the official BEIR BM25 score.
- Dense: sentence-transformers/msmarco-MiniLM-L6-cos-v5 (revision in config),
  normalized FP32 embeddings, model's default tokenizer/truncation, exact
  cosine scoring against all documents. No fine-tuning or reranking.
- Both rank all documents; exact score ties use ascending string document ID.
  All test queries count, including those without relevant top-10 results.
- Metrics: macro-averaged nDCG@10 (gain 2^rel - 1), Recall@10, MRR@10.
  Unjudged documents are treated as non-relevant for metrics.
- Timing: sequential single-query requests, 10 warm-ups per method,
  3 measurements per query; mean/P95 across raw measurements; includes
  tokenization, query encoding where applicable, scoring, and sorting.
  BM25 runs first on CPU, then dense on the chosen device. GPU synchronization
  is included. Setup times are separate and include model loading/download if
  uncached; do not treat them as controlled index-only timings.
- Lexical overlap: fraction of unique query terms shared by a judged relevant
  document, maximized over positive qrels. Sort by overlap and then query ID,
  split into three equally sized groups. Qrels are used only for evaluation
  and this post-hoc analysis, never to rank documents.
- Statistics: seed 42, 2,000 paired bootstrap replicates, percentile 95% CIs
  for overall and per-group mean nDCG differences; independently resample
  the low and high groups for their difference-in-differences interval.
  All settings are fixed in config.json prior to evaluating results.

Results are hardware/software dependent. Timing across CPU and GPU is a
deployment-style comparison, not an isolated algorithmic cost comparison.
Floating-point results may vary slightly across devices and versions.

## Outputs

| File | Contents |
| --- | --- |
| summary.csv | RQ1 overall and RQ2 groups, metrics, nDCG differences and CIs |
| per_query.csv | Per-query metrics, lexical overlap, group and mean latency |
| rankings.csv | Top-K document IDs, scores and relevance labels |
| timing_samples.csv | Each timed query repetition |
| latency.csv | Mean/P95 milliseconds and separate setup seconds |
| metadata.json | Config, model revision, environment and H2 contrast |

## Reference experiment (19 December 2026)

The genuine Windows 11 / Python 3.12.10 / RTX 5080 experiment is archived in
[reference_results/scifact/](reference_results/scifact/).
The original output files are unchanged. New runs write to the ignored
results/ directory, not to the reference results.

| Metric | BM25 | Dense (MiniLM) |
| --- | ---: | ---: |
| nDCG@10 | 0.6622 | 0.4870 |
| Recall@10 | 0.7843 | 0.6393 |
| MRR@10 | 0.6302 | 0.4488 |
| Mean query latency (ms) | 0.2423 | 3.4761 |
| P95 query latency (ms) | 0.2962 | 4.7069 |

Overall nDCG difference (Dense minus BM25): -0.1752, paired 95% bootstrap CI
[-0.2223, -0.1281]. The low/high group difference contrast is +0.2202,
95% CI [0.1162, 0.3283]. H1 is supported; H2 is partially supported because
the low-overlap group does not show a positive Dense advantage. Association
is not causation and conclusions are specific to these two implementations
and this dataset.

The original run passed 13 offline unit tests. A separate CPU environment
reproduced all BM25 ranks and scores using the checksum-verified dataset,
and recalculated both methods' metrics and bootstrap intervals from ranked
document IDs and the timing summaries from all 1,800 samples. Dense inference
itself was executed on the student's GPU, not independently rerun.

Windows setup encountered TLS verification failure on the dataset URL; the
official archive was downloaded separately and checksum verified. A Windows
application-control error importing scikit-learn was resolved by reinstalling
scikit-learn==1.6.1, now pinned in requirements.txt. The original metadata
does not list that dependency; subsequent runs will record it.

The original reference metadata describes the hardware and package versions
used by the real experiment. Latency measurements are not expected to be
identical on another computer.

## Structure

- data.py: dataset acquisition and parsing
- retrieval.py: BM25, Dense and timing
- evaluation.py: metrics, overlap and statistics
- run.py: experimental orchestration and CSV exports
- config.json: experiment protocol
- tests/: offline unit tests

Future extensions: hybrid retrieval, other datasets/models, reranking,
RAG generation evaluation, and a web dashboard.

## Sources

- BEIR: https://github.com/beir-cellar/beir/wiki/Datasets-available
- SciFact: https://github.com/allenai/scifact
- Model: https://huggingface.co/sentence-transformers/msmarco-MiniLM-L6-cos-v5

AI involvement: ChatGPT assisted with research planning and generated the
initial implementation, unit tests and troubleshooting instructions. The
student selected the research direction, set up the local environment,
ran the unit tests and full GPU experiment, and supplied the original data
and outputs. ChatGPT independently checked the recorded scores and statistics.
No mock result was used. The student should review and be able to explain
the methodology and limitations before submission.
