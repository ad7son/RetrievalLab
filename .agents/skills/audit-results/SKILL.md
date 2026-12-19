---
name: audit-results
description: Verify RetrievalLab SciFact reference or new experiment results against official qrels, recomputing lexical groups, ranking metrics, paired bootstrap intervals, timing aggregates, and BM25 rankings without GPU inference.
---

# Audit the results

From the repository root, read `config.json`, `README.md`, and `scripts/audit_results.py`.

Use the preserved reference outputs by default:

```sh
python scripts/audit_results.py
```

The audit requires NumPy and the official `data/scifact.zip`. If missing, obtain the archive from the source in config.json; when network access is permitted, use:

```sh
python scripts/audit_results.py --download
```

The shared data loader checks the archive checksum before extraction. To audit a new run, use:

```sh
python scripts/audit_results.py --results-dir results/scifact-agent-run
```

The script checks dataset identity, ranking shape, document IDs, score order, qrels, per-query metrics, lexical groups, paired bootstrap CIs, H2 contrast, latency summaries, and BM25 ranks and scores. It returns a nonzero exit code on a mismatch. It does not rerun dense inference or benchmark latency. `--skip-bm25-rerank` is a reduced audit; disclose this if used.

Report what passed, what failed, the path audited, and what was not independently reproduced. Never change input results to make a check pass. Preserve the original archived results. When numerical discrepancies arise, diagnose them from source files and ask before changing the experiment or paper.
