---
name: run-experiment
description: Run or reproduce the RetrievalLab SciFact BM25 and MiniLM benchmark on CPU or CUDA, saving independent result files without replacing the published reference run.
---

# Run the experiment

Use the repository root as the working directory.

1. Read `README.md`, `config.json`, and `requirements.txt`. Preserve the fixed corpus, model revision, cutoff, and random seed. Do not tune using test results.
2. Check Python 3.11/3.12, installed dependencies and CUDA availability. Follow the README installation instructions if needed; use CPU only when requested or CUDA is unavailable. Tell the user which device will be used. First-time dataset/model downloads may require network access. Never disable TLS verification or bypass system application controls.
3. Run the offline unit tests:

   ```sh
   python -m unittest discover -s tests -v
   ```

4. Choose an unused output path under `results/`, never `reference_results/`. Example:

   ```sh
   python run.py --device auto --output-dir results/scifact-agent-run
   ```

   If the directory exists, select a different unused name. Do not silently overwrite outputs. For explicitly requested GPU or CPU runs use `--device cuda` or `--device cpu`.
5. On success, confirm all six expected files (summary, per-query metrics, rankings, timing samples, latency, metadata). Invoke the audit-results workflow on the new directory. Report actual overall and subgroup nDCG, confidence intervals, latency and device. Compare with the reference run only after checking settings. Timing need not be reproducible across hardware.
6. If the run fails, report the exact blocker, test status and whether usable outputs exist. Never fabricate a result or call the archived run a fresh run.

Do not commit or push automatically. Do not change paper numbers without the user's explicit request.
