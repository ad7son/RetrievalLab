---
name: generate-figures
description: Regenerate the RetrievalLab LaTeX numerical macros and vector confidence interval figure from the frozen reference results, checking consistency with the manuscript.
---

# Generate figures and numerical macros

1. Work from the repository root. Use the audit-results workflow first if the reference data have not already been verified in the current session.
2. Inspect `paper/generate_assets.py` and `paper/README.md`. The generator consumes `reference_results/scifact/`, not new experiment outputs. Install the documented matplotlib version if necessary.
3. Preserve the existing generated files until the user requests replacement. For a non-destructive preview, copy the `paper/` and `reference_results/` directories to an isolated temporary parent directory and run the following from that copy; otherwise run from the repository root:

   ```sh
   python paper/generate_assets.py
   ```

4. The outputs are `paper/results.tex` and `paper/overlap_ci.pdf`. Verify the overall and group values against summary.csv, the low/high contrast against metadata.json, and that CI signs, zero line and group labels are correct. View the vector PDF; check legibility and clipping. Byte-for-byte PDF equality is not required across renderers.
5. Report the generated paths and any differences. Never replace the frozen reference CSVs, alter the author fields, or mix a new run with the published source macros. If asked to use new data, explain that the manuscript and results need deliberate versioning.

Do not commit or push unless asked.
