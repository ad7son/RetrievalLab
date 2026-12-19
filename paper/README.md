# HW3 paper

**Lexical Overlap and the Relative Effectiveness of BM25 and Dense Retrieval on SciFact**

- [main.pdf](main.pdf): compiled six-page paper
- [main.tex](main.tex): LaTeX manuscript
- [references.bib](references.bib): seven references
- [results.tex](results.tex): generated numerical values
- [overlap_ci.pdf](overlap_ci.pdf): generated vector confidence-interval figure
- [generate_assets.py](generate_assets.py): reconstructs the numerical macros and figure from the unchanged reference experiment

The manuscript is based on the real reference run in
[reference_results/scifact](../reference_results/scifact/), not synthetic results.
The public draft uses the repository handle as its author. Before academic
submission, review the text and replace the author field with the required
student identification as appropriate.

## Build

With a full TeX Live or MiKTeX installation, run the following from this directory.
The generated assets are already checked in, so regeneration is optional.

```sh
python -m pip install matplotlib==3.10.8
python generate_assets.py
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Alternatively, compile with pdflatex, bibtex main, and pdflatex twice. For
Overleaf, upload main.tex, arxiv.sty, references.bib, results.tex, and
overlap_ci.pdf as a project; select pdfLaTeX and main.tex.

This is a course report, not a published arXiv preprint. The unchanged
arxiv.sty comes from the course-specified
[arXiv preprint template](https://www.overleaf.com/latex/templates/style-and-template-for-preprints-arxiv-bio-arxiv/fxsnsrzpnvwc),
maintained at [kourgeorge/arxiv-style](https://github.com/kourgeorge/arxiv-style)
(blob 081d21c8a77f08d13db53ee7d04ce47b2569ab86).
