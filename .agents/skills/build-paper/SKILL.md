---
name: build-paper
description: Compile the RetrievalLab HW3 LaTeX manuscript to PDF, checking references, mathematical notation, figures, page count, author metadata, and layout while preserving the current manuscript.
---

# Build the paper

1. Read `paper/README.md` and confirm the current `paper/main.tex` author and PDF metadata. Preserve the author's current identity and all numerical content. Do not regenerate assets unless requested or missing; use generate-figures if needed.
2. Check that `main.tex`, `arxiv.sty`, `references.bib`, `results.tex`, and `overlap_ci.pdf` exist.
3. By default, build in an ignored output folder. From the repository root create `results/paper-build`, then copy those five files into it (shell or file tools). Change into the copied directory. With a working TeX Live/MiKTeX installation:

   ```sh
   latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
   ```

   Where latexmk is unavailable but pdfLaTeX and BibTeX work, run:

   ```sh
   pdflatex -interaction=nonstopmode -halt-on-error main.tex
   bibtex main
   pdflatex -interaction=nonstopmode -halt-on-error main.tex
   pdflatex -interaction=nonstopmode -halt-on-error main.tex
   ```

   If a working Tectonic installation is available, `tectonic main.tex` is another local route. If no local route is available, report the limitation and give the documented Overleaf upload instructions; do not pretend the PDF compiled.
4. The preview is `results/paper-build/main.pdf`. Check compilation log for unresolved citations/references, overfull boxes and errors. Open the resulting PDF, verify 3–10 pages, inspect title, author, equations, tables, plot, references and AI usage statement. Confirm PDF text and figure match the source. Report defects.
5. Only when explicitly requested, replace `paper/main.pdf` with the verified copy. Never overwrite unrelated files or commit/push automatically.
