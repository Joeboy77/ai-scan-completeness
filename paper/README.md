# Paper source

LaTeX source of "How Many Vulnerabilities Did the AI Miss? Calibrated Estimates and the
Limits of Stopping Rules for Repeated AI Security Scans", for Empirical Software Engineering
(Springer Nature template `sn-jnl`, reference style `sn-basic`).

## Compile on Overleaf

1. Overleaf > New project > Templates > search "Springer Nature LaTeX Template" > Open as template.
2. Delete the template's `sn-article.tex` and `sn-bibliography.bib` (keep `sn-jnl.cls` and the `.bst` files).
3. Upload `main.tex`, `references.bib`, the folder `sections/` and the folder `figures/`.
4. Menu > Main document: `main.tex`. Compiler: pdfLaTeX. Recompile.

## Before submission

- Authors to confirm the funding, competing-interests and contribution statements in
  `sections/declarations.tex` (marked `AUTHORS TO CONFIRM`).
- Add the statement on the use of AI tools required by Springer Nature where the comment in
  `sections/declarations.tex` says.
- Update the archive DOI (`10.5281/zenodo.25813972`) in `references.bib` and
  `sections/declarations.tex` to the version that includes this folder.

## Figures

Every figure is drawn from the archived results by `python scripts/12_paper_figures.py`.
