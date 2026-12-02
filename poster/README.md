# Poster drafts

- `draft.html` is the browser-previewable layout draft.
- `latex/poster.tex` is the editable LaTeX poster source, set to 30 × 20 inches
  landscape for the CS230 poster specification.
- `powerpoint/poster_draft.pptx` is the editable PowerPoint draft; its source is
  `powerpoint/make_poster_draft.py`.
- `figures/` contains the vector PDF charts and the 2025 test error diagnostic and 2026 PCA presentation image
  used by the poster sources. The script rebuilds the charts from the saved
  development run and the saved 2025 test predictions.

To rebuild the figures from the project root:

```powershell
.\.venv\Scripts\python.exe poster\figures\make_poster_figures.py
.\.venv\Scripts\python.exe poster\powerpoint\make_poster_draft.py
```

To compile the LaTeX draft, use a TeX installation with `beamerposter` and run
from `poster/latex`:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error poster.tex
```

This workspace does not currently have `pdflatex` or Poppler installed, so the
LaTeX source has not yet been compiled or PDF-preflighted. The HTML draft is
available for visual review in the meantime.

The LaTeX PDF has not been compiled or print-preflighted in this workspace.
