# Task: build the paper PDF (no content changes)

Objective: compile `paper/main.tex` into `deliverables/paper.pdf`.

Scope / allowed:
- Run LaTeX in `paper/` (pdflatex + bibtex + pdflatex x2, or latexmk -pdf). Use `paper/generated/` as is;
  do NOT run `scripts/paper/make_assets.py` and do NOT edit any `.tex`, `.bib` or generated file.
- Copy the resulting `paper/main.pdf` to `deliverables/paper.pdf` (overwrite).
- Remove LaTeX build byproducts you created (`.aux`, `.bbl`, `.blg`, `.out`, `.fls`, `.fdb_latexmk`,
  `.synctex.gz`, and `paper/main.pdf`) except keep `paper/main.log`. No files outside the repo.

Forbidden: editing any source file, git commands, network access.

Acceptance checks:
- Build exits 0; `deliverables/paper.pdf` exists and is newer than `paper/main.tex`.
- `main.log` has no undefined references, undefined citations or undefined control sequences.

Report (<= 15 lines): build command used, exit status, page count, any warnings about undefined
refs/citations/macros or overfull boxes > 10pt (count + line numbers), final PDF path and size.
