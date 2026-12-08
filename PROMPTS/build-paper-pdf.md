# Task: build the paper PDF (no content changes)

Objective: compile `paper/main.tex` (now on the ICLR 2026 style, `paper/iclr2026_conference.sty/.bst`)
into `deliverables/paper.pdf`.

Scope / allowed:
- Run LaTeX in `paper/` (pdflatex + bibtex + pdflatex x2, or latexmk -pdf). Use `paper/generated/` as is;
  do NOT run `scripts/paper/make_assets.py` and do NOT edit any `.tex`, `.bib`, `.sty`, `.bst` or generated
  file. If local TeX lacks packages (xcolor, infwarerr, pdftexcmds were missing before), supply them via a
  temporary `TEXINPUTS` shim directory as in previous builds and delete that directory afterwards.
- Copy the resulting `paper/main.pdf` to `deliverables/paper.pdf` (overwrite).
- Render page 1 of the PDF to PNG at 110 dpi at
  `/tmp/claude-1040/s/706845818256/scratchpad/paper_p1.png` (e.g. `pdftoppm -f 1 -l 1 -r 110 -png`).
- Remove LaTeX build byproducts you created (`.aux`, `.bbl`, `.blg`, `.out`, `.fls`, `.fdb_latexmk`,
  `.synctex.gz`, and `paper/main.pdf`) except keep `paper/main.log`.

Forbidden: editing any source file, git commands, network access.

Acceptance checks:
- Build exits 0; `deliverables/paper.pdf` exists and is newer than `paper/main.tex`.
- `main.log` has no undefined references, undefined citations or undefined control sequences, and no
  natbib/package option-clash errors.

Report (<= 15 lines): build command used, exit status, page count, the running header text on page 1,
any warnings about undefined refs/citations/macros, every overfull box > 2pt (amount + source line /
generated file it comes from), whether any table or figure runs past the text width, final PDF path and
size, and the PNG path.
