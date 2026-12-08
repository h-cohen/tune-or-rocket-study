# Task: port paper to the TMLR style pack and compile

Objective: switch `paper/main.tex` from the ICLR 2026 style to the official TMLR style, build the PDF.

Steps:
1. Download the public repo https://github.com/JmlrOrg/tmlr-style-file into a temp dir inside the repo (remove it afterwards). Copy only `tmlr.sty`, `tmlr.bst` (and `fancyhdr`/other helper files if the repo ships them and they are needed) into `paper/`.
2. Edit `paper/main.tex` preamble and title/author block only: replace the ICLR style package with `\usepackage{tmlr}` (use the `[preprint]` option; follow the repo's template for title, author, `\def\month`, `\def\year`, `\def\openreview` as the template shows; anonymous or named author per the preprint option, keep the existing author line). Use the TMLR bibliography style. Do not change body text, numbers, tables or figures. Fix only compile errors that stem from the style switch (e.g. conflicting packages, 4-page-limit macros).
3. Remove `paper/iclr2026_conference.sty` and `.bst` only if nothing else references them (`git rm`-free: just delete files; do not commit).
4. Compile with the project's usual paper build (see `WORKFLOWS/` and `scripts/` for the build command), output PDF to `deliverables/paper.pdf`. Report page count.
5. Do NOT commit or push. Do not touch `paper/generated/`.

Allowed files: `paper/main.tex`, `paper/*.sty`, `paper/*.bst`, `deliverables/paper.pdf`.
Report (<= 15 lines): files added/changed, build command used, page count, any warnings (overfull boxes, missing refs), any deviation.
