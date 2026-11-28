You are a demanding workshop reviewer and fact-checker, repo /mnt5/home/hadar/tune-or-rocket. Do not edit paper/main.tex or any code; you may only build the PDF and write the review file. Do not commit, dispatch sub-agents, or launch GPU jobs. Never read or print secrets.
1. Build: cd paper && pdflatex/bibtex as in experiments/reviews/paper-assets_fix3.md (latexmk is not installed; reuse that build recipe). Report body page count (before references), LaTeX errors, undefined refs/cites/macros, overfull boxes > 5pt.
2. Fact-check every claim in paper/main.tex against paper/generated/*.tex (numbers.tex, tables) and paper/generated/provenance.md: each sentence with a number, a significance claim, a ranking or an "all/every/none" quantifier must be literally supported. Check p-values are the Holm-adjusted ones, interval claims ("excludes zero for all five") are true, the methods description matches what was run (recipe, 70/30 split, seeds, selection rule, grid trained on 100% of data, scratch for 3 models, random probe for 5, head/LoRA/full with 3 seeds for all 5 after E2b).
3. Review as a reviewer: unsupported or overstated claims, missing baselines/controls a reviewer will ask for, unclear sentences, LLM-sounding phrasing, flow. Be concrete (quote the sentence, propose a fix).
Also verify every item of the previous round, experiments/reviews/paper_r1.md, is fixed or report it as still open.
Write experiments/reviews/paper_r2.md:
BUILD: pages <n>; errors <...>
FACTS: <n checked>; wrong: <list: quote -> correct value/source>
REVIEW:
1. [major|minor] <quote> — <problem> — <fix>
Reply with only the BUILD and FACTS lines and the count of review items by severity.
