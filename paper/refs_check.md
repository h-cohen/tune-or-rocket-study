# Reference verification (paper 2)

All entries were checked on 2026-11-26 by fetching the URLs below. Bibliographic author
names only; no personal details of the repository owner were sent anywhere.
`refs.bib` contains 22 entries; every key was checked with BibTeX (`bibtex` on a synthetic
`.aux` citing all keys: 22 `\bibitem`s, no warnings).

| key | URL fetched | verified | unverified fields |
|---|---|---|---|
| dempster2020rocket | https://arxiv.org/abs/1910.13051 ; https://api.crossref.org/works/10.1007/s10618-020-00701-z | yes | none |
| dempster2021minirocket | https://arxiv.org/abs/2012.08791 ; https://api.crossref.org/works/10.1145/3447548.3467231 | yes | none |
| tan2022multirocket | https://arxiv.org/abs/2102.00457 ; https://api.crossref.org/works/10.1007/s10618-022-00844-1 | yes | none |
| dempster2023hydra | https://arxiv.org/abs/2203.13652 ; https://api.crossref.org/works/10.1007/s10618-023-00939-3 ; https://link.springer.com/article/10.1007/s10618-023-00939-3 | yes | none |
| dempster2023multirockethydra | https://link.springer.com/article/10.1007/s10618-023-00939-3 | no | standalone title/venue: no separate publication exists (see note 2) |
| orourke2026rocketpfn | https://arxiv.org/abs/2606.21786 | yes | none |
| goswami2024moment | https://arxiv.org/abs/2402.03885 | yes | exact proceedings title/volume (ICML 2024 is stated only in the arXiv comment) |
| feofanov2026mantis | https://arxiv.org/abs/2502.15637 | yes | none |
| feofanov2026mantisv2 | https://arxiv.org/abs/2602.17868 | yes | none |
| ansari2024chronos | https://arxiv.org/abs/2403.07815 ; https://api2.openreview.net/notes/search?term=Chronos... ; https://huggingface.co/amazon/chronos-bolt-base | yes | volume/pages (TMLR has none) |
| ansari2024chronosbolt | https://huggingface.co/amazon/chronos-bolt-base | no | title, author list, year (no standalone publication; see note 3) |
| liu2026unishape | https://arxiv.org/abs/2601.06429 ; https://github.com/qianlima-lab/UniShape | yes | none |
| hollmann2025tabpfn | https://api.crossref.org/works/10.1038/s41586-024-08328-6 | yes | none |
| hollmann2023tabpfn | https://arxiv.org/abs/2207.01848 ; https://iclr.cc/virtual/2023/poster/12113 | yes | none |
| hu2022lora | https://arxiv.org/abs/2106.09685 ; https://iclr.cc/virtual/2022/poster/6319 | yes | none |
| dau2019ucr | https://api.crossref.org/works/10.1109/jas.2019.1911747 | yes | none |
| isiacik2026random | https://arxiv.org/abs/2610.30950 | yes | none |
| jain2026bigmodels | https://arxiv.org/abs/2611.06988 | yes | none |
| auer2025pretrained | https://arxiv.org/abs/2510.26777 | yes | none |
| xu2025specialized | https://arxiv.org/abs/2411.02796 ; https://iclr.cc/virtual/2025/poster/30102 | yes | none |
| middlehurst2021hivecote | https://api.crossref.org/works/10.1007/s10994-021-06057-9 | yes | none |
| middlehurst2024bakeoff | https://api.crossref.org/works/10.1007/s10618-024-01022-1 | yes | none |

Verified: 20/22 entries have every written field confirmed on a fetched page.

## Notes

1. **Fetches that failed / were blocked.**
   - `https://doi.org/10.1145/3447548.3467231` redirects to `dl.acm.org`, which is behind a
     Cloudflare challenge (HTTP 403 "Just a moment..."). The MiniRocket venue, year and page range
     were therefore taken from Crossref (DOI metadata) instead, which resolved fine.
   - `openreview.net/forum?id=...` pages and `api2.openreview.net/notes?id=...` return a bot
     challenge (HTTP 403 `ChallengeRequiredError`); the OpenReview *search* endpoint
     (`api2.openreview.net/notes/search`) did answer, and `iclr.cc/virtual/...` poster pages were
     fetchable, so ICLR venue checks were done there.
   - `api.semanticscholar.org` was rate-limited (HTTP 429) for every request except one; the one
     successful call returned the Hydra reference list (35 references), which lists MultiRocket as
     "Tan, Dempster, Bergmeir, Webb, 2021/2022, MultiRocket: multiple pooling operators ...".
   - `dblp.org` was not used (bot protection), per instructions.

2. **MultiRocket-Hydra (entry `dempster2023multirockethydra`).** The Hydra paper (DMKD 37(5),
   2023; full text fetched from link.springer.com) **does not** contain the string
   "MultiRocket-Hydra" and cites no separate work for the combination. It reports the combination
   as "Hydra + MultiRocket" and describes the method as: "Hydra is combined with MultiRocket by
   simply concatenating the features produced by each transform." Its reference list has no
   combination entry; MultiRocket is cited as Tan et al. (2022). Independently, the Crossref
   abstract of Bake-off redux (10.1007/s10618-024-01022-1) calls the method "MultiROCKET+Hydra
   (Dempster et al. 2022)", i.e. it points at the Hydra paper itself. Conclusion: there is no
   standalone publication for the combination, so the entry reuses the Hydra bibliographic record
   (with a `note` making this explicit) rather than inventing a title. `NOT FOUND` for a
   standalone MultiRocket-Hydra paper.

3. **Chronos-Bolt (entry `ansari2024chronosbolt`).** `https://huggingface.co/amazon/chronos-bolt`
   does not exist (HTTP 404). The model cards live at
   `https://huggingface.co/amazon/chronos-bolt-{base,small,tiny}`; I used
   `https://huggingface.co/amazon/chronos-bolt-base` (page title "amazon/chronos-bolt-base ·
   Hugging Face"), whose card is headed "Chronos-Bolt⚡ (Base)" and describes "a family of
   pretrained time series forecasting models ... based on the T5 encoder-decoder architecture".
   The card's "Citation" section cites **only** the Chronos paper (`@article{ansari2024chronos,
   ... journal={Transactions on Machine Learning Research}, year={2024}, url={...gerNCVqqtR}}`).
   There is no separate citable Chronos-Bolt paper, so the entry is a `@misc` model-card citation
   sharing the Chronos author list; the title string, author list and year are therefore marked
   unverified for the Bolt family specifically.

4. **Chronos TMLR venue.** OpenReview search returned forum `gerNCVqqtR` with
   `venue: "Accepted by TMLR"` (venueid `TMLR`), and the Chronos-Bolt model card's BibTeX block
   gives `journal={Transactions on Machine Learning Research}, issn={2835-8856}, year={2024}`.
   Volume and pages do not exist for TMLR.

5. **Mantis.** The arXiv abstract page's *Journal reference* field reads: "Proceedings of the 43rd
   International Conference on Machine Learning, Seoul, South Korea. PMLR 306, 2026" — reproduced
   verbatim; year 2026 in the entry and in the key follows that field (v2 revised 2026-06-29).

6. **UniShape.** arXiv comment: "Accepted in AAAI 2026". `https://github.com/qianlima-lab/UniShape`
   exists (page title: "GitHub - qianlima-lab/UniShape: This is an official pytorch implementation
   for paper \"A Unified Shape-Aware Foundation Model for Time Series Classification\" (AAAI-26)")
   and its BibTeX block gives `booktitle={Proceedings of the AAAI Conference on Artificial
   Intelligence}, year={2026}`, which is what the entry uses. Lab account `qianlima-lab` confirmed
   by fetching `https://github.com/qianlima-lab`.

7. **UCR archive.** Crossref returns IEEE/CAA Journal of Automatica Sinica 6(6):1293–1305, 2019,
   DOI 10.1109/JAS.2019.1911747, with the full 8-author list used in the entry.

8. **TabPFN (Nature).** Crossref: Nature 637(8045):319–326, published 2025-01-08, authors Hollmann,
   Müller, Purucker, Krishnakumar, Körfer, Hoo, Schirrmeister, Hutter.

9. **Workshop papers.** arXiv comments used verbatim: `isiacik2026random` ("Accepted by the
   NeurIPS-26 Workshop on TS-LIMITS"), `jain2026bigmodels` ("Asian Conference on Machine Learning,
   FMLTS Workshop, 2026"), `auer2025pretrained` ("NeurIPS 2025 Workshop on Recent Advances in Time
   Series Foundation Models (BERT2S)"). Author name "Böck, Sebastinan" is spelled as printed on the
   arXiv page.
