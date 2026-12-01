# paper assets — fix round 3 (FullDelta/FullStat unification, r3 minors, build, CD)

Status: implemented, assets regenerated with `--strict`, fast tests green.

## 1. `FullDelta*` vs `FullStat*Mean` (root cause and fix)

**Cause.** The two macro families came from different code paths with different pairing.

- `\numFullDelta*` was built by `with_reference()`: an inner merge of the `full`-arm cell with the
  reference cell on the exact `(dataset, budget, seed)` tuple. When a model's `full` cells exist for
  seed 0 only (MOMENT-large and UniShape were run in `signal2`, where `full` has seed 0) while the
  pilot references have seeds 0–2 on the 5-per-class budget, the merge silently dropped the
  reference's seeds 1 and 2. The "delta" then was `full@seed0 − ref@seed0`, and `_dataset_mean`
  averaged those seed-0 differences over datasets.
- `\numFullStat*Mean` (in `add_statistics`) used `dataset_seed_mean` on both sides and
  `paired_delta` on the common dataset index: full seed mean (1 seed) − reference seed mean
  (3 seeds).

So the gap was the reference side: seed 0 only vs seed mean. Evidence on the real log:

| macro | value |
|---|---|
| `\numFullDeltaUnishapeFiveRocketpfn` (old) | −0.066 |
| `\numFullStatUnishapeFiveRocketpfnMean` | −0.059 |
| `\numFullDeltaMomentlargeFiveRocketpfn` (old) | −0.071 |
| `\numFullStatMomentlargeFiveRocketpfnMean` | −0.065 |

Only 2 of the 20 `FullDelta*`/`FullStat*Mean` pairs were inconsistent (both 5-per-class, both
models whose `full` arm is seed-0-only in `signal2`). The full-data pairs already agreed because
at `fraction_1.0` both sides have seed 0 only on those cells. `tab_main` was already consistent
with `tab_stats` for the base models (their `full` arm has seeds 0–2), and is unchanged.

**Fix (one definition).** New helper `arm_reference_deltas(cells, arm, model, budget, ref)`:
one accuracy per dataset per side (mean over that side's own seeds), paired on the common dataset
index, difference per dataset, then the mean over datasets. It is now the only source for:

- every `\numFullDelta*` macro (and the `info["full_delta"]` n / mean reporting),
- every `FullStat*` mean/CI/p in `add_statistics`,
- the `tab_main` delta columns (accuracy stays the arm's own seed mean; both are reported on the
  common dataset block, as before).

`with_reference()` was removed, so no seed-level delta path remains. `--strict` regenerates with
exit 0 and all 20 pairs now satisfy `FullDelta* == FullStat*Mean` (checked programmatically; e.g.
UniShape five/RocketPFN = −0.059, MOMENT-large five/RocketPFN = −0.065). Because the deltas changed,
the p-values and CIs of those two (model, budget) full-vs-reference rows changed too; all values are
regenerated from the run log, none typed.

**Tests added (`tests/test_paper_assets.py`).**

- `test_full_delta_and_full_stat_share_one_seed_mean_definition`: a log where `full` has one seed
  and references three; asserts all 20 `FullDelta*` == `FullStat*Mean` pairs and the expected value.
- `test_tab_main_full_row_matches_full_stat_definition`: parses the `full` rows of `tab_main.tex`
  and asserts both delta columns equal the corresponding `FullDelta*` macros.

## 2. The three r3 minors

1. `paper/generated/provenance.md` "failed cells ... excluded per cell" is gone. `cells_frame` now
   records, per failed config, whether a sibling config (same dataset/budget/model/arm/seed, only
   `grad_ckpt` flipped) has an `ok` record. The text is derived from those counts:
   67 failed attempts, 67 recovered by a sibling config, 0 leave a missing cell. This is also more
   accurate than the reviewer's premise: 53 are OOM `grad_ckpt=False` attempts recovered by a
   gradient-checkpointed retry, and 14 are `grad_ckpt=True` HandOutlines attempts whose
   non-checkpointed sibling succeeded. The UniShape block says the same and "Missing cells: None"
   is unchanged.
2. `\numRocketpfnCpuCoreHours` removed (not used in `paper/main.tex`): CPU core-hours are defined
   only for the CPU-only MR-Hydra arm. Macro count 296 → 295, no `--` macros.
3. `FM_ARMS` removed from `scripts/paper/make_assets.py` (dead since R1; `tab_main` uses
   `MAIN_ARMS`, the best-FM series uses `WTL_ARMS`).

## 3. Build

`latexmk` is **not installed** on this host (`/usr/bin/latexmk` absent). `pdflatex` exists, but the
system TeX tree is `texlive-latex-base` only: `booktabs.sty`, `xcolor.sty` and hyperref's
`pdftexcmds.sty` / `infwarerr.sty` are missing, and nothing may be installed. A faithful build was
still possible without installing anything: a cached tectonic bundle on the host
(`~/.cache/tectonic/bundles/data/…`, read-only) supplies the real `booktabs.sty` and hyperref's
dependency chain; the system hyperref 7.00n is kept (the bundle's hyperref mismatches the system
`hpdftex.def`), and only `xcolor.sty` is a no-op stub, which affects just the three `\todo` colour
markers (text unchanged). Build in `/tmp/paperbuild2` (`pdflatex` → `bibtex` → `pdflatex` ×2);
`paper/main.tex`, `paper/refs.bib` and `paper/generated/` untouched.

- **Body:** 4 pages (pages 1–4, ending with Section 5, Limitations); `References` starts on
  page 5; total PDF 6 pages.
- **LaTeX errors:** none (`^!` count 0). No undefined `\num...` macros, no undefined citations.
- **Undefined references:** 1 — `\ref{tab:stats}` (`paper/main.tex:81`) has no matching label; the
  generated tables define `tab:stats-full`, `tab:stats-bestfm`, `tab:stats-pretrain`,
  `tab:stats-oracle`. The fix is `tab:stats-full` (not applied: `main.tex` is off-limits in this task).
- **Overfull boxes:** 0, so none >5 pt.

Because `latexmk` is missing, `latexmk -pdf -interaction=nonstopmode main.tex` could not be run
verbatim; the numbers above come from the equivalent `pdflatex`/`bibtex` sequence. No PDF was
committed (the build tree is outside the repo).

## 4. Critical-difference data and the 20-dataset selection

`fig_cd.pdf` data, recomputed from `_cd_panel(cells, budget)` (seed-mean accuracy per dataset,
ranks per dataset, average over the 20 common datasets; k = 7 methods, N = 20; α = 0.05, Nemenyi
CD via the studentized range):

**5 per class** — CD = 2.014, Friedman p = 0.00167

| method | avg rank |
|---|---|
| Chronos-Bolt | 2.875 |
| MOMENT-base | 3.400 |
| MOMENT-large | 3.400 |
| MantisV2 | 3.775 |
| UniShape | 4.200 |
| MR-Hydra | 5.125 |
| RocketPFN | 5.225 |

Within one CD of the best-ranked method (Chronos-Bolt): Chronos-Bolt, MOMENT-base, MOMENT-large,
MantisV2, UniShape (all five FM arms). MR-Hydra (5.125) and RocketPFN (5.225) are not.

**Full data** — CD = 2.014, Friedman p = 4.65e-07

| method | avg rank |
|---|---|
| UniShape | 2.825 |
| MOMENT-base | 2.975 |
| MOMENT-large | 3.050 |
| Chronos-Bolt | 3.475 |
| MR-Hydra | 5.000 |
| MantisV2 | 5.150 |
| RocketPFN | 5.525 |

Within one CD of the best-ranked method (UniShape): UniShape, MOMENT-base, MOMENT-large,
Chronos-Bolt. MR-Hydra (5.000) and MantisV2 (5.150) exceed CD = 2.014; RocketPFN is last.

**Selection of the 20 pilot datasets.** The list is `splits/pilot/datasets.json`, written by
`tor/signal/split.py::write_all` via `choose_datasets(meta, n=20)`; `eligible()` also requires the
metadata `archive == "UCR"`. The committed rule string is:

> "UCR univariate (channels==1), equal length, no missing values, length >= 16, 2-10 classes,
> ShapeletSim excluded. Order by sha256(f'{name}|signal-check|v1') ascending; accept a name if every
> class has >= 8 members in the 70% pool; stop at 20."

Mechanics: the 70% pool is the pool side of a frozen stratified 30% holdout of **TRAIN**
(`holdout_split`, seed `sha256(f"{dataset}|signal-holdout|0.3")`); "every class has >= 8 members in
the 70% pool" is `MIN_POOL_PER_CLASS = 8`; names are visited in `sha256(f"{name}|signal-check|v1")`
ascending order and skipped with a recorded reason when a class is too small (e.g. Lightning7,
FaceFour). The design spec (`docs/superpowers/specs/2026-11-24-phase1-pilot-design.md`, "Datasets")
states the same rule: "`choose_datasets(meta, n=20)` with the signal rule (equal length, no
missing, length ≥ 16, 2–10 classes, ≥ 8 per class in the pool, ShapeletSim excluded) … The list is
committed before any run." `docs/phase1/decisions.md` adds no dataset-selection rule (it records
venue, baselines, pilot models, TIGER and the TabPFN version only).

Superseded 2026-12-01: the E2c rerun of the moment-large and unishape full seed-0 cells changed the rank recomputation; current ranks are in paper/generated/numbers.tex (assets @ a989831).

## Verification

- `python scripts/paper/make_assets.py --out paper/generated --strict` → exit 0, "wrote 9 files".
- 20/20 `FullDelta*` == `FullStat*Mean`; `tab_main` full rows equal `tab_stats` full rows.
- `tests/test_paper_assets.py`: 14 passed.
- Full fast suite: `pytest -m "not slow and not network"` → 287 passed, 85 deselected (4 min 08 s).

## Correction 2026-11-28 (§4 average ranks)

§4's rank lists are inverted: they print the mirrored value `8 − rank`, not the average rank. In
`fig_cd.pdf`, `numbers.tex` (`\numRank*`) and `provenance.md` a **lower** value is a **better** rank
(rank 1 = most accurate on the dataset, ties averaged), so those three are correct and §4 is the
only place with the inverted numbers. Recomputed read-only from `_cd_panel(cells, budget)` on the
same run log (k = 7, N = 20, CD = 2.014, unchanged p-values):

- **5 per class** — RocketPFN 2.775, MR-Hydra 2.875, UniShape 3.800, MantisV2 4.225,
  MOMENT-base 4.600, MOMENT-large 4.600, Chronos-Bolt 5.125. RocketPFN is the best-ranked method;
  every method except Chronos-Bolt is within one CD of it. §4's "best-ranked method (Chronos-Bolt)
  ... all five FM arms" names the inverted opposite: its 2.875 for Chronos-Bolt is MR-Hydra's true
  rank and 5.225 for RocketPFN is `8 − 2.775`, so the group it lists is the complement.
- **Full data** — RocketPFN 2.475, MantisV2 2.850, MR-Hydra 3.000, Chronos-Bolt 4.525,
  MOMENT-large 4.950, MOMENT-base 5.025, UniShape 5.175. RocketPFN is the best-ranked method, and
  RocketPFN, MantisV2 and MR-Hydra are within one CD of it. §4's "best-ranked (UniShape) ... MR-Hydra
  and MantisV2 exceed CD" is again the inverted reading (UniShape's 2.825 is `8 − 5.175`).

Pairwise rank distances are unaffected by the reflection, so the CD value and every significance
grouping that §4 reports as a set of distances hold; only the direction ("best"/"worst", and
therefore which named group is within one CD of the best) is reversed. §4 is left as written rather
than rewritten; this paragraph is the correction of record.

