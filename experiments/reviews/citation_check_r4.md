# Citation check r4 — Related work and baseline citations

Read-only audit of `paper/refs.bib` and `paper/main.tex` (Related work; Setup "Baselines and
statistics"). Sources fetched directly from arXiv and Springer (web search cancelled). Nothing
edited, nothing committed. Quotes are verbatim and capped at two sentences each.

## 1. isiacik2026random and jain2026bigmodels vs. the Related-work sentence

VERDICT: **overstated**

**isiacik2026random** — arXiv:2610.30950 (NeurIPS-26 TS-LIMITS workshop), *Random Initialization as a
Baseline for Time Series Foundation Models*.
- Models: seven instances from four TSFM families — MOMENT (Small/Base/Large), Mantis, MantisV2,
  UniTS, NuTime. Archive: the 30-dataset UEA MTSC archive. Frozen in both conditions ("The encoder
  remains frozen in both conditions, and the encoder weights are the experimental variable").
- Random-weight control: five architecture-matched random initializations per instance (seeds
  0, 7, 42, 123, 2026), same configuration, "No pretrained encoder parameters are retained in the
  random condition", same preprocessing and downstream classifier.
- Conclusion quote: "Pretrained variants achieve higher mean accuracy across all seven instances,
  but the mean advantage is modest, ranging from 1.43 to 5.19 percentage points, with an overall
  average gain of 2.58 percentage points."
- Second quote: "After Holm correction for multiple comparisons, only NuTime remains statistically
  significant."

**jain2026bigmodels** — arXiv:2611.06988 (ACML 2026 FMLTS workshop), *Big Models, Small Gains:
Frozen Forecasters as Classifiers on MONSTER*.
- Models: two frozen forecasting foundation models, Reverso (2.6M) and Chronos-Bolt (205M).
  Archive: six large MONSTER datasets (UCIActivity, WISDM2, CrowdSourced, InsectSound,
  FordChallenge, LenDB) at 1/10/100% labels. Primary comparison is on frozen embeddings; Reverso is
  additionally fine-tuned as a secondary experiment.
- Random-weight control: "a single copy with the same architecture and input normalisation but
  randomly initialised weights (seed 0)", features extracted identically.
- Conclusion quote: "Pretraining improves classification performance: on five of the six datasets,
  both frozen forecasters outperform their random-weight counterparts in every fold."
- Second quote: "However, on the larger MONSTER datasets, neither consistently outperforms the
  simpler baselines at any label budget, and the gap is largest at low label budgets on three
  datasets."

**Assessment.** The first half of the main.tex sentence (random-weight control, frozen models, UEA
vs. MONSTER) is accurate for both. "Both find that pretrained weights add little beyond the
architecture" is accurate only for isiacik; for jain it is wrong: the paper reports pretraining
gains over the random-weight copies of "up to 23 percentage points" and treats them as reliable on
five of six datasets. What jain finds "small" is frozen representations relative to strong
non-pretrained baselines, not weights relative to architecture. Its Chronos-Bolt result also
contradicts the following clause "consistent with our probe results ... not for Chronos-Bolt".

**Proposed fix.**

> Two recent studies apply the random-weight control to frozen time-series foundation models, on the
> UEA multivariate archive~\cite{isiacik2026random} and on large MONSTER datasets~\cite{jain2026bigmodels}.
> The first finds pretraining gains of 1.4--5.2 points (2.6 on average, only one model surviving
> correction); the second finds larger gains for its frozen forecasters (up to 23 points), yet their
> frozen representations still lose to the strongest non-pretrained baseline in 15 of 17 settings.

## 2. dempster2023hydra / tan2022multirocket for "MultiRocket-Hydra"

VERDICT: **ok** (primary citation correct; citation set incomplete)

- **tan2022multirocket** (DMKD 36(5):1623–1646): the full text contains zero occurrences of
  "Hydra"; it describes no combined variant.
- **dempster2023hydra** (DMKD 37(5):1779–1805): does describe and evaluate the combination, under
  the name "Hydra+MultiRocket". Quote: "Hydra is combined with MultiRocket by simply concatenating
  the features produced by each transform." Second quote: "The addition of Hydra significantly
  improves the accuracy of Rocket, MiniRocket, and MultiRocket."
- **middlehurst2024bakeoff** coins the name used by the paper: "The best results in Dempster et al.
  (2022) come from concatenating features from Hydra with features from MultiROCKET to form its
  pipeline. We call this classifier MultiROCKET-Hydra." (The bake off bibliography dates the Hydra
  paper 2022; refs.bib's 2023 journal record is the correct one.)
- **Implementation**: `paper/baseline_configs.md` shows the arm reproduces aeon's
  `MultiRocketHydraClassifier` (`aeon/classification/convolution_based/_mr_hydra.py`), whose class
  docstring references only "Dempster, A., Schmidt, D.F. and Webb, G.I., 2023. Hydra: Competing
  convolutional kernels ...". sktime wraps the same class.

**Assessment.** Citing `dempster2023hydra` alone for MR-Hydra is correct — that is where the
concatenation is published and evaluated; `tan2022multirocket` is not a citation for the
combination but should be given for the MultiRocket component that the pipeline concatenates.

**Proposed exact citation set.** First mention (`main.tex:79`):
`\cite{dempster2023hydra,tan2022multirocket}`; where the name "MultiRocket-Hydra (MR-Hydra)" is
introduced, optionally add `middlehurst2024bakeoff` for the naming/benchmark. Keep
`dempster2023hydra` as the lead entry in both cases.

## 3. middlehurst2024bakeoff on MR-Hydra's rank

VERDICT: **ok**

Quotes (verbatim, one sentence each):
- "Overall, we find that two recently proposed algorithms, MultiROCKET+Hydra (Dempster et al.
  2022) and HIVE-COTEv2 (Middlehurst et al. Mach Learn 110:3211-3243. 2021), perform significantly
  better than other approaches on both the current and new TSC problems."
- "HC2 and MR-Hydra are the top performing algorithms in terms of accuracy."
- "HC2 is on average about 0.5% more accurate than MR-Hydra, over 6% more accurate than PF and over
  12% more accurate than 1NN-DTW."
- "We evidence progress by benchmarking against algorithms previously considered the best
  performing, and show that two classifiers, MR-Hydra and HC2, generally perform the best."

Benchmark: 112 UCR datasets plus 30 new ones (142 total), 30 resamples each. This fully supports
"among the most accurate methods in a recent large benchmark". Optional tightening: "second only to
HIVE-COTE 2.0".

## 4. orourke2026rocketpfn

VERDICT: **ok**

- arXiv id verified: **arXiv:2606.21786**, *RocketPFN: Accurate Time Series Classification via
  In-Context Learning*, O'Rourke, Trisovic, Bertsimas; submitted 19 Jun 2026 (v1 only). Matches
  `refs.bib` (year 2026, eprint 2606.21786).
- Default configuration: training-free two-stage pipeline — z-normalised series, G = 10 groups of
  k = 1,000 Rocket kernels (2,000 features per group, 10,000 kernels total), each group's features
  classified by TabPFN v2.5 (internal ensemble e = 8), probabilities averaged across groups then
  argmax (Eq. 1); no parameters fitted on the target data.
  Quote: "With G=10 groups, RocketPFN uses the same total number of random kernels as default Rocket
  (10×1,000=10,000), enabling a controlled comparison that isolates the classifier: ridge regression
  versus TabPFN."
  Quote: "The chosen settings—Rocket, G∈{1,10}, k=1,000 (width 2,000)—were not the result of any
  optimisation or tuning."
- The paper's headline numbers are for G = 10; G = 1 (1,000 kernels) is the reduced-budget variant.
  Our arm (`paper/baseline_configs.md`: G = 10, k = 1,000, TabPFN v2.5 default checkpoint, e = 8,
  probability averaging) matches the published recipe, with `e` fixed to 8 rather than the package
  "auto" default. No fix needed.
