# Tune or Rocket? When does fine-tuning a time-series foundation model beat training-free classification, and what does pretraining contribute?

One-page plan for Prof. Raja Giryes · Hadar Cohen · 2026-11-23 · status: Phase 0 done, pilot not started

## Question
For time-series classification, training-free pipelines (ROCKET-family features with a ridge or a tabular in-context model) remain hard to beat. Three questions follow:
1. When, if ever, does fine-tuning a time-series foundation model (FM) beat the best training-free pipeline?
2. How much of any gain comes from pretraining?
3. What does that gain cost in compute?

## Why now (from our literature review; numbers are the papers' own, not re-run by us)
- **RocketPFN** (O'Rourke, Trišović, Bertsimas, arXiv 2606.21786) feeds ROCKET features to TabPFN with no training. Our notes say that under the same classifier, frozen MOMENT and Mantis embeddings are significantly worse than ROCKET features. That claim is not yet checked against the paper text. Fine-tuning is the obvious open follow-up.
- **Jain et al. 2026** (arXiv 2611.06988): a fine-tuned 2.6M forecaster stays below the best baseline. They tested 3 datasets with one seed, no LoRA, no full-label fine-tuning and no tuning protocol.
- **UniShape** (AAAI 2026): full fine-tuning beats MR-Hydra by about 0.9 points at full labels. There is no label-budget study and no cost reporting. UCR train splits are in its pretraining data.
- **Isiacik & Ifrim 2026**: the frozen pretrained vs random-initialisation gap is +2.58 points pooled. They never fine-tune.
- **Gap:** no study runs fine-tuned FMs against the strongest training-free pipeline across label budgets, with a from-scratch control and measured cost.

## Contribution
1. A controlled comparison. Every arm gets the same support draws, the same tuning budget and model selection on training data only. Arms: fine-tuned FMs (head, LoRA, full) vs RocketPFN (primary) and MR-Hydra, at 5 and 20 labels per class, 10% and 100%.
2. **A decomposition of the pretraining gain.** Today, "pretraining helps" means pretrained beats random initialisation. We add a third initialisation that keeps each layer's weight statistics but destroys the learned structure:
   - (a) a spectrum-matched random matrix: same singular values, random singular vectors;
   - (b) weights shuffled within each layer: the same entries in random positions.

   This splits the pretraining gain into two parts:
   - Δ_pre = acc(pretrained) − acc(random)
   - Δ_pre = [acc(stats-matched) − acc(random)], the gain from weight statistics and scale
   - \+ [acc(pretrained) − acc(stats-matched)], the gain from learned knowledge

   It tests whether FM fine-tuning wins are knowledge transfer or a better-conditioned starting point. This links to work on initialisation of long-range recurrences.
3. **Cost.** For each arm we measure GPU-hours, CPU core-hours and peak memory on one hardware type. We report Pareto fronts of accuracy against cost, and the break-even label budget at which fine-tuning stops losing to RocketPFN.

## Design
- **Models (pilot):** chosen to span family and size, with clean licences:
  - Mantis v2 (4.2M parameters, classification, pretrained on synthetic data only, so no UCR/UEA exposure);
  - MOMENT-base (110M, general purpose, saw UCR/UEA train splits);
  - Chronos-Bolt-base (205M, forecaster).
  The main study adds models after the pilot.
- **Arms per FM:**
  - frozen embedding + linear probe;
  - head only;
  - LoRA;
  - full fine-tuning;
  - from scratch;
  - statistics-matched initialisation (a and b), fine-tuned with the same recipe;
  - fine-tuned-FM embeddings + TabPFN, which answers RocketPFN directly.
- **Training-free arms:** RocketPFN (TabPFN v2.5 now, v3.5 added later as a separate arm) and MR-Hydra. TIGER is included only if its public code runs reproducibly. HC2 published results serve as a reference at full labels.
- **Data:**
  - pilot: about 20 UCR/UEA datasets chosen by a seeded rule before any score exists; budgets of 5 labels per class and 100%;
  - main study: the equal-length UCR set, plus UEA and the wearable benchmarks.
- **Protocol:**
  - at least 3 training seeds;
  - the test split is read once;
  - at 5 labels per class, a fixed recipe and the last epoch (no validation data exists);
  - otherwise, inner validation on the training split.
- **Statistics:**
  - datasets are the unit of analysis, with paired tests (Wilcoxon or sign-flip) and Holm correction;
  - bootstrap intervals and a preregistered equivalence margin;
  - the hypotheses are preregistered after the pilot and before any confirmatory score.

## Expected figures
1. Accuracy difference vs RocketPFN (Δ_TF) against label budget, one line per FM arm, with intervals.
2. A bar chart decomposing Δ_pre into its statistics and knowledge parts, per model and budget.
3. Accuracy against GPU-hours (Pareto front) per benchmark.
4. The break-even label budget per FM.

## Feasibility (Phase 0, measured)
- The harness is built and tested. 15 FMs are available with public weights.
- On one 11 GB RTX 2080 Ti, every mode (head, LoRA, full, scratch) of all three pilot models runs at batch 8, length 1500, 1 channel.
- Training-free cost at that shape (synthetic data, 512 series): MR-Hydra 28.8 s wall-clock on CPU; RocketPFN with local TabPFN v2.5 142.6 s on GPU.
- Compute available: up to 6 GPUs (RTX 2080 Ti, 11 GB) and 36 cores.

## Risks
- **Null result:** fine-tuning may never beat RocketPFN. Combined with the decomposition and cost analysis, that is still a reportable controlled negative result.
- **Pretraining exposure:** MOMENT, Mantis-8M, UniShape and NuTime saw UCR/UEA train splits during pretraining. Mantis v2 has none and serves as a clean model.
- **Hardware limits:**
  - TabPFN handles at most 10 classes locally, so some datasets will be reported as not run;
  - the 11 GB cards run out of memory for the larger models on long series.

## Questions for you
1. Is the knowledge-vs-statistics decomposition the right mechanism question? Spectrum-matched or shuffle as the primary control, or another control?
2. Venue: TMLR, or does this angle justify a NeurIPS or ICLR main-track submission?
3. Should the wearable or medical domain (subject splits) be in scope for this paper, or kept for a follow-up?
