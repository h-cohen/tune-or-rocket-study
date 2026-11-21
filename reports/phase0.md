# Phase 0 report

Measurements only: no model-quality score appears anywhere in this report. Every number is read from a run record (`runs/runlog.jsonl`) or a committed CSV; a missing value is shown as `missing: <reason>` and is never imputed.

GPU filter: probe and smoke records are restricted to cost.gpu_model = `NVIDIA GeForce RTX 2080 Ti`; excluded from this report: 54 probe and 0 smoke records (counted from the log), of which 2 have no recorded GPU model and could not be attributed. Static not_run records (unsupported mode, no grad-ckpt support) and non-GPU records (baselines, availability, TabPFN) are not filtered.

## 1. What was run

Run records by kind: availability 15, baseline 14, probe 1187, smoke 60, tabpfn_limits 3 (total 1279).
Git commits recorded in the log: 09277ad, 205bd96, 234a3cc, 4e807c1, 59b5fd0, 5b302c9, 5cc9d77, 654e640, 77fa74e, 8d15c03+dirty, 92bea67, 9c04ee7, 9d01d66, 9f53a60, cadb0bf, e287c4a, f7e5090, f8be6f3, fdead6a, fe5341e.
FITS shape: length 1500, 1 channel, batch 8 (p90 of lengths over equal-length datasets, including those with unknown missingness: require_no_missing=False). Synthetic data; 512 series, 1 warmup + 3 timed epochs (from record configs), 5 (probe-runner constant) classes.
`s_per_epoch` is the mean over timed epochs of the FITS-shape record. When both idle and shared (other GPU tenants) records exist, the idle one is used; otherwise the latest shared or unmeasured record, flagged in `shared_flag`.

## 2. Model table

| model | family | available | licence | params_total (used + unused = checkpoint + head) | unused (removed from checkpoint) | params_used (classifier incl. head) | params_source | modes | fits_full | fits_lora | fits_head | fits_scratch | ckpt_needed | s_per_epoch_fits (full) | shared_flag | fits_full_run_id | peak_alloc_mib (full) | peak_reserved_mib (full) | hosted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| unishape | classification | True | none stated (inclusion is the user's decision) | 3168024 | 565634 | 2602390 | full: probe-unishape-full-1795210330976 | head, lora, full, scratch | yes | yes | yes | yes | no | 3.7 | idle | probe-unishape-full-1795210330976 (chosen of 1) | 674 | 738 | no |
| mantis8m | classification | True | apache-2.0 | 8105733 | 0 (adapter reports none) | 8105733 | full: probe-mantis8m-full-1795210205909 | head, lora, full, scratch | yes | yes | yes | yes | no | 3.0 | idle | probe-mantis8m-full-1795210205909 (chosen of 1) | 192 | 208 | no |
| mantisv2 | classification | True | apache-2.0 | 4190469 | 0 (adapter reports none) | 4190469 | full: probe-mantisv2-full-1795210251617 | head, lora, full, scratch | yes | yes | yes | yes | no | 4.2 | idle | probe-mantisv2-full-1795210251617 (chosen of 1) | 124 | 164 | no |
| nutime | classification | True | mit | 2396231 | 258 | 2395973 | full: probe-nutime-full-1795210289388 | head, lora, full, scratch | yes | yes | yes | yes | no | 2.5 | idle | probe-nutime-full-1795210289388 (chosen of 1) | 76 | 82 | no |
| moment-small | general | True | mit | 35339973 | 16449536 | 18890437 | full: probe-moment-small-full-1795210420237 | head, lora, full, scratch | yes | yes | yes | yes | no | 4.0 | idle | probe-moment-small-full-1795210420237 (chosen of 1) | 544 | 564 | no |
| moment-base | general | True | mit | 109639301 | 24674304 | 84964997 | full: probe-moment-base-full-1795210475415 | head, lora, full, scratch | yes | yes | yes | yes | no | 5.5 | idle | probe-moment-base-full-1795210475415 (chosen of 1) | 2088 | 2106 | no |
| moment-large | general | True | mit | 341245445 | 32899072 | 308346373 | full: probe-moment-large-full-1795210933806 | head, lora, full, scratch | yes | yes | yes | yes | no | 16.8 | idle | probe-moment-large-full-1795210933806 (chosen of 1) | 7074 | 7118 | no |
| chronos-bolt-small | forecaster | True | apache-2.0 | 47720581 | 27702144 | 20018437 | full: probe-chronos-bolt-small-full-1795210517249 | head, lora, full, scratch | yes | yes | yes | yes | no | 3.0 | idle | probe-chronos-bolt-small-full-1795210517249 (chosen of 1) | 559 | 590 | no |
| chronos-bolt-base | forecaster | True | apache-2.0 | 205296773 | 117850368 | 87446405 | full: probe-chronos-bolt-base-full-1795210577598 | head, lora, full, scratch | yes | yes | yes | yes | no | 6.7 | idle | probe-chronos-bolt-base-full-1795210577598 (chosen of 1) | 2109 | 2170 | no |
| chronos2 | forecaster | True | apache-2.0 | 119481509 | 3653280 | 115828229 | full: probe-chronos2-full-1795210661141 | head, lora, full, scratch | yes | yes | yes | yes | no | 10.2 | idle | probe-chronos2-full-1795210661141 (chosen of 1) | 2846 | 2866 | no |
| timesfm25 | forecaster | True | apache-2.0 | 231295685 | 32768000 | 198527685 | full: probe-timesfm25-full-1795210763658 | head, lora, full, scratch | yes | yes | yes | yes | no | 13.8 | idle | probe-timesfm25-full-1795210763658 (chosen of 1) | 4221 | 4450 | no |
| toto | forecaster | True | apache-2.0 | 151309925 | 37871712 | 113438213 | full: probe-toto-full-1795210821019 | head, lora, full, scratch | yes | yes | yes | yes | no | 5.8 | idle | probe-toto-full-1795210821019 (chosen of 1) | 2193 | 2406 | no |
| reverso | forecaster | True | none stated | 2611382 | 164529 | 2446853 | full: probe-reverso-full-1795214767910 | head, lora, full, scratch | yes | yes | yes | yes | no | 872.8 | idle | probe-reverso-full-1795214767910 (chosen of 1) | 3489 | 3586 | no |
| reverso-small | forecaster | True | none stated | 551062 | 110897 | 440165 | full: probe-reverso-small-full-1795217114249 | head, lora, full, scratch | yes | yes | yes | yes | no | 514.1 | idle | probe-reverso-small-full-1795217114249 (chosen of 1) | 576 | 630 | no |
| inceptiontime | deep_ref | True | none stated | 420837 | 0 (adapter reports none) | 420837 | scratch: probe-inceptiontime-scratch-1795210375213 | scratch | not_run: mode unsupported | not_run: mode unsupported | not_run: mode unsupported | yes | no | 4.8 (scratch) | idle | probe-inceptiontime-scratch-1795210375213 (chosen of 1) (scratch) | 163 (scratch) | 200 (scratch) | no |

Params: `params_used (classifier incl. head)` is the parameter count of the classifier actually built (probe field `params_total`), including the freshly initialised classification head; `unused (removed from checkpoint)` is the checkpoint parameters dropped from it (e.g. forecast decoders; "0 (adapter reports none)" means the adapter defines no unused count); `params_total (used + unused = checkpoint + head)` is their sum: it is the checkpoint size plus the head, and the head size depends on the probe's n_classes=5 and channels=1 (nothing unrecorded is subtracted). `params_source` names the mode and record they came from (full preferred; lora counts include adapter parameters). `fits_*` values: yes, yes (grad ckpt), no (oom), timeout, not_run: <reason>, missing: <reason>.

### Recipes, pretraining corpora and availability notes

- **unishape** (modes: head, lora, full, scratch; hosted: no). Recipe: unishape_finetune.py of github.com/qianlima-lab/UniShape @ 78d326590e: AdamW lr 1e-3, weight_decay 0.05, --epoch 300, --batch_size 512 default (per-dataset overrides in utils/hyp_batch_shape_sizes.py), constant LR; matches R2R's 'up to 300 epochs' for UniShape. Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): UniShape paper (Liu et al., arXiv 2601.06429, AAAI 2026): 1.89M univariate samples built from the TRAIN splits of the UCR archive (128 datasets) and UEA archive (30 datasets, split into univariate series) plus eight TFC datasets; UCR/UEA data ARE included (test splits excluded per the paper; overlap with downstream UCR train sets not discussed). Availability note: No HF repo (HF search empty). Checkpoints in GitHub repo pretrained_model_ckpt/ (finetune 56 MB, zeroshot 51 MB). No LICENSE file in repo: licence unknown, treat as all rights reserved until clarified.
- **mantis8m** (modes: head, lora, full, scratch; hosted: no). Recipe: Feofanov et al., Mantis, arXiv 2502.15637v2, Appendix C.1 (full fine-tuning, 500 epochs, batch 128, AdamW lr 2e-4, wd 0.05; LayerNorm+Linear head); 10-epoch warmup from mantis-tsfm trainer/trainer_utils/scheduling.py. DEVIATIONS: harness holds lr constant after warmup (paper/package use cosine decay); batch 128 is the paper's, package default is 256. Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): Verified in Mantis v1 paper (arXiv 2502.15637v1, Sec. 2.4 Pre-training): union of public datasets including UCR and UEA (all except EigenWorms and InsectWingbeat), ECG, EMG, Epilepsy, FD-A/FD-B, HAR, SleepEEG; 7 million series total; the paper states the test sets used for its evaluation are not part of pre-training (which UCR/UEA splits were used is not stated, so treat UCR/UEA train data as included). Note: v2 text (App. B.1) describes a 1.89M-series NuTime-like corpus for 'the first version'; the two sizes differ and were not reconciled.
- **mantisv2** (modes: head, lora, full, scratch; hosted: no). Recipe: Feofanov et al., Mantis, arXiv 2502.15637v2, Appendix C.1 (full fine-tuning, 500 epochs, batch 128, AdamW lr 2e-4, wd 0.05; LayerNorm+Linear head); 10-epoch warmup from mantis-tsfm trainer/trainer_utils/scheduling.py. DEVIATIONS: harness holds lr constant after warmup (paper/package use cosine decay); batch 128 is the paper's, package default is 256. Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): Verified in arXiv 2502.15637v2, Sec. 3.3 ('Synthetic data'): pre-trained exclusively on synthetic series generated by CauKer (Xie et al. 2026), chosen to avoid UCR/UEA leakage; no UCR/UEA data. (Paper text; the HF model card has no details.)
- **nutime** (modes: head, lora, full, scratch; hosted: no). Recipe: configs/demo_ft_epilepsy.json of github.com/chenguolin/NuTime @ 9acdd3d0e8: AdamW lr 2e-4, weight_decay 0.05, num_epochs 100, batch_size 2048 (their schedule is cosine with 10 warmup epochs; the harness trainer applies warmup only) (dataset-specific demo for Epilepsy; train_ft.json differs: lr 2e-3, bs 1024, 200 epochs; paper full-FT default 100 ep, lr 2e-4). Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): NuTime paper (Lin et al., arXiv 2310.07402, TMLR 2024), via notes lit-c.md (arXiv abstract: 'over a million sequences'). Evidence: repo config configs/train_ssl.json names the pretraining dataset 'ucr-merged', so UCR inclusion is likely. The 1.89M univariate series, UEA inclusion (split into univariate) and train-only splits come from our notes (lit-c.md), NOT verified against the paper or the repo's data code. Availability note: No HF repo. Checkpoint ckpt/checkpoint_bias9.pth in GitHub repo.
- **moment-small** (modes: head, lora, full, scratch; hosted: no). Recipe: momentfm repo tutorials/finetune_demo/classification.py (PTB-XL full fine-tuning demo): Adam, OneCycleLR init lr 1e-6 -> max_lr 1e-4, batch 16, 5 epochs, reduction concat. The paper (arXiv 2402.03885, App. F.2) publishes no classification fine-tuning recipe (it evaluates frozen embeddings + SVM); its general fine-tuning text gives batch 64 and a one-cycle schedule for MOMENT-Large but the peak-lr values did not survive text extraction. DEVIATIONS: harness holds lr constant after a short warmup (no one-cycle decay), Adam without weight decay is approximated by AdamW wd=0; 5 epochs is a tutorial default, not a tuned value. Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): Time Series Pile (Goswami et al., arXiv 2402.03885v3, Sec. 3.1 and App. E): 13M series, 1.23B timestamps from 4 public repositories: Informer long-horizon forecasting datasets, Monash forecasting archive, UCR/UEA classification archive (159 datasets), and TSB-UAD anomaly benchmark. So UCR/UEA IS included, TRAIN SPLITS ONLY: the paper uses each creator's splits (60/10/30 random split otherwise, seed 13) and states that MOMENT only observes the training splits during pre-training. Not verified here: which individual UCR/UEA datasets entered the Pile (App. E lists only examples).
- **moment-base** (modes: head, lora, full, scratch; hosted: no). Recipe: momentfm repo tutorials/finetune_demo/classification.py (PTB-XL full fine-tuning demo): Adam, OneCycleLR init lr 1e-6 -> max_lr 1e-4, batch 16, 5 epochs, reduction concat. The paper (arXiv 2402.03885, App. F.2) publishes no classification fine-tuning recipe (it evaluates frozen embeddings + SVM); its general fine-tuning text gives batch 64 and a one-cycle schedule for MOMENT-Large but the peak-lr values did not survive text extraction. DEVIATIONS: harness holds lr constant after a short warmup (no one-cycle decay), Adam without weight decay is approximated by AdamW wd=0; 5 epochs is a tutorial default, not a tuned value. Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): Time Series Pile (Goswami et al., arXiv 2402.03885v3, Sec. 3.1 and App. E): 13M series, 1.23B timestamps from 4 public repositories: Informer long-horizon forecasting datasets, Monash forecasting archive, UCR/UEA classification archive (159 datasets), and TSB-UAD anomaly benchmark. So UCR/UEA IS included, TRAIN SPLITS ONLY: the paper uses each creator's splits (60/10/30 random split otherwise, seed 13) and states that MOMENT only observes the training splits during pre-training. Not verified here: which individual UCR/UEA datasets entered the Pile (App. E lists only examples).
- **moment-large** (modes: head, lora, full, scratch; hosted: no). Recipe: momentfm repo tutorials/finetune_demo/classification.py (PTB-XL full fine-tuning demo): Adam, OneCycleLR init lr 1e-6 -> max_lr 1e-4, batch 16, 5 epochs, reduction concat. The paper (arXiv 2402.03885, App. F.2) publishes no classification fine-tuning recipe (it evaluates frozen embeddings + SVM); its general fine-tuning text gives batch 64 and a one-cycle schedule for MOMENT-Large but the peak-lr values did not survive text extraction. DEVIATIONS: harness holds lr constant after a short warmup (no one-cycle decay), Adam without weight decay is approximated by AdamW wd=0; 5 epochs is a tutorial default, not a tuned value. Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): Time Series Pile (Goswami et al., arXiv 2402.03885v3, Sec. 3.1 and App. E): 13M series, 1.23B timestamps from 4 public repositories: Informer long-horizon forecasting datasets, Monash forecasting archive, UCR/UEA classification archive (159 datasets), and TSB-UAD anomaly benchmark. So UCR/UEA IS included, TRAIN SPLITS ONLY: the paper uses each creator's splits (60/10/30 random split otherwise, seed 13) and states that MOMENT only observes the training splits during pre-training. Not verified here: which individual UCR/UEA datasets entered the Pile (App. E lists only examples).
- **chronos-bolt-small** (modes: head, lora, full, scratch; hosted: no). Recipe: harness default: no published classification fine-tuning recipe for Chronos-Bolt / Chronos-2 (Ansari et al. arXiv 2403.07815 and 2510.15821 evaluate forecasting only; the package's Chronos2Pipeline.fit is a forecasting fine-tune with lr 1e-6, 1000 steps, batch 256, not classification). Search of the papers/repo only; not an exhaustive literature search. Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): Chronos-Bolt model card (huggingface.co/amazon/chronos-bolt-small): trained on 'nearly 100 billion time series observations'. The card does not list the corpora; the Chronos paper (Ansari et al., arXiv 2403.07815) documents the original Chronos corpus (public + KernelSynth synthetic), and that Bolt reuses it is inferred, not verified. UCR/UEA inclusion: not documented.
- **chronos-bolt-base** (modes: head, lora, full, scratch; hosted: no). Recipe: harness default: no published classification fine-tuning recipe for Chronos-Bolt / Chronos-2 (Ansari et al. arXiv 2403.07815 and 2510.15821 evaluate forecasting only; the package's Chronos2Pipeline.fit is a forecasting fine-tune with lr 1e-6, 1000 steps, batch 256, not classification). Search of the papers/repo only; not an exhaustive literature search. Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): Chronos-Bolt model card (huggingface.co/amazon/chronos-bolt-small): trained on 'nearly 100 billion time series observations'. The card does not list the corpora; the Chronos paper (Ansari et al., arXiv 2403.07815) documents the original Chronos corpus (public + KernelSynth synthetic), and that Bolt reuses it is inferred, not verified. UCR/UEA inclusion: not documented.
- **chronos2** (modes: head, lora, full, scratch; hosted: no). Recipe: harness default: no published classification fine-tuning recipe for Chronos-Bolt / Chronos-2 (Ansari et al. arXiv 2403.07815 and 2510.15821 evaluate forecasting only; the package's Chronos2Pipeline.fit is a forecasting fine-tune with lr 1e-6, 1000 steps, batch 256, not classification). Search of the papers/repo only; not an exhaustive literature search. Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): Chronos-2 model card (huggingface.co/amazon/chronos-2, 'Training data') and Ansari et al., arXiv 2510.15821: subset of autogluon/chronos_datasets (excluding test portions overlapping GIFT-Eval), subset of Salesforce/GiftEvalPretrain, and synthetic univariate and multivariate data. UCR/UEA classification archives are not listed on the card; whether any are inside those subsets: not documented (not verified).
- **timesfm25** (modes: head, lora, full, scratch; hosted: no). Recipe: harness default: no published classification fine-tuning recipe for TimesFM (arXiv 2310.10688 and the google-research/timesfm repo cover forecasting only; paper/repo/model card checked, not an exhaustive literature search). Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): TimesFM-2.5 model card (huggingface.co/google/timesfm-2.5-200m-pytorch) and the TimesFM paper (Das et al., ICML 2024, arXiv 2310.10688, Sec. 'Pretraining Data'): Google Trends, Wikipedia pageviews, synthetic data, plus public sets (M4, electricity, traffic, weather, Favorita, LibCity, etc.) for the paper's 200M model. There is no separate 2.5 paper; the exact 2.5 corpus is not described in the sources checked, so the paper's list is not verified for 2.5. UCR/UEA classification archives: not documented. Availability note: Also flax and transformers variants exist; pytorch variant chosen.
- **toto** (modes: head, lora, full, scratch; hosted: no). Recipe: harness default: the DataDog/toto repo ships a forecasting fine-tuning pipeline only (toto/scripts/finetune_toto.py); no classification fine-tuning recipe found in the paper/README/repo (checked, not exhaustive). Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): Toto paper (Cohen et al., arXiv 2505.14766): about 2.36 trillion time series points (1.59 trillion non-repeated, non-synthetic); 43% anonymous Datadog observability metrics; public data (GIFT-Eval Pretrain and the Chronos collections minus the subset overlapping the GIFT-Eval benchmark); plus synthetic data (proportion not read). UCR/UEA classification archives: not documented (not mentioned in the parts of the paper read; the last ~48% of the HTML text and the appendices were not read). Availability note: Toto-Open-Base-1.0 (the paper-1 era model). Newer Datadog/Toto-2.0-* family exists on HF (4m, 22m, 313m, 1B, 2.5B); not surveyed.
- **reverso** (modes: head, lora, full, scratch; hosted: no). Recipe: third-party protocol (Jain et al., not the model authors): Jain et al. arXiv 2611.06988 Sec. 3 + App. B/C (as summarised by a fetch tool, not raw text): AdamW, lr 1e-4 (head 1e-3), wd 0.01, cosine, clip 1.0, ~64 series/update; epochs for full labels not stated -> harness default epochs=100; head lr/cosine/clip not representable in Recipe. Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): Reverso paper (Fu et al., ICML 2026, arXiv 2602.17634): GiftEval pretraining data (capped per dataset) plus 1M synthetic series (GP kernels, spikes, trend/seasonality/irregularity); UCR/UEA are not in pretraining per the paper (notes from reading part of the paper only; not fully verified). Availability note: 2.6M model. GitHub README still says 'coming soon', but HF repo shinfxh/reverso-base (updated 2026-04-06) has config 8 layers d_model=128 (the paper's 2.6M spec) and an 11.5 MB model.safetensors. Mapping reverso-base = 2.6M is inferred from that match, not stated by the authors. HF card has no licence; GitHub repo is MIT.
- **reverso-small** (modes: head, lora, full, scratch; hosted: no). Recipe: third-party protocol (Jain et al., not the model authors): Jain et al. arXiv 2611.06988 Sec. 3 + App. B/C (as summarised by a fetch tool, not raw text): AdamW, lr 1e-4 (head 1e-3), wd 0.01, cosine, clip 1.0, ~64 series/update; epochs for full labels not stated -> harness default epochs=100; head lr/cosine/clip not representable in Recipe. Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): Reverso paper (Fu et al., ICML 2026, arXiv 2602.17634): GiftEval pretraining data (capped per dataset) plus 1M synthetic series (GP kernels, spikes, trend/seasonality/irregularity); UCR/UEA are not in pretraining per the paper (notes from reading part of the paper only; not fully verified). Availability note: 550K model (4 layers, d_model=64). HF card has no licence; GitHub repo is MIT.
- **inceptiontime** (modes: scratch; hosted: no). Recipe: Ismail Fawaz et al. 2020, InceptionTime (Data Min Knowl Disc 34). Pretraining corpora (UCR/UEA exposure as stated by the adapter; labels such as inferred/not verified are kept): none (trained from scratch) Availability note: trained from scratch; no pretrained weights

## 3. Probe grid

Planned cells: supported modes x 24 grid shapes per model (no grad-ckpt retries). `timeout` and `not_run` are cells that were attempted and did not complete (the reason is in the status); `no_record` cells have no log entry yet. The outcome columns sum to `planned`.

| model | planned | ok | oom | diverged | timeout | error | not_run | no_record |
|---|---|---|---|---|---|---|---|---|
| unishape | 96 | 66 | 30 | 0 | 0 | 0 | 0 | 0 |
| mantis8m | 96 | 96 | 0 | 0 | 0 | 0 | 0 | 0 |
| mantisv2 | 96 | 96 | 0 | 0 | 0 | 0 | 0 | 0 |
| nutime | 96 | 96 | 0 | 0 | 0 | 0 | 0 | 0 |
| moment-small | 96 | 96 | 0 | 0 | 0 | 0 | 0 | 0 |
| moment-base | 96 | 72 | 24 | 0 | 0 | 0 | 0 | 0 |
| moment-large | 96 | 44 | 52 | 0 | 0 | 0 | 0 | 0 |
| chronos-bolt-small | 96 | 94 | 2 | 0 | 0 | 0 | 0 | 0 |
| chronos-bolt-base | 96 | 85 | 11 | 0 | 0 | 0 | 0 | 0 |
| chronos2 | 96 | 72 | 24 | 0 | 0 | 0 | 0 | 0 |
| timesfm25 | 96 | 69 | 27 | 0 | 0 | 0 | 0 | 0 |
| toto | 96 | 93 | 3 | 0 | 0 | 0 | 0 | 0 |
| reverso | 96 | 4 | 0 | 0 | 0 | 0 | 0 | 92 |
| reverso-small | 96 | 4 | 0 | 0 | 0 | 0 | 0 | 92 |
| inceptiontime | 24 | 22 | 2 | 0 | 0 | 0 | 0 | 0 |

Planned total 1368; ok 1009, oom 175, diverged 0, timeout 0, error 0, not_run 0, no_record 184. The grid is partial unless no_record is 0.

Length rule as observed in the ok probe records (`extra.raw_len` is the series length given to the model, `extra.preprocessed_len` the length after the adapter's truncation, resizing or padding):

| model | ok records | raw_len min-max | preprocessed_len min-max | records with preprocessed_len != raw_len |
|---|---|---|---|---|
| chronos-bolt-base | 85 | 65-17984 | 65-2048 | 18 |
| chronos-bolt-small | 94 | 65-17984 | 65-2048 | 22 |
| chronos2 | 72 | 65-17984 | 65-8192 | 8 |
| inceptiontime | 22 | 65-17984 | 65-17984 | 0 |
| mantis8m | 96 | 65-17984 | 512-512 | 96 |
| mantisv2 | 96 | 65-17984 | 512-512 | 96 |
| moment-base | 72 | 65-17984 | 512-512 | 72 |
| moment-large | 44 | 65-17984 | 512-512 | 44 |
| moment-small | 96 | 65-17984 | 512-512 | 96 |
| nutime | 96 | 65-17984 | 512-512 | 96 |
| reverso | 4 | 1500-1500 | 1500-1500 | 0 |
| reverso-small | 4 | 1500-1500 | 1500-1500 | 0 |
| timesfm25 | 69 | 65-17984 | 65-16384 | 5 |
| toto | 93 | 65-17984 | 65-4096 | 21 |
| unishape | 66 | 65-1500 | 65-1500 | 0 |

Probe records measured with another GPU tenant present (shared=True) among the included records: 55 of 1184.

Appendix: every probe record as CSV, [phase0/probe_grid.csv](phase0/probe_grid.csv).

## 4. Training-free timing (CPU, synthetic data)

| arm | mode | length | channels | n_series | threads | status | fit_s | transform_s | predict_s | n_features | hosted | shared | wall_s | reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| minirocket | cpu | 1500 | 1 | 512 | 36 | ok | 1.723 | 0.3466 | 0.01213 | 9996 | False | idle | 2.107 |  |
| minirocket | cpu | 300 | 1 | 512 | 36 | ok | 1.294 | 0.1146 | 0.01137 | 9996 | False | idle | 1.427 |  |
| mr_hydra | cpu | 1500 | 1 | 512 | 36 | ok | 14.04 | 14.67 | 0.01609 | 57920 | False | idle | 28.76 |  |
| mr_hydra | cpu | 300 | 1 | 512 | 36 | ok | 5.456 | 5.858 | 0.01822 | 55872 | False | idle | 11.34 |  |
| quant | cpu | 1500 | 1 | 512 | 36 | ok | 2.525 | 0.9489 | 0.3575 | 13315 | False | idle | 3.86 |  |
| quant | cpu | 300 | 1 | 512 | 36 | ok | 0.9512 | 0.3108 | 0.2775 | 2889 | False | idle | 1.545 |  |

## 5. TabPFN limits

Limits record `tabpfn_limits-1795217878329` (package tabpfn 10.2.0, client 0.10.1; read from the installed packages).

| where | max_samples | max_features | max_classes | max_cpu_samples | reason |
|---|---|---|---|---|---|
| local v2 | 10000 | 500 | 10 | 1000 |  |
| local v2.5 | 50000 | 2000 | 10 | 1000 |  |
| local v3 |  |  |  | 5000 | inference config lives in the checkpoint (weights not read): No inference config is configured for model_version=<ModelVersion.V3: 'v3'>. Please make sure you are using a correct model checkpoint that contains the inference config. |
| hosted (default) |  |  |  |  | per-version server limits in by_version |
| hosted v2 | 50000 | 2000 | 10 |  |  |
| hosted v2.5 | 50000 | 2000 | 10 |  |  |
| hosted v2.6 | 100000 | 2000 | 10 |  |  |
| hosted v3 | 1000000 | 2000 | 160 |  |  |
| hosted v3.5 | 1100000 | 23000 | 160 |  |  |
| hosted v3.5-fast | 1100000 | 23000 | 160 |  |  |

Weights: v2.5/v2.6/v3/v3.5 HF repos (Prior-Labs/tabpfn_*) are gated; tabpfn.model_loading._download_model requires licence acceptance.

Timing of TabPFN-based arms (synthetic data):

| arm | mode | length | channels | n_series | threads | status | fit_s | transform_s | predict_s | n_features | hosted | shared | wall_s | reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rocketpfn | local-cuda | 1500 | 1 | 512 | 36 | ok | 83.5 | 8.434 | 50.66 | 20000 | False | idle | 142.6 |  |
| rocketpfn | local-cuda | 300 | 1 | 512 | 36 | ok | 41.34 | 1.741 | 50.79 | 20000 | False | idle | 93.89 |  |
| masht | local-cuda | 1500 | 1 | 512 | 36 | ok | 3.699 | 0.8432 | 2.471 | 1440 | False | idle | 7.057 |  |
| masht | local-cuda | 300 | 1 | 512 | 36 | ok | 2.548 | 0.1268 | 2.552 | 1632 | False | idle | 5.244 |  |
| rocketpfn | hosted | 1500 | 1 | 512 | 36 | error | 45.44 | 8.507 |  |  | True | idle | 64.06 | RuntimeError: Fail to call predict: [HTTP 429] Monthly usage limit reached. Your monthly limit is 40000000 tokens. Resets on 2026-12-01 00:00:00 UTC. Need more? |
| rocketpfn | hosted | 300 | 1 | 512 | 36 | error | 31.53 | 1.703 |  |  | True | idle | 35.36 | RuntimeError: Fail to call predict: [HTTP 429] Monthly usage limit reached. Your monthly limit is 40000000 tokens. Resets on 2026-12-01 00:00:00 UTC. Need more? |
| masht | hosted | 1500 | 1 | 512 | 36 | ok | 4.428 | 0.8422 | 2.296 | 1440 | True | idle | 7.592 |  |
| masht | hosted | 300 | 1 | 512 | 36 | ok | 3.811 | 0.1401 | 2.895 | 1632 | True | idle | 6.853 |  |

## 6. Smoke runs

60 smoke records on dataset(s) ShapeletSim (training split only; no evaluation of any kind). The dataset is declared pilot-exposed. `mean_epoch_s` = sum of recorded epoch times / number of epochs (no warmup epoch excluded).

| model | mode | status | epochs | mean_epoch_s (all epochs incl. first) | peak_reserved_mib | shared |
|---|---|---|---|---|---|---|
| inceptiontime | head | not_run: mode unsupported |  |  |  | unmeasured |
| inceptiontime | lora | not_run: mode unsupported |  |  |  | unmeasured |
| inceptiontime | full | not_run: mode unsupported |  |  |  | unmeasured |
| chronos-bolt-base | full | ok | 5 | 0.2429 | 1986 | idle |
| chronos-bolt-small | head | ok | 5 | 0.117 | 130 | idle |
| chronos-bolt-base | head | ok | 5 | 0.119 | 428 | idle |
| chronos-bolt-base | lora | ok | 5 | 0.1981 | 820 | idle |
| chronos-bolt-small | lora | ok | 5 | 0.1607 | 254 | idle |
| chronos-bolt-base | scratch | ok | 5 | 0.1831 | 1986 | idle |
| chronos-bolt-small | full | ok | 5 | 0.1526 | 530 | idle |
| chronos-bolt-small | scratch | ok | 5 | 0.1532 | 530 | idle |
| chronos2 | head | ok | 5 | 0.5362 | 550 | idle |
| chronos2 | full | ok | 5 | 0.6067 | 2700 | idle |
| chronos2 | lora | ok | 5 | 0.6485 | 1202 | idle |
| inceptiontime | scratch | ok | 5 | 0.1812 | 162 | idle |
| chronos2 | scratch | ok | 5 | 0.6256 | 2700 | idle |
| mantis8m | head | ok | 5 | 0.0824 | 100 | idle |
| mantis8m | lora | ok | 5 | 0.1206 | 140 | idle |
| mantis8m | scratch | ok | 5 | 0.127 | 276 | idle |
| mantis8m | full | ok | 5 | 0.1433 | 276 | idle |
| mantisv2 | head | ok | 5 | 0.1364 | 88 | idle |
| mantisv2 | lora | ok | 5 | 0.18 | 128 | idle |
| mantisv2 | full | ok | 5 | 0.1809 | 204 | shared |
| mantisv2 | scratch | error | 5 | 0.1768 | 204 | idle |
| moment-base | head | ok | 5 | 0.1535 | 450 | idle |
| moment-base | lora | error | 5 | 0.3073 | 1548 | idle |
| moment-base | full | ok | 5 | 0.3425 | 2788 | idle |
| moment-base | scratch | error | 5 | 0.3298 | 2788 | idle |
| moment-large | head | ok | 5 | 0.2618 | 1376 | idle |
| moment-large | lora | ok | 5 | 0.6919 | 4566 | idle |
| moment-small | head | ok | 5 | 0.1395 | 138 | idle |
| moment-large | full | ok | 5 | 0.6808 | 8890 | idle |
| moment-small | lora | ok | 5 | 0.2662 | 522 | idle |
| moment-small | full | ok | 5 | 0.2698 | 792 | idle |
| moment-large | scratch | ok | 5 | 0.7247 | 8890 | idle |
| nutime | head | ok | 5 | 0.08009 | 36 | idle |
| moment-small | scratch | ok | 5 | 0.2569 | 792 | idle |
| nutime | lora | ok | 5 | 0.1192 | 92 | idle |
| nutime | full | ok | 5 | 0.1249 | 128 | idle |
| nutime | scratch | error | 5 | 0.1374 | 128 | idle |
| reverso | head | ok | 5 | 2.739 | 390 | idle |
| reverso-small | head | ok | 5 | 1.39 | 154 | idle |
| reverso-small | lora | ok | 5 | 7.494 | 1136 | idle |
| reverso-small | full | ok | 5 | 7.553 | 1502 | idle |
| timesfm25 | head | ok | 5 | 0.1582 | 868 | idle |
| reverso-small | scratch | ok | 5 | 8.698 | 1502 | idle |
| reverso | scratch | ok | 5 | 15.94 | 9136 | idle |
| timesfm25 | lora | ok | 5 | 0.2956 | 1642 | idle |
| reverso | full | ok | 5 | 16.76 | 9136 | idle |
| timesfm25 | full | ok | 5 | 0.2954 | 4390 | idle |
| reverso | lora | ok | 5 | 17.89 | 8004 | idle |
| timesfm25 | scratch | ok | 5 | 0.3495 | 4390 | idle |
| toto | head | ok | 5 | 0.4935 | 502 | idle |
| toto | lora | ok | 5 | 0.5574 | 772 | idle |
| unishape | head | ok | 5 | 0.1194 | 76 | idle |
| toto | scratch | ok | 5 | 0.5654 | 2390 | shared |
| toto | full | ok | 5 | 0.581 | 2390 | idle |
| unishape | lora | ok | 5 | 0.1447 | 286 | idle |
| unishape | full | ok | 5 | 0.165 | 374 | idle |
| unishape | scratch | ok | 5 | 0.1511 | 374 | idle |

## 7. HC2 and MR-Hydra published-results availability

Full notes: `reports/phase0/hc2_availability.md` (sources, name matching). Availability only; no published result value is read or shown anywhere in this report.

**Coverage (datasets with a published result / datasets in our metadata)**

| Archive | HC2 | MR-Hydra |
|---|---|---|
| UCR | 112 / 128 | 112 / 128 |
| UEA | 26 / 30 | 0 / 30 |

Every available dataset has 30 resamples (columns 0 to 29) in every file.

**Resample 0 and the official split**

- Verified in installed code: the `get_estimator_results` docstring says "The first
  resample is the default train/test split for the dataset" (`num_resamples=1` returns
  resample 0 only). This is aeon's statement about its loader of these files.
- Primary source for the UCR files: Bake off redux (Middlehurst, Schaefer, Bagnall 2024,
  arXiv 2304.13029), as verified by the reviewer: "Resample 0 uses the original train and
  test split from the UCR archive." and "We resample each pair of train/test data 30 times
  ... stratifying to retain the same class distribution." So resample 0 is the official
  split and resamples 1 to 29 are stratified resamples.
- Not verified: that the UEA file `HIVE-COTEV2/HC2_TESTFOLDS.csv` follows the same
  convention (assumed from tsml practice, not checked).

**Usage restriction**

These are full-label results only (the whole official training set, resample 0, or
resamples of the full pool). They can serve as a reference only at the 100% label
budget. They give no information about reduced-label budgets.

## 8. Literature

The literature report is `reports/phase0/literature.md`. It is not inlined: it quotes published scores of other methods, and this report carries none. Its open decisions are listed under 'Open items for the user' below.

Sources that could not be accessed (from the literature report):

- OpenReview TS-LIMITS group page (openreview.net/group?id=NeurIPS.cc/2026/Workshop/TS-LIMITS): page rendered only "Loading". The arXiv comment search is a partial substitute (only authors who posted to arXiv).
- OpenReview forum for Isiacik and Ifrim (GQ1J1w8pCJ): blocked by a verification page.
- ACML 2026 FMLTS workshop site: not found (two searches). Substitute: the arXiv "FMLTS" comment search, one paper only. Full workshop list unknown.
- Semantic Scholar API: HTTP 429 on 3 of 3 attempts. Replaced by arXiv API abstract searches; the four requested Semantic Scholar queries were not run verbatim.
- Google Scholar: not reachable directly.
- Springer PDF of Isiacik et al. ECML 2025 redirects to login (the ECML preprint copy on S3 was read instead).
- UniShape appendix F (runtime) and supplementary: not read. Mantis appendix Tables 7-9 (variants) not in the preprint PDF. Isiacik et al. ECML appendix (Mantis adapter results): not read.
- Papers after 4 Nov 2026: only reachable via the arXiv API (30-result window; newest returned were 2611.06988 and 2611.00670), so nothing newer matched the queries.

## 9. Deviations and disclosures

- Cache location (deviation from the design's repo-local `cache/`): model weights, dataset downloads and probe logs live in `TOR_CACHE`, default `/data/hadar/tor-cache`, because `/` had 63 GB free against 8 TB on `/data`; the repo `cache/` is only a fallback if `/data` is not writable, and the variable overrides both. On Geoffrey `TOR_CACHE=/mnt5/home/hadar/tor-cache` (no `/data/hadar` there).
- Reverso per-run timeout is 5400 s instead of the default 1800 s: the LoRA FITS cell needed about 650 s per epoch and timed out at 1800 s; each timeout is written into the record status.
- Reverso timings reflect the pure-PyTorch reference implementation (Python-loop DeltaNet), not FlashFFTConv/fla kernels, and inputs are padded to 2048, so its compute is independent of series length. More generally, most models truncate, resize or pad the input to a fixed length (e.g. Mantis, NuTime and MOMENT map every length to 512; Chronos-Bolt, Toto, Chronos-2 and TimesFM cap at 2048, 4096, 8192 and 16384; the per-model rule observed in the records is the table in section 3). Probe timings and memory at a raw length above a model's cap therefore reflect the truncated or resized input, so the length axis does not measure cost at full length for those models; `raw_len` and `preprocessed_len` are columns of `probe_grid.csv`.
- The harness trainer applies warmup only (no cosine or other decay schedule), while several model recipes (e.g. Reverso, NuTime) cite cosine schedules; clipping and per-parameter-group learning rates are not represented either.
- GPU memory peaks exclude the CUDA context (about 0.5 GB). On real data the peak exceeds the probe peak by (N-512)*C*L*4 bytes, because the trainer moves all of X to the device.
- Inference timing has no warmup pass, so the first-call overhead is included in `inference_s_per_1000`.
- Probes use synthetic data only (random series, 5 classes, 512 training series, 1 warmup + 3 timed epochs); times are per-epoch means over the timed epochs.
- MASHT uses n_estimators 8 instead of the paper's 88 (the extracted appendix lists 88, possibly a typo; unverified).
- The smoke dataset (ShapeletSim, chosen by a seeded draw, training split only) is declared pilot-exposed: treat it as seen in any later selection or reporting.
- The probe grid may be partial; the grid-completeness table lists exactly which cells ran, and fits-shape cells ran first.
- Literature sources were not all accessible (OpenReview TS-LIMITS, ACML FMLTS list, Semantic Scholar, Google Scholar); absence of hits is not proof of absence.
- `config_hash` excludes the git commit and the device, so resumed runs keep records made at earlier commits; `--force` re-runs a cell. Each record still stores its own commit.
- FITS and probe lengths use `require_no_missing=False` (equal-length datasets including unknown missingness; missingness does not change compute shape): p90 is 1500, versus 1496 with the no-missing filter.
- Metadata alias: `MixedShapesRegularTrain` (archive name) maps to `MixedShapes` in the published metadata CSV (sizes and length match).
- Thread cap exceeded in the first FITS pass: two probe CLIs ran side by side with `--jobs 1` each (16 intra-op threads each), so FITS records written before 2026-11-20 ~14:00 UTC on hpc-node9 may have run with up to 32 threads on a 16-core budget; their CPU-side timing may be inflated. Later runs use one CLI at a time with `--jobs 2` (8 threads per child). Re-measure with `--force --fits-only` if this matters.
- Hardware (user ruling, 2026-11-20): all probes and smoke runs were re-run on machine Geoffrey (NVIDIA GeForce RTX 2080 Ti, 11 GB) so the timing/memory tables are single-hardware. The report is rendered with `--gpu-model "NVIDIA GeForce RTX 2080 Ti"`; the earlier hpc-node9 (RTX A6000 48 GB) records stay in `runs/runlog.jsonl` but are excluded from the tables (the excluded counts are stated in the report). The thread-cap deviation above therefore concerns only excluded records.
- "Fits" on Geoffrey means fits on one 11 GB RTX 2080 Ti, not on the 48 GB card named in the design; `oom` cells are out-of-memory on 11 GB and may fit on a larger card.
- Compute cap on Geoffrey (user ruling): 6 GPUs and 36 CPU cores (hpc-node9: 2 / 16). Probes ran with `--jobs 6`, i.e. up to 6 concurrent probe children on separate GPUs with 6 intra-op threads each; CPU baselines ran alone with 36 threads. CPU-side timings are therefore not directly comparable with the hpc-node9 settings (8 threads per child).
- Geoffrey's GPU 3 is broken (nvidia-smi "Unknown Error"); it was never used. The harness was changed to query only healthy GPUs and to bind each lease by GPU UUID, because integer `CUDA_VISIBLE_DEVICES` values are shifted past the broken device on this machine (task 15).
- Hosted TabPFN: both hosted RocketPFN cells failed with `[HTTP 429] Monthly usage limit reached` (Prior Labs monthly limit of 40,000,000 tokens; resets 2026-12-01). The hosted MASHT cells ran. The RocketPFN hosted cells are reported as `error`; re-running them after the reset is the user's decision.
- Smoke runs: 4 cells (mantisv2 scratch, moment-base lora, moment-base scratch, nutime scratch) have status `error` with reason "loss did not decrease". ShapeletSim has 20 training series, so each epoch is one optimiser step and the first-vs-last loss check is noisy; the per-epoch losses are in the records. The status was not changed.
- The Reverso and reverso-small probe grids beyond the FITS shape were not run (the driver runs them only if time allows); their grid cells appear as missing in the completeness table.
- Records whose `git_commit` ends in `+dirty` were written from a working tree with uncommitted changes: the 15 availability records (commit 8d15c03+dirty, the only dirty commit that appears in the report's commit list), and 26 probe records (commits 09277ad, d329884, 6feed53, 0baaf0d; 25 on an RTX A6000, 1 with no recorded GPU model) that the GPU filter excludes from every table. Counts from the log.

Records with status not_run: not_run: mode unsupported x6.

## 10. Open items for the user

1. UniShape licence: the repository has no licence file (research-use terms unclear). Whether UniShape stays in the study is the user's decision; it is measured here but flagged.
2. Training-free newcomers (TIGER, MASHT, TS2TabPFN, TimEE, ChorusTIC, SwitchPFN) versus the definition of "best training-free pipeline": fixed by preregistration to MR-Hydra and ROCKET+TabPFN with HC2 as reference, or widened to include them (TIGER in particular, which also uses a different tabular model)?
3. TabPFN version: v2.5 local, v3 local, or hosted v3.5. The hosted service caps MASHT at 2000 columns; the choice changes the arms' limits (see §5 TabPFN limits).
4. RocketPFN arXiv ID discrepancy: 2606.21786 in the brief versus 2606.21776 in the literature notes. Unresolved; one check would settle whether they are one paper.
5. UEA HC2 resample convention: that `HC2_TESTFOLDS.csv` resample 0 is the official split is assumed from tsml practice and not verified (UCR is verified).
6. Mantis v1 pretraining corpus size is unreconciled: 7M series (v1 paper, Sec. 2.4) versus 1.89M (v2 text). Name the version whenever a figure is quoted.

## 11. Anything unexpected

6 records ended in error or diverged: mantisv2/scratch error (loss did not decrease; loss check on 1-step epochs (20 training series); see §9); moment-base/lora error (loss did not decrease; loss check on 1-step epochs (20 training series); see §9); moment-base/scratch error (loss did not decrease; loss check on 1-step epochs (20 training series); see §9); nutime/scratch error (loss did not decrease; loss check on 1-step epochs (20 training series); see §9); rocketpfn/hosted error; rocketpfn/hosted error.

## 12. Next steps

Complete the remaining probe cells (see section 3), resolve the open items above, then freeze the model list and training-free arms before any scored run.
