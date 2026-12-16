# pcg-murmur

![Graphical abstract: CirCor input, five questions under one protocol, patient-level evaluation](docs/graphical_abstract.png)

Heart-sound (phonocardiogram, PCG) murmur detection on the public CirCor DigiScope dataset
(PhysioNet / Computing in Cardiology Challenge 2022), scored with the unmodified official Challenge
scorer under patient-level cross-validation. Five stages, all on the same folds and seeds:

1. log-mel CNN with patient-level aggregation over auscultation sites (baseline);
2. an AudioSet-pretrained Audio Spectrogram Transformer (AST), fine-tuned;
3. attention fusion over auscultation sites;
4. a latent-diffusion generator of log-mel PCG crops conditioned on murmur class and grade, used to
   add synthetic minority-class crops to training (test folds stay real-only);
5. a causal, streaming TCN, with parameter count and CPU cost per second of audio.

Uses only the public CirCor data. Code: Apache License 2.0 (see `LICENSE` and `NOTICE`); the vendored
official scorer keeps its BSD 2-Clause licence. Data: ODC-By 1.0 (not redistributed here).

## Results

Patient-level 5-fold cross-validation on the 807 CV patients of the public training set (135 tune patients never reported), 5 seeds, official Challenge scorer. Mean ± 95% t-interval over seeds; Δ is the paired difference from the CNN on the same patients and seeds, with the patient-level bootstrap CI (2,000 resamples). After Holm adjustment over the five audio-model comparisons, AST P = 0.100; nothing else differs from the baseline. These are cross-validation scores, not comparable with the Challenge leaderboard (hidden test set).

CPU cost (1 thread, Intel Core Ultra 9 285H, incl. log-mel): causal TCN 2.2 ms per second of audio (streaming output equals offline to 6e-7); CNN 13.0 ms per 4-s window. AST latency not measured.

| Model | Params | Weighted acc. (official) | Δ vs baseline, per-seed ± 95% CI [patient bootstrap 95% CI], p | Macro AUROC | Acc. Present / Unknown / Absent |
|---|---|---|---|---|---|
| Metadata only (no audio; confound check) | — | 0.483 ± 0.000 | -0.298 ± 0.012 [-0.351, -0.252], p=0.001 | 0.612 ± 0.000 | 0.81 / 0.10 / 0.17 |
| Log-mel CNN, max over sites (baseline) | 0.29 M | 0.781 ± 0.012 | — | 0.886 ± 0.015 | 0.85 / 0.35 / 0.82 |
| AST (AudioSet-pretrained), fine-tuned | 85.62 M | 0.802 ± 0.013 | +0.020 ± 0.019 [+0.004, +0.038], p=0.020 | 0.893 ± 0.009 | 0.88 / 0.40 / 0.82 |
| CNN + attention fusion over sites | 0.34 M | 0.774 ± 0.016 | -0.007 ± 0.020 [-0.022, +0.009], p=0.427 | 0.887 ± 0.017 | 0.83 / 0.47 / 0.79 |
| CNN + 25% real minority crops per batch (control) | 0.29 M | 0.782 ± 0.018 | +0.001 ± 0.013 [-0.010, +0.013], p=0.850 | 0.884 ± 0.010 | 0.86 / 0.37 / 0.80 |
| CNN + 25% LDM-synthetic minority crops per batch | 0.29 M | 0.784 ± 0.008 | +0.003 ± 0.013 [-0.010, +0.015], p=0.682 | 0.888 ± 0.005 | 0.87 / 0.30 / 0.82 |
| Causal TCN (streaming) | 0.23 M | 0.772 ± 0.016 | -0.010 ± 0.019 [-0.024, +0.005], p=0.212 | 0.874 ± 0.006 | 0.87 / 0.28 / 0.79 |
| Predict 'Present' for everyone | — | 0.498 | | | 1.00 / 0.00 / 0.00 |

Synthetic vs real-crop control (same class mix): Δ +0.002 ± 0.019 [bootstrap -0.010, +0.014], p=0.783, seeds [0, 1, 2, 3, 4]

## Protocol

**Data.** CirCor DigiScope v1.0.3 training set: 942 patients, 3,163 recordings at 4 kHz from the
AV, PV, TV, MV (and 4 "Phc") sites. All 10,434 files are checked against PhysioNet's SHA256SUMS.txt.
Patient murmur labels are Present 179, Unknown 68 and Absent 695.

**Splits** (`prepare.py`, `data/splits.json`). 135 patients form a tuning split that no reported
number uses. The other 807 patients form 5 patient-level folds, stratified by murmur label (161–162
patients per fold). Patients linked by the dataset's *Additional ID* field (the same child recorded in
both campaigns; 70 linked groups) always share a fold. Inside each outer training set, one sixth of the
patients (seed-dependent, identical across models) form an inner validation split. That split is used
for early stopping and for the two decision thresholds. Tuning-split patients may be used for
training, but never for testing.

**Scoring.** For each seed, out-of-fold predictions for all 807 CV patients go through the
official `evaluate_model.py` (vendored unmodified in `third_party/`, commit in
`third_party/evaluation-2022.COMMIT`). The headline metric is the Challenge's murmur weighted accuracy,
with weights 5 / 3 / 1 for Present / Unknown / Absent, read from the scorer's own code. A faster copy
of the metric, used for threshold search and the bootstrap, is asserted equal to the scorer on every
call. The table reports mean ± 95% t-interval across 5 seeds. Comparisons with the baseline are
paired: same folds, same inner splits, same seeds. For each, we give the per-seed difference
(t-interval) and a patient-level paired bootstrap (2,000 resamples, averaged over seeds).

**Not comparable to the leaderboard.** Challenge leaderboard scores (top murmur weighted
accuracy 0.780) come from the hidden test set. These numbers are cross-validation on the public
training set.

**Recording labels.** For a Present patient, a recording is labelled Present if its site is listed in
*Murmur locations*, and Absent otherwise. For Unknown patients, every recording is Unknown. At the
patient level, p(Present) is the maximum over sites, while p(Unknown) and p(Absent) are means. The
decision is Present if p(Present) > t_P, then Unknown if p(Unknown) > t_U, else Absent. t_P and t_U
are fitted on the inner validation split only.

**Leakage and confound checks** (`data/audit.json`, `meta_baseline.py`):
- no patient or linked group appears on both sides of any split (asserted in code);
- no recording is bit-identical across patients (SHA-256 of decoded samples);
- recording duration does not differ by label (median 21.6 s Absent, 21.3 s Present, 21.1 s Unknown);
- Unknown patients have fewer recordings than the others (mean 2.29 vs 3.44 sites). A metadata-only
  model (age group, sex, height, weight, pregnancy, campaign, number and set of sites, durations), run
  through the same pipeline and scorer, shows how much of the score is available without audio.

**Features.** Log-mel: 64 bands, 20–2000 Hz, 25 ms window, 10 ms hop, from the 4 kHz audio,
normalised per band with training-fold statistics. AST: audio resampled to 16 kHz with AST's Kaldi
fbank (128 bands) and AudioSet normalisation. Because the source is 4 kHz, the bands above 2 kHz carry
no signal.

## Reproduce

```
py prepare.py            # verify, decode, features, splits, audit
py prepare_ast.py        # AST input features
run_all.cmd              # every stage, resumable; progress in runs/STATUS.md and runs/run_all.log
```

Hardware used: one RTX 5070 Laptop GPU (8 GB), bf16 autocast.

## References

- Oliveira J, Renna F, Costa PD, et al. The CirCor DigiScope dataset: from murmur detection to murmur
  classification. *IEEE J Biomed Health Inform*, 2022. doi:10.1109/JBHI.2021.3137048.
  Data: https://physionet.org/content/circor-heart-sound/1.0.3/ (ODC-By 1.0).
- Reyna MA, Kiarashi Y, Elola A, et al. Heart murmur detection from phonocardiogram recordings: the
  George B. Moody PhysioNet Challenge 2022. *PLOS Digit Health* 2(9):e0000324, 2023. doi:10.1371/journal.pdig.0000324.
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215–e220, 2000.
- Gong Y, Chung Y-A, Glass J. AST: Audio Spectrogram Transformer. *Interspeech* 2021.
  Checkpoint `MIT/ast-finetuned-audioset-10-10-0.4593`.
- Ilse M, Tomczak J, Welling M. Attention-based deep multiple instance learning. *ICML* 2018.
- Salimans T, Ho J. Progressive distillation for fast sampling of diffusion models (v-prediction).
  *ICLR* 2022. Song J, Meng C, Ermon S. DDIM. *ICLR* 2021. Ho J, Salimans T. Classifier-free diffusion
  guidance. 2022.
