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
