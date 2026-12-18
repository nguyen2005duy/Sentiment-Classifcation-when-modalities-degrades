# Stable sentiment signal probe

Three seeds (42, 43, 44) using 90% of official training source-video groups per seed.
Training pool CMU-MOSEI (7,660). Test set CMU-MOSEI and MELD (3,126). MELD is transfer evaluation.
All probes predict binary sentiment with logistic regression and use training-only scaling.
The facial selection scores use training clean/S1 pairs. Signal is the absolute difference between class means averaged over the two views. Drift is the per-feature RMS clean-to-S1 change in units of training clean standard deviation.
The combined score divides signal by drift plus 0.25. All full-face probes train on clean plus S1 with equal weight.
N95 and dark cloth are held out of feature selection and fitting. The upper-face features have one cached view per clip, so these probes measure utility rather than empirical mask stability.
The HuBERT probe trains on clean audio and tests on both clean and low-pass-filtered versions.
The modalities are evaluated without transcripts or quality metadata.

## Pooled (3,126 clips)

| Signal | View | Acc-2 | UAR (seed SD) | Macro-F1 | ECE | Median paired RMS drift |
|---|---|---:|---:|---:|---:|---:|
| All full-face features | clean | 0.624 | 0.600 (0.010) | 0.601 | 0.135 | — |
| All full-face features | s1 | 0.621 | 0.599 (0.005) | 0.599 | 0.102 | 1.16 |
| All full-face features | s3 | 0.562 | 0.584 (0.029) | 0.560 | 0.172 | 1.32 |
| All full-face features | dark | 0.434 | 0.531 (0.004) | 0.375 | 0.406 | 1.24 |
| Sentiment alone (64) | clean | 0.641 | 0.630 (0.007) | 0.627 | 0.025 | — |
| Sentiment alone (64) | s1 | 0.626 | 0.632 (0.014) | 0.621 | 0.029 | 1.11 |
| Sentiment alone (64) | s3 | 0.612 | 0.622 (0.002) | 0.606 | 0.032 | 1.20 |
| Sentiment alone (64) | dark | 0.575 | 0.606 (0.008) | 0.574 | 0.063 | 1.15 |
| Stability alone (64) | clean | 0.634 | 0.626 (0.002) | 0.622 | 0.041 | — |
| Stability alone (64) | s1 | 0.581 | 0.603 (0.007) | 0.580 | 0.055 | 0.76 |
| Stability alone (64) | s3 | 0.568 | 0.600 (0.008) | 0.566 | 0.074 | 0.92 |
| Stability alone (64) | dark | 0.594 | 0.593 (0.003) | 0.583 | 0.049 | 0.91 |
| Sentiment and stability (64) | clean | 0.634 | 0.622 (0.009) | 0.620 | 0.026 | — |
| Sentiment and stability (64) | s1 | 0.633 | 0.645 (0.007) | 0.630 | 0.032 | 0.89 |
| Sentiment and stability (64) | s3 | 0.609 | 0.632 (0.004) | 0.608 | 0.037 | 1.01 |
| Sentiment and stability (64) | dark | 0.597 | 0.617 (0.002) | 0.596 | 0.052 | 1.01 |
| Upper-face appearance | single cached view | 0.586 | 0.561 (0.014) | 0.562 | 0.171 | — |
| Upper-face temporal statistics | single cached view | 0.563 | 0.536 (0.005) | 0.536 | 0.238 | — |
| Upper-face optical flow and pose | single cached view | 0.542 | 0.533 (0.005) | 0.530 | 0.068 | — |
| HuBERT audio | clean | 0.644 | 0.609 (0.005) | 0.611 | 0.221 | — |
| HuBERT audio | muffled | 0.611 | 0.582 (0.005) | 0.583 | 0.256 | 0.71 |

| Paired comparisons | UAR difference in points | Accuracy difference in points (95% CI) |
|---|---:|---:|
| Sentiment and stability (64), s3 vs. Sentiment alone (64), s3 | +0.95 | -0.30 [-1.97, +1.48] |
| Sentiment and stability (64), s3 vs. All full-face features, s3 | +4.70 | +4.69 [+2.07, +7.35] |
| Sentiment and stability (64), dark vs. Sentiment alone (64), dark | +1.07 | +2.23 [+0.70, +3.78] |
| Sentiment and stability (64), dark vs. All full-face features, dark | +8.63 | +16.36 [+12.30, +20.47] |
| HuBERT audio, muffled vs. HuBERT audio, clean | -2.71 | -3.33 [-4.76, -1.87] |

## CMU-MOSEI (2,137 clips)

| Signal | View | Acc-2 | UAR (seed SD) | Macro-F1 | ECE | Median paired RMS drift |
|---|---|---:|---:|---:|---:|---:|
| All full-face features | clean | 0.681 | 0.662 (0.008) | 0.640 | 0.093 | — |
| All full-face features | s1 | 0.683 | 0.647 (0.009) | 0.633 | 0.062 | 1.23 |
| All full-face features | s3 | 0.564 | 0.607 (0.019) | 0.550 | 0.178 | 1.37 |
| All full-face features | dark | 0.349 | 0.534 (0.005) | 0.327 | 0.481 | 1.31 |
| Sentiment alone (64) | clean | 0.676 | 0.652 (0.004) | 0.633 | 0.017 | — |
| Sentiment alone (64) | s1 | 0.658 | 0.646 (0.011) | 0.621 | 0.042 | 1.16 |
| Sentiment alone (64) | s3 | 0.628 | 0.623 (0.006) | 0.593 | 0.035 | 1.25 |
| Sentiment alone (64) | dark | 0.568 | 0.603 (0.011) | 0.551 | 0.066 | 1.21 |
| Stability alone (64) | clean | 0.649 | 0.626 (0.008) | 0.606 | 0.040 | — |
| Stability alone (64) | s1 | 0.581 | 0.583 (0.010) | 0.552 | 0.059 | 0.81 |
| Stability alone (64) | s3 | 0.558 | 0.590 (0.010) | 0.540 | 0.085 | 0.95 |
| Stability alone (64) | dark | 0.615 | 0.576 (0.015) | 0.560 | 0.044 | 0.97 |
| Sentiment and stability (64) | clean | 0.664 | 0.635 (0.002) | 0.618 | 0.019 | — |
| Sentiment and stability (64) | s1 | 0.659 | 0.643 (0.010) | 0.620 | 0.041 | 0.93 |
| Sentiment and stability (64) | s3 | 0.618 | 0.623 (0.007) | 0.589 | 0.027 | 1.05 |
| Sentiment and stability (64) | dark | 0.604 | 0.600 (0.001) | 0.572 | 0.042 | 1.07 |
| Upper-face appearance | single cached view | 0.651 | 0.617 (0.008) | 0.602 | 0.133 | — |
| Upper-face temporal statistics | single cached view | 0.611 | 0.576 (0.007) | 0.562 | 0.189 | — |
| Upper-face optical flow and pose | single cached view | 0.562 | 0.555 (0.008) | 0.530 | 0.040 | — |
| HuBERT audio | clean | 0.723 | 0.680 (0.001) | 0.670 | 0.138 | — |
| HuBERT audio | muffled | 0.681 | 0.660 (0.000) | 0.639 | 0.172 | 0.60 |

| Paired comparisons | UAR difference in points | Accuracy difference in points (95% CI) |
|---|---:|---:|
| Sentiment and stability (64), s3 vs. Sentiment alone (64), s3 | -0.00 | -0.92 [-3.13, +1.41] |
| Sentiment and stability (64), s3 vs. All full-face features, s3 | +1.65 | +5.38 [+1.62, +9.32] |
| Sentiment and stability (64), dark vs. Sentiment alone (64), dark | -0.26 | +3.65 [+1.48, +5.87] |
| Sentiment and stability (64), dark vs. All full-face features, dark | +6.66 | +25.52 [+19.82, +31.36] |
| HuBERT audio, muffled vs. HuBERT audio, clean | -1.99 | -4.24 [-5.96, -2.55] |

## MELD (989 clips)

| Signal | View | Acc-2 | UAR (seed SD) | Macro-F1 | ECE | Median paired RMS drift |
|---|---|---:|---:|---:|---:|---:|
| All full-face features | clean | 0.501 | 0.539 (0.013) | 0.500 | 0.227 | — |
| All full-face features | s1 | 0.485 | 0.498 (0.004) | 0.483 | 0.193 | 0.99 |
| All full-face features | s3 | 0.555 | 0.520 (0.017) | 0.516 | 0.163 | 1.20 |
| All full-face features | dark | 0.617 | 0.507 (0.003) | 0.423 | 0.248 | 1.03 |
| Sentiment alone (64) | clean | 0.566 | 0.567 (0.009) | 0.558 | 0.071 | — |
| Sentiment alone (64) | s1 | 0.557 | 0.512 (0.011) | 0.508 | 0.065 | 0.97 |
| Sentiment alone (64) | s3 | 0.577 | 0.531 (0.011) | 0.522 | 0.059 | 1.08 |
| Sentiment alone (64) | dark | 0.591 | 0.524 (0.007) | 0.509 | 0.070 | 0.98 |
| Stability alone (64) | clean | 0.601 | 0.596 (0.009) | 0.590 | 0.055 | — |
| Stability alone (64) | s1 | 0.581 | 0.511 (0.005) | 0.493 | 0.059 | 0.66 |
| Stability alone (64) | s3 | 0.590 | 0.518 (0.007) | 0.497 | 0.054 | 0.85 |
| Stability alone (64) | dark | 0.547 | 0.502 (0.011) | 0.496 | 0.082 | 0.77 |
| Sentiment and stability (64) | clean | 0.571 | 0.571 (0.020) | 0.562 | 0.073 | — |
| Sentiment and stability (64) | s1 | 0.576 | 0.509 (0.015) | 0.494 | 0.071 | 0.78 |
| Sentiment and stability (64) | s3 | 0.587 | 0.511 (0.008) | 0.488 | 0.067 | 0.88 |
| Sentiment and stability (64) | dark | 0.582 | 0.510 (0.010) | 0.487 | 0.082 | 0.84 |
| Upper-face appearance | single cached view | 0.447 | 0.471 (0.016) | 0.446 | 0.266 | — |
| Upper-face temporal statistics | single cached view | 0.459 | 0.497 (0.002) | 0.458 | 0.343 | — |
| Upper-face optical flow and pose | single cached view | 0.498 | 0.514 (0.013) | 0.496 | 0.138 | — |
| HuBERT audio | clean | 0.474 | 0.519 (0.003) | 0.472 | 0.403 | — |
| HuBERT audio | muffled | 0.461 | 0.510 (0.005) | 0.456 | 0.437 | 0.89 |

| Paired comparisons | UAR difference in points | Accuracy difference in points (95% CI) |
|---|---:|---:|
| Sentiment and stability (64), s3 vs. Sentiment alone (64), s3 | -2.00 | +1.04 [-1.26, +3.23] |
| Sentiment and stability (64), s3 vs. All full-face features, s3 | -0.81 | +3.20 [-0.29, +6.67] |
| Sentiment and stability (64), dark vs. Sentiment alone (64), dark | -1.38 | -0.84 [-2.62, +0.88] |
| Sentiment and stability (64), dark vs. All full-face features, dark | +0.28 | -3.44 [-6.31, -0.41] |
| HuBERT audio, muffled vs. HuBERT audio, clean | -0.85 | -1.35 [-4.06, +1.71] |

The intervals are exploratory source-group bootstrap intervals across test utterances, with effects averaged over the three training seeds.
