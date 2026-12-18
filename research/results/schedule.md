# Modality degradation schedules for robust sentiment recognition

TMC, seeds 42–44, 12 epochs. Each update uses clean and second views, both subject to the same modality dropout. Paired always assigns all three changes. Balanced rotates through all seven nonempty subsets per clip in seven epochs. Shuffle randomizes the assignments across clips while matching the balanced counts each epoch. Random independently samples each subset with probability 1/7. Adaptive mixes 50% uniform with 50% proportional to the previous epoch mean excess negative log likelihood over clean for each subset, clipped at zero. Only training batches inform it. Epochs use MOSEI development UAR for selection. No MELD data enters fitting or selection.

V uses a synthetic surgical overlay, A uses 3.2 kHz low-pass audio, T substitutes Whisper transcripts from filtered speech for reference text. C denotes clean. The noise stress adds 5 dB SNR noise to the ASR input only. Unseen means excluded from training, not first use of the test set. Unseen single averages N95-style, dark cloth and noisy transcripts separately. Unseen combined averages both mask substitutions with AT, VAT with noisy transcripts and both mask substitutions with noisy transcripts and filtered audio.

Metrics are percentages, averaged equally across seeds and the named conditions. Δ is UAR change in percentage points. Intervals use 4,000 paired source-group bootstrap draws conditional on fitted models. They are exploratory and unadjusted. Gap is clean UAR minus degraded UAR. A smaller gap can result from lower clean UAR.

## Training exposure

Each model saw 6,478 fit clips per epoch. Unique subsets count per-clip assignments before dropout. Effective changes count modalities actually retained after dropout. Epochs are the selected checkpoints by seed.

| Schedule | Epochs | Distinct subsets at checkpoint | Distinct subsets after 12 epochs | All three assigned (%) | All three retained (%) |
|---|---|---:|---:|---:|---:|
| paired | 7, 8, 6 | 1.00 | 1.00 | 100.00 | 54.02 |
| balanced | 10, 7, 8 | 7.00 | 7.00 | 14.28 | 7.67 |
| shuffle | 8, 5, 8 | 4.56 | 5.90 | 14.28 | 7.73 |
| random | 9, 4, 8 | 4.47 | 5.90 | 14.38 | 7.77 |
| adaptive | 7, 8, 8 | 4.79 | 5.80 | 19.46 | 10.50 |

## CMU-MOSEI (2137 clips, 548 groups)

| View | Training | UAR | Macro-F1 | Acc-2 | ECE | Gap | Δ UAR vs paired (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | paired | 87.06 | 85.69 | 88.08 | 2.56 | 0.00 | +0.00 [+0.00, +0.00] |
| Clean | balanced | 86.94 | 85.85 | 88.30 | 2.32 | 0.00 | -0.12 [-0.55, +0.28] |
| Clean | shuffle | 87.00 | 85.81 | 88.24 | 2.70 | 0.00 | -0.06 [-0.43, +0.28] |
| Clean | random | 86.76 | 85.53 | 87.99 | 3.20 | 0.00 | -0.31 [-0.76, +0.10] |
| Clean | adaptive | 86.95 | 85.84 | 88.29 | 2.57 | 0.00 | -0.12 [-0.49, +0.23] |
| Single | paired | 86.23 | 84.83 | 87.34 | 2.21 | 0.83 | +0.00 [+0.00, +0.00] |
| Single | balanced | 86.17 | 85.04 | 87.62 | 1.95 | 0.77 | -0.06 [-0.37, +0.23] |
| Single | shuffle | 86.20 | 84.96 | 87.51 | 2.55 | 0.80 | -0.03 [-0.31, +0.22] |
| Single | random | 86.04 | 84.84 | 87.42 | 2.92 | 0.71 | -0.19 [-0.47, +0.08] |
| Single | adaptive | 86.11 | 84.98 | 87.56 | 2.18 | 0.84 | -0.12 [-0.41, +0.14] |
| Pairs | paired | 85.19 | 83.75 | 86.41 | 1.92 | 1.87 | +0.00 [+0.00, +0.00] |
| Pairs | balanced | 85.19 | 83.98 | 86.69 | 1.83 | 1.75 | -0.00 [-0.27, +0.28] |
| Pairs | shuffle | 85.26 | 83.96 | 86.64 | 2.08 | 1.74 | +0.07 [-0.21, +0.33] |
| Pairs | random | 85.12 | 83.91 | 86.64 | 2.66 | 1.64 | -0.07 [-0.35, +0.22] |
| Pairs | adaptive | 85.20 | 84.00 | 86.71 | 1.77 | 1.75 | +0.01 [-0.27, +0.29] |
| All three | paired | 84.19 | 82.71 | 85.52 | 1.40 | 2.87 | +0.00 [+0.00, +0.00] |
| All three | balanced | 84.22 | 82.98 | 85.84 | 1.08 | 2.72 | +0.03 [-0.40, +0.46] |
| All three | shuffle | 84.31 | 83.03 | 85.87 | 1.72 | 2.69 | +0.12 [-0.27, +0.51] |
| All three | random | 83.99 | 82.81 | 85.71 | 2.07 | 2.77 | -0.20 [-0.59, +0.19] |
| All three | adaptive | 84.13 | 82.82 | 85.68 | 1.52 | 2.82 | -0.06 [-0.46, +0.32] |
| Unseen single | paired | 84.57 | 82.84 | 85.57 | 2.52 | 2.49 | +0.00 [+0.00, +0.00] |
| Unseen single | balanced | 84.54 | 83.11 | 85.91 | 2.44 | 2.40 | -0.03 [-0.33, +0.27] |
| Unseen single | shuffle | 84.52 | 83.01 | 85.80 | 2.65 | 2.48 | -0.05 [-0.36, +0.23] |
| Unseen single | random | 84.31 | 82.90 | 85.73 | 2.79 | 2.45 | -0.27 [-0.57, +0.03] |
| Unseen single | adaptive | 84.57 | 83.14 | 85.94 | 2.56 | 2.38 | -0.01 [-0.31, +0.28] |
| Unseen combined | paired | 81.29 | 79.57 | 82.71 | 1.90 | 5.77 | +0.00 [+0.00, +0.00] |
| Unseen combined | balanced | 81.17 | 79.62 | 82.84 | 1.97 | 5.77 | -0.12 [-0.38, +0.14] |
| Unseen combined | shuffle | 81.31 | 79.67 | 82.84 | 1.83 | 5.68 | +0.02 [-0.19, +0.25] |
| Unseen combined | random | 81.05 | 79.59 | 82.85 | 2.21 | 5.71 | -0.24 [-0.51, +0.03] |
| Unseen combined | adaptive | 81.28 | 79.70 | 82.90 | 1.83 | 5.67 | -0.01 [-0.25, +0.23] |

### Balanced UAR differences in points

| View | vs paired | vs shuffle | vs random | vs adaptive |
|---|---:|---:|---:|---:|
| Clean | -0.12 [-0.55, +0.28] | -0.06 [-0.34, +0.22] | +0.18 [-0.14, +0.50] | -0.01 [-0.31, +0.29] |
| Single | -0.06 [-0.37, +0.23] | -0.03 [-0.19, +0.14] | +0.13 [-0.08, +0.34] | +0.06 [-0.08, +0.20] |
| Pairs | -0.00 [-0.27, +0.28] | -0.07 [-0.24, +0.10] | +0.07 [-0.12, +0.26] | -0.01 [-0.17, +0.15] |
| All three | +0.03 [-0.40, +0.46] | -0.09 [-0.36, +0.18] | +0.22 [-0.12, +0.58] | +0.09 [-0.20, +0.39] |
| Unseen single | -0.03 [-0.33, +0.27] | +0.02 [-0.16, +0.22] | +0.24 [+0.03, +0.45] | -0.02 [-0.21, +0.16] |
| Unseen combined | -0.12 [-0.38, +0.14] | -0.14 [-0.36, +0.06] | +0.12 [-0.10, +0.35] | -0.11 [-0.29, +0.07] |
| C | -0.12 [-0.55, +0.28] | -0.06 [-0.34, +0.22] | +0.18 [-0.14, +0.50] | -0.01 [-0.31, +0.29] |
| V | +0.13 [-0.26, +0.51] | +0.13 [-0.10, +0.37] | +0.21 [-0.12, +0.55] | +0.06 [-0.17, +0.31] |
| A | -0.08 [-0.46, +0.28] | -0.17 [-0.45, +0.10] | +0.22 [-0.06, +0.51] | +0.01 [-0.23, +0.24] |
| T | -0.22 [-0.71, +0.22] | -0.04 [-0.31, +0.23] | -0.05 [-0.43, +0.29] | +0.13 [-0.10, +0.36] |
| VA | -0.10 [-0.51, +0.31] | -0.03 [-0.32, +0.25] | +0.10 [-0.21, +0.40] | -0.19 [-0.42, +0.05] |
| VT | -0.01 [-0.42, +0.38] | -0.23 [-0.54, +0.06] | -0.04 [-0.38, +0.31] | -0.13 [-0.39, +0.14] |
| AT | +0.11 [-0.29, +0.52] | +0.05 [-0.22, +0.33] | +0.15 [-0.14, +0.44] | +0.28 [-0.01, +0.60] |
| VAT | +0.03 [-0.40, +0.46] | -0.09 [-0.36, +0.18] | +0.22 [-0.12, +0.58] | +0.09 [-0.20, +0.39] |
| N95+AT | -0.17 [-0.54, +0.20] | -0.04 [-0.36, +0.26] | +0.05 [-0.26, +0.37] | +0.01 [-0.22, +0.25] |
| Dark+AT | -0.05 [-0.48, +0.35] | -0.42 [-0.77, -0.10] | -0.27 [-0.64, +0.09] | +0.13 [-0.13, +0.38] |
| VAT+noiseASR | -0.23 [-0.68, +0.24] | -0.06 [-0.41, +0.29] | +0.46 [+0.06, +0.87] | -0.38 [-0.70, -0.07] |
| N95 | +0.14 [-0.22, +0.52] | +0.18 [-0.03, +0.39] | +0.31 [+0.04, +0.61] | +0.25 [+0.03, +0.49] |
| Dark | +0.06 [-0.36, +0.48] | +0.08 [-0.22, +0.38] | +0.20 [-0.12, +0.52] | -0.10 [-0.38, +0.17] |
| NoiseASR | -0.30 [-0.83, +0.22] | -0.20 [-0.57, +0.19] | +0.19 [-0.18, +0.58] | -0.22 [-0.58, +0.16] |
| N95+A+NoiseASR | +0.01 [-0.43, +0.44] | -0.07 [-0.38, +0.24] | +0.22 [-0.16, +0.61] | -0.07 [-0.37, +0.24] |
| Dark+A+NoiseASR | -0.18 [-0.57, +0.22] | -0.14 [-0.49, +0.22] | +0.13 [-0.27, +0.50] | -0.24 [-0.53, +0.06] |

## MELD (989 clips, 243 groups)

| View | Training | UAR | Macro-F1 | Acc-2 | ECE | Gap | Δ UAR vs paired (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | paired | 75.88 | 74.87 | 75.60 | 3.58 | 0.00 | +0.00 [+0.00, +0.00] |
| Clean | balanced | 76.18 | 75.04 | 75.70 | 3.97 | 0.00 | +0.30 [-0.33, +0.98] |
| Clean | shuffle | 76.07 | 75.08 | 75.83 | 4.01 | 0.00 | +0.19 [-0.48, +0.86] |
| Clean | random | 76.23 | 75.47 | 76.34 | 3.59 | 0.00 | +0.36 [-0.47, +1.18] |
| Clean | adaptive | 75.57 | 74.31 | 74.92 | 4.22 | 0.00 | -0.30 [-0.91, +0.32] |
| Single | paired | 73.49 | 72.83 | 73.82 | 5.06 | 2.39 | +0.00 [+0.00, +0.00] |
| Single | balanced | 73.28 | 72.50 | 73.42 | 5.58 | 2.90 | -0.21 [-0.64, +0.22] |
| Single | shuffle | 73.20 | 72.57 | 73.62 | 5.12 | 2.87 | -0.29 [-0.75, +0.19] |
| Single | random | 73.25 | 72.73 | 73.86 | 4.49 | 2.99 | -0.24 [-0.76, +0.29] |
| Single | adaptive | 73.07 | 72.20 | 73.06 | 5.56 | 2.50 | -0.42 [-0.82, -0.02] |
| Pairs | paired | 70.76 | 70.35 | 71.64 | 6.45 | 5.12 | +0.00 [+0.00, +0.00] |
| Pairs | balanced | 70.71 | 70.21 | 71.41 | 7.08 | 5.47 | -0.05 [-0.52, +0.42] |
| Pairs | shuffle | 70.70 | 70.37 | 71.74 | 6.36 | 5.37 | -0.06 [-0.57, +0.46] |
| Pairs | random | 70.96 | 70.67 | 72.08 | 6.00 | 5.28 | +0.19 [-0.34, +0.76] |
| Pairs | adaptive | 70.59 | 70.05 | 71.21 | 7.05 | 4.98 | -0.17 [-0.65, +0.29] |
| All three | paired | 68.28 | 68.14 | 69.77 | 7.90 | 7.60 | +0.00 [+0.00, +0.00] |
| All three | balanced | 68.29 | 68.09 | 69.63 | 8.44 | 7.89 | +0.01 [-0.74, +0.79] |
| All three | shuffle | 68.05 | 67.99 | 69.77 | 7.83 | 8.01 | -0.22 [-0.94, +0.54] |
| All three | random | 68.18 | 68.10 | 69.83 | 7.36 | 8.06 | -0.10 [-0.78, +0.60] |
| All three | adaptive | 68.10 | 67.86 | 69.36 | 8.40 | 7.47 | -0.17 [-0.87, +0.54] |
| Unseen single | paired | 71.66 | 71.08 | 72.13 | 6.20 | 4.22 | +0.00 [+0.00, +0.00] |
| Unseen single | balanced | 71.72 | 71.01 | 71.96 | 6.77 | 4.46 | +0.06 [-0.35, +0.48] |
| Unseen single | shuffle | 71.73 | 71.18 | 72.26 | 6.32 | 4.34 | +0.07 [-0.39, +0.51] |
| Unseen single | random | 71.91 | 71.43 | 72.55 | 5.99 | 4.32 | +0.25 [-0.25, +0.74] |
| Unseen single | adaptive | 71.60 | 70.82 | 71.71 | 6.48 | 3.97 | -0.06 [-0.43, +0.33] |
| Unseen combined | paired | 65.84 | 65.73 | 67.52 | 9.81 | 10.04 | +0.00 [+0.00, +0.00] |
| Unseen combined | balanced | 66.13 | 65.99 | 67.69 | 9.99 | 10.05 | +0.29 [-0.32, +0.91] |
| Unseen combined | shuffle | 65.91 | 65.85 | 67.74 | 9.46 | 10.16 | +0.07 [-0.55, +0.66] |
| Unseen combined | random | 66.04 | 65.96 | 67.77 | 9.12 | 10.19 | +0.20 [-0.30, +0.70] |
| Unseen combined | adaptive | 66.08 | 65.85 | 67.44 | 9.91 | 9.49 | +0.24 [-0.28, +0.79] |

### Balanced UAR differences in points

| View | vs paired | vs shuffle | vs random | vs adaptive |
|---|---:|---:|---:|---:|
| Clean | +0.30 [-0.33, +0.98] | +0.11 [-0.40, +0.63] | -0.05 [-0.71, +0.63] | +0.61 [+0.11, +1.12] |
| Single | -0.21 [-0.64, +0.22] | +0.08 [-0.29, +0.48] | +0.03 [-0.45, +0.52] | +0.21 [-0.06, +0.49] |
| Pairs | -0.05 [-0.52, +0.42] | +0.01 [-0.36, +0.38] | -0.24 [-0.71, +0.26] | +0.12 [-0.20, +0.44] |
| All three | +0.01 [-0.74, +0.79] | +0.23 [-0.39, +0.87] | +0.11 [-0.55, +0.80] | +0.18 [-0.38, +0.71] |
| Unseen single | +0.06 [-0.35, +0.48] | -0.00 [-0.37, +0.37] | -0.19 [-0.64, +0.29] | +0.12 [-0.21, +0.45] |
| Unseen combined | +0.29 [-0.32, +0.91] | +0.22 [-0.11, +0.55] | +0.09 [-0.39, +0.58] | +0.05 [-0.35, +0.42] |
| C | +0.30 [-0.33, +0.98] | +0.11 [-0.40, +0.63] | -0.05 [-0.71, +0.63] | +0.61 [+0.11, +1.12] |
| V | -0.18 [-0.73, +0.36] | -0.22 [-0.84, +0.41] | -0.08 [-0.65, +0.49] | +0.24 [-0.19, +0.69] |
| A | -0.15 [-0.80, +0.49] | -0.18 [-0.78, +0.44] | -0.27 [-0.90, +0.35] | +0.24 [-0.25, +0.75] |
| T | -0.29 [-1.03, +0.47] | +0.65 [-0.01, +1.28] | +0.46 [-0.39, +1.33] | +0.14 [-0.39, +0.68] |
| VA | -0.62 [-1.13, -0.11] | -0.46 [-0.98, +0.06] | -0.76 [-1.20, -0.31] | +0.09 [-0.35, +0.54] |
| VT | +0.25 [-0.50, +0.95] | -0.42 [-0.98, +0.14] | -0.40 [-1.16, +0.33] | +0.02 [-0.54, +0.52] |
| AT | +0.23 [-0.56, +1.01] | +0.92 [+0.30, +1.54] | +0.44 [-0.30, +1.21] | +0.26 [-0.36, +0.87] |
| VAT | +0.01 [-0.74, +0.79] | +0.23 [-0.39, +0.87] | +0.11 [-0.55, +0.80] | +0.18 [-0.38, +0.71] |
| N95+AT | +0.37 [-0.41, +1.19] | +0.37 [-0.21, +0.97] | +0.30 [-0.38, +0.95] | +0.42 [-0.24, +1.04] |
| Dark+AT | -0.39 [-1.14, +0.41] | +0.21 [-0.48, +0.91] | -0.30 [-0.98, +0.39] | -0.02 [-0.53, +0.47] |
| VAT+noiseASR | +0.58 [-0.28, +1.42] | +0.50 [-0.05, +1.12] | +0.26 [-0.39, +0.91] | -0.02 [-0.60, +0.54] |
| N95 | -0.36 [-0.88, +0.21] | -0.04 [-0.69, +0.65] | -0.11 [-0.75, +0.58] | +0.18 [-0.34, +0.70] |
| Dark | +0.03 [-0.50, +0.58] | -0.06 [-0.58, +0.49] | -0.42 [-0.99, +0.17] | +0.39 [-0.08, +0.85] |
| NoiseASR | +0.52 [-0.32, +1.33] | +0.09 [-0.42, +0.62] | -0.04 [-0.75, +0.65] | -0.21 [-0.91, +0.44] |
| N95+A+NoiseASR | +0.45 [-0.42, +1.30] | -0.12 [-0.53, +0.28] | +0.07 [-0.61, +0.75] | -0.07 [-0.75, +0.57] |
| Dark+A+NoiseASR | +0.43 [-0.40, +1.25] | +0.13 [-0.43, +0.69] | +0.11 [-0.52, +0.72] | -0.06 [-0.50, +0.39] |

