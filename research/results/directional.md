# Does one-sided consistency improve sentiment under degradation?

Two architectures, six training seeds and 12 epochs. Clean (C) uses all reference inputs. V applies a synthetic surgical mask, A filters audio and T uses Whisper text from filtered speech. Triple combines V, A and T. Unseen masks use N95-style and dark overlays in place of the surgical mask. Noisy ASR averages all three masks with filtered audio and transcripts decoded after adding 5 dB SNR noise. Only the ASR input receives additive noise.

All training arms share paired feature consistency and modality dropout. The clean probability target is detached for every added loss. Symmetric penalizes either change in probability, ungated penalizes decreases only, gated penalizes changes only if clean is correct, and directional combines these two restrictions. Boundary additionally caps the target probability at 0.60. Base has no added output penalty. The exploratory balanced and brier arms use inverse class frequencies from the fit split. Balanced weights the directional term. Brier weights squared degraded classification error. These two arms were added after observing the first six arms.

Metrics are percentages. Gap means clean UAR minus degraded UAR in points. Paired 95% intervals use 4,000 source-group bootstrap draws, holding the trained models fixed. Effects average across seeds and, where indicated, architectures and mask styles. These are exploratory, unadjusted results from previously examined test sets.

## CMU-MOSEI · Average

| Method | Clean UAR | Triple UAR | Triple macro-F1 | Acc-2 | ECE | Gap | Noisy ASR UAR | Triple Δ vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 87.06 | 84.16 | 82.74 | 85.57 | 3.68 | 2.91 | 79.61 | — |
| directional | 87.03 | 84.08 | 83.02 | 85.93 | 3.58 | 2.95 | 79.49 | -0.08 [-0.32, +0.15] |
| symmetric | 87.08 | 84.22 | 83.01 | 85.87 | 3.36 | 2.86 | 79.69 | +0.06 [-0.16, +0.28] |
| ungated | 87.03 | 84.08 | 83.03 | 85.95 | 3.56 | 2.95 | 79.47 | -0.08 [-0.32, +0.14] |
| gated | 87.05 | 84.15 | 83.03 | 85.93 | 3.42 | 2.90 | 79.55 | -0.01 [-0.24, +0.20] |
| boundary | 87.04 | 84.11 | 82.84 | 85.70 | 3.55 | 2.93 | 79.58 | -0.05 [-0.16, +0.06] |
| balanced | 86.98 | 84.26 | 82.85 | 85.66 | 3.68 | 2.72 | 79.77 | +0.11 [-0.03, +0.25] |
| brier | 86.99 | 84.21 | 82.79 | 85.61 | 3.76 | 2.78 | 79.58 | +0.05 [-0.08, +0.20] |

| Directional minus control | Clean Δ | Triple Δ | Noisy ASR Δ | Triple Δ seeds 42–44 | Triple Δ seeds 45–47 |
|---|---:|---:|---:|---:|---:|
| base | -0.03 [-0.14, +0.07] | -0.08 [-0.32, +0.15] | -0.13 [-0.31, +0.05] | -0.03 | -0.12 |
| symmetric | -0.05 [-0.14, +0.04] | -0.14 [-0.27, -0.01] | -0.21 [-0.33, -0.09] | -0.20 | -0.08 |
| ungated | +0.00 [-0.03, +0.03] | +0.00 [-0.03, +0.04] | +0.02 [-0.01, +0.04] | +0.01 | -0.00 |
| gated | -0.02 [-0.07, +0.03] | -0.06 [-0.14, +0.00] | -0.06 [-0.11, -0.01] | -0.08 | -0.04 |
| boundary | -0.01 [-0.09, +0.07] | -0.03 [-0.19, +0.12] | -0.09 [-0.21, +0.02] | +0.00 | -0.06 |
| balanced | +0.05 [-0.03, +0.12] | -0.18 [-0.40, +0.02] | -0.28 [-0.45, -0.11] | -0.11 | -0.25 |
| brier | +0.04 [-0.10, +0.17] | -0.13 [-0.37, +0.10] | -0.09 [-0.29, +0.10] | -0.13 | -0.13 |

| Triple recall | Negative | Positive | Δ negative vs base | Δ positive vs base |
|---|---:|---:|---:|---:|
| base | 80.97 | 87.35 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| directional | 79.90 | 88.26 | -1.06 [-1.49, -0.69] | +0.91 [+0.69, +1.16] |
| symmetric | 80.50 | 87.94 | -0.46 [-0.87, -0.10] | +0.59 [+0.36, +0.84] |
| ungated | 79.86 | 88.29 | -1.11 [-1.53, -0.73] | +0.95 [+0.72, +1.20] |
| gated | 80.13 | 88.16 | -0.84 [-1.23, -0.50] | +0.82 [+0.59, +1.06] |
| boundary | 80.52 | 87.71 | -0.45 [-0.65, -0.27] | +0.36 [+0.26, +0.47] |
| balanced | 81.11 | 87.42 | +0.14 [-0.11, +0.39] | +0.07 [-0.09, +0.23] |
| brier | 81.05 | 87.37 | +0.08 [-0.16, +0.35] | +0.02 [-0.13, +0.18] |

Balanced minus Brier triple UAR in points +0.05 [-0.10, +0.21].

Transition rates use all clips as denominator. A harmful change turns a correct prediction into an error. A recovery does the reverse. Triple compares C with VAT. Noisy compares standard and noisy ASR at the same mask and filtered audio.

| Transition | Base | Directional | Difference (points) |
|---|---:|---:|---:|
| Triple harm | 5.82 | 5.54 | -0.28 [-0.46, -0.11] |
| Triple recovery | 3.30 | 3.35 | +0.05 [-0.06, +0.16] |
| Noisy harm | 7.29 | 7.10 | -0.18 [-0.31, -0.06] |
| Noisy recovery | 3.48 | 3.39 | -0.09 [-0.20, +0.01] |

## CMU-MOSEI · TMC

| Method | Clean UAR | Triple UAR | Triple macro-F1 | Acc-2 | ECE | Gap | Noisy ASR UAR | Triple Δ vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 86.87 | 84.19 | 83.01 | 85.88 | 1.05 | 2.68 | 79.43 | — |
| directional | 86.88 | 84.12 | 83.21 | 86.16 | 1.16 | 2.76 | 79.34 | -0.07 [-0.34, +0.19] |
| symmetric | 86.87 | 84.27 | 83.21 | 86.09 | 1.28 | 2.60 | 79.50 | +0.08 [-0.22, +0.35] |
| ungated | 86.89 | 84.12 | 83.23 | 86.17 | 1.21 | 2.77 | 79.32 | -0.07 [-0.34, +0.19] |
| gated | 86.87 | 84.17 | 83.18 | 86.10 | 1.23 | 2.70 | 79.43 | -0.02 [-0.29, +0.24] |
| boundary | 86.87 | 84.11 | 83.03 | 85.94 | 1.28 | 2.75 | 79.42 | -0.07 [-0.22, +0.07] |
| balanced | 86.79 | 84.25 | 83.10 | 85.97 | 1.07 | 2.54 | 79.62 | +0.06 [-0.16, +0.28] |
| brier | 86.73 | 84.31 | 83.08 | 85.93 | 1.27 | 2.42 | 79.42 | +0.12 [-0.05, +0.30] |

| Directional minus control | Clean Δ | Triple Δ | Noisy ASR Δ | Triple Δ seeds 42–44 | Triple Δ seeds 45–47 |
|---|---:|---:|---:|---:|---:|
| base | +0.01 [-0.14, +0.14] | -0.07 [-0.34, +0.19] | -0.09 [-0.29, +0.11] | -0.02 | -0.12 |
| symmetric | +0.01 [-0.10, +0.12] | -0.15 [-0.32, +0.03] | -0.16 [-0.30, -0.03] | -0.20 | -0.09 |
| ungated | -0.01 [-0.07, +0.03] | -0.00 [-0.06, +0.05] | +0.02 [-0.01, +0.05] | -0.02 | +0.02 |
| gated | +0.01 [-0.06, +0.07] | -0.05 [-0.17, +0.06] | -0.09 [-0.17, -0.02] | -0.08 | -0.01 |
| boundary | +0.01 [-0.10, +0.11] | +0.01 [-0.20, +0.19] | -0.08 [-0.22, +0.05] | -0.00 | +0.01 |
| balanced | +0.08 [-0.02, +0.19] | -0.13 [-0.36, +0.08] | -0.29 [-0.48, -0.10] | -0.09 | -0.17 |
| brier | +0.15 [-0.02, +0.31] | -0.19 [-0.48, +0.09] | -0.08 [-0.30, +0.14] | -0.23 | -0.15 |

| Triple recall | Negative | Positive | Δ negative vs base | Δ positive vs base |
|---|---:|---:|---:|---:|
| base | 80.36 | 88.01 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| directional | 79.52 | 88.72 | -0.84 [-1.36, -0.39] | +0.70 [+0.45, +0.97] |
| symmetric | 80.14 | 88.39 | -0.22 [-0.76, +0.27] | +0.38 [+0.12, +0.65] |
| ungated | 79.50 | 88.75 | -0.87 [-1.37, -0.42] | +0.73 [+0.48, +1.00] |
| gated | 79.80 | 88.53 | -0.56 [-1.06, -0.10] | +0.52 [+0.28, +0.76] |
| boundary | 80.00 | 88.23 | -0.36 [-0.62, -0.13] | +0.22 [+0.10, +0.35] |
| balanced | 80.36 | 88.13 | +0.00 [-0.39, +0.41] | +0.12 [-0.12, +0.36] |
| brier | 80.64 | 87.97 | +0.28 [-0.03, +0.60] | -0.04 [-0.24, +0.16] |

Balanced minus Brier triple UAR in points -0.06 [-0.29, +0.16].

Transition rates use all clips as denominator. A harmful change turns a correct prediction into an error. A recovery does the reverse. Triple compares C with VAT. Noisy compares standard and noisy ASR at the same mask and filtered audio.

| Transition | Base | Directional | Difference (points) |
|---|---:|---:|---:|
| Triple harm | 5.48 | 5.32 | -0.16 [-0.36, +0.02] |
| Triple recovery | 3.35 | 3.38 | +0.02 [-0.13, +0.18] |
| Noisy harm | 7.59 | 7.41 | -0.18 [-0.34, -0.02] |
| Noisy recovery | 3.51 | 3.44 | -0.06 [-0.19, +0.05] |

## CMU-MOSEI · Softmax

| Method | Clean UAR | Triple UAR | Triple macro-F1 | Acc-2 | ECE | Gap | Noisy ASR UAR | Triple Δ vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 87.26 | 84.13 | 82.48 | 85.26 | 6.31 | 3.13 | 79.79 | — |
| directional | 87.18 | 84.04 | 82.82 | 85.71 | 5.99 | 3.14 | 79.64 | -0.08 [-0.39, +0.19] |
| symmetric | 87.29 | 84.18 | 82.81 | 85.64 | 5.45 | 3.11 | 79.89 | +0.05 [-0.21, +0.29] |
| ungated | 87.16 | 84.03 | 82.83 | 85.72 | 5.91 | 3.13 | 79.62 | -0.09 [-0.41, +0.18] |
| gated | 87.22 | 84.12 | 82.88 | 85.75 | 5.62 | 3.10 | 79.67 | -0.00 [-0.29, +0.26] |
| boundary | 87.20 | 84.11 | 82.65 | 85.47 | 5.82 | 3.10 | 79.74 | -0.02 [-0.19, +0.13] |
| balanced | 87.17 | 84.28 | 82.60 | 85.35 | 6.30 | 2.89 | 79.91 | +0.15 [+0.02, +0.29] |
| brier | 87.24 | 84.11 | 82.50 | 85.29 | 6.26 | 3.13 | 79.74 | -0.01 [-0.20, +0.17] |

| Directional minus control | Clean Δ | Triple Δ | Noisy ASR Δ | Triple Δ seeds 42–44 | Triple Δ seeds 45–47 |
|---|---:|---:|---:|---:|---:|
| base | -0.08 [-0.23, +0.08] | -0.08 [-0.39, +0.19] | -0.16 [-0.39, +0.06] | -0.05 | -0.11 |
| symmetric | -0.11 [-0.26, +0.03] | -0.13 [-0.31, +0.04] | -0.25 [-0.41, -0.10] | -0.20 | -0.06 |
| ungated | +0.02 [+0.00, +0.04] | +0.01 [-0.05, +0.08] | +0.02 [-0.02, +0.06] | +0.05 | -0.02 |
| gated | -0.04 [-0.12, +0.03] | -0.08 [-0.15, -0.01] | -0.03 [-0.08, +0.03] | -0.08 | -0.07 |
| boundary | -0.02 [-0.14, +0.09] | -0.06 [-0.27, +0.12] | -0.10 [-0.27, +0.05] | +0.01 | -0.14 |
| balanced | +0.01 [-0.09, +0.11] | -0.23 [-0.56, +0.06] | -0.27 [-0.49, -0.07] | -0.13 | -0.33 |
| brier | -0.06 [-0.26, +0.12] | -0.07 [-0.39, +0.23] | -0.10 [-0.33, +0.12] | -0.03 | -0.11 |

| Triple recall | Negative | Positive | Δ negative vs base | Δ positive vs base |
|---|---:|---:|---:|---:|
| base | 81.57 | 86.68 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| directional | 80.28 | 87.81 | -1.29 [-1.85, -0.84] | +1.12 [+0.84, +1.45] |
| symmetric | 80.87 | 87.48 | -0.70 [-1.14, -0.30] | +0.80 [+0.53, +1.11] |
| ungated | 80.22 | 87.84 | -1.34 [-1.91, -0.89] | +1.16 [+0.87, +1.48] |
| gated | 80.45 | 87.80 | -1.12 [-1.62, -0.70] | +1.11 [+0.83, +1.44] |
| boundary | 81.04 | 87.18 | -0.53 [-0.84, -0.28] | +0.50 [+0.35, +0.65] |
| balanced | 81.85 | 86.71 | +0.28 [+0.06, +0.52] | +0.02 [-0.14, +0.19] |
| brier | 81.46 | 86.77 | -0.11 [-0.44, +0.22] | +0.09 [-0.11, +0.28] |

Balanced minus Brier triple UAR in points +0.16 [-0.03, +0.36].

Transition rates use all clips as denominator. A harmful change turns a correct prediction into an error. A recovery does the reverse. Triple compares C with VAT. Noisy compares standard and noisy ASR at the same mask and filtered audio.

| Transition | Base | Directional | Difference (points) |
|---|---:|---:|---:|
| Triple harm | 6.15 | 5.76 | -0.40 [-0.63, -0.16] |
| Triple recovery | 3.24 | 3.31 | +0.08 [-0.04, +0.20] |
| Noisy harm | 6.99 | 6.80 | -0.19 [-0.34, -0.03] |
| Noisy recovery | 3.46 | 3.34 | -0.12 [-0.27, +0.01] |

## MELD · Average

| Method | Clean UAR | Triple UAR | Triple macro-F1 | Acc-2 | ECE | Gap | Noisy ASR UAR | Triple Δ vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 75.73 | 68.00 | 67.71 | 69.18 | 12.05 | 7.73 | 63.95 | — |
| directional | 75.71 | 68.06 | 67.50 | 68.66 | 12.22 | 7.65 | 64.14 | +0.06 [-0.36, +0.50] |
| symmetric | 75.71 | 67.86 | 67.39 | 68.66 | 11.45 | 7.85 | 63.99 | -0.15 [-0.53, +0.26] |
| ungated | 75.69 | 68.02 | 67.46 | 68.61 | 12.15 | 7.66 | 64.16 | +0.02 [-0.41, +0.47] |
| gated | 75.69 | 68.00 | 67.45 | 68.61 | 11.89 | 7.70 | 64.12 | -0.01 [-0.42, +0.44] |
| boundary | 75.64 | 67.99 | 67.60 | 68.95 | 11.73 | 7.65 | 63.90 | -0.01 [-0.23, +0.24] |
| balanced | 75.62 | 68.10 | 67.78 | 69.19 | 11.94 | 7.52 | 63.97 | +0.10 [-0.18, +0.38] |
| brier | 75.75 | 68.20 | 67.95 | 69.45 | 11.70 | 7.55 | 64.15 | +0.20 [-0.08, +0.49] |

| Directional minus control | Clean Δ | Triple Δ | Noisy ASR Δ | Triple Δ seeds 42–44 | Triple Δ seeds 45–47 |
|---|---:|---:|---:|---:|---:|
| base | -0.02 [-0.27, +0.24] | +0.06 [-0.36, +0.50] | +0.19 [-0.16, +0.55] | -0.11 | +0.22 |
| symmetric | +0.00 [-0.21, +0.21] | +0.20 [-0.04, +0.45] | +0.15 [-0.05, +0.34] | +0.12 | +0.29 |
| ungated | +0.03 [-0.04, +0.10] | +0.04 [-0.02, +0.10] | -0.02 [-0.06, +0.02] | -0.02 | +0.09 |
| gated | +0.02 [-0.11, +0.14] | +0.06 [-0.02, +0.15] | +0.02 [-0.06, +0.08] | +0.11 | +0.01 |
| boundary | +0.07 [-0.14, +0.30] | +0.07 [-0.22, +0.37] | +0.23 [+0.00, +0.47] | +0.01 | +0.13 |
| balanced | +0.09 [-0.08, +0.27] | -0.04 [-0.39, +0.30] | +0.17 [-0.11, +0.44] | -0.20 | +0.12 |
| brier | -0.04 [-0.35, +0.28] | -0.14 [-0.58, +0.32] | -0.01 [-0.40, +0.40] | -0.35 | +0.06 |

| Triple recall | Negative | Positive | Δ negative vs base | Δ positive vs base |
|---|---:|---:|---:|---:|
| base | 72.91 | 63.10 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| directional | 70.58 | 65.54 | -2.32 [-2.84, -1.84] | +2.44 [+1.78, +3.19] |
| symmetric | 71.19 | 64.52 | -1.71 [-2.23, -1.21] | +1.42 [+0.82, +2.07] |
| ungated | 70.49 | 65.56 | -2.42 [-2.95, -1.91] | +2.46 [+1.80, +3.19] |
| gated | 70.57 | 65.43 | -2.34 [-2.86, -1.85] | +2.33 [+1.68, +3.07] |
| boundary | 72.00 | 63.98 | -0.91 [-1.19, -0.65] | +0.89 [+0.54, +1.28] |
| balanced | 72.66 | 63.54 | -0.24 [-0.61, +0.10] | +0.44 [+0.04, +0.90] |
| brier | 73.40 | 63.01 | +0.49 [+0.09, +0.92] | -0.09 [-0.55, +0.37] |

Balanced minus Brier triple UAR in points -0.10 [-0.36, +0.16].

Transition rates use all clips as denominator. A harmful change turns a correct prediction into an error. A recovery does the reverse. Triple compares C with VAT. Noisy compares standard and noisy ASR at the same mask and filtered audio.

| Transition | Base | Directional | Difference (points) |
|---|---:|---:|---:|
| Triple harm | 13.36 | 13.35 | -0.02 [-0.37, +0.33] |
| Triple recovery | 7.47 | 7.20 | -0.26 [-0.54, +0.02] |
| Noisy harm | 11.44 | 11.40 | -0.04 [-0.33, +0.27] |
| Noisy recovery | 7.25 | 7.32 | +0.07 [-0.11, +0.26] |

## MELD · TMC

| Method | Clean UAR | Triple UAR | Triple macro-F1 | Acc-2 | ECE | Gap | Noisy ASR UAR | Triple Δ vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 75.60 | 68.40 | 67.96 | 69.21 | 9.04 | 7.20 | 64.41 | — |
| directional | 75.63 | 68.69 | 68.06 | 69.13 | 8.84 | 6.95 | 64.44 | +0.28 [-0.09, +0.71] |
| symmetric | 75.65 | 68.49 | 67.91 | 69.03 | 8.54 | 7.16 | 64.39 | +0.09 [-0.33, +0.54] |
| ungated | 75.71 | 68.64 | 68.00 | 69.06 | 8.84 | 7.07 | 64.44 | +0.24 [-0.15, +0.68] |
| gated | 75.63 | 68.59 | 67.97 | 69.04 | 8.70 | 7.04 | 64.39 | +0.19 [-0.17, +0.61] |
| boundary | 75.53 | 68.59 | 68.06 | 69.23 | 8.72 | 6.95 | 64.39 | +0.18 [-0.06, +0.46] |
| balanced | 75.46 | 68.46 | 67.99 | 69.21 | 8.90 | 7.00 | 64.24 | +0.06 [-0.22, +0.35] |
| brier | 75.62 | 68.45 | 68.07 | 69.38 | 8.71 | 7.17 | 64.39 | +0.05 [-0.29, +0.39] |

| Directional minus control | Clean Δ | Triple Δ | Noisy ASR Δ | Triple Δ seeds 42–44 | Triple Δ seeds 45–47 |
|---|---:|---:|---:|---:|---:|
| base | +0.03 [-0.27, +0.34] | +0.28 [-0.09, +0.71] | +0.03 [-0.31, +0.39] | +0.17 | +0.39 |
| symmetric | -0.02 [-0.25, +0.21] | +0.19 [-0.07, +0.47] | +0.05 [-0.18, +0.28] | +0.11 | +0.27 |
| ungated | -0.07 [-0.16, -0.01] | +0.05 [-0.05, +0.14] | -0.00 [-0.06, +0.05] | -0.06 | +0.15 |
| gated | +0.00 [-0.14, +0.13] | +0.09 [+0.01, +0.19] | +0.05 [-0.05, +0.15] | +0.16 | +0.03 |
| boundary | +0.10 [-0.18, +0.38] | +0.10 [-0.16, +0.38] | +0.05 [-0.18, +0.31] | +0.07 | +0.12 |
| balanced | +0.17 [-0.05, +0.40] | +0.22 [-0.11, +0.57] | +0.20 [-0.08, +0.48] | +0.17 | +0.28 |
| brier | +0.01 [-0.41, +0.47] | +0.23 [-0.26, +0.76] | +0.05 [-0.39, +0.52] | +0.04 | +0.43 |

| Triple recall | Negative | Positive | Δ negative vs base | Δ positive vs base |
|---|---:|---:|---:|---:|
| base | 71.78 | 65.03 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| directional | 70.53 | 66.84 | -1.25 [-1.70, -0.84] | +1.82 [+1.16, +2.66] |
| symmetric | 70.72 | 66.27 | -1.06 [-1.65, -0.51] | +1.24 [+0.63, +1.97] |
| ungated | 70.39 | 66.89 | -1.39 [-1.87, -0.93] | +1.86 [+1.19, +2.68] |
| gated | 70.47 | 66.71 | -1.31 [-1.77, -0.87] | +1.68 [+1.04, +2.50] |
| boundary | 71.26 | 65.91 | -0.52 [-0.80, -0.27] | +0.89 [+0.46, +1.41] |
| balanced | 71.59 | 65.34 | -0.19 [-0.55, +0.18] | +0.31 [-0.12, +0.76] |
| brier | 72.32 | 64.58 | +0.54 [+0.15, +0.96] | -0.44 [-1.08, +0.18] |

Balanced minus Brier triple UAR in points +0.01 [-0.37, +0.40].

Transition rates use all clips as denominator. A harmful change turns a correct prediction into an error. A recovery does the reverse. Triple compares C with VAT. Noisy compares standard and noisy ASR at the same mask and filtered audio.

| Transition | Base | Directional | Difference (points) |
|---|---:|---:|---:|
| Triple harm | 12.87 | 12.74 | -0.13 [-0.51, +0.22] |
| Triple recovery | 7.31 | 7.31 | +0.00 [-0.25, +0.26] |
| Noisy harm | 11.61 | 11.58 | -0.02 [-0.33, +0.30] |
| Noisy recovery | 7.38 | 7.28 | -0.10 [-0.31, +0.12] |

## MELD · Softmax

| Method | Clean UAR | Triple UAR | Triple macro-F1 | Acc-2 | ECE | Gap | Noisy ASR UAR | Triple Δ vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 75.86 | 67.60 | 67.47 | 69.14 | 15.06 | 8.26 | 63.48 | — |
| directional | 75.79 | 67.43 | 66.95 | 68.20 | 15.60 | 8.36 | 63.84 | -0.17 [-0.84, +0.53] |
| symmetric | 75.77 | 67.22 | 66.87 | 68.28 | 14.37 | 8.55 | 63.59 | -0.38 [-0.92, +0.19] |
| ungated | 75.67 | 67.41 | 66.92 | 68.17 | 15.47 | 8.26 | 63.87 | -0.20 [-0.87, +0.49] |
| gated | 75.76 | 67.40 | 66.93 | 68.18 | 15.08 | 8.35 | 63.86 | -0.20 [-0.86, +0.48] |
| boundary | 75.75 | 67.39 | 67.15 | 68.67 | 14.75 | 8.36 | 63.42 | -0.21 [-0.52, +0.12] |
| balanced | 75.78 | 67.74 | 67.57 | 69.18 | 14.97 | 8.04 | 63.69 | +0.14 [-0.27, +0.55] |
| brier | 75.89 | 67.95 | 67.84 | 69.51 | 14.68 | 7.94 | 63.90 | +0.35 [-0.06, +0.79] |

| Directional minus control | Clean Δ | Triple Δ | Noisy ASR Δ | Triple Δ seeds 42–44 | Triple Δ seeds 45–47 |
|---|---:|---:|---:|---:|---:|
| base | -0.07 [-0.42, +0.28] | -0.17 [-0.84, +0.53] | +0.35 [-0.16, +0.87] | -0.38 | +0.04 |
| symmetric | +0.02 [-0.29, +0.33] | +0.21 [-0.16, +0.59] | +0.24 [-0.04, +0.53] | +0.12 | +0.31 |
| ungated | +0.12 [+0.02, +0.26] | +0.03 [-0.04, +0.10] | -0.04 [-0.10, +0.02] | +0.03 | +0.03 |
| gated | +0.04 [-0.16, +0.24] | +0.03 [-0.12, +0.18] | -0.02 [-0.11, +0.07] | +0.06 | +0.00 |
| boundary | +0.04 [-0.26, +0.35] | +0.04 [-0.45, +0.56] | +0.42 [+0.06, +0.79] | -0.05 | +0.13 |
| balanced | +0.01 [-0.22, +0.25] | -0.31 [-0.86, +0.24] | +0.14 [-0.28, +0.56] | -0.57 | -0.05 |
| brier | -0.10 [-0.44, +0.27] | -0.52 [-1.13, +0.09] | -0.07 [-0.58, +0.45] | -0.74 | -0.30 |

| Triple recall | Negative | Positive | Δ negative vs base | Δ positive vs base |
|---|---:|---:|---:|---:|
| base | 74.03 | 61.17 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| directional | 70.64 | 64.23 | -3.40 [-4.21, -2.65] | +3.06 [+2.04, +4.17] |
| symmetric | 71.67 | 62.77 | -2.37 [-3.08, -1.67] | +1.60 [+0.77, +2.49] |
| ungated | 70.58 | 64.23 | -3.45 [-4.28, -2.69] | +3.06 [+2.04, +4.16] |
| gated | 70.66 | 64.14 | -3.37 [-4.17, -2.63] | +2.97 [+1.98, +4.07] |
| boundary | 72.73 | 62.06 | -1.31 [-1.76, -0.89] | +0.89 [+0.45, +1.37] |
| balanced | 73.74 | 61.75 | -0.30 [-0.86, +0.25] | +0.58 [+0.04, +1.19] |
| brier | 74.47 | 61.44 | +0.44 [-0.16, +1.03] | +0.27 [-0.34, +0.94] |

Balanced minus Brier triple UAR in points -0.21 [-0.51, +0.09].

Transition rates use all clips as denominator. A harmful change turns a correct prediction into an error. A recovery does the reverse. Triple compares C with VAT. Noisy compares standard and noisy ASR at the same mask and filtered audio.

| Transition | Base | Directional | Difference (points) |
|---|---:|---:|---:|
| Triple harm | 13.85 | 13.95 | +0.10 [-0.44, +0.63] |
| Triple recovery | 7.62 | 7.09 | -0.52 [-0.97, -0.09] |
| Noisy harm | 11.27 | 11.22 | -0.05 [-0.46, +0.39] |
| Noisy recovery | 7.12 | 7.36 | +0.24 [-0.02, +0.51] |

