# Multimodal degradation experiment

Each clip has eight input combinations. C uses clean video, original audio and reference text. V adds a synthetic surgical overlay, A replaces the audio features with 3.2 kHz low-pass HuBERT features, and T replaces the reference transcript with Whisper decoded on filtered audio. T therefore includes ordinary ASR errors. Crossing A and T changes classifier inputs independently using cached features. The noise stress changes the ASR input only (+5 dB SNR).

The first three models reproduce the manuscript predictions in all nine overlapping conditions. The main tables average metrics over these models and three seeds, with each clip paired across views. All changes use percentage points. Intervals are exploratory, unadjusted 95% percentiles from 4,000 source-group draws per corpus, conditional on these fits. The same test sets informed previous hypotheses.

The TMC pilots add a unit-weight squared mean change in positive probability from C to VAT, with the clean output detached. Global uses the whole batch. Class averages the two within-label squared means. Both retain the original paired feature loss and shared modality dropout. All runs use MOSEI training only and select epochs on MOSEI development UAR. No penalty weight search.

## CMU-MOSEI (2137 clips, 548 groups)

| Input | UAR | Macro-F1 | Acc-2 | ECE | Flips vs C | Δ UAR vs C |
|---|---:|---:|---:|---:|---:|---:|
| C | 87.15 | 85.73 | 88.10 | 3.49 | 0.00 | +0.00 [+0.00, +0.00] |
| V | 86.72 | 85.09 | 87.50 | 3.51 | 3.25 | -0.42 [-1.05, +0.16] |
| A | 87.16 | 85.80 | 88.18 | 3.28 | 1.62 | +0.01 [-0.28, +0.32] |
| T | 84.57 | 83.33 | 86.13 | 3.93 | 7.01 | -2.58 [-4.02, -1.27] |
| VA | 86.77 | 85.20 | 87.62 | 3.44 | 3.75 | -0.38 [-1.02, +0.25] |
| VT | 84.14 | 82.58 | 85.38 | 4.13 | 8.79 | -3.01 [-4.66, -1.52] |
| AT | 84.62 | 83.41 | 86.21 | 3.93 | 7.52 | -2.53 [-3.99, -1.19] |
| VAT | 84.09 | 82.67 | 85.51 | 3.96 | 8.97 | -3.06 [-4.68, -1.57] |
| N95+AT | 84.38 | 82.26 | 84.90 | 4.17 | 9.44 | -2.77 [-4.39, -1.25] |
| Dark+AT | 83.93 | 82.50 | 85.36 | 3.79 | 9.47 | -3.22 [-4.86, -1.71] |
| VAT+noiseASR | 79.38 | 78.21 | 81.82 | 6.05 | 13.98 | -7.77 [-9.68, -5.98] |

Marginal changes average over all four settings of the other inputs. Recall is measured within each true class.

| Change | Δ UAR | Δ positive recall | Δ negative recall | Δ P(positive) |
|---|---:|---:|---:|---:|
| V | -0.44 [-0.95, +0.03] | -0.91 [-1.47, -0.40] | +0.02 [-0.92, +0.97] | -0.77 [-1.19, -0.36] |
| A | +0.01 [-0.21, +0.25] | +0.21 [-0.08, +0.48] | -0.18 [-0.54, +0.21] | +0.18 [+0.03, +0.33] |
| T | -2.60 [-4.06, -1.29] | -1.34 [-2.37, -0.36] | -3.85 [-6.35, -1.65] | +0.13 [-0.46, +0.73] |

Interactions use UAR loss (C minus condition). Positive means extra loss. Pair terms hold the third factor clean. Total excess compares VAT loss to the sum of the three single losses.

| Excess loss | Average (95% CI) | TMC | Softmax | EF-TMC |
|---|---:|---:|---:|---:|
| VA | -0.03 [-0.32, +0.26] | +0.21 | -0.16 | -0.15 |
| VT | +0.01 [-0.53, +0.55] | +0.21 | -0.12 | -0.07 |
| AT | -0.05 [-0.35, +0.27] | +0.21 | -0.21 | -0.13 |
| Three-way | +0.14 [-0.22, +0.51] | -0.25 | +0.47 | +0.20 |
| Total excess | +0.06 [-0.58, +0.73] | +0.38 | -0.02 | -0.16 |

### Which joint failures do isolated tests miss?

Denominator is the count of clean-correct predictions that become wrong under VAT. A missed failure stays correct under V, A and T separately. The final column also requires correctness on VA, VT and AT. Counts pool clip predictions across seeds within a model. Intervals resample whole source groups.

| Model | VAT failures | Missed by singles (%) | Missed by singles and pairs (%) |
|---|---:|---:|---:|
| TMC | 362 | +17.40 [+12.78, +22.64] | +3.04 [+1.34, +5.13] |
| Softmax | 387 | +20.41 [+15.56, +25.83] | +4.39 [+2.37, +6.77] |
| EF-TMC | 363 | +19.28 [+14.60, +24.24] | +2.75 [+1.23, +4.51] |

A joint failure may arise from several small additive changes crossing the decision threshold. These rates do not establish a nonlinear interaction.

### TMC training comparison

| Variant | Input | UAR | Macro-F1 | Acc-2 | ECE | Flips vs own C | Δ UAR vs standard TMC at same input |
|---|---|---:|---:|---:|---:|---:|---:|
| TMC | C | 87.06 | 85.69 | 88.08 | 2.56 | 0.00 | +0.00 [+0.00, +0.00] |
| TMC_global | C | 86.96 | 85.75 | 88.18 | 2.36 | 0.00 | -0.11 [-0.33, +0.09] |
| TMC_class | C | 87.07 | 85.71 | 88.10 | 2.70 | 0.00 | +0.01 [-0.21, +0.22] |
| TMC | VAT | 84.19 | 82.71 | 85.52 | 1.40 | 8.73 | +0.00 [+0.00, +0.00] |
| TMC_global | VAT | 84.13 | 82.91 | 85.79 | 1.32 | 8.78 | -0.06 [-0.40, +0.23] |
| TMC_class | VAT | 84.04 | 82.62 | 85.46 | 1.50 | 8.81 | -0.15 [-0.39, +0.08] |
| TMC | N95+AT | 84.46 | 82.30 | 84.92 | 1.27 | 9.34 | +0.00 [+0.00, +0.00] |
| TMC_global | N95+AT | 84.37 | 82.35 | 85.01 | 1.36 | 9.41 | -0.09 [-0.34, +0.14] |
| TMC_class | N95+AT | 84.43 | 82.24 | 84.85 | 1.45 | 9.39 | -0.03 [-0.26, +0.21] |
| TMC | Dark+AT | 83.91 | 82.36 | 85.20 | 1.04 | 9.22 | +0.00 [+0.00, +0.00] |
| TMC_global | Dark+AT | 83.96 | 82.48 | 85.32 | 0.84 | 9.28 | +0.05 [-0.14, +0.22] |
| TMC_class | Dark+AT | 83.68 | 82.14 | 85.01 | 1.26 | 9.23 | -0.23 [-0.53, +0.05] |
| TMC | VAT+noiseASR | 79.63 | 78.28 | 81.78 | 2.54 | 14.10 | +0.00 [+0.00, +0.00] |
| TMC_global | VAT+noiseASR | 79.48 | 78.35 | 81.95 | 2.65 | 14.12 | -0.16 [-0.42, +0.09] |
| TMC_class | VAT+noiseASR | 79.56 | 78.27 | 81.80 | 2.41 | 13.70 | -0.08 [-0.34, +0.18] |

## MELD (989 clips, 243 groups)

| Input | UAR | Macro-F1 | Acc-2 | ECE | Flips vs C | Δ UAR vs C |
|---|---:|---:|---:|---:|---:|---:|
| C | 75.85 | 74.78 | 75.49 | 8.53 | 0.00 | +0.00 [+0.00, +0.00] |
| V | 74.19 | 73.49 | 74.43 | 9.34 | 5.42 | -1.66 [-2.61, -0.83] |
| A | 75.54 | 74.53 | 75.27 | 8.92 | 3.36 | -0.31 [-0.86, +0.20] |
| T | 70.39 | 69.90 | 71.08 | 11.44 | 17.30 | -5.45 [-7.61, -3.35] |
| VA | 73.80 | 73.14 | 74.12 | 9.82 | 7.03 | -2.05 [-3.18, -1.02] |
| VT | 68.10 | 67.95 | 69.60 | 12.21 | 19.64 | -7.75 [-10.23, -5.31] |
| AT | 70.20 | 69.70 | 70.88 | 11.66 | 18.16 | -5.65 [-7.99, -3.38] |
| VAT | 68.00 | 67.85 | 69.48 | 12.58 | 20.73 | -7.85 [-10.44, -5.31] |
| N95+AT | 67.88 | 67.88 | 69.76 | 12.66 | 21.46 | -7.97 [-10.68, -5.33] |
| Dark+AT | 67.77 | 67.78 | 69.67 | 12.81 | 21.08 | -8.08 [-10.71, -5.55] |
| VAT+noiseASR | 64.47 | 64.15 | 65.64 | 15.48 | 25.70 | -11.38 [-14.29, -8.52] |

Marginal changes average over all four settings of the other inputs. Recall is measured within each true class.

| Change | Δ UAR | Δ positive recall | Δ negative recall | Δ P(positive) |
|---|---:|---:|---:|---:|
| V | -1.98 [-2.84, -1.18] | -4.90 [-6.48, -3.47] | +0.95 [+0.04, +1.92] | -2.47 [-3.09, -1.85] |
| A | -0.25 [-0.69, +0.17] | -0.39 [-1.02, +0.23] | -0.10 [-0.74, +0.51] | -0.25 [-0.55, +0.06] |
| T | -5.67 [-7.92, -3.46] | -10.26 [-13.90, -6.49] | -1.07 [-3.83, +1.37] | -2.75 [-4.20, -1.26] |

Interactions use UAR loss (C minus condition). Positive means extra loss. Pair terms hold the third factor clean. Total excess compares VAT loss to the sum of the three single losses.

| Excess loss | Average (95% CI) | TMC | Softmax | EF-TMC |
|---|---:|---:|---:|---:|
| VA | +0.08 [-0.37, +0.52] | -0.06 | +0.26 | +0.04 |
| VT | +0.63 [-0.56, +1.76] | +1.35 | +0.24 | +0.31 |
| AT | -0.12 [-0.73, +0.47] | -0.26 | -0.08 | -0.01 |
| Three-way | -0.17 [-0.75, +0.41] | -0.59 | +0.33 | -0.26 |
| Total excess | +0.42 [-0.99, +1.72] | +0.44 | +0.75 | +0.07 |

### Which joint failures do isolated tests miss?

Denominator is the count of clean-correct predictions that become wrong under VAT. A missed failure stays correct under V, A and T separately. The final column also requires correctness on VA, VT and AT. Counts pool clip predictions across seeds within a model. Intervals resample whole source groups.

| Model | VAT failures | Missed by singles (%) | Missed by singles and pairs (%) |
|---|---:|---:|---:|
| TMC | 387 | +18.86 [+14.07, +23.67] | +2.33 [+1.04, +3.80] |
| Softmax | 407 | +23.59 [+18.31, +28.64] | +3.19 [+1.58, +5.12] |
| EF-TMC | 396 | +21.72 [+16.46, +27.15] | +2.78 [+1.03, +5.00] |

A joint failure may arise from several small additive changes crossing the decision threshold. These rates do not establish a nonlinear interaction.

### TMC training comparison

| Variant | Input | UAR | Macro-F1 | Acc-2 | ECE | Flips vs own C | Δ UAR vs standard TMC at same input |
|---|---|---:|---:|---:|---:|---:|---:|
| TMC | C | 75.88 | 74.87 | 75.60 | 3.58 | 0.00 | +0.00 [+0.00, +0.00] |
| TMC_global | C | 75.79 | 74.52 | 75.13 | 4.07 | 0.00 | -0.09 [-0.54, +0.35] |
| TMC_class | C | 75.50 | 74.46 | 75.19 | 3.71 | 0.00 | -0.38 [-0.78, +0.05] |
| TMC | VAT | 68.28 | 68.14 | 69.77 | 7.90 | 20.26 | +0.00 [+0.00, +0.00] |
| TMC_global | VAT | 68.51 | 68.18 | 69.57 | 8.13 | 20.53 | +0.23 [-0.25, +0.75] |
| TMC_class | VAT | 68.29 | 68.14 | 69.80 | 7.86 | 20.22 | +0.01 [-0.47, +0.47] |
| TMC | N95+AT | 68.10 | 68.10 | 69.97 | 7.87 | 21.47 | +0.00 [+0.00, +0.00] |
| TMC_global | N95+AT | 68.40 | 68.24 | 69.83 | 8.20 | 21.87 | +0.30 [-0.23, +0.88] |
| TMC_class | N95+AT | 67.92 | 67.93 | 69.90 | 8.02 | 21.40 | -0.17 [-0.61, +0.28] |
| TMC | Dark+AT | 68.01 | 68.02 | 69.90 | 8.06 | 20.66 | +0.00 [+0.00, +0.00] |
| TMC_global | Dark+AT | 68.44 | 68.29 | 69.90 | 8.25 | 20.86 | +0.43 [-0.12, +1.04] |
| TMC_class | Dark+AT | 67.71 | 67.74 | 69.70 | 8.29 | 20.86 | -0.30 [-0.69, +0.07] |
| TMC | VAT+noiseASR | 64.52 | 64.22 | 65.72 | 11.22 | 25.51 | +0.00 [+0.00, +0.00] |
| TMC_global | VAT+noiseASR | 64.55 | 64.06 | 65.32 | 11.56 | 25.72 | +0.03 [-0.49, +0.58] |
| TMC_class | VAT+noiseASR | 64.51 | 64.23 | 65.82 | 11.01 | 25.55 | -0.00 [-0.52, +0.51] |

