# Zero-shot transfer to CMU-MOSI

All 656 non-neutral test clips from 31 videos. Training and all fitted transformations used MOSEI alone. 0 clips with no detected face use zero visual features. 51 clips reached the speech duration cap. Corpus WER changed from 29.4% to 46.2%.

Clean uses reference text, original audio and visible faces. Joint uses a surgical overlay with the same noisy speech at 5 dB SNR entering HuBERT and Whisper. Gaps are clean minus joint UAR. Results are percentages and differences are in points. Intervals resample whole videos and hold fitted models fixed. A previous pipeline evaluated these test clips. [Study design](../experiments/mosi_protocol.md).

## mean

| Method | Clean UAR | Joint UAR | Macro-F1 | Acc-2 | ECE | Gap | Joint Δ vs base [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 80.55 | 76.14 | 76.19 | 76.84 | 8.00 | 4.40 | +0.00 [+0.00, +0.00] |
| t | 80.82 | 75.85 | 75.91 | 76.59 | 8.45 | 4.98 | -0.30 [-0.76, +0.21] |
| a | 80.59 | 76.52 | 76.64 | 77.35 | 7.44 | 4.07 | +0.37 [+0.06, +0.64] |
| v | 81.10 | 76.61 | 76.67 | 77.31 | 7.57 | 4.48 | +0.47 [-0.00, +1.00] |
| ta | 81.15 | 76.07 | 76.20 | 76.93 | 8.32 | 5.08 | -0.07 [-0.61, +0.47] |
| tv | 81.07 | 76.24 | 76.31 | 76.98 | 8.08 | 4.83 | +0.09 [-0.59, +0.85] |
| av | 81.16 | 76.65 | 76.79 | 77.52 | 7.39 | 4.50 | +0.51 [-0.05, +1.17] |
| tav | 81.39 | 76.49 | 76.63 | 77.36 | 8.12 | 4.90 | +0.35 [-0.32, +1.14] |
| diagonal | 79.97 | 76.09 | 76.19 | 76.89 | 7.97 | 3.88 | -0.06 [-0.59, +0.49] |
| rotated | 80.06 | 75.30 | 75.33 | 75.99 | 8.19 | 4.76 | -0.85 [-1.89, +0.28] |
| mean | 80.15 | 76.38 | 76.42 | 77.03 | 7.72 | 3.77 | +0.24 [-0.38, +0.82] |
| capped | 80.50 | 76.10 | 76.15 | 76.79 | 7.73 | 4.40 | -0.04 [-0.16, +0.08] |
| unit | 80.30 | 76.18 | 76.22 | 76.87 | 7.50 | 4.12 | +0.03 [-0.10, +0.18] |
| zero | 80.55 | 76.08 | 76.12 | 76.77 | 7.81 | 4.47 | -0.06 [-0.19, +0.07] |
| permuted | 80.44 | 76.06 | 76.10 | 76.75 | 7.70 | 4.38 | -0.08 [-0.25, +0.09] |

## TMC

| Method | Clean UAR | Joint UAR | Macro-F1 | Acc-2 | ECE | Gap | Joint Δ vs base [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 80.44 | 76.58 | 76.53 | 77.06 | 4.48 | 3.86 | +0.00 [+0.00, +0.00] |
| t | 81.03 | 76.37 | 76.29 | 76.80 | 4.87 | 4.66 | -0.21 [-0.91, +0.57] |
| a | 80.79 | 77.02 | 77.03 | 77.59 | 4.10 | 3.77 | +0.44 [+0.09, +0.80] |
| v | 81.49 | 76.96 | 76.90 | 77.41 | 4.03 | 4.53 | +0.37 [-0.21, +0.94] |
| ta | 81.56 | 76.61 | 76.62 | 77.18 | 4.99 | 4.95 | +0.03 [-0.71, +0.74] |
| tv | 81.71 | 76.61 | 76.56 | 77.08 | 4.38 | 5.09 | +0.03 [-0.69, +0.82] |
| av | 81.67 | 77.11 | 77.15 | 77.74 | 3.91 | 4.56 | +0.53 [-0.19, +1.30] |
| tav | 82.18 | 76.94 | 76.98 | 77.57 | 4.59 | 5.24 | +0.36 [-0.44, +1.25] |
| diagonal | 80.02 | 76.40 | 76.36 | 76.91 | 4.49 | 3.62 | -0.18 [-0.72, +0.32] |
| rotated | 80.29 | 75.71 | 75.68 | 76.24 | 4.67 | 4.58 | -0.87 [-1.89, +0.19] |
| mean | 80.43 | 76.71 | 76.69 | 77.24 | 4.32 | 3.71 | +0.13 [-0.62, +0.88] |
| capped | 80.42 | 76.63 | 76.56 | 77.08 | 4.17 | 3.79 | +0.05 [-0.06, +0.14] |
| unit | 80.21 | 76.75 | 76.68 | 77.18 | 3.88 | 3.46 | +0.17 [-0.04, +0.41] |
| zero | 80.48 | 76.58 | 76.51 | 77.03 | 4.37 | 3.91 | -0.01 [-0.11, +0.11] |
| permuted | 80.30 | 76.62 | 76.55 | 77.06 | 4.23 | 3.67 | +0.04 [-0.15, +0.23] |

## Softmax

| Method | Clean UAR | Joint UAR | Macro-F1 | Acc-2 | ECE | Gap | Joint Δ vs base [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 80.66 | 75.71 | 75.86 | 76.63 | 11.53 | 4.95 | +0.00 [+0.00, +0.00] |
| t | 80.62 | 75.33 | 75.53 | 76.37 | 12.02 | 5.30 | -0.38 [-0.85, +0.12] |
| a | 80.39 | 76.02 | 76.25 | 77.11 | 10.79 | 4.37 | +0.31 [-0.19, +0.78] |
| v | 80.71 | 76.27 | 76.44 | 77.21 | 11.12 | 4.44 | +0.56 [-0.06, +1.30] |
| ta | 80.73 | 75.53 | 75.78 | 76.68 | 11.65 | 5.20 | -0.17 [-0.84, +0.46] |
| tv | 80.43 | 75.86 | 76.06 | 76.88 | 11.79 | 4.56 | +0.16 [-0.78, +1.17] |
| av | 80.64 | 76.20 | 76.43 | 77.29 | 10.87 | 4.44 | +0.49 [-0.18, +1.27] |
| tav | 80.59 | 76.04 | 76.28 | 77.16 | 11.66 | 4.55 | +0.33 [-0.51, +1.23] |
| diagonal | 79.91 | 75.77 | 76.01 | 76.88 | 11.45 | 4.13 | +0.07 [-0.72, +0.90] |
| rotated | 79.82 | 74.89 | 74.99 | 75.74 | 11.71 | 4.94 | -0.82 [-2.09, +0.54] |
| mean | 79.88 | 76.05 | 76.15 | 76.83 | 11.11 | 3.83 | +0.35 [-0.44, +1.08] |
| capped | 80.58 | 75.58 | 75.73 | 76.50 | 11.29 | 5.00 | -0.13 [-0.35, +0.08] |
| unit | 80.39 | 75.61 | 75.76 | 76.55 | 11.12 | 4.79 | -0.10 [-0.37, +0.17] |
| zero | 80.62 | 75.59 | 75.73 | 76.50 | 11.24 | 5.03 | -0.12 [-0.34, +0.10] |
| permuted | 80.58 | 75.50 | 75.66 | 76.45 | 11.17 | 5.08 | -0.20 [-0.47, +0.05] |

## Duplicate sensitivity

Two test IDs share a byte-identical video and transcript from the same source. Both have negative labels. Official results retain both and the bootstrap keeps them in one group. After counting the clip only once, retaining either ID, the largest absolute change in any architecture-averaged joint UAR contrast was 0.002 percentage points. [Sensitivity results](mosi_sensitivity.csv) · [Exact duplicates](mosi_duplicates.csv).

## Isolating the speech paths

This secondary analysis was specified after examining MOSEI and MELD, before scoring MOSI. With the surgical mask held fixed, each loss uses unperturbed speech and its Whisper transcript as reference. Extra transcript loss equals transcript loss minus acoustic loss. Excess loss is joint loss minus both isolated losses. Marginal filter effects are signed UAR changes averaged over the four other-channel settings. Intervals resample 31 source videos and six training seeds independently using the same draws for paired models.

| Contrast | UAR points | 95% interval | Positive seeds |
|---|---:|---:|---:|
| audio loss | -0.41 | [-1.40, +0.53] | 1/6 |
| transcript loss | +5.67 | [+3.58, +7.72] | 6/6 |
| extra transcript loss | +6.08 | [+3.88, +8.35] | 6/6 |
| joint loss | +5.56 | [+2.82, +7.98] | 6/6 |
| excess loss | +0.30 | [-0.76, +1.42] | 3/6 |
| clean marginal t | +0.26 | [-0.52, +1.07] | 4/6 |
| clean marginal a | +0.19 | [-0.26, +0.60] | 4/6 |
| clean marginal v | +0.40 | [-0.38, +1.29] | 6/6 |
| joint marginal t | -0.32 | [-0.80, +0.19] | 0/6 |
| joint marginal a | +0.22 | [-0.19, +0.67] | 6/6 |
| joint marginal v | +0.35 | [-0.27, +1.02] | 6/6 |

[Class-level effects and intervals](mosi_paths.csv) · [Per-run metrics](mosi_metrics.csv) · [Paired source intervals](mosi_effects.csv)
