# Matched decoding and repeat controls

Matched uses a new unshifted decode with the same one-thread setting as the shifted decode. Blend averages their transcript embeddings. Mean averages their class probabilities. Archived uses the earlier two-thread decode. Repeat_blend averages the two unshifted embeddings. Archive_shift averages archived and shifted embeddings. Repeat_mean averages two unshifted predictions. All methods reuse each of twelve frozen models. Paired intervals resample seeds and foreground sources. [Protocol](../experiments/offset_protocol.md).

## CMU-MOSEI · 439 sources

| Waveform | Unshifted words changed | Archive WER | Matched WER |
|---|---:|---:|---:|
| original | 5.01 | 36.62 | 36.68 |
| white | 9.79 | 46.95 | 46.28 |
| speech | 12.53 | 54.50 | 54.15 |

| Method | Original UAR | Joint UAR | Both correct | Switch | Joint Δ vs matched [95%] |
|---|---:|---:|---:|---:|---:|
| matched | 83.11 | 75.77 | 66.14 | 19.25 | +0.00 [+0.00, +0.00] |
| blend | 82.87 | 77.39 | 68.46 | 17.86 | +1.62 [+0.33, +2.98] |
| shift | 81.72 | 76.67 | 67.20 | 18.94 | +0.90 [-0.99, +2.81] |
| mean | 82.68 | 77.05 | 68.41 | 17.28 | +1.28 [+0.00, +2.65] |
| archived | 83.05 | 75.48 | 65.89 | 19.17 | -0.29 [-1.17, +0.58] |
| repeat_blend | 83.05 | 75.86 | 66.36 | 19.01 | +0.09 [-0.45, +0.71] |
| archive_shift | 82.71 | 77.50 | 68.53 | 17.93 | +1.73 [+0.33, +3.18] |
| repeat_mean | 83.05 | 75.70 | 66.23 | 18.95 | -0.07 [-0.72, +0.56] |

## MELD · 147 sources

| Waveform | Unshifted words changed | Archive WER | Matched WER |
|---|---:|---:|---:|
| original | 1.36 | 38.38 | 38.46 |
| white | 5.44 | 52.57 | 52.65 |
| speech | 8.16 | 54.04 | 53.82 |

| Method | Original UAR | Joint UAR | Both correct | Switch | Joint Δ vs matched [95%] |
|---|---:|---:|---:|---:|---:|
| matched | 69.15 | 63.52 | 52.22 | 22.60 | +0.00 [+0.00, +0.00] |
| blend | 69.96 | 65.91 | 55.53 | 20.77 | +2.39 [-0.10, +4.96] |
| shift | 69.92 | 64.37 | 52.53 | 23.69 | +0.85 [-3.41, +5.23] |
| mean | 69.89 | 65.09 | 54.24 | 21.71 | +1.57 [-0.75, +4.02] |
| archived | 69.15 | 63.47 | 51.65 | 23.64 | -0.05 [-1.00, +0.93] |
| repeat_blend | 69.15 | 63.79 | 52.15 | 23.29 | +0.27 [-0.33, +1.00] |
| archive_shift | 69.96 | 65.60 | 54.82 | 21.55 | +2.07 [-0.40, +4.68] |
| repeat_mean | 69.15 | 63.84 | 52.29 | 23.10 | +0.32 [-0.26, +1.09] |

[Per-run scores](alignment_metrics.csv) · [Contrasts](alignment_effects.csv) · [Decode audit](alignment_audit.csv)
