# Two hypotheses from alignment or beam search

Blend averages the embeddings of two greedy transcripts with a 320 ms shift. Beam_embed averages the two returned by width-two beam search at the original alignment. Mean and beam_mean average sentiment probabilities. Matched uses greedy decoding without the shift. Repeat_blend uses two unshifted greedy runs. Original uses unperturbed speech and masked video. Joint averages white noise and competing speech at 5 dB. Both correct requires correct decisions under both interference types. The two architectures and six training seeds remain fixed. Intervals resample sources and seeds 8,000 times. [Design](../experiments/beam_protocol.md).

## CMU-MOSEI · 439 sources

| Waveform | Alignment pair differs | Beam pair differs | First beam WER |
|---|---:|---:|---:|
| original | 38.72 | 52.85 | 35.15 |
| white | 65.38 | 64.69 | 44.85 |
| speech | 73.35 | 72.21 | 52.89 |

| Method | Original UAR | Joint UAR | Both correct | Switch | Joint Δ vs matched [95%] |
|---|---:|---:|---:|---:|---:|
| matched | 83.11 | 75.77 | 66.14 | 19.25 | +0.00 [+0.00, +0.00] |
| blend | 82.87 | 77.39 | 68.46 | 17.86 | +1.62 [+0.33, +2.98] |
| shift | 81.72 | 76.67 | 67.20 | 18.94 | +0.90 [-0.99, +2.81] |
| mean | 82.68 | 77.05 | 68.41 | 17.28 | +1.28 [+0.00, +2.65] |
| repeat_blend | 83.05 | 75.86 | 66.36 | 19.01 | +0.09 [-0.45, +0.71] |
| beam_first | 82.25 | 76.34 | 66.58 | 19.51 | +0.57 [-1.28, +2.45] |
| beam_second | 82.84 | 76.40 | 66.75 | 19.30 | +0.63 [-1.49, +2.75] |
| beam_embed | 82.90 | 76.83 | 67.45 | 18.76 | +1.06 [-0.77, +2.97] |
| beam_mean | 82.96 | 76.33 | 67.11 | 18.44 | +0.56 [-1.26, +2.45] |

Alignment minus beam embedding average for joint in points +0.56 [-1.29, +2.38].

Alignment minus beam embedding average for both in points +1.01 [-1.89, +3.86].

Alignment minus beam embedding average for original in points -0.03 [-1.08, +1.05].

## MELD · 147 sources

| Waveform | Alignment pair differs | Beam pair differs | First beam WER |
|---|---:|---:|---:|
| original | 33.33 | 45.58 | 38.16 |
| white | 50.34 | 54.42 | 50.07 |
| speech | 57.82 | 56.46 | 52.21 |

| Method | Original UAR | Joint UAR | Both correct | Switch | Joint Δ vs matched [95%] |
|---|---:|---:|---:|---:|---:|
| matched | 69.15 | 63.52 | 52.22 | 22.60 | +0.00 [+0.00, +0.00] |
| blend | 69.96 | 65.91 | 55.53 | 20.77 | +2.39 [-0.10, +4.96] |
| shift | 69.92 | 64.37 | 52.53 | 23.69 | +0.85 [-3.41, +5.23] |
| mean | 69.89 | 65.09 | 54.24 | 21.71 | +1.57 [-0.75, +4.02] |
| repeat_blend | 69.15 | 63.79 | 52.15 | 23.29 | +0.27 [-0.33, +1.00] |
| beam_first | 67.52 | 64.20 | 52.39 | 23.62 | +0.68 [-2.12, +3.41] |
| beam_second | 70.83 | 64.37 | 54.00 | 20.73 | +0.85 [-2.97, +4.74] |
| beam_embed | 69.93 | 65.24 | 54.50 | 21.48 | +1.72 [-1.51, +5.02] |
| beam_mean | 69.86 | 65.51 | 55.09 | 20.85 | +1.99 [-1.08, +5.09] |

Alignment minus beam embedding average for joint in points +0.67 [-2.35, +3.65].

Alignment minus beam embedding average for both in points +1.03 [-3.69, +5.78].

Alignment minus beam embedding average for original in points +0.03 [-2.94, +3.30].

[Per-run scores](beam_metrics.csv) · [Contrasts](beam_effects.csv) · [Decode audit](beam_audit.csv)
