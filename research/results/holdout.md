# Source-disjoint validation of transcript alignment

Blend averages the embeddings of two greedy transcripts with a 320 ms shift. Beam_embed averages the two returned by width-two beam search at the original alignment. Mean and beam_mean average sentiment probabilities. Matched uses greedy decoding without the shift. Confidence and ratio reuse the fixed training-calibration thresholds. One example per validation source is evaluated. MOSEI validation has prior development use. Original uses unperturbed speech and masked video. Joint averages white noise and competing speech at 5 dB. Both correct requires correct decisions under both interference types. The two architectures and six training seeds remain fixed. Intervals resample sources and seeds 8,000 times. [Design](../experiments/holdout_protocol.md).

## CMU-MOSEI · 241 sources

| Waveform | Alignment pair differs | Beam pair differs | First beam WER |
|---|---:|---:|---:|
| original | 35.27 | 43.98 | 34.89 |
| white | 61.83 | 63.90 | 42.87 |
| speech | 68.05 | 73.86 | 49.60 |

| Method | Original UAR | Joint UAR | Both correct | Switch | Joint Δ vs matched [95%] |
|---|---:|---:|---:|---:|---:|
| matched | 81.05 | 78.28 | 71.23 | 14.09 | +0.00 [+0.00, +0.00] |
| blend | 81.70 | 79.18 | 72.09 | 14.19 | +0.91 [-1.17, +3.19] |
| shift | 81.57 | 77.62 | 68.95 | 17.35 | -0.66 [-3.75, +2.49] |
| mean | 81.74 | 78.57 | 71.38 | 14.38 | +0.29 [-1.65, +2.19] |
| beam_first | 81.33 | 77.83 | 70.64 | 14.37 | -0.45 [-2.39, +1.44] |
| beam_second | 80.38 | 77.35 | 69.55 | 15.59 | -0.93 [-3.06, +1.19] |
| beam_embed | 80.77 | 77.78 | 71.17 | 13.23 | -0.50 [-2.38, +1.39] |
| beam_mean | 80.99 | 77.82 | 71.22 | 13.20 | -0.46 [-2.36, +1.44] |
| confidence | 81.57 | 79.14 | 72.09 | 14.11 | +0.86 [-0.97, +2.85] |
| ratio | 81.51 | 78.42 | 71.86 | 13.13 | +0.14 [-1.12, +1.32] |

| Policy | Original requests | Noisy requests |
|---|---:|---:|
| confidence | 23.86 | 26.33 |
| ratio | 22.93 | 23.08 |

Alignment minus beam embedding average for joint in points +1.40 [-0.58, +3.56].

Alignment minus beam embedding average for both in points +0.92 [-1.95, +3.86].

Alignment minus beam embedding average for original in points +0.93 [-0.45, +2.66].

## MELD · 101 sources

| Waveform | Alignment pair differs | Beam pair differs | First beam WER |
|---|---:|---:|---:|
| original | 31.68 | 35.64 | 29.97 |
| white | 58.42 | 49.50 | 45.01 |
| speech | 63.37 | 59.41 | 48.74 |

| Method | Original UAR | Joint UAR | Both correct | Switch | Joint Δ vs matched [95%] |
|---|---:|---:|---:|---:|---:|
| matched | 68.30 | 64.58 | 52.96 | 23.24 | +0.00 [+0.00, +0.00] |
| blend | 68.01 | 64.37 | 53.28 | 22.16 | -0.21 [-3.27, +2.78] |
| shift | 68.61 | 62.62 | 50.75 | 23.75 | -1.96 [-7.48, +3.80] |
| mean | 67.66 | 64.69 | 54.55 | 20.30 | +0.12 [-2.97, +3.62] |
| beam_first | 68.79 | 64.61 | 51.86 | 25.50 | +0.04 [-4.49, +4.56] |
| beam_second | 71.55 | 65.81 | 53.51 | 24.61 | +1.24 [-3.83, +6.40] |
| beam_embed | 70.03 | 65.31 | 53.51 | 23.60 | +0.73 [-3.96, +5.26] |
| beam_mean | 70.81 | 65.08 | 53.51 | 23.13 | +0.50 [-4.16, +5.02] |
| confidence | 68.01 | 65.03 | 54.81 | 20.44 | +0.45 [-2.05, +2.98] |
| ratio | 67.98 | 64.54 | 53.65 | 21.77 | -0.04 [-1.76, +1.70] |

| Policy | Original requests | Noisy requests |
|---|---:|---:|
| confidence | 39.19 | 43.48 |
| ratio | 31.85 | 31.56 |

Alignment minus beam embedding average for joint in points -0.94 [-5.13, +3.43].

Alignment minus beam embedding average for both in points -0.23 [-5.18, +4.61].

Alignment minus beam embedding average for original in points -2.02 [-7.52, +3.12].

[Per-run scores](holdout_metrics.csv) · [Contrasts](holdout_effects.csv) · [Decode audit](holdout_audit.csv)
