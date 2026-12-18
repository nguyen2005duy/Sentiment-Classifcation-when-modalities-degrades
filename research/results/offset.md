# Does the second transcript help?

Two greedy transcripts come from the same speech with and without 320 ms of leading silence. Audio and masked video remain fixed. Median lets the text-free model decide disagreements. Mean averages two transcript-based scores. Original is unperturbed speech under the same mask. Joint averages the two noisy conditions. All scores are percentages. Estimates use six seeds, two architectures and one example per foreground source. Intervals use 8,000 paired draws over seeds and sources. [Protocol](../experiments/offset_protocol.md).

## CMU-MOSEI · 439 sources

| Waveform | Transcript changed | Original WER | Offset WER | Decision disagreement |
|---|---:|---:|---:|---:|
| original | 38.50 | 36.62 | 35.86 | 3.48 |
| white | 65.38 | 46.95 | 46.36 | 8.57 |
| speech | 72.67 | 54.50 | 55.01 | 11.61 |

| Method | Original UAR | Joint UAR | Both correct | Switch | Joint Δ vs base [95%] |
|---|---:|---:|---:|---:|---:|
| base | 83.05 | 75.48 | 65.89 | 19.17 | +0.00 [+0.00, +0.00] |
| median | 82.80 | 76.44 | 67.70 | 17.48 | +0.95 [-0.60, +2.53] |
| offset | 81.72 | 76.67 | 67.20 | 18.94 | +1.19 [-0.81, +3.22] |
| mean | 82.61 | 77.06 | 68.43 | 17.27 | +1.58 [+0.29, +2.96] |
| embedding | 82.71 | 77.50 | 68.53 | 17.93 | +2.01 [+0.68, +3.45] |
| no_text | 68.40 | 61.26 | 49.59 | 23.34 | -14.22 [-18.56, -9.88] |
| three_mean | 81.42 | 74.86 | 66.43 | 16.85 | -0.62 [-2.63, +1.27] |
| neutral | 82.61 | 77.06 | 68.43 | 17.27 | +1.58 [+0.29, +2.96] |
| base_av | 78.74 | 72.62 | 63.34 | 18.57 | -2.86 [-5.20, -0.64] |

On noisy disagreements the text-free vote changed conditional correctness by -6.20 [-17.13, +4.46] points relative to the two-score mean. This uses the class weights of the full corpus. It is a conditional fraction of correct decisions, not UAR recomputed in the subset.

## MELD · 147 sources

| Waveform | Transcript changed | Original WER | Offset WER | Decision disagreement |
|---|---:|---:|---:|---:|
| original | 33.33 | 38.38 | 37.87 | 5.41 |
| white | 51.70 | 52.57 | 50.88 | 14.60 |
| speech | 56.46 | 54.04 | 59.34 | 16.18 |

| Method | Original UAR | Joint UAR | Both correct | Switch | Joint Δ vs base [95%] |
|---|---:|---:|---:|---:|---:|
| base | 69.15 | 63.47 | 51.65 | 23.64 | +0.00 [+0.00, +0.00] |
| median | 68.59 | 62.23 | 50.67 | 23.14 | -1.24 [-4.06, +1.31] |
| offset | 69.92 | 64.37 | 52.53 | 23.69 | +0.90 [-3.37, +5.22] |
| mean | 69.89 | 64.66 | 53.45 | 22.42 | +1.19 [-1.12, +3.61] |
| embedding | 69.96 | 65.60 | 54.82 | 21.55 | +2.12 [-0.30, +4.57] |
| no_text | 50.92 | 51.42 | 36.55 | 29.74 | -12.06 [-18.76, -5.22] |
| three_mean | 66.83 | 62.94 | 51.86 | 22.16 | -0.53 [-3.10, +1.96] |
| neutral | 69.89 | 64.66 | 53.45 | 22.42 | +1.19 [-1.12, +3.61] |
| base_av | 64.47 | 62.20 | 49.84 | 24.73 | -1.27 [-3.90, +1.26] |

On noisy disagreements the text-free vote changed conditional correctness by -15.80 [-31.30, +1.45] points relative to the two-score mean. This uses the class weights of the full corpus. It is a conditional fraction of correct decisions, not UAR recomputed in the subset.

[Per-run scores](offset_metrics.csv) · [Contrasts](offset_effects.csv) · [Disagreements](offset_ties.csv) · [Decode audit](offset_audit.csv)
