# Can equal-SNR noise contrasts reduce prediction drift?

The [protocol](../experiments/drift_protocol.md) defines five fixed projections. Contrast removes the average direction between competing speech and white noise. White and speech remove the corresponding mean displacement from unperturbed speech. Span removes both. Random removes one unrelated direction. All use only fit clips. Inference absorbs each projection into the first acoustic layer.

Drift is the difference in the proportion of positive decisions under competing speech versus white noise with the transcript and masked video fixed, giving each true class equal weight. Positive drift means competing speech produces more positive decisions. The first interval is for the change in drift compared with paired training. Joint UAR averages the two noise types equally, with noise applied to both speech paths. All figures are percentages or percentage points. Intervals resample six seeds and source groups 8,000 times.

## CMU-MOSEI

| Method | Drift | Drift Δ | Joint UAR | Joint Δ | White Δ | Speech Δ |
|---|---:|---:|---:|---:|---:|---:|
| base | +5.29 | +0.00 [+0.00, +0.00] | 77.74 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| contrast | +0.75 | -4.54 [-7.59, -2.24] | 77.37 | -0.37 [-1.62, +0.70] | -0.94 [-3.04, +0.79] | +0.20 [-1.18, +1.78] |
| white | +5.74 | +0.45 [-0.81, +1.76] | 77.57 | -0.17 [-1.04, +0.69] | +0.00 [-1.08, +0.91] | -0.33 [-1.80, +1.10] |
| speech | +0.65 | -4.64 [-8.11, -1.70] | 78.79 | +1.06 [-0.76, +3.12] | +1.39 [+0.05, +3.07] | +0.72 [-2.40, +4.11] |
| span | -1.04 | -6.33 [-10.20, -3.13] | 78.31 | +0.57 [-1.07, +2.30] | +0.64 [-0.69, +2.06] | +0.50 [-2.69, +4.01] |
| random | +5.45 | +0.16 [-0.40, +0.96] | 77.60 | -0.13 [-0.58, +0.15] | +0.06 [-0.49, +0.44] | -0.33 [-1.21, +0.17] |

## MELD

| Method | Drift | Drift Δ | Joint UAR | Joint Δ | White Δ | Speech Δ |
|---|---:|---:|---:|---:|---:|---:|
| base | +7.60 | +0.00 [+0.00, +0.00] | 61.79 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| contrast | +3.33 | -4.26 [-6.86, -2.07] | 61.60 | -0.18 [-1.32, +0.94] | -0.19 [-1.33, +1.16] | -0.18 [-2.08, +1.46] |
| white | +9.22 | +1.62 [-0.33, +3.55] | 61.15 | -0.63 [-1.69, +0.35] | -0.74 [-2.22, +0.70] | -0.53 [-1.75, +0.65] |
| speech | +4.34 | -3.26 [-6.37, -0.43] | 60.91 | -0.87 [-3.31, +1.28] | -0.63 [-2.99, +1.50] | -1.11 [-5.12, +2.50] |
| span | +2.47 | -5.13 [-8.92, -1.46] | 60.91 | -0.88 [-3.05, +1.18] | -0.74 [-2.74, +1.17] | -1.01 [-4.90, +2.63] |
| random | +7.93 | +0.34 [-0.53, +1.38] | 61.77 | -0.02 [-0.38, +0.39] | -0.03 [-0.48, +0.47] | -0.01 [-0.55, +0.51] |

## CMU-MOSI

| Method | Drift | Drift Δ | Joint UAR | Joint Δ | White Δ | Speech Δ |
|---|---:|---:|---:|---:|---:|---:|
| base | +4.54 | +0.00 [+0.00, +0.00] | 76.42 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| contrast | +0.11 | -4.43 [-7.66, -1.94] | 76.19 | -0.23 [-1.31, +0.78] | -0.12 [-1.22, +1.12] | -0.33 [-2.26, +1.44] |
| white | +5.64 | +1.10 [-0.06, +2.63] | 76.81 | +0.39 [-0.33, +1.12] | +0.49 [-0.30, +1.29] | +0.30 [-0.89, +1.43] |
| speech | +2.02 | -2.52 [-5.74, +0.22] | 76.90 | +0.48 [-1.15, +2.06] | +0.26 [-1.17, +1.48] | +0.69 [-2.00, +3.28] |
| span | -0.39 | -4.93 [-8.31, -2.20] | 76.63 | +0.21 [-1.49, +1.78] | +0.29 [-0.93, +1.29] | +0.13 [-3.10, +3.17] |
| random | +5.07 | +0.53 [+0.00, +1.39] | 76.33 | -0.09 [-0.48, +0.28] | -0.25 [-0.71, +0.00] | +0.07 [-0.67, +0.75] |

