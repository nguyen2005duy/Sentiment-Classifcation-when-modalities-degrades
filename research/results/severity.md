# Does the correction transfer to different signal-to-noise ratios?

The correction uses a single direction estimated at 5 dB. Every model is frozen. The 0 and 10 dB conditions were held out by severity. They reuse the same clips and noise realizations. The transcript from unperturbed speech and the surgical mask stay fixed. Lower SNR means more noise. A single white-noise realization is used throughout, including at 5 dB, so the central estimates may differ from the earlier two-draw analysis.

![Transfer by severity](../figures/severity.png)

Changes relative to paired training use 95% paired intervals resampling sources and training seeds. Mean UAR averages the two noise types. Both correct requires the prediction to be correct under each. Probability shift is the class-balanced mean absolute change in positive probability between competing speech and white noise. All scores are percentages or percentage points. [Protocol](../experiments/severity_protocol.md).

## CMU-MOSEI

| SNR | Drift before → after | Probability shift Δ | Mean UAR Δ | Both correct Δ |
|---|---:|---:|---:|---:|
| 0 dB | +6.75 → +1.58 | -2.62 [-3.83, -1.50] | +0.17 [-0.77, +1.13] | +2.17 [+0.78, +3.87] |
| 5 dB | +5.17 → +0.91 | -2.49 [-3.59, -1.53] | +0.06 [-1.09, +1.08] | +0.97 [-0.61, +2.68] |
| 10 dB | +5.89 → +4.07 | -2.16 [-2.85, -1.53] | -0.34 [-1.36, +0.51] | +0.04 [-1.14, +1.14] |

## MELD

| SNR | Drift before → after | Probability shift Δ | Mean UAR Δ | Both correct Δ |
|---|---:|---:|---:|---:|
| 0 dB | +8.20 → +3.60 | -2.99 [-3.97, -2.10] | -0.55 [-1.57, +0.49] | +1.31 [-0.13, +3.33] |
| 5 dB | +7.22 → +3.03 | -2.89 [-3.80, -2.06] | +0.13 [-0.99, +1.21] | +1.19 [-0.12, +2.83] |
| 10 dB | +6.48 → +4.05 | -2.16 [-2.79, -1.60] | -0.31 [-1.10, +0.48] | +0.45 [-0.68, +1.61] |

## CMU-MOSI

| SNR | Drift before → after | Probability shift Δ | Mean UAR Δ | Both correct Δ |
|---|---:|---:|---:|---:|
| 0 dB | +3.36 → -1.35 | -1.89 [-3.22, -0.77] | -0.30 [-1.29, +0.55] | +0.50 [-0.55, +1.67] |
| 5 dB | +4.54 → +0.11 | -2.52 [-3.76, -1.53] | -0.18 [-1.21, +0.76] | +1.03 [+0.09, +2.29] |
| 10 dB | +6.53 → +3.38 | -2.81 [-3.73, -2.11] | -0.10 [-1.06, +0.68] | +1.47 [+0.61, +2.50] |

[Per-seed results](severity_metrics.csv) · [Controls and intervals](severity_effects.csv)
