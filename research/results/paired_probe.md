# Training with matched transcript changes

This internal replication uses one example per remaining source group in MOSEI and MELD. The same waveform is sent to both frozen encoders for the joint conditions. Original means unperturbed speech and its own Whisper transcript. The simulated surgical mask stays fixed. Each method is frozen. The test is exploratory because of earlier use of both corpora. [Design](../experiments/paired_protocol.md).

Reported percentages weight both classes equally. Joint UAR is mean recall averaged over the two 5 dB noise types. Both correct requires a correct prediction under both. Differences in parentheses compare against paired training, with 95% intervals over 8,000 paired source and seed draws.

## CMU-MOSEI

439 clips. Original WER 36.6%, white noise 47.0%, competing speech 54.5%.

| Changed path | White noise UAR loss | Competing speech UAR loss |
|---|---:|---:|
| Audio | +0.01 [-1.45, +1.39] | +1.91 [+0.16, +3.92] |
| Transcript | +3.63 [+0.29, +7.10] | +7.31 [+3.72, +11.16] |
| Joint | +4.26 [+0.79, +7.78] | +10.87 [+6.83, +15.12] |
| Extra transcript loss | +3.61 [+0.39, +6.96] | +5.40 [+1.24, +9.66] |

| Method | Original UAR | Joint UAR | Both correct | Switch |
|---|---:|---:|---:|---:|
| base | 83.05 | 75.48 | 65.89 | 19.17 |
| shared | 83.00 | 75.46 (-0.02 [-0.62, +0.55]) | 65.85 (-0.05 [-0.84, +0.77]) | 19.23 |
| difference | 82.91 | 75.53 (+0.04 [-0.51, +0.59]) | 65.84 (-0.06 [-0.86, +0.77]) | 19.38 |
| mismatch | 82.90 | 75.31 (-0.17 [-0.68, +0.33]) | 65.63 (-0.27 [-0.96, +0.48]) | 19.36 |
| repeat | 83.45 | 75.75 (+0.27 [-0.31, +0.84]) | 65.77 (-0.12 [-0.94, +0.66]) | 19.96 |
| single | 83.21 | 75.80 (+0.32 [-0.23, +0.88]) | 65.95 (+0.05 [-0.76, +0.86]) | 19.71 |
| isotropic | 83.19 | 75.67 (+0.19 [-0.52, +0.86]) | 66.13 (+0.24 [-0.76, +1.18]) | 19.07 |

## MELD

147 clips. Original WER 38.4%, white noise 52.6%, competing speech 54.0%.

| Changed path | White noise UAR loss | Competing speech UAR loss |
|---|---:|---:|
| Audio | -1.28 [-3.64, +1.20] | -0.49 [-2.47, +1.60] |
| Transcript | +6.79 [+0.55, +13.23] | +3.85 [-2.14, +9.84] |
| Joint | +7.10 [+0.61, +13.93] | +4.25 [-2.13, +10.74] |
| Extra transcript loss | +8.07 [+1.37, +14.75] | +4.34 [-1.99, +10.66] |

| Method | Original UAR | Joint UAR | Both correct | Switch |
|---|---:|---:|---:|---:|
| base | 69.15 | 63.47 | 51.65 | 23.64 |
| shared | 68.60 | 63.36 (-0.11 [-1.02, +0.77]) | 52.06 (+0.40 [-1.03, +1.93]) | 22.62 |
| difference | 68.12 | 63.49 (+0.02 [-0.88, +0.94]) | 51.96 (+0.31 [-1.28, +1.90]) | 23.07 |
| mismatch | 68.43 | 63.25 (-0.22 [-1.26, +0.81]) | 51.89 (+0.23 [-1.24, +1.78]) | 22.73 |
| repeat | 68.92 | 63.61 (+0.13 [-0.92, +1.24]) | 52.46 (+0.81 [-0.93, +2.60]) | 22.28 |
| single | 69.54 | 64.01 (+0.54 [-0.43, +1.60]) | 53.01 (+1.36 [-0.23, +3.10]) | 22.00 |
| isotropic | 69.10 | 63.72 (+0.24 [-0.78, +1.42]) | 52.17 (+0.52 [-0.79, +1.88]) | 23.10 |

Extra transcript loss is transcript loss minus direct acoustic loss. Shared uses matched changes across noise types. Mismatch uses different sources. Repeat uses two white draws. Difference subtracts the two matched changes. Single uses one white draw. Isotropic uses Gaussian noise.

[Per-run scores](paired_probe_metrics.csv) · [Paired comparisons](paired_probe_effects.csv) · [Noise paths](paired_probe_paths.csv) · [Waveform audit](joint_speech_audit.csv)
