# Joint acoustic and transcript degradation on additional sources

This internal replication uses one example per remaining source group in MOSEI and MELD. The same waveform is sent to both frozen encoders for the joint conditions. Original means unperturbed speech and its own Whisper transcript. The simulated surgical mask stays fixed. Each method is frozen. The test is exploratory because of earlier use of both corpora. [Design](../experiments/joint_protocol.md).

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
| contrast | 82.93 | 75.22 (-0.26 [-0.99, +0.41]) | 66.12 (+0.22 [-0.95, +1.39]) | 18.20 |
| white | 82.83 | 75.40 (-0.08 [-0.66, +0.48]) | 65.93 (+0.04 [-0.83, +0.78]) | 18.95 |
| speech | 82.94 | 76.66 (+1.18 [+0.07, +2.41]) | 67.37 (+1.48 [-0.24, +3.41]) | 18.58 |
| span | 82.88 | 76.39 (+0.91 [-0.13, +2.04]) | 67.27 (+1.37 [-0.37, +3.27]) | 18.24 |
| random | 82.99 | 75.48 (-0.00 [-0.25, +0.25]) | 65.77 (-0.13 [-0.55, +0.19]) | 19.42 |
| muted | 82.30 | 76.03 (+0.55 [-0.88, +2.00]) | 66.81 (+0.92 [-1.31, +3.15]) | 18.44 |
| silent | 83.03 | 76.34 (+0.86 [-0.53, +2.32]) | 67.64 (+1.75 [-0.29, +3.99]) | 17.41 |
| mixture | 83.31 | 76.05 (+0.57 [-0.37, +1.57]) | 66.82 (+0.92 [-0.52, +2.43]) | 18.46 |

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
| contrast | 68.95 | 63.79 (+0.32 [-0.59, +1.25]) | 52.37 (+0.72 [-0.57, +2.06]) | 22.85 |
| white | 69.41 | 63.31 (-0.17 [-1.00, +0.65]) | 51.54 (-0.12 [-1.50, +1.26]) | 23.54 |
| speech | 69.30 | 63.47 (-0.00 [-1.96, +1.84]) | 52.55 (+0.90 [-1.65, +3.34]) | 21.84 |
| span | 69.39 | 63.32 (-0.15 [-1.92, +1.41]) | 52.21 (+0.56 [-1.68, +2.76]) | 22.22 |
| random | 69.11 | 63.42 (-0.05 [-0.49, +0.40]) | 51.49 (-0.16 [-0.79, +0.48]) | 23.85 |
| muted | 70.75 | 64.13 (+0.66 [-1.64, +2.97]) | 52.65 (+1.00 [-2.11, +4.08]) | 22.96 |
| silent | 70.76 | 64.55 (+1.08 [-1.22, +3.39]) | 53.70 (+2.05 [-0.78, +5.11]) | 21.70 |
| mixture | 70.79 | 64.17 (+0.70 [-0.58, +2.04]) | 52.78 (+1.12 [-0.81, +3.07]) | 22.79 |

Extra transcript loss is transcript loss minus direct acoustic loss. The white and speech controls remove one direction relative to clean training audio. Contrast removes their difference. Span removes both. Muted and silent disable direct audio at inference only or throughout training and inference respectively. Mixture averages baseline and muted predictions.

[Per-run scores](joint_speech_metrics.csv) · [Paired comparisons](joint_speech_effects.csv) · [Noise paths](joint_speech_paths.csv) · [Waveform audit](joint_speech_audit.csv)
