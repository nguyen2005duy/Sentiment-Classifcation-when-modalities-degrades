# Orienting transcript changes

This internal replication uses one example per remaining source group in MOSEI and MELD. The same waveform is sent to both frozen encoders for the joint conditions. Original means unperturbed speech and its own Whisper transcript. The simulated surgical mask stays fixed. Each method is frozen. The test is exploratory because of earlier use of both corpora. [Design](../experiments/orient_protocol.md).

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
| inward | 82.93 | 75.68 (+0.20 [-0.54, +0.93]) | 65.79 (-0.11 [-1.03, +0.82]) | 19.80 |
| outward | 82.90 | 75.37 (-0.11 [-0.71, +0.50]) | 65.73 (-0.16 [-1.06, +0.82]) | 19.29 |
| coordinate | 82.39 | 75.25 (-0.24 [-1.30, +0.77]) | 64.96 (-0.93 [-2.62, +0.61]) | 20.57 |
| randomaxis | 83.34 | 75.59 (+0.11 [-0.44, +0.68]) | 65.81 (-0.08 [-0.83, +0.65]) | 19.55 |
| shared | 83.00 | 75.46 (-0.02 [-0.62, +0.55]) | 65.85 (-0.05 [-0.84, +0.77]) | 19.23 |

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
| inward | 68.39 | 63.42 (-0.05 [-1.32, +1.15]) | 52.07 (+0.42 [-1.39, +2.20]) | 22.70 |
| outward | 68.78 | 63.47 (-0.00 [-1.31, +1.30]) | 52.19 (+0.53 [-1.43, +2.51]) | 22.57 |
| coordinate | 68.14 | 63.51 (+0.04 [-1.59, +1.60]) | 52.22 (+0.57 [-1.70, +2.84]) | 22.58 |
| randomaxis | 68.40 | 63.17 (-0.30 [-1.37, +0.68]) | 51.91 (+0.26 [-1.40, +1.95]) | 22.52 |
| shared | 68.60 | 63.36 (-0.11 [-1.02, +0.77]) | 52.06 (+0.40 [-1.03, +1.93]) | 22.62 |

Extra transcript loss is transcript loss minus direct acoustic loss. Inward and outward orient the same donor toward or away from the reference class midpoint. Coordinate restricts the perturbation to the sentiment axis. Randomaxis orients along a random coordinate. Shared assigns signs randomly.

[Per-run scores](orient_probe_metrics.csv) · [Paired comparisons](orient_probe_effects.csv) · [Noise paths](orient_probe_paths.csv) · [Waveform audit](joint_speech_audit.csv)
