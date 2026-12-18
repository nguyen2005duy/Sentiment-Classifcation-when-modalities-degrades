# Competing speech and white noise on the same clips

All comparisons keep the synthetic surgical mask fixed. Each clip receives a 5 dB mixture of four distinct training video sources. This simulates competing speech. Source IDs cannot guarantee distinct speakers. The reference uses unperturbed speech decoded by Whisper. Extra transcript loss is UAR under acoustic corruption alone minus UAR under transcript corruption alone. Positive values mean that corrupting the transcript hurt more. White noise averages two draws for MOSEI and MELD and one for MOSI.

Intervals independently resample training seeds and whole source videos or dialogues 8,000 times. Both architectures are retained. All three corpora are exploratory. [Protocol](../experiments/babble_protocol.md).

## CMU-MOSEI

128 examples from 109 sources. Competing speech WER was 50.0%.

| Comparison | UAR points | 95% interval | Negative recall Δ | Positive recall Δ |
|---|---:|---:|---:|---:|
| speech audio loss | -1.44 | [-4.27, +1.84] | +2.85 | -5.74 |
| speech transcript loss | +5.28 | [-1.27, +12.08] | +8.99 | +1.57 |
| speech joint loss | +6.24 | [-1.36, +14.04] | +15.35 | -2.87 |
| white joint loss | +2.42 | [-2.65, +7.50] | +4.39 | +0.46 |
| extra transcript loss under speech | +6.73 | [-0.79, +14.35] | +6.14 | +7.31 |
| extra transcript loss under white noise | +3.47 | [-1.12, +8.17] | +6.58 | +0.37 |
| change in extra loss | +3.25 | [-2.80, +9.45] | -0.44 | +6.94 |
| a minus base under speech | -0.42 | [-1.78, +0.77] | +0.00 | -0.83 |
| tav minus base under speech | -0.17 | [-2.49, +2.82] | +1.97 | -2.31 |
| anchor minus base under speech | -0.07 | [-1.89, +2.07] | +0.88 | -1.02 |
| high minus base under speech | +0.54 | [-0.99, +2.18] | +1.54 | -0.46 |

## MELD

128 examples from 96 sources. Competing speech WER was 54.9%.

| Comparison | UAR points | 95% interval | Negative recall Δ | Positive recall Δ |
|---|---:|---:|---:|---:|
| speech audio loss | -2.49 | [-5.82, +0.44] | +1.73 | -6.70 |
| speech transcript loss | +8.04 | [+1.36, +14.91] | +8.84 | +7.25 |
| speech joint loss | +5.58 | [-2.22, +13.20] | +10.98 | +0.18 |
| white joint loss | +8.23 | [+2.71, +13.56] | +9.30 | +7.16 |
| extra transcript loss under speech | +10.53 | [+3.47, +17.71] | +7.11 | +13.95 |
| extra transcript loss under white noise | +9.29 | [+3.09, +15.29] | +18.85 | -0.27 |
| change in extra loss | +1.24 | [-6.69, +9.13] | -11.74 | +14.22 |
| a minus base under speech | +0.11 | [-1.50, +1.79] | -1.22 | +1.45 |
| tav minus base under speech | +0.36 | [-3.01, +3.71] | +0.00 | +0.72 |
| anchor minus base under speech | +0.49 | [-1.70, +2.97] | +0.61 | +0.36 |
| high minus base under speech | -0.51 | [-2.12, +1.15] | +0.61 | -1.63 |

## CMU-MOSI

128 examples from 31 sources. Competing speech WER was 50.8%.

| Comparison | UAR points | 95% interval | Negative recall Δ | Positive recall Δ |
|---|---:|---:|---:|---:|
| speech audio loss | +0.19 | [-4.19, +4.02] | +5.44 | -5.06 |
| speech transcript loss | +6.89 | [+0.66, +13.07] | +10.07 | +3.72 |
| speech joint loss | +5.75 | [-1.16, +12.01] | +16.55 | -5.06 |
| white joint loss | +4.26 | [-1.54, +10.01] | +10.30 | -1.79 |
| extra transcript loss under speech | +6.70 | [-0.34, +14.08] | +4.63 | +8.78 |
| extra transcript loss under white noise | +5.13 | [-1.53, +12.10] | +10.42 | -0.15 |
| change in extra loss | +1.57 | [-5.14, +8.02] | -5.79 | +8.93 |
| a minus base under speech | -0.16 | [-1.34, +0.93] | -0.46 | +0.15 |
| tav minus base under speech | -0.07 | [-2.33, +2.15] | +1.04 | -1.19 |
| anchor minus base under speech | -0.06 | [-1.73, +1.60] | -0.12 | +0.00 |
| high minus base under speech | +0.39 | [-1.44, +2.24] | -0.12 | +0.89 |

The method labels a and tav mean acoustic-only and all-channel filtering. Anchor is the rank-one correction. High directs dropout to the higher-disagreement transcript. All four interventions were trained exclusively on MOSEI. The same official clips are used for both noise types.

[Per-run metrics](babble_metrics.csv) · [Contrasts](babble_effects.csv) · [Waveform checks](babble_audit.csv)
