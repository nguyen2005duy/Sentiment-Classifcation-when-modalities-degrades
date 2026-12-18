# Prediction changes when the ASR input receives noise

The waveform used for the transcript receives 5 dB SNR white noise while filtered classifier audio and video stay fixed. Percentages use all predictions as the denominator. Harmful means correct to wrong. Recovery means wrong to correct. The resulting accuracy loss equals harmful minus recovery. Rates average over two architectures, three masks and three seeds per clip. Intervals resample whole source groups 4,000 times.

## CMU-MOSEI

| Training | Harmful (%) | Recovery (%) | Total flips (%) | Accuracy loss (points) |
|---|---:|---:|---:|---:|
| base | 7.29 | 3.49 | 10.78 | 3.80 |
| zero | 7.60 | 3.52 | 11.12 | 4.08 |
| nearest | 7.32 | 3.47 | 10.79 | 3.84 |
| noise | 7.39 | 3.56 | 10.94 | 3.83 |
| filtered | 7.53 | 3.51 | 11.04 | 4.02 |
| isotropic | 7.47 | 3.54 | 11.00 | 3.93 |

- Harmful change for nearest vs base in points +0.03 [-0.20, +0.26]
- Recovery change for nearest vs base in points -0.01 [-0.21, +0.18]
- Flips change for nearest vs base in points +0.02 [-0.30, +0.33]
- Accuracy loss change for nearest vs base in points +0.04 [-0.25, +0.35]

## MELD

| Training | Harmful (%) | Recovery (%) | Total flips (%) | Accuracy loss (points) |
|---|---:|---:|---:|---:|
| base | 11.31 | 7.31 | 18.62 | 4.01 |
| zero | 11.45 | 7.45 | 18.90 | 3.99 |
| nearest | 11.26 | 7.59 | 18.85 | 3.67 |
| noise | 11.30 | 7.43 | 18.73 | 3.88 |
| filtered | 11.31 | 7.41 | 18.73 | 3.90 |
| isotropic | 11.33 | 7.38 | 18.71 | 3.95 |

- Harmful change for nearest vs base in points -0.05 [-0.56, +0.45]
- Recovery change for nearest vs base in points +0.28 [-0.09, +0.66]
- Flips change for nearest vs base in points +0.23 [-0.38, +0.85]
- Accuracy loss change for nearest vs base in points -0.33 [-0.99, +0.32]

