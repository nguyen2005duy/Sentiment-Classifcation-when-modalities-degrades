# Does facial occlusion change predicted polarity?

Exploratory analysis on previously inspected test sets. The main contrasts hold filtered HuBERT audio and Whisper text fixed. A separate S1 control holds original audio and reference text fixed. Changes are percentage points relative to clean video unless specified. Each row averages paired changes across seeds 42–44. Summary rows give equal weight to each model and style before resampling. Intervals are unadjusted 95% percentiles of 4,000 source-group bootstrap draws, conditional on fitted models. Counts across overlapping comparisons are descriptive.

The shared correction adds the mean clean minus surgical visual embedding from 1,182 MOSEI training calibration clips to any masked embedding. The specific variant uses calibration pairs for the matching style, so S3 and dark are no longer unseen for that variant. No labels or test statistics determine the offset. Both assume a known masked input.

## CMU-MOSEI (2137 clips)

| View | Δ P(positive) | Δ positive recall | Δ negative recall | Δ UAR |
|---|---:|---:|---:|---:|
| All masks | -1.53 [-1.95, -1.10] | -1.53 [-2.15, -0.96] | +0.55 [-0.51, +1.63] | -0.49 [-1.05, +0.07] |
| Shared vs masked | -0.11 [-0.29, +0.07] | -0.18 [-0.43, +0.09] | -0.24 [-0.77, +0.32] | -0.21 [-0.49, +0.08] |
| Specific vs masked | +0.93 [+0.71, +1.15] | +0.70 [+0.36, +1.06] | -1.29 [-1.94, -0.64] | -0.29 [-0.66, +0.06] |
| s1 | -0.79 [-1.22, -0.37] | -0.90 [-1.51, -0.35] | -0.17 [-1.26, +0.92] | -0.53 [-1.11, +0.01] |
| s3 | -2.76 [-3.21, -2.31] | -2.64 [-3.39, -1.97] | +2.17 [+1.05, +3.41] | -0.24 [-0.87, +0.41] |
| dark | -1.04 [-1.53, -0.56] | -1.04 [-1.70, -0.40] | -0.35 [-1.50, +0.81] | -0.70 [-1.34, -0.08] |
| s1 with original audio and reference text | -0.73 [-1.16, -0.33] | -0.83 [-1.45, -0.23] | -0.02 [-1.15, +1.08] | -0.42 [-1.05, +0.16] |

Mean positive probability fell in 26/27 model × seed × mask cells. Positive recall fell in 24/27.

Within positive clips the probability change was -1.85 [-2.28, -1.42] and within negative clips it was -0.71 [-1.47, +0.04].

| Model and view | Acc-2 | UAR | Macro-F1 | ECE |
|---|---:|---:|---:|---:|
| Softmax clean | 0.8629 | 0.8463 | 0.8347 | 0.0584 |
| Softmax masked | 0.8524 | 0.8407 | 0.8245 | 0.0582 |
| Softmax shared | 0.8498 | 0.8378 | 0.8215 | 0.0632 |
| Softmax specific | 0.8536 | 0.8374 | 0.8244 | 0.0629 |
| TMC clean | 0.8618 | 0.8473 | 0.8342 | 0.0175 |
| TMC masked | 0.8521 | 0.8419 | 0.8246 | 0.0124 |
| TMC shared | 0.8508 | 0.8402 | 0.8230 | 0.0123 |
| TMC specific | 0.8536 | 0.8378 | 0.8245 | 0.0140 |
| EF-TMC clean | 0.8615 | 0.8450 | 0.8332 | 0.0420 |
| EF-TMC masked | 0.8532 | 0.8414 | 0.8253 | 0.0486 |
| EF-TMC shared | 0.8512 | 0.8398 | 0.8233 | 0.0512 |
| EF-TMC specific | 0.8550 | 0.8401 | 0.8264 | 0.0490 |

Equal-area TMC control on 160 clips, averaging two appearances and up to three frames. Mouth minus eyes Δ P(positive) was +0.18 [-0.66, +1.00]. Mouth minus re-encoded clean was -1.32 [-2.12, -0.56] and eyes minus re-encoded clean was -1.50 [-2.32, -0.72].

## MELD (989 clips)

| View | Δ P(positive) | Δ positive recall | Δ negative recall | Δ UAR |
|---|---:|---:|---:|---:|
| All masks | -3.53 [-4.22, -2.85] | -6.80 [-8.90, -4.78] | +2.16 [+1.06, +3.29] | -2.32 [-3.51, -1.16] |
| Shared vs masked | -0.73 [-1.04, -0.41] | -0.49 [-1.35, +0.37] | +0.71 [+0.08, +1.32] | +0.11 [-0.42, +0.63] |
| Specific vs masked | +0.62 [+0.26, +1.00] | +1.18 [+0.27, +2.15] | -0.71 [-1.44, -0.02] | +0.24 [-0.32, +0.82] |
| s1 | -2.63 [-3.35, -1.95] | -5.53 [-7.48, -3.61] | +1.12 [-0.10, +2.33] | -2.20 [-3.39, -1.07] |
| s3 | -3.90 [-4.58, -3.22] | -7.33 [-9.60, -5.11] | +2.68 [+1.62, +3.78] | -2.32 [-3.57, -1.08] |
| dark | -4.06 [-4.79, -3.33] | -7.54 [-9.88, -5.35] | +2.66 [+1.40, +3.96] | -2.44 [-3.70, -1.21] |
| s1 with original audio and reference text | -2.28 [-2.89, -1.68] | -4.20 [-5.91, -2.67] | +0.87 [-0.07, +1.85] | -1.66 [-2.61, -0.83] |

Mean positive probability fell in 27/27 model × seed × mask cells. Positive recall fell in 27/27.

Within positive clips the probability change was -6.12 [-7.34, -4.89] and within negative clips it was -1.94 [-2.62, -1.31].

| Model and view | Acc-2 | UAR | Macro-F1 | ECE |
|---|---:|---:|---:|---:|
| Softmax clean | 0.7105 | 0.7032 | 0.6985 | 0.1377 |
| Softmax masked | 0.6939 | 0.6752 | 0.6751 | 0.1498 |
| Softmax shared | 0.6979 | 0.6778 | 0.6781 | 0.1555 |
| Softmax specific | 0.6952 | 0.6783 | 0.6772 | 0.1577 |
| TMC clean | 0.7095 | 0.7021 | 0.6973 | 0.0719 |
| TMC masked | 0.6988 | 0.6813 | 0.6809 | 0.0795 |
| TMC shared | 0.7021 | 0.6827 | 0.6829 | 0.0781 |
| TMC specific | 0.6989 | 0.6839 | 0.6825 | 0.0802 |
| EF-TMC clean | 0.7064 | 0.7008 | 0.6952 | 0.1403 |
| EF-TMC masked | 0.6963 | 0.6800 | 0.6790 | 0.1512 |
| EF-TMC shared | 0.6967 | 0.6793 | 0.6786 | 0.1528 |
| EF-TMC specific | 0.6952 | 0.6815 | 0.6795 | 0.1534 |

Equal-area TMC control on 160 clips, averaging two appearances and up to three frames. Mouth minus eyes Δ P(positive) was -2.49 [-3.47, -1.60]. Mouth minus re-encoded clean was -3.87 [-5.07, -2.72] and eyes minus re-encoded clean was -1.38 [-2.31, -0.51].

The probability changes describe classifier outputs. They cannot establish underlying human sentiment or separate lost expression cues from overlay artifacts. All three models share a visual encoder. The equal-area control reuses a subset of the benchmark.

[Per-seed metrics](polarity_metrics.csv) · [Offset experiment](../experiments/paired_shift.py) · [Audit script](../experiments/polarity_audit.py)
