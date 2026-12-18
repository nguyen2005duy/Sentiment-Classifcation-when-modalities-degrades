# Paired ASR repair and multimodal sentiment

Eligible matches among 3,126 cached Whisper test clips. Classifiers trained on 7,660 official CMU-MOSEI training clips using 90% of source-video groups per seed.
Seeds 42, 43, 44. MELD is transfer evaluation.

Matched 255 utterances ({'CMU-MOSEI': 191, 'MELD': 64}) with repairs of type {'delete': 96, 'insert': 73, 'replace': 86}.
Each selected clip has one sentiment-cue repair and one ordinary function-word repair of the same edit type. Selection uses only reference and Whisper text.
The lexical categories are heuristics and the repairs are diagnostic oracle interventions.

The ASR and audio features both come from the low-pass-filtered condition. Video uses the cached clean or surgical-mask FER features. The same video-enabled classifier scores both views.
No reference-transcript metadata enters the models. Negative log-likelihood uses raw probabilities.

## Pooled

255 matched utterances across 190 source videos or dialogues.

| Model | Whisper Acc-2 / UAR / macro-F1 / ECE | Cue repair accuracy | Control repair accuracy | Cue vs. control accuracy gap in points (95% CI) | Cue vs. control NLL improvement (95% CI) |
|---|---:|---:|---:|---:|---:|
| Text | 0.669 ± 0.015 / 0.657 ± 0.015 / 0.656 ± 0.015 / 0.099 ± 0.014 | 0.712 | 0.682 | +3.01 [-0.65, +6.69] | +0.023 [-0.034, +0.076] |
| Text + audio | 0.668 ± 0.014 / 0.652 ± 0.014 / 0.649 ± 0.014 / 0.108 ± 0.013 | 0.695 | 0.686 | +0.92 [-2.44, +4.51] | +0.013 [-0.039, +0.064] |
| Text + audio + clean video | 0.706 ± 0.000 / 0.692 ± 0.001 / 0.692 ± 0.001 / 0.114 ± 0.005 | 0.723 | 0.695 | +2.75 [-0.38, +6.19] | +0.022 [-0.040, +0.076] |
| Text + audio + masked video | 0.676 ± 0.009 / 0.662 ± 0.009 / 0.661 ± 0.009 / 0.131 ± 0.007 | 0.702 | 0.685 | +1.70 [-1.67, +5.11] | +0.020 [-0.047, +0.078] |

| Comparison on original Whisper | Wrong→right % | Right→wrong % | Net accuracy points (95% CI) |
|---|---:|---:|---:|
| Text + audio vs. Text | 6.14 | 6.27 | -0.13 [-3.99, +3.90] |
| Text + audio + clean video vs. Text + audio | 6.27 | 2.48 | +3.79 [+0.63, +7.01] |
| Text + audio + masked video vs. Text + audio | 3.40 | 2.61 | +0.78 [-1.60, +3.18] |
| Text + audio + masked video vs. Text | 7.19 | 6.54 | +0.65 [-3.30, +4.82] |
| Text + audio + masked video vs. Text + audio + clean video | 1.70 | 4.71 | -3.01 [-5.64, -0.63] |

## CMU-MOSEI

191 matched utterances across 139 source videos or dialogues.

| Model | Whisper Acc-2 / UAR / macro-F1 / ECE | Cue repair accuracy | Control repair accuracy | Cue vs. control accuracy gap in points (95% CI) | Cue vs. control NLL improvement (95% CI) |
|---|---:|---:|---:|---:|---:|
| Text | 0.693 ± 0.008 / 0.643 ± 0.010 / 0.648 ± 0.011 / 0.087 ± 0.016 | 0.736 | 0.693 | +4.36 [+0.35, +8.60] | +0.024 [-0.046, +0.084] |
| Text + audio | 0.695 ± 0.011 / 0.637 ± 0.013 / 0.642 ± 0.014 / 0.102 ± 0.014 | 0.702 | 0.705 | -0.35 [-4.49, +3.89] | +0.020 [-0.044, +0.073] |
| Text + audio + clean video | 0.728 ± 0.000 / 0.680 ± 0.006 / 0.687 ± 0.005 / 0.120 ± 0.012 | 0.733 | 0.712 | +2.09 [-1.09, +5.26] | +0.026 [-0.055, +0.090] |
| Text + audio + masked video | 0.693 ± 0.008 / 0.642 ± 0.007 / 0.647 ± 0.008 / 0.128 ± 0.005 | 0.705 | 0.696 | +0.87 [-2.84, +4.43] | +0.025 [-0.055, +0.089] |

| Comparison on original Whisper | Wrong→right % | Right→wrong % | Net accuracy points (95% CI) |
|---|---:|---:|---:|
| Text + audio vs. Text | 5.76 | 5.58 | +0.17 [-4.32, +4.23] |
| Text + audio + clean video vs. Text + audio | 5.76 | 2.44 | +3.32 [-0.00, +6.81] |
| Text + audio + masked video vs. Text + audio | 2.44 | 2.62 | -0.17 [-2.65, +2.43] |
| Text + audio + masked video vs. Text | 5.76 | 5.76 | -0.00 [-4.30, +4.33] |
| Text + audio + masked video vs. Text + audio + clean video | 1.40 | 4.89 | -3.49 [-6.97, -0.54] |

## MELD

64 matched utterances across 51 source videos or dialogues.

| Model | Whisper Acc-2 / UAR / macro-F1 / ECE | Cue repair accuracy | Control repair accuracy | Cue vs. control accuracy gap in points (95% CI) | Cue vs. control NLL improvement (95% CI) |
|---|---:|---:|---:|---:|---:|
| Text | 0.599 ± 0.039 / 0.608 ± 0.047 / 0.563 ± 0.041 / 0.155 ± 0.016 | 0.641 | 0.651 | -1.04 [-8.46, +6.43] | +0.020 [-0.077, +0.128] |
| Text + audio | 0.589 ± 0.036 / 0.642 ± 0.043 / 0.569 ± 0.036 / 0.144 ± 0.035 | 0.677 | 0.630 | +4.69 [-2.30, +11.98] | -0.008 [-0.115, +0.102] |
| Text + audio + clean video | 0.641 ± 0.000 / 0.705 ± 0.012 / 0.622 ± 0.003 / 0.142 ± 0.016 | 0.693 | 0.646 | +4.69 [-3.23, +13.24] | +0.009 [-0.108, +0.137] |
| Text + audio + masked video | 0.625 ± 0.016 / 0.667 ± 0.028 / 0.600 ± 0.018 / 0.142 ± 0.017 | 0.693 | 0.651 | +4.17 [-3.23, +11.83] | +0.006 [-0.116, +0.133] |

| Comparison on original Whisper | Wrong→right % | Right→wrong % | Net accuracy points (95% CI) |
|---|---:|---:|---:|
| Text + audio vs. Text | 7.29 | 8.33 | -1.04 [-9.90, +7.65] |
| Text + audio + clean video vs. Text + audio | 7.81 | 2.60 | +5.21 [-1.61, +11.43] |
| Text + audio + masked video vs. Text + audio | 6.25 | 2.60 | +3.65 [-1.96, +9.14] |
| Text + audio + masked video vs. Text | 11.46 | 8.85 | +2.60 [-7.46, +13.45] |
| Text + audio + masked video vs. Text + audio + clean video | 2.60 | 4.17 | -1.56 [-6.37, +3.65] |

## Full-test comparison

This follow-up comparison was added after the matched pilot. The same seeded models score the original Whisper output for every test clip.

| Cohort | N | Clean video UAR | Masked video UAR | Masked minus clean accuracy points (95% CI) |
|---|---:|---:|---:|---:|
| Full test | 3126 | 0.696 | 0.690 | -0.82 [-1.56, -0.07] |
| Matched | 255 | 0.692 | 0.662 | -3.01 [-5.53, -0.38] |
| Remaining test clips | 2871 | 0.697 | 0.692 | -0.63 [-1.43, +0.15] |

Difference in mask penalty, matched minus remaining: -2.38 accuracy points (95% CI [-5.09, +0.37]).

Intervals resample source videos or dialogues within each table and average paired effects over seeds. Pooled intervals draw both datasets together. The selected subset describes clips with matched edits, and it is not a full-test benchmark.
These comparisons are exploratory. They measure the effects of transcript repairs and input substitutions in the model, rather than the real-world effect of putting on a mask.
