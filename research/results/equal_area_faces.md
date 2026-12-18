# Equal-area eye versus mouth occlusion

Evaluated 320 official test clips with three frozen TMC replicas reconstructed from the manuscript training recipe. Cached S1 predictions were reproduced on the matched clips (maximum absolute probability difference 1.2e-07).
The test sample was drawn before collecting predictions. The face cache contained 0 clips with no successful decode/detection; these clips are excluded from all views.
Each example uses the same frames, filtered audio and Whisper transcript in all comparisons.
Each patch covers exactly 144 × 56 pixels of the 224 × 224 aligned crop. The identical blue pleated or solid dark patch is placed at the eye midpoint or mouth midpoint. This compares two regions under controlled rectangular occlusion.
The new views use up to 3 sampled frames per clip, including their re-encoded clean baseline. The TMC classifiers use the manuscript feature pipeline, and the matched control views are test-only.
The paired intervals resample source videos or dialogues and average across seeds.

## Pooled sampled clips (320 clips, 243 source groups)

| View | Acc-2 | UAR | Macro-F1 | ECE |
|---|---:|---:|---:|---:|
| Re-encoded clean | 0.756 | 0.758 | 0.756 | 0.072 |
| Blue, mouth | 0.755 | 0.758 | 0.755 | 0.062 |
| Blue, eyes | 0.763 | 0.765 | 0.762 | 0.072 |
| Dark, mouth | 0.750 | 0.752 | 0.749 | 0.072 |
| Dark, eyes | 0.765 | 0.766 | 0.764 | 0.058 |

| Contrast | Paired UAR difference in points (95% CI) |
|---|---:|
| Mouth minus eyes, blue | -0.69 [-2.05, +0.64] |
| Mouth minus eyes, dark | -1.43 [-2.98, -0.01] |
| Mouth minus eyes, both appearances | -1.06 [-2.39, +0.17] |
| Mouth minus clean, both appearances | -0.27 [-1.48, +0.95] |
| Eyes minus clean, both appearances | +0.78 [-0.23, +1.92] |

## CMU-MOSEI (160 clips, 127 source groups)

| View | Acc-2 | UAR | Macro-F1 | ECE |
|---|---:|---:|---:|---:|
| Re-encoded clean | 0.819 | 0.832 | 0.798 | 0.073 |
| Blue, mouth | 0.823 | 0.839 | 0.803 | 0.062 |
| Blue, eyes | 0.827 | 0.846 | 0.808 | 0.064 |
| Dark, mouth | 0.819 | 0.832 | 0.798 | 0.063 |
| Dark, eyes | 0.829 | 0.846 | 0.810 | 0.073 |

| Contrast | Paired UAR difference in points (95% CI) |
|---|---:|
| Mouth minus eyes, blue | -0.72 [-2.97, +1.09] |
| Mouth minus eyes, dark | -1.38 [-3.42, +0.38] |
| Mouth minus eyes, both appearances | -1.05 [-2.90, +0.47] |
| Mouth minus clean, both appearances | +0.36 [-1.03, +1.66] |
| Eyes minus clean, both appearances | +1.41 [-0.66, +3.77] |

## MELD (160 clips, 116 source groups)

| View | Acc-2 | UAR | Macro-F1 | ECE |
|---|---:|---:|---:|---:|
| Re-encoded clean | 0.694 | 0.681 | 0.679 | 0.096 |
| Blue, mouth | 0.688 | 0.669 | 0.669 | 0.097 |
| Blue, eyes | 0.698 | 0.684 | 0.682 | 0.099 |
| Dark, mouth | 0.681 | 0.665 | 0.664 | 0.101 |
| Dark, eyes | 0.700 | 0.687 | 0.685 | 0.084 |

| Contrast | Paired UAR difference in points (95% CI) |
|---|---:|
| Mouth minus eyes, blue | -1.47 [-4.10, +1.20] |
| Mouth minus eyes, dark | -2.25 [-4.70, +0.29] |
| Mouth minus eyes, both appearances | -1.86 [-4.27, +0.52] |
| Mouth minus clean, both appearances | -1.44 [-4.01, +1.01] |
| Eyes minus clean, both appearances | +0.42 [-1.04, +1.71] |

A negative mouth-minus-eyes estimate means the mouth occlusion is more damaging. The pooled rows use a balanced-by-corpus sample before decode exclusions, rather than the original corpus proportions.
