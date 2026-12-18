# Paired manuscript contrasts

Differences use the saved predictions and paired source-group bootstrap intervals. UAR is shown in percentage points. Negative NLL favors the first model.

The exploratory interaction subtracts the S1-minus-clean-face difference with original audio and reference text from the same difference with filtered audio and Whisper text. A negative interaction indicates a larger mask penalty under degraded speech inputs.

## Pooled

| Contrast | Metric | Difference (95% CI) |
|---|---|---:|
| S1 face vs. face absent | UAR | +0.911 [+0.263, +1.569] |
| Clean face vs. face absent | UAR | +1.493 [+0.845, +2.118] |
| S1 vs. clean face | UAR | -0.582 [-1.084, -0.095] |
| S1 vs. clean face with original audio and reference text | UAR | -0.364 [-0.852, +0.117] |
| TMC vs. temperature scaling at S1 | NLL | +0.003 [-0.005, +0.011] |
| Extra S1 penalty with filtered audio and Whisper | UAR | -0.219 [-0.799, +0.347] |

## CMU-MOSEI

| Contrast | Metric | Difference (95% CI) |
|---|---|---:|
| S1 face vs. face absent | UAR | +1.059 [+0.137, +1.940] |
| Clean face vs. face absent | UAR | +1.599 [+0.749, +2.400] |
| S1 vs. clean face | UAR | -0.540 [-1.197, +0.093] |
| S1 vs. clean face with original audio and reference text | UAR | -0.374 [-1.063, +0.297] |
| TMC vs. temperature scaling at S1 | NLL | +0.014 [+0.005, +0.023] |
| Extra S1 penalty with filtered audio and Whisper | UAR | -0.166 [-0.957, +0.624] |

## MELD

| Contrast | Metric | Difference (95% CI) |
|---|---|---:|
| S1 face vs. face absent | UAR | -1.356 [-2.797, +0.033] |
| Clean face vs. face absent | UAR | +0.573 [-0.676, +1.847] |
| S1 vs. clean face | UAR | -1.928 [-3.119, -0.817] |
| S1 vs. clean face with original audio and reference text | UAR | -1.229 [-2.160, -0.364] |
| TMC vs. temperature scaling at S1 | NLL | -0.021 [-0.036, -0.006] |
| Extra S1 penalty with filtered audio and Whisper | UAR | -0.699 [-2.006, +0.561] |

## Cross-corpus difference in masked-video benefit

Each benefit compares S1 with absent video under fixed filtered audio and Whisper. The last column subtracts MELD benefit from CMU-MOSEI benefit in UAR points. The exploratory 95% intervals use 2,000 independent source-group draws within each corpus, paired across conditions. The mixture reuses the component models. Temperature scaling preserves argmax.

| Model | CMU-MOSEI | MELD | Difference (95% CI) |
|---|---:|---:|---:|
| Softmax | +0.51 | +0.26 | +0.25 [-1.08, +1.63] |
| TMC | +1.06 | -1.36 | +2.42 [+0.76, +4.09] |
| EF-TMC | +0.37 | -0.63 | +1.00 [-0.55, +2.59] |
| Evidential hybrid | +0.37 | -0.50 | +0.87 [-0.63, +2.48] |
