# Training without direct acoustic information

Six seeds per architecture. Numbers are UAR and ROC AUC differences in percentage points. The 95% source-group intervals use 4,000 paired resamples for UAR and a first-order approximation with per-class placement values for AUC. Both condition on the trained models. See the [protocol](../experiments/silent_protocol.md).

## CMU-MOSEI · mean

| Method minus control | Condition | UAR | AUC | Positive rate |
|---|---|---:|---:|---:|
| silent − base | clean | -0.06 [-0.75, +0.67] | -0.07 [-0.43, +0.29] | -0.63 [-1.22, -0.09] |
| silent − base | triple | -0.33 [-1.01, +0.37] | -0.34 [-0.76, +0.06] | -0.52 [-1.15, +0.09] |
| silent − base | noise | -1.27 [-2.05, -0.48] | -1.09 [-1.65, -0.57] | -0.96 [-1.62, -0.30] |

## CMU-MOSEI · TMC

| Method minus control | Condition | UAR | AUC | Positive rate |
|---|---|---:|---:|---:|
| silent − base | clean | +0.10 [-0.74, +0.97] | +0.01 [-0.44, +0.48] | -0.42 [-1.10, +0.22] |
| silent − base | triple | -0.36 [-1.09, +0.40] | -0.27 [-0.79, +0.21] | -0.57 [-1.21, +0.04] |
| silent − base | noise | -1.28 [-2.08, -0.52] | -1.08 [-1.75, -0.47] | -0.74 [-1.40, -0.11] |

## CMU-MOSEI · Softmax

| Method minus control | Condition | UAR | AUC | Positive rate |
|---|---|---:|---:|---:|
| silent − base | clean | -0.21 [-0.89, +0.50] | -0.15 [-0.44, +0.15] | -0.84 [-1.46, -0.27] |
| silent − base | triple | -0.30 [-1.07, +0.47] | -0.41 [-0.79, -0.05] | -0.47 [-1.18, +0.25] |
| silent − base | noise | -1.25 [-2.16, -0.35] | -1.11 [-1.62, -0.62] | -1.18 [-1.94, -0.42] |

## MELD · mean

| Method minus control | Condition | UAR | AUC | Positive rate |
|---|---|---:|---:|---:|
| silent − base | clean | +0.35 [-0.52, +1.20] | +0.84 [+0.15, +1.52] | -1.88 [-2.87, -0.92] |
| silent − base | triple | +0.32 [-0.59, +1.22] | +0.95 [+0.12, +1.81] | -3.83 [-4.86, -2.83] |
| silent − base | noise | -0.27 [-1.29, +0.75] | +0.54 [-0.34, +1.43] | -4.42 [-5.51, -3.37] |

## MELD · TMC

| Method minus control | Condition | UAR | AUC | Positive rate |
|---|---|---:|---:|---:|
| silent − base | clean | +0.39 [-0.58, +1.33] | +1.29 [+0.48, +2.10] | -1.37 [-2.41, -0.33] |
| silent − base | triple | +0.08 [-0.83, +0.98] | +0.96 [+0.01, +1.88] | -3.20 [-4.18, -2.28] |
| silent − base | noise | -0.40 [-1.41, +0.58] | +0.81 [-0.08, +1.77] | -3.46 [-4.52, -2.42] |

## MELD · Softmax

| Method minus control | Condition | UAR | AUC | Positive rate |
|---|---|---:|---:|---:|
| silent − base | clean | +0.32 [-0.72, +1.31] | +0.39 [-0.22, +1.00] | -2.39 [-3.56, -1.27] |
| silent − base | triple | +0.56 [-0.53, +1.69] | +0.95 [+0.09, +1.82] | -4.47 [-5.77, -3.18] |
| silent − base | noise | -0.13 [-1.41, +1.12] | +0.27 [-0.67, +1.22] | -5.38 [-6.69, -4.12] |
