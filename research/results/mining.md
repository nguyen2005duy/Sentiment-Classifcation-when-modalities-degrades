# Joint-degradation training pilot

TMC, seeds 42–44. The standard model already trains on clean and combined views. All additional losses start in epoch 2. Select the top floor(batch size / 20) training examples in each batch, using the true-label probability p with dropout off. Add 0.05 times their mean negative log p(VAT) to the usual objective. The isolated score is min(p(C), p(V), p(A), p(T)) − p(VAT). The clean control uses p(C) − p(VAT). The hard control uses −p(VAT). All three compute the same views and spend the same number of additional gradient examples. The method leaves inference unchanged.

Training diagnostics across all epochs after warm-up and seeds count selections, including repeated clips.

| Ranking | Selections | Correct on clean and every single | Also wrong on VAT |
|---|---:|---:|---:|
| isolated | 9999 | 7662 | 1141 |
| clean | 9999 | 4732 | 1154 |
| hard | 9999 | 200 | 200 |

Values in percent. Changes in UAR and failure rates are percentage points with unadjusted 95% intervals from 4,000 paired source-group resamples. Seeds are averaged within clip. A joint failure is correct on C and wrong on VAT. A missed failure also passes every single. Both rates use all clips as denominator. Conditional shares use joint failures as denominator. A reduction in missed failures alone can also reflect worse isolated performance.

## CMU-MOSEI

| Ranking | Input | UAR | Macro-F1 | Acc-2 | ECE | Δ UAR vs base |
|---|---|---:|---:|---:|---:|---:|
| base | C | 87.06 | 85.69 | 88.08 | 2.56 | +0.00 [+0.00, +0.00] |
| isolated | C | 86.94 | 85.81 | 88.25 | 3.33 | -0.12 [-0.49, +0.22] |
| clean | C | 86.71 | 85.46 | 87.93 | 4.07 | -0.35 [-0.72, +0.00] |
| hard | C | 86.93 | 85.46 | 87.86 | 5.78 | -0.13 [-0.54, +0.26] |
| base | VAT | 84.19 | 82.71 | 85.52 | 1.40 | +0.00 [+0.00, +0.00] |
| isolated | VAT | 84.07 | 83.01 | 85.93 | 1.94 | -0.11 [-0.52, +0.27] |
| clean | VAT | 84.07 | 82.92 | 85.82 | 2.75 | -0.12 [-0.64, +0.34] |
| hard | VAT | 83.82 | 82.58 | 85.49 | 4.67 | -0.37 [-0.83, +0.10] |
| base | N95+AT | 84.46 | 82.30 | 84.92 | 1.27 | +0.00 [+0.00, +0.00] |
| isolated | N95+AT | 84.40 | 82.66 | 85.38 | 2.19 | -0.05 [-0.49, +0.36] |
| clean | N95+AT | 84.43 | 82.61 | 85.31 | 3.23 | -0.02 [-0.45, +0.41] |
| hard | N95+AT | 84.17 | 82.24 | 84.95 | 4.79 | -0.29 [-0.72, +0.11] |
| base | Dark+AT | 83.91 | 82.36 | 85.20 | 1.04 | +0.00 [+0.00, +0.00] |
| isolated | Dark+AT | 83.80 | 82.62 | 85.56 | 2.07 | -0.11 [-0.56, +0.32] |
| clean | Dark+AT | 83.75 | 82.60 | 85.56 | 2.86 | -0.16 [-0.65, +0.29] |
| hard | Dark+AT | 83.80 | 82.52 | 85.43 | 4.68 | -0.11 [-0.62, +0.37] |
| base | VAT+noiseASR | 79.63 | 78.28 | 81.78 | 2.54 | +0.00 [+0.00, +0.00] |
| isolated | VAT+noiseASR | 79.07 | 78.24 | 82.03 | 2.11 | -0.57 [-1.12, -0.01] |
| clean | VAT+noiseASR | 79.64 | 78.64 | 82.28 | 1.14 | +0.00 [-0.63, +0.61] |
| hard | VAT+noiseASR | 79.21 | 78.16 | 81.84 | 3.02 | -0.42 [-0.96, +0.12] |

| Ranking | Joint failures | Missed failures | Missed share | Δ missed rate vs base |
|---|---:|---:|---:|---:|
| base | 5.65 | 0.98 | 17.4 | +0.00 [+0.00, +0.00] |
| isolated | 5.43 | 0.72 | 13.2 | -0.27 [-0.49, -0.05] |
| clean | 5.29 | 1.00 | 18.9 | +0.02 [-0.24, +0.26] |
| hard | 5.65 | 0.95 | 16.9 | -0.03 [-0.28, +0.21] |

VAT UAR for isolated minus hard was +0.25 [-0.20, +0.71] points.

VAT UAR for isolated minus clean was +0.01 [-0.37, +0.41] points.

## MELD

| Ranking | Input | UAR | Macro-F1 | Acc-2 | ECE | Δ UAR vs base |
|---|---|---:|---:|---:|---:|---:|
| base | C | 75.88 | 74.87 | 75.60 | 3.58 | +0.00 [+0.00, +0.00] |
| isolated | C | 74.73 | 73.24 | 73.81 | 5.19 | -1.15 [-1.91, -0.36] |
| clean | C | 75.88 | 74.67 | 75.33 | 2.48 | +0.01 [-0.65, +0.67] |
| hard | C | 76.81 | 76.19 | 77.11 | 2.60 | +0.93 [+0.11, +1.77] |
| base | VAT | 68.28 | 68.14 | 69.77 | 7.90 | +0.00 [+0.00, +0.00] |
| isolated | VAT | 68.61 | 68.01 | 69.26 | 7.44 | +0.33 [-0.60, +1.29] |
| clean | VAT | 68.28 | 67.99 | 69.53 | 5.52 | -0.00 [-0.95, +1.02] |
| hard | VAT | 68.32 | 68.47 | 70.54 | 3.34 | +0.04 [-1.06, +1.05] |
| base | N95+AT | 68.10 | 68.10 | 69.97 | 7.87 | +0.00 [+0.00, +0.00] |
| isolated | N95+AT | 68.05 | 67.67 | 69.13 | 7.67 | -0.05 [-0.91, +0.89] |
| clean | N95+AT | 68.13 | 68.00 | 69.73 | 5.52 | +0.03 [-0.92, +0.96] |
| hard | N95+AT | 67.96 | 68.19 | 70.48 | 3.45 | -0.14 [-1.32, +1.03] |
| base | Dark+AT | 68.01 | 68.02 | 69.90 | 8.06 | +0.00 [+0.00, +0.00] |
| isolated | Dark+AT | 68.12 | 67.75 | 69.23 | 7.67 | +0.11 [-0.76, +0.99] |
| clean | Dark+AT | 68.37 | 68.25 | 69.97 | 5.40 | +0.36 [-0.60, +1.42] |
| hard | Dark+AT | 67.84 | 68.05 | 70.27 | 4.06 | -0.16 [-1.29, +0.92] |
| base | VAT+noiseASR | 64.52 | 64.22 | 65.72 | 11.22 | +0.00 [+0.00, +0.00] |
| isolated | VAT+noiseASR | 64.36 | 63.57 | 64.68 | 11.02 | -0.16 [-1.02, +0.70] |
| clean | VAT+noiseASR | 64.91 | 64.44 | 65.79 | 8.77 | +0.40 [-0.47, +1.25] |
| hard | VAT+noiseASR | 64.65 | 64.63 | 66.63 | 6.22 | +0.13 [-0.91, +1.18] |

| Ranking | Joint failures | Missed failures | Missed share | Δ missed rate vs base |
|---|---:|---:|---:|---:|
| base | 13.04 | 2.46 | 18.9 | +0.00 [+0.00, +0.00] |
| isolated | 11.93 | 1.92 | 16.1 | -0.54 [-1.11, +0.03] |
| clean | 12.81 | 2.36 | 18.4 | -0.10 [-0.73, +0.49] |
| hard | 13.31 | 2.29 | 17.2 | -0.17 [-0.81, +0.41] |

VAT UAR for isolated minus hard was +0.29 [-0.96, +1.59] points.

VAT UAR for isolated minus clean was +0.33 [-0.63, +1.33] points.

