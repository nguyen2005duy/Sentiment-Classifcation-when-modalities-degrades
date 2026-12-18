# Should a second transcript be requested?

Frozen training-only thresholds target 25% of calibration inputs. Actual request rates can differ on test data. Ratio is the absolute change when muting text divided by the distance to the decision boundary. Confidence prioritizes uncertain predictions. Movement uses only the numerator. Batch controls rank a fixed set of first-pass outputs at a common budget. [Protocol](../experiments/redecode_protocol.md).

All scores are percentages averaged over six seeds and two architectures. The noisy condition averages white noise and competing speech for MOSEI and MELD. MOSI has white noise only. Intervals resample source groups and seeds 8,000 times. Request rates are simulated.

## CMU-MOSEI · 439 clips from 439 sources

| Strategy | Unperturbed UAR | Noisy UAR | Requests under noise | Noisy Δ vs never [95%] |
|---|---:|---:|---:|---:|
| never | 83.11 | 75.77 | 0.00 | +0.00 [+0.00, +0.00] |
| always | 82.87 | 77.39 | 100.00 | +1.62 [+0.32, +3.00] |
| ratio | 83.13 | 76.94 | 24.95 | +1.17 [+0.14, +2.31] |
| confidence | 82.93 | 77.32 | 29.97 | +1.55 [+0.38, +2.79] |
| movement | 83.02 | 76.11 | 23.67 | +0.34 [-0.28, +1.01] |
| random | 82.97 | 76.12 | 24.41 | +0.35 [-0.08, +0.80] |
| batch_ratio | 83.16 | 76.94 | 25.06 | +1.17 [+0.14, +2.29] |
| batch_confidence | 82.93 | 77.18 | 25.06 | +1.41 [+0.30, +2.61] |
| batch_movement | 83.01 | 76.21 | 25.06 | +0.44 [-0.23, +1.14] |
| batch_random | 83.03 | 76.16 | 25.06 | +0.39 [-0.07, +0.83] |

## MELD · 147 clips from 147 sources

| Strategy | Unperturbed UAR | Noisy UAR | Requests under noise | Noisy Δ vs never [95%] |
|---|---:|---:|---:|---:|
| never | 69.15 | 63.52 | 0.00 | +0.00 [+0.00, +0.00] |
| always | 69.96 | 65.91 | 100.00 | +2.39 [-0.04, +4.94] |
| ratio | 69.17 | 64.03 | 33.53 | +0.51 [-0.82, +1.83] |
| confidence | 69.32 | 65.43 | 49.60 | +1.91 [-0.12, +4.11] |
| movement | 69.27 | 63.82 | 27.78 | +0.30 [-0.53, +1.17] |
| random | 69.39 | 64.06 | 23.89 | +0.54 [-0.29, +1.41] |
| batch_ratio | 69.17 | 63.90 | 25.17 | +0.38 [-0.87, +1.60] |
| batch_confidence | 69.05 | 64.82 | 25.17 | +1.30 [-0.49, +3.19] |
| batch_movement | 69.17 | 63.74 | 25.17 | +0.22 [-0.55, +1.05] |
| batch_random | 69.46 | 64.07 | 25.17 | +0.55 [-0.31, +1.43] |

## CMU-MOSI · 656 clips from 31 sources

| Strategy | Unperturbed UAR | Noisy UAR | Requests under noise | Noisy Δ vs never [95%] |
|---|---:|---:|---:|---:|
| never | 81.83 | 75.97 | 0.00 | +0.00 [+0.00, +0.00] |
| always | 81.54 | 77.20 | 100.00 | +1.23 [-0.34, +2.79] |
| ratio | 81.41 | 76.46 | 30.87 | +0.49 [-0.56, +1.60] |
| confidence | 81.59 | 76.92 | 33.31 | +0.95 [-0.46, +2.42] |
| movement | 81.47 | 76.26 | 33.09 | +0.29 [-0.11, +0.71] |
| random | 81.68 | 76.50 | 24.63 | +0.53 [+0.10, +1.02] |
| batch_ratio | 81.50 | 76.38 | 25.00 | +0.41 [-0.55, +1.43] |
| batch_confidence | 81.59 | 76.71 | 25.00 | +0.74 [-0.58, +2.14] |
| batch_movement | 81.47 | 76.22 | 25.00 | +0.25 [-0.04, +0.62] |
| batch_random | 81.70 | 76.48 | 25.00 | +0.51 [+0.07, +0.98] |

[Run metrics](redecode_metrics.csv) · [Effects](redecode_effects.csv) · [Training thresholds](redecode_thresholds.csv)
