# Fusion with upper-face view + mask augmentation + consistency

Subset: 11861 clips (train 7908 / test 2965)
A0 clean/full-only; A1 clean/full+upper224; B1 mask-aug/full+upper224; C1 B1 + consistency.
Mask views swap the full-face block; upper-face view is unchanged (mask-invariant).

## Accuracy
| cond | clean | S1 | S2 | S3 | erase | gap clean→S1 | gap clean→S3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 | 0.4265 | 0.4024 | 0.4103 | 0.4069 | 0.3911 | +0.0241 | +0.0196 |
| A1 | 0.4457 | 0.4239 | 0.4324 | 0.4280 | 0.4197 | +0.0218 | +0.0177 |
| B1 | 0.4467 | 0.4450 | 0.4425 | 0.4476 | 0.4459 | +0.0017 | -0.0008 |
| C1 | 0.4486 | 0.4484 | 0.4449 | 0.4432 | 0.4447 | +0.0002 | +0.0054 |

## UAR
| cond | clean | S1 | S3 |
|---|---:|---:|---:|
| A0 | 0.3023 | 0.2804 | 0.2795 |
| A1 | 0.3025 | 0.2838 | 0.2769 |
| B1 | 0.2984 | 0.2901 | 0.2991 |
| C1 | 0.2981 | 0.2986 | 0.2960 |
