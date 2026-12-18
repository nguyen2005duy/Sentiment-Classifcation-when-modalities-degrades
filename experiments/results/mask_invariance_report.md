# Mask-invariance experiment (phase 2)

Pilot clips: 5841 | train 3896 | val 782 | test 1163
Features: text SVD(256), audio stats, RGB ResNet18, Farneback flow, face ResNet18 (landmark-aligned mask severities + random-erase control).
Conditions: A=clean-only; B=mask augmentation; C=B+paired clean/masked consistency on fused embedding; D=B+modality dropout.
Views: clean / S1 (surgical mask) / S2 (surgical+nose) / S3 (N95-like) / erase (random rectangle, matched area).

## Test accuracy by condition x view (mean over 3 seeds)

| condition | clean | S1 | S2 | S3 | erase |
|---|---:|---:|---:|---:|---:|
| A | 0.418 | 0.325 | 0.351 | 0.340 | 0.394 |
| B | 0.423 | 0.413 | 0.418 | 0.418 | 0.419 |
| C | 0.425 | 0.431 | 0.429 | 0.438 | 0.422 |
| D | 0.431 | 0.424 | 0.438 | 0.436 | 0.430 |

## Full metrics (acc/UAR/macro-F1) with bootstrap CIs


### Condition A

| view | acc | UAR | macro-F1 | gap vs clean (acc) |
|---|---:|---:|---:|---:|
| clean | 0.418 [0.370,0.428] | 0.253 | 0.252 | +0.000 |
| s1 | 0.325 [0.281,0.335] | 0.249 | 0.232 | +0.091 |
| s2 | 0.351 [0.300,0.357] | 0.252 | 0.241 | +0.070 |
| s3 | 0.340 [0.286,0.340] | 0.261 | 0.246 | +0.087 |
| erase | 0.394 [0.335,0.394] | 0.265 | 0.262 | +0.034 |

### Condition B

| view | acc | UAR | macro-F1 | gap vs clean (acc) |
|---|---:|---:|---:|---:|
| clean | 0.423 [0.387,0.448] | 0.248 | 0.247 | +0.000 |
| s1 | 0.413 [0.392,0.448] | 0.244 | 0.242 | -0.001 |
| s2 | 0.418 [0.398,0.454] | 0.248 | 0.246 | -0.008 |
| s3 | 0.418 [0.393,0.451] | 0.247 | 0.245 | -0.003 |
| erase | 0.419 [0.398,0.454] | 0.249 | 0.247 | -0.006 |

### Condition C

| view | acc | UAR | macro-F1 | gap vs clean (acc) |
|---|---:|---:|---:|---:|
| clean | 0.425 [0.401,0.459] | 0.248 | 0.248 | +0.000 |
| s1 | 0.431 [0.404,0.463] | 0.247 | 0.246 | -0.003 |
| s2 | 0.429 [0.402,0.458] | 0.247 | 0.244 | +0.000 |
| s3 | 0.438 [0.412,0.469] | 0.251 | 0.249 | -0.012 |
| erase | 0.422 [0.402,0.458] | 0.245 | 0.243 | +0.000 |

### Condition D

| view | acc | UAR | macro-F1 | gap vs clean (acc) |
|---|---:|---:|---:|---:|
| clean | 0.431 [0.407,0.464] | 0.257 | 0.256 | +0.000 |
| s1 | 0.424 [0.408,0.462] | 0.259 | 0.258 | +0.002 |
| s2 | 0.438 [0.408,0.466] | 0.272 | 0.269 | -0.002 |
| s3 | 0.436 [0.411,0.467] | 0.268 | 0.266 | -0.003 |
| erase | 0.430 [0.399,0.454] | 0.257 | 0.255 | +0.008 |

## Headline

- Clean->S1 accuracy gap: condition B -0.001, condition C -0.003 (less negative = better invariance)
- Dose-response check: B gaps clean->S1 -0.001, S2 -0.008, S3 -0.003
