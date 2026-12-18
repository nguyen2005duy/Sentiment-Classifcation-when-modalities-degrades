# Mask-invariant training on full near-frontal set (synthetic mask augmentation)

Clips: 30581 (train 21600 / val 2545 / test 6436); with face crops: 30581
Synthetic masks: S1 surgical, S2 surgical+nose, S3 N95-like, erase = matched-area random occlusion.
Conditions: A clean-only; B mask augmentation; C B + clean/masked consistency (fused embedding).

## v2 test (unmasked faces) — accuracy by condition × view
| cond | clean | S1 | S2 | S3 | erase |
|---|---:|---:|---:|---:|---:|
| A | 0.450 | 0.396 | 0.368 | 0.390 | 0.404 |
| B | 0.458 | 0.454 | 0.450 | 0.455 | 0.454 |
| C | 0.451 | 0.453 | 0.453 | 0.454 | 0.452 |

## Full metrics (acc / UAR / macro-F1), mean of 3 seeds

### Condition A
| view | acc | UAR | macro-F1 |
|---|---:|---:|---:|
| clean | 0.450 | 0.298 | 0.299 |
| s1 | 0.396 | 0.243 | 0.236 |
| s2 | 0.368 | 0.241 | 0.230 |
| s3 | 0.390 | 0.244 | 0.236 |
| erase | 0.404 | 0.274 | 0.273 |

### Condition B
| view | acc | UAR | macro-F1 |
|---|---:|---:|---:|
| clean | 0.458 | 0.307 | 0.308 |
| s1 | 0.454 | 0.303 | 0.303 |
| s2 | 0.450 | 0.304 | 0.304 |
| s3 | 0.455 | 0.306 | 0.305 |
| erase | 0.454 | 0.302 | 0.302 |

### Condition C
| view | acc | UAR | macro-F1 |
|---|---:|---:|---:|
| clean | 0.451 | 0.301 | 0.303 |
| s1 | 0.453 | 0.307 | 0.308 |
| s2 | 0.453 | 0.308 | 0.309 |
| s3 | 0.454 | 0.310 | 0.311 |
| erase | 0.452 | 0.305 | 0.305 |

## MEFD external masked test (condition C, no face features)
- 4-class acc 0.253 | UAR 0.257 | macro-F1 0.113 | 7-class top-1 0.137
