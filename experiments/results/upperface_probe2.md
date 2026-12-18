# Upper-face (96 vs 224 px) vs full-face probes

Subset: 11861 clips (train 7908 / test 2965); upper/lower crops from YuNet face boxes.
Mask views only change the FULL-face block; upper-face views are mask-invariant by construction.

## 7-class emotion — accuracy
| probe | clean | S1 | S2 | S3 | erase | gap clean→S1 |
|---|---:|---:|---:|---:|---:|---:|
| face_full96 | 0.3349 | 0.3089 | 0.3312 | 0.3332 | 0.3059 | +0.0260 |
| face_upper96 | 0.3484 | 0.3484 | 0.3484 | 0.3484 | 0.3484 | +0.0000 |
| face_upper224 | 0.3430 | 0.3430 | 0.3430 | 0.3430 | 0.3430 | +0.0000 |
| face_lower96 | 0.3551 | 0.3551 | 0.3551 | 0.3551 | 0.3551 | +0.0000 |
| fusion_full96 | 0.3349 | 0.3089 | 0.3312 | 0.3332 | 0.3059 | +0.0260 |
| fusion_full96+upper96 | 0.3609 | 0.3204 | 0.3497 | 0.3383 | 0.3319 | +0.0405 |
| fusion_full96+upper224 | 0.3585 | 0.3352 | 0.3524 | 0.3518 | 0.3332 | +0.0233 |

## 7-class — UAR (clean / S1)
| probe | clean UAR | S1 UAR |
|---|---:|---:|
| face_full96 | 0.2302 | 0.2183 |
| face_upper96 | 0.2383 | 0.2383 |
| face_upper224 | 0.2345 | 0.2345 |
| face_lower96 | 0.2440 | 0.2440 |
| fusion_full96 | 0.2302 | 0.2183 |
| fusion_full96+upper96 | 0.2317 | 0.2336 |
| fusion_full96+upper224 | 0.2398 | 0.2281 |

## Sentiment Acc-2 (4615 clips)
| probe | clean | S1 | S2 | S3 | erase | gap clean→S1 |
|---|---:|---:|---:|---:|---:|---:|
| sent_face_full96 | 0.5847 | 0.5889 | 0.5797 | 0.5868 | 0.5819 | -0.0043 |
| sent_face_upper224 | 0.5847 | 0.5847 | 0.5847 | 0.5847 | 0.5847 | +0.0000 |
| sent_fusion_full96 | 0.5847 | 0.5889 | 0.5797 | 0.5868 | 0.5819 | -0.0043 |
| sent_fusion_full96+upper224 | 0.5804 | 0.5634 | 0.5726 | 0.5783 | 0.5734 | +0.0170 |
