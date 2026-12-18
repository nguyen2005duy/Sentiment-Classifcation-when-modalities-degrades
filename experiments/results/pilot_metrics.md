# Pilot unimodal / fusion results (CPU features, synthetic-mask test)

Samples: 5997 (train 3997, val 800, test 1200)
Features: text TF-IDF; audio log-mel stats; video RGB ResNet18 mean/std; Farneback flow stats; face-crop ResNet18 (clean + synthetic mask).

| model | test acc | UAR | macro F1 |
|---|---:|---:|---:|
| text | 0.4300 | 0.3398 | 0.3138 |
| text+audio | 0.4092 | 0.3056 | 0.2839 |
| text+rgb | 0.3725 | 0.2893 | 0.2622 |
| text+audio+rgb+face | 0.3617 | 0.2831 | 0.2584 |
| text+audio+rgb | 0.3600 | 0.2904 | 0.2633 |
| all | 0.3567 | 0.2763 | 0.2560 |
| text+audio+rgb+flow | 0.3483 | 0.2666 | 0.2482 |
| audio | 0.3242 | 0.2676 | 0.2395 |
| face_masked | 0.2925 | 0.2232 | 0.2067 |
| rgb | 0.2733 | 0.2370 | 0.2044 |
| face | 0.2567 | 0.1913 | 0.1833 |
| face_clean_only | 0.2567 | 0.1913 | 0.1833 |
| face_aug__maskedtest | 0.2292 | 0.1969 | 0.1745 |
| face_clean_plus_maskaug | 0.2092 | 0.1680 | 0.1552 |
| face_aug__cleantest | 0.1825 | 0.1334 | 0.1337 |
| face_clean_train__masked_test | 0.1750 | 0.1498 | 0.1344 |
| flow | 0.1492 | 0.1645 | 0.1249 |

## Face mask-invariance

| train -> test | acc | UAR | macro F1 |
|---|---:|---:|---:|
| face_masked | 0.2925 | 0.2232 | 0.2067 |
| face_clean_only | 0.2567 | 0.1913 | 0.1833 |
| face_clean_train__masked_test | 0.1750 | 0.1498 | 0.1344 |
| face_clean_plus_maskaug | 0.2092 | 0.1680 | 0.1552 |
| face_aug__cleantest | 0.1825 | 0.1334 | 0.1337 |
| face_aug__maskedtest | 0.2292 | 0.1969 | 0.1745 |
