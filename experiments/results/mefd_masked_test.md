# Train on ALL v2 (near-frontal) → test on MEFD (masked)

Training clips: 30937 (all v2 near-frontal rows, no held-out)
MEFD test clips: 146 (4 emotions, all subjects masked)

## v2 sanity check (original v2 test split, unmasked)
- acc 0.5817 | UAR 0.6319 | macro-F1 0.5286

## MEFD masked test (4-class restricted decision)
- acc 0.2671 | UAR 0.2669 | macro-F1 0.2580
- full 7-class top-1 accuracy: 0.1849

## MEFD confusion matrix (rows = true, cols = predicted)
| true \ pred | happy | sad | angry | fearful |
|---|---|---|---|---|
| happy | 5 | 14 | 8 | 9 |
| sad | 5 | 13 | 9 | 9 |
| angry | 6 | 14 | 7 | 10 |
| fearful | 6 | 9 | 8 | 14 |

Note: training data faces are unmasked; MEFD faces are masked (domain shift). This is the external masked-domain test only, not a 7-class benchmark.
