# Full-scale sentiment Acc-2 (near-frontal, MOSEI+MELD sentiment labels)

Samples: 4274 (train 2694 / test 1176); views: clean/S1/S2/S3/erase.
Late-fusion stackers calibrated on clean+masked train views.

## Acc-2
| features | clean | S1 | S2 | S3 | erase | gap clean→S1 |
|---|---:|---:|---:|---:|---:|---:|
| F1_old | 0.6224 | 0.6224 | 0.6224 | 0.6241 | 0.6241 | +0.0000 |
| F2_new | 0.7066 | 0.7058 | 0.7024 | 0.7083 | 0.7015 | +0.0009 |
| F3_new+meta | 0.7279 | 0.7262 | 0.7253 | 0.7236 | 0.7296 | +0.0017 |
| F4_new+upper | 0.7083 | 0.7041 | 0.6990 | 0.7058 | 0.7032 | +0.0043 |
| F5_new+upper+meta | 0.7296 | 0.7279 | 0.7287 | 0.7279 | 0.7287 | +0.0017 |

Text-only Acc-2: TF-IDF **0.7058** vs MiniLM **0.7696**

## UAR
| features | clean | S1 | S3 |
|---|---:|---:|---:|
| F1_old | 0.6109 | 0.6111 | 0.6126 |
| F2_new | 0.7012 | 0.7004 | 0.7031 |
| F3_new+meta | 0.7114 | 0.7096 | 0.7071 |
| F4_new+upper | 0.7034 | 0.6998 | 0.7013 |
| F5_new+upper+meta | 0.7120 | 0.7100 | 0.7102 |
