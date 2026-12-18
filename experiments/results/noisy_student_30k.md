# Semi-Supervised Noisy-Student Self-Training Across All 30,581 Multi-Corpus Clips

Gold train: 7469 clips (MOSEI+MELD) | Unlabeled non-test pool: 15425 clips (MER2024+RAVDESS+MSP-Face+neutral).
High-confidence pseudo-labels added (p >= 0.8): **10441** -> Total student train: **17910 clips** (~2.4x data).
Mean over 3 seeds ([42, 43, 44]). Evaluated on 3058 held-out test clips.

## Evaluation: `full_AVT`
| Method | Clean Acc-2 (UAR) | S1 Acc-2 (UAR) | S3 Acc-2 (UAR) | Erase Acc-2 (UAR) | Gap Clean→S1 |
|---|---:|---:|---:|---:|---:|
| Supervised-Only (7.5k) | 0.8167 (0.8117) | 0.8175 (0.8126) | 0.8176 (0.8127) | 0.8161 (0.8114) | -0.0009 |
| Noisy-Student Self-Training (~20k+) | 0.8250 (0.8175) | 0.8252 (0.8181) | 0.8264 (0.8193) | 0.8260 (0.8191) | -0.0001 |

## Evaluation: `asr_50pct_text_drop`
| Method | Clean Acc-2 (UAR) | S1 Acc-2 (UAR) | S3 Acc-2 (UAR) | Erase Acc-2 (UAR) | Gap Clean→S1 |
|---|---:|---:|---:|---:|---:|
| Supervised-Only (7.5k) | 0.7158 (0.7053) | 0.7176 (0.7095) | 0.7190 (0.7110) | 0.7121 (0.7039) | -0.0017 |
| Noisy-Student Self-Training (~20k+) | 0.7229 (0.7190) | 0.7226 (0.7216) | 0.7217 (0.7208) | 0.7240 (0.7229) | +0.0003 |

## Evaluation: `AV_no_text`
| Method | Clean Acc-2 (UAR) | S1 Acc-2 (UAR) | S3 Acc-2 (UAR) | Erase Acc-2 (UAR) | Gap Clean→S1 |
|---|---:|---:|---:|---:|---:|
| Supervised-Only (7.5k) | 0.6257 (0.6108) | 0.6275 (0.6166) | 0.6297 (0.6187) | 0.6236 (0.6126) | -0.0019 |
| Noisy-Student Self-Training (~20k+) | 0.6268 (0.6274) | 0.6251 (0.6303) | 0.6248 (0.6299) | 0.6311 (0.6361) | +0.0016 |

## Evaluation: `V_only_face`
| Method | Clean Acc-2 (UAR) | S1 Acc-2 (UAR) | S3 Acc-2 (UAR) | Erase Acc-2 (UAR) | Gap Clean→S1 |
|---|---:|---:|---:|---:|---:|
| Supervised-Only (7.5k) | 0.6004 (0.5959) | 0.6030 (0.6038) | 0.6045 (0.6045) | 0.6055 (0.6069) | -0.0026 |
| Noisy-Student Self-Training (~20k+) | 0.5992 (0.6033) | 0.5868 (0.5984) | 0.5864 (0.5981) | 0.5951 (0.6055) | +0.0124 |

