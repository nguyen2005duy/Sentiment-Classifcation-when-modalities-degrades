# Phase 6 Breakthrough Masked-Face Sentiment Benchmark (Deep Unimodal Supervision + Multi-Face Reliability + Test-Time FT-ViT Blend)

Clips: 12063 (train 7660 / val 1277 / test 3126). Mean over 3 seeds ([42, 43, 44]).
Strict train-only scaling/PCA; Phase 3 Fine-Tuned Masked ViT blended ONLY at test time with validation-selected weight.

## Evaluation: `full_AVT`
| Method | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR | Gate (T / A / V) |
|---|---:|---:|---:|---:|---:|---:|---|
| M5_xmodal_p6 | 0.8374 | 0.8341 | 0.8306 | 0.8356 | +0.0033 | 0.8384 / 0.8338 / 0.8305 | 0.36 / 0.10 / 0.54 |
| M6_multitask_p6 | 0.8414 | 0.8348 | 0.8324 | 0.8374 | +0.0066 | 0.8380 / 0.8300 / 0.8288 | 0.37 / 0.11 / 0.52 |
| M8_deep_sup_xmodal | 0.8346 | 0.8335 | 0.8313 | 0.8349 | +0.0011 | 0.8327 / 0.8291 / 0.8252 | 0.38 / 0.12 / 0.50 |
| ENS_FINAL_P6 | 0.8412 | 0.8353 | 0.8325 | 0.8376 | +0.0060 | 0.8396 / 0.8318 / 0.8296 | 0.37 / 0.11 / 0.52 |

*ENS_FINAL_P6 95% Paired Bootstrap CI:* Clean Acc `[0.8298, 0.8564]`, S1 Acc `[0.8273, 0.8525]`, S1 UAR `[0.824, 0.8501]`, Gap `[-0.0026, 0.0093]`.

## Evaluation: `physical_mask_full`
| Method | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR | Gate (T / A / V) |
|---|---:|---:|---:|---:|---:|---:|---|
| M5_xmodal_p6 | 0.7940 | 0.7911 | 0.7864 | 0.7951 | +0.0029 | 0.7952 / 0.7895 / 0.7856 | 0.31 / 0.12 / 0.57 |
| M6_multitask_p6 | 0.7983 | 0.7922 | 0.7900 | 0.7951 | +0.0061 | 0.7944 / 0.7870 / 0.7863 | 0.33 / 0.13 / 0.54 |
| M8_deep_sup_xmodal | 0.7889 | 0.7901 | 0.7857 | 0.7931 | -0.0013 | 0.7861 / 0.7805 / 0.7725 | 0.33 / 0.15 / 0.52 |
| ENS_FINAL_P6 | 0.7960 | 0.7969 | 0.7924 | 0.7972 | -0.0009 | 0.7927 / 0.7914 / 0.7869 | 0.33 / 0.13 / 0.54 |

*ENS_FINAL_P6 95% Paired Bootstrap CI:* Clean Acc `[0.7844, 0.8122]`, S1 Acc `[0.7847, 0.8129]`, S1 UAR `[0.7789, 0.8081]`, Gap `[-0.0077, 0.0067]`.

## Evaluation: `asr_50pct_text_drop`
| Method | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR | Gate (T / A / V) |
|---|---:|---:|---:|---:|---:|---:|---|
| M5_xmodal_p6 | 0.7631 | 0.7618 | 0.7569 | 0.7643 | +0.0013 | 0.7637 / 0.7585 / 0.7545 | 0.28 / 0.13 / 0.59 |
| M6_multitask_p6 | 0.7700 | 0.7641 | 0.7609 | 0.7660 | +0.0059 | 0.7650 / 0.7572 / 0.7556 | 0.30 / 0.14 / 0.56 |
| M8_deep_sup_xmodal | 0.7562 | 0.7588 | 0.7536 | 0.7604 | -0.0026 | 0.7521 / 0.7439 / 0.7341 | 0.30 / 0.16 / 0.53 |
| ENS_FINAL_P6 | 0.7679 | 0.7679 | 0.7628 | 0.7682 | +0.0000 | 0.7632 / 0.7598 / 0.7550 | 0.30 / 0.15 / 0.56 |

*ENS_FINAL_P6 95% Paired Bootstrap CI:* Clean Acc `[0.7572, 0.7863]`, S1 Acc `[0.7559, 0.7841]`, S1 UAR `[0.747, 0.7767]`, Gap `[-0.0067, 0.0099]`.

## Evaluation: `AV_no_text`
| Method | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR | Gate (T / A / V) |
|---|---:|---:|---:|---:|---:|---:|---|
| M5_xmodal_p6 | 0.6761 | 0.6721 | 0.6695 | 0.6753 | +0.0039 | 0.6750 / 0.6646 / 0.6632 | 0.19 / 0.16 / 0.64 |
| M6_multitask_p6 | 0.6851 | 0.6795 | 0.6733 | 0.6826 | +0.0057 | 0.6768 / 0.6687 / 0.6645 | 0.23 / 0.17 / 0.60 |
| M8_deep_sup_xmodal | 0.6762 | 0.6715 | 0.6686 | 0.6757 | +0.0047 | 0.6686 / 0.6532 / 0.6423 | 0.23 / 0.21 / 0.56 |
| ENS_FINAL_P6 | 0.6823 | 0.6815 | 0.6768 | 0.6834 | +0.0009 | 0.6714 / 0.6686 / 0.6656 | 0.22 / 0.18 / 0.60 |

*ENS_FINAL_P6 95% Paired Bootstrap CI:* Clean Acc `[0.6705, 0.7031]`, S1 Acc `[0.6667, 0.6996]`, S1 UAR `[0.6529, 0.6862]`, Gap `[-0.0074, 0.0147]`.

## Evaluation: `V_only_face`
| Method | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR | Gate (T / A / V) |
|---|---:|---:|---:|---:|---:|---:|---|
| M5_xmodal_p6 | 0.6481 | 0.6416 | 0.6290 | 0.6421 | +0.0065 | 0.6354 / 0.6200 / 0.6086 | 0.18 / 0.15 / 0.67 |
| M6_multitask_p6 | 0.6437 | 0.6367 | 0.6290 | 0.6435 | +0.0070 | 0.6422 / 0.6294 / 0.6236 | 0.22 / 0.15 / 0.63 |
| M8_deep_sup_xmodal | 0.6462 | 0.6360 | 0.6303 | 0.6362 | +0.0102 | 0.6415 / 0.6216 / 0.6057 | 0.24 / 0.19 / 0.57 |
| ENS_FINAL_P6 | 0.6496 | 0.6412 | 0.6368 | 0.6459 | +0.0084 | 0.6416 / 0.6279 / 0.6249 | 0.22 / 0.16 / 0.62 |

*ENS_FINAL_P6 95% Paired Bootstrap CI:* Clean Acc `[0.6459, 0.6779]`, S1 Acc `[0.6379, 0.6724]`, S1 UAR `[0.6255, 0.6608]`, Gap `[-0.0064, 0.0182]`.

## Per-Dataset Breakdown (`ENS_FINAL_P6`)
| Eval Setting | Dataset | N | Clean Acc-2 | S1 Acc-2 | S1 UAR |
|---|---|---:|---:|---:|---:|
| full_AVT | CMU-MOSEI | 2137 | 0.8741 | 0.8755 | 0.8714 |
| full_AVT | MELD | 989 | 0.7786 | 0.7654 | 0.7594 |
| physical_mask_full | CMU-MOSEI | 2137 | 0.8297 | 0.8358 | 0.8222 |
| physical_mask_full | MELD | 989 | 0.7290 | 0.7179 | 0.7087 |
| AV_no_text | CMU-MOSEI | 2137 | 0.7375 | 0.7454 | 0.7070 |
| AV_no_text | MELD | 989 | 0.5784 | 0.5490 | 0.5334 |
| V_only_face | CMU-MOSEI | 2137 | 0.6883 | 0.6958 | 0.6633 |
| V_only_face | MELD | 989 | 0.6026 | 0.5703 | 0.5629 |
