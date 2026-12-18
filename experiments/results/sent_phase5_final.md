# Phase 5 Final Masked-Face Sentiment Benchmark (with End-to-End Fine-Tuned Masked FER-ViT)

Clips: 12063 (train 7660 / val 1277 / test 3126). Mean over 3 seeds ([42, 43, 44]).
Features: RoBERTa-large + RoBERTa-twitter + MiniLM | HuBERT-large-ER (clean & muffled) + wav2vec2 | Fine-Tuned Dual-Stream Masked FER-ViT + Frozen FER-ViT + Visible Upper-Face Micro-Expressions.

## Evaluation: `full_AVT`
| Method | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR | Gate (T / A / V) |
|---|---:|---:|---:|---:|---:|---:|---|
| M4_clean_teacher_kd | 0.8294 | 0.8323 | 0.8311 | 0.8333 | -0.0029 | 0.8250 / 0.8257 / 0.8264 | 0.75 / 0.01 / 0.24 |
| M5_xmodal_transformer | 0.8292 | 0.8268 | 0.8264 | 0.8259 | +0.0023 | 0.8240 / 0.8233 / 0.8233 | 0.54 / 0.09 / 0.37 |
| M6_multitask_xmodal | 0.8254 | 0.8264 | 0.8244 | 0.8252 | -0.0010 | 0.8188 / 0.8204 / 0.8189 | 0.49 / 0.09 / 0.42 |
| M7_smooth_multitask_xmodal | 0.8287 | 0.8307 | 0.8279 | 0.8301 | -0.0019 | 0.8215 / 0.8223 / 0.8202 | 0.44 / 0.10 / 0.46 |
| ENS_TOP4 | 0.8323 | 0.8295 | 0.8290 | 0.8289 | +0.0028 | 0.8265 / 0.8236 / 0.8237 | 0.55 / 0.07 / 0.37 |

*ENS_TOP4 95% Paired Bootstrap CI:* Clean Acc `[0.8228, 0.8496]`, S1 Acc `[0.8228, 0.8481]`, S1 UAR `[0.8161, 0.8434]`, Gap `[-0.0048, 0.0074]`.

## Evaluation: `physical_mask_full`
| Method | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR | Gate (T / A / V) |
|---|---:|---:|---:|---:|---:|---:|---|
| M4_clean_teacher_kd | 0.7771 | 0.7776 | 0.7745 | 0.7800 | -0.0004 | 0.7718 / 0.7682 / 0.7688 | 0.70 / 0.02 / 0.29 |
| M5_xmodal_transformer | 0.7746 | 0.7730 | 0.7696 | 0.7734 | +0.0016 | 0.7648 / 0.7655 / 0.7638 | 0.47 / 0.10 / 0.43 |
| M6_multitask_xmodal | 0.7746 | 0.7746 | 0.7728 | 0.7762 | +0.0000 | 0.7625 / 0.7630 / 0.7638 | 0.43 / 0.10 / 0.47 |
| M7_smooth_multitask_xmodal | 0.7764 | 0.7794 | 0.7750 | 0.7816 | -0.0030 | 0.7640 / 0.7643 / 0.7630 | 0.38 / 0.11 / 0.51 |
| ENS_TOP4 | 0.7784 | 0.7770 | 0.7749 | 0.7792 | +0.0014 | 0.7675 / 0.7660 / 0.7663 | 0.49 / 0.08 / 0.42 |

*ENS_TOP4 95% Paired Bootstrap CI:* Clean Acc `[0.7674, 0.7959]`, S1 Acc `[0.771, 0.7988]`, S1 UAR `[0.7585, 0.788]`, Gap `[-0.0102, 0.0051]`.

## Evaluation: `asr_50pct_text_drop`
| Method | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR | Gate (T / A / V) |
|---|---:|---:|---:|---:|---:|---:|---|
| M4_clean_teacher_kd | 0.7407 | 0.7410 | 0.7375 | 0.7429 | -0.0003 | 0.7340 / 0.7293 / 0.7303 | 0.67 / 0.02 / 0.31 |
| M5_xmodal_transformer | 0.7383 | 0.7367 | 0.7327 | 0.7386 | +0.0016 | 0.7255 / 0.7260 / 0.7246 | 0.43 / 0.11 / 0.46 |
| M6_multitask_xmodal | 0.7395 | 0.7409 | 0.7379 | 0.7443 | -0.0014 | 0.7238 / 0.7260 / 0.7266 | 0.39 / 0.11 / 0.51 |
| M7_smooth_multitask_xmodal | 0.7397 | 0.7439 | 0.7413 | 0.7480 | -0.0042 | 0.7234 / 0.7240 / 0.7257 | 0.34 / 0.12 / 0.54 |
| ENS_TOP4 | 0.7416 | 0.7425 | 0.7393 | 0.7472 | -0.0009 | 0.7275 / 0.7278 / 0.7280 | 0.45 / 0.09 / 0.45 |

*ENS_TOP4 95% Paired Bootstrap CI:* Clean Acc `[0.73, 0.7594]`, S1 Acc `[0.7342, 0.7646]`, S1 UAR `[0.7178, 0.749]`, Gap `[-0.0134, 0.0051]`.

## Evaluation: `AV_no_text`
| Method | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR | Gate (T / A / V) |
|---|---:|---:|---:|---:|---:|---:|---|
| M4_clean_teacher_kd | 0.6367 | 0.6373 | 0.6365 | 0.6425 | -0.0006 | 0.6253 / 0.6185 / 0.6258 | 0.58 / 0.03 / 0.39 |
| M5_xmodal_transformer | 0.6389 | 0.6394 | 0.6340 | 0.6459 | -0.0004 | 0.6173 / 0.6197 / 0.6204 | 0.31 / 0.14 / 0.55 |
| M6_multitask_xmodal | 0.6396 | 0.6451 | 0.6404 | 0.6527 | -0.0055 | 0.6137 / 0.6203 / 0.6214 | 0.28 / 0.13 / 0.60 |
| M7_smooth_multitask_xmodal | 0.6356 | 0.6418 | 0.6421 | 0.6514 | -0.0062 | 0.6085 / 0.6101 / 0.6182 | 0.23 / 0.15 / 0.62 |
| ENS_TOP4 | 0.6395 | 0.6438 | 0.6411 | 0.6542 | -0.0044 | 0.6163 / 0.6197 / 0.6234 | 0.35 / 0.11 / 0.54 |

*ENS_TOP4 95% Paired Bootstrap CI:* Clean Acc `[0.6238, 0.658]`, S1 Acc `[0.6276, 0.6631]`, S1 UAR `[0.6023, 0.6368]`, Gap `[-0.016, 0.0074]`.

## Evaluation: `V_only_face`
| Method | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR | Gate (T / A / V) |
|---|---:|---:|---:|---:|---:|---:|---|
| M4_clean_teacher_kd | 0.6351 | 0.6352 | 0.6357 | 0.6398 | -0.0001 | 0.6243 / 0.6175 / 0.6255 | 0.58 / 0.02 / 0.40 |
| M5_xmodal_transformer | 0.6266 | 0.6286 | 0.6210 | 0.6303 | -0.0020 | 0.6058 / 0.6090 / 0.6076 | 0.31 / 0.14 / 0.55 |
| M6_multitask_xmodal | 0.6308 | 0.6330 | 0.6284 | 0.6337 | -0.0021 | 0.6098 / 0.6128 / 0.6130 | 0.30 / 0.12 / 0.58 |
| M7_smooth_multitask_xmodal | 0.6297 | 0.6352 | 0.6284 | 0.6410 | -0.0055 | 0.6036 / 0.6036 / 0.6053 | 0.24 / 0.14 / 0.62 |
| ENS_TOP4 | 0.6297 | 0.6341 | 0.6316 | 0.6385 | -0.0045 | 0.6091 / 0.6118 / 0.6161 | 0.36 / 0.11 / 0.54 |

*ENS_TOP4 95% Paired Bootstrap CI:* Clean Acc `[0.6171, 0.651]`, S1 Acc `[0.6228, 0.6561]`, S1 UAR `[0.5964, 0.6298]`, Gap `[-0.0166, 0.0077]`.

## Per-Dataset Breakdown (`ENS_TOP4`)
| Eval Setting | Dataset | N | Clean Acc-2 | S1 Acc-2 | S1 UAR |
|---|---|---:|---:|---:|---:|
| full_AVT | CMU-MOSEI | 2137 | 0.8680 | 0.8755 | 0.8673 |
| full_AVT | MELD | 989 | 0.7695 | 0.7492 | 0.7448 |
| physical_mask_full | CMU-MOSEI | 2137 | 0.8175 | 0.8306 | 0.8083 |
| physical_mask_full | MELD | 989 | 0.7048 | 0.6855 | 0.6862 |
| AV_no_text | CMU-MOSEI | 2137 | 0.6996 | 0.7131 | 0.6645 |
| AV_no_text | MELD | 989 | 0.5147 | 0.4985 | 0.5127 |
| V_only_face | CMU-MOSEI | 2137 | 0.6898 | 0.7024 | 0.6539 |
| V_only_face | MELD | 989 | 0.5126 | 0.5005 | 0.5163 |
