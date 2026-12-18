# Masked-Face Robust Sentiment (Gated Residual + Modality Dropout + Consistency)

Sentiment clips: 11778 (train 7469 / val 1251 / test 3058). Mean over seeds [42, 43, 44].
Strict train-only StandardScaler & PCA fitting.

## Evaluation: `full_AVT`
| Mode | Clean Acc-2 | S1 | S2 | S3 | Erase | Gap Clean→S1 | Clean / S1 UAR | Gate (T / A / V) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| clean_only | 0.7746 | 0.7726 | 0.7739 | 0.7739 | 0.7708 | +0.0020 | 0.7664 / 0.7632 | 0.79 / 0.03 / 0.18 |
| mask_aug_cons | 0.7809 | 0.7807 | 0.7817 | 0.7800 | 0.7821 | +0.0002 | 0.7739 / 0.7696 | 0.71 / 0.11 / 0.18 |
| robust_moddrop_cons | 0.7767 | 0.7759 | 0.7776 | 0.7776 | 0.7755 | +0.0008 | 0.7704 / 0.7688 | 0.64 / 0.13 / 0.23 |

## Evaluation: `asr_50pct_text_drop`
| Mode | Clean Acc-2 | S1 | S2 | S3 | Erase | Gap Clean→S1 | Clean / S1 UAR | Gate (T / A / V) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| clean_only | 0.6959 | 0.6953 | 0.6961 | 0.6964 | 0.6970 | +0.0005 | 0.6389 / 0.6378 | 0.80 / 0.03 / 0.18 |
| mask_aug_cons | 0.7059 | 0.7079 | 0.7086 | 0.7061 | 0.7090 | -0.0020 | 0.6650 / 0.6564 | 0.71 / 0.11 / 0.18 |
| robust_moddrop_cons | 0.7023 | 0.7048 | 0.7078 | 0.7058 | 0.7020 | -0.0025 | 0.6955 / 0.6992 | 0.49 / 0.20 / 0.31 |

## Evaluation: `AV_no_text`
| Mode | Clean Acc-2 | S1 | S2 | S3 | Erase | Gap Clean→S1 | Clean / S1 UAR | Gate (T / A / V) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| clean_only | 0.6100 | 0.6101 | 0.6104 | 0.6095 | 0.6149 | -0.0001 | 0.5046 / 0.5051 | 0.80 / 0.02 / 0.18 |
| mask_aug_cons | 0.6257 | 0.6239 | 0.6249 | 0.6233 | 0.6264 | +0.0017 | 0.5499 / 0.5329 | 0.71 / 0.11 / 0.18 |
| robust_moddrop_cons | 0.6354 | 0.6400 | 0.6426 | 0.6420 | 0.6383 | -0.0046 | 0.6276 / 0.6339 | 0.34 / 0.27 / 0.40 |

## Evaluation: `V_only_face`
| Mode | Clean Acc-2 | S1 | S2 | S3 | Erase | Gap Clean→S1 | Clean / S1 UAR | Gate (T / A / V) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| clean_only | 0.6076 | 0.6075 | 0.6074 | 0.6075 | 0.6077 | +0.0001 | 0.5000 / 0.4999 | 0.86 / 0.02 / 0.12 |
| mask_aug_cons | 0.6115 | 0.6081 | 0.6078 | 0.6079 | 0.6088 | +0.0034 | 0.5178 / 0.5012 | 0.69 / 0.12 / 0.19 |
| robust_moddrop_cons | 0.6101 | 0.6194 | 0.6172 | 0.6176 | 0.6148 | -0.0093 | 0.6026 / 0.6117 | 0.33 / 0.19 / 0.48 |

