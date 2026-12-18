# Consolidated Measured Results

All numbers below are locally measured on `dev-23` across Phases 1–3. Published paper scores are kept separate (see [../findings/literature_synthesis.md](../findings/literature_synthesis.md)).

---

## 1. Phase 3 — 7-Class Masked Emotion (Unified v2 Near-Frontal)

### 1a. Latest Deep Multimodal + Upper-224 + KD (30,581 clips: 21,600 / 2,545 / 6,436; 100% with upper-224)
*Source:* [../../experiments/results/7class_deep_masked.md](../../experiments/results/7class_deep_masked.md) · 3 seeds (42/43/44) · `MiniLM` + GPU `wav2vec2-base` + RGB/flow + full-face + `upper-224` + reliability meta · Strict train-only scaling/PCA.

| Condition | Clean Acc | S1 Acc | S2 Acc | S3 Acc | Erase Acc | Gap Clean→S1 | Clean / S1 / S3 UAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A0_clean_full` | 0.5053 | 0.4760 | 0.4802 | 0.4777 | 0.4902 | +0.0293 | 0.4041 / 0.3878 / 0.3865 |
| `B1_aug_full_up` | 0.5128 | 0.5069 | 0.5056 | 0.5064 | 0.5154 | +0.0059 | 0.4086 / 0.4075 / 0.4100 |
| `C1_cons_full_up` | 0.5193 | 0.5104 | 0.5093 | 0.5110 | 0.5211 | +0.0089 | 0.4120 / 0.4084 / 0.4113 |
| **`C2_kd_full_up`** | **0.5245** | 0.5162 | **0.5194** | 0.5175 | **0.5238** | +0.0083 | **0.4177** / 0.4075 / **0.4110** |
| **`C3_kd_moddrop_meta`** | 0.5213 | **0.5196** | 0.5169 | **0.5185** | 0.5227 | **+0.0018** | 0.4153 / **0.4126** / 0.4102 |

### 1b. Earlier Full Near-Frontal Set — Light Features (30,581 clips: train 21,600 / val 2,545 / test 6,436)
*Source:* [../../experiments/results/maskinvariant_full_report.md](../../experiments/results/maskinvariant_full_report.md) · Mean of 3 seeds · Synthetic landmark-aligned masks (`S1` surgical, `S2` surgical+nose, `S3` N95, `erase` matched-area random occlusion).
*Conditions:* `A` clean-only · `B` mask augmentation · `C` `B` + paired clean/masked consistency on fused embedding.

| Condition | Clean Acc (UAR / mF1) | S1 Acc (UAR / mF1) | S2 Acc (UAR / mF1) | S3 Acc (UAR / mF1) | Erase Acc (UAR / mF1) |
|---|---:|---:|---:|---:|---:|
| **A** (clean-only) | 0.450 (0.298 / 0.299) | 0.396 (0.243 / 0.236) | 0.368 (0.241 / 0.230) | 0.390 (0.244 / 0.236) | 0.404 (0.274 / 0.273) |
| **B** (mask aug) | **0.458** (0.307 / 0.308) | **0.454** (0.303 / 0.303) | 0.450 (0.304 / 0.304) | **0.455** (0.306 / 0.305) | **0.454** (0.302 / 0.302) |
| **C** (aug + consistency) | 0.451 (0.301 / 0.303) | 0.453 (**0.307** / **0.308**) | **0.453** (**0.308** / **0.309**) | 0.454 (**0.310** / **0.311**) | 0.452 (**0.305** / **0.305**) |

### 1b. Upper-Face 224 px Fusion + Mask Augmentation + Consistency (11,861 clips: train 7,908 / test 2,965)
*Source:* [../../experiments/results/fusion_upper_masks.md](../../experiments/results/fusion_upper_masks.md) · MLP, 2 seeds · Mask views modify only the full-face block; upper-face 224 px crop is mask-invariant by construction.

| Condition | Clean Acc | S1 Acc | S2 Acc | S3 Acc | Erase Acc | Gap Clean→S1 | Clean / S1 / S3 UAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A0** clean, full-face only | 0.4265 | 0.4024 | 0.4103 | 0.4069 | 0.3911 | +0.0241 | 0.3023 / 0.2804 / 0.2795 |
| **A1** clean, full + upper-224 | 0.4457 | 0.4239 | 0.4324 | 0.4280 | 0.4197 | +0.0218 | 0.3025 / 0.2838 / 0.2769 |
| **B1** mask-aug, full + upper-224 | 0.4467 | 0.4450 | 0.4425 | **0.4476** | **0.4459** | +0.0017 | 0.2984 / 0.2901 / **0.2991** |
| **C1** B1 + consistency | **0.4486** | **0.4484** | **0.4449** | 0.4432 | 0.4447 | **+0.0002** | 0.2981 / **0.2986** / 0.2960 |

### 1c. Earlier Pilot Comparison (5,841 clips: train 3,896 / val 782 / test 1,163)
*Source:* [../../experiments/results/mask_invariance_report.md](../../experiments/results/mask_invariance_report.md) · 3 seeds + bootstrap CIs · Adds Condition `D` (mask aug + modality dropout).

| Condition | Clean Acc | S1 Acc | S2 Acc | S3 Acc | Erase Acc |
|---|---:|---:|---:|---:|---:|
| A (clean-only) | 0.418 | 0.325 | 0.351 | 0.340 | 0.394 |
| B (mask aug) | 0.423 | 0.413 | 0.418 | 0.418 | 0.419 |
| C (B + consistency) | 0.425 | **0.431** | 0.429 | **0.438** | 0.422 |
| D (B + modality dropout) | **0.431** | 0.424 | **0.438** | 0.436 | **0.430** |

---

## 2. Phase 3 — Binary Sentiment Acc-2 Under Synthetic Masks & Real Whisper ASR (MOSEI + MELD)

### 2.0. Final 5-Seed Evidential Benchmarks (12,063 clips: 7,660 / 1,277 / 3,126)
*Sources:* [../../experiments/results/paper_5seed_real_masked_asr.md](../../experiments/results/paper_5seed_real_masked_asr.md) & [../../experiments/results/paper_push_to_limit.md](../../experiments/results/paper_push_to_limit.md) · 5 seeds (`42..46`) · Strict train-only scaling/PCA.

| Condition | Baseline 5-Seed `ENS_EVIDENTIAL_HYBRID` Acc-2 / UAR (ECE) | **Push-to-Limit (Causal MELD + ASR-Aware Train)** Acc-2 / UAR (ECE) | MOSEI / MELD Acc-2 (Push-to-Limit) |
|---|---:|---:|---:|
| Clean `AVT` | **0.8429±0.004** / 0.8416 (**0.015**) | 0.8416±0.003 / **0.8437** (0.018) | **0.8769** / **0.7786** |
| Masked `S1` (Oracle/Ctx Text) | **0.8363±0.005** / **0.8353** (**0.019**) | 0.8313±0.001 / 0.8350 (0.021) | 0.8718 / 0.7543 |
| **Real PhysicalMask `S1` (31% WER)** | 0.8101±0.005 / 0.8069 (0.038) | **0.8109±0.001 / 0.8096 (0.028)** | **0.8521** / 0.7189 |
| **Real PhysicalMask `S3` (31% WER)** | 0.8084±0.004 / 0.8047 (0.039) | **0.8085±0.001 / 0.8074 (0.030)** | — |
| **Real NoisyMask 5 dB (47% WER)** | 0.7701±0.007 / 0.7629 (0.067) | **0.7715±0.002 / 0.7658 (0.056)** | **0.8128** / 0.6764 |
| `AV_NoText_S1` (Muffled + Masked) | 0.6636±0.015 / **0.6637** (0.024) | **0.6646±0.009** / 0.6608 (**0.019**) | — |
| `V_Only_S1` (Masked Face + Upper Micro) | 0.6234±0.027 / **0.6256** (0.034) | **0.6351±0.007** / 0.6201 (**0.024**) | — |

### 2a. Earlier Gated Residual + Modality Dropout + Consistency (11,778 clips: 7,469 / 1,251 / 3,058)
*Source:* [../../experiments/results/sent_masked_robust.md](../../experiments/results/sent_masked_robust.md) · 3 seeds (42/43/44) · Strict train-only scaling/PCA · Evaluated on full `AVT` and text-degradation stress tests.

| Eval Setting | Mode | Clean Acc-2 | S1 Acc-2 | S3 Acc-2 | Gap Clean→S1 | Clean / S1 UAR | Gate (T / A / V) |
|---|---|---:|---:|---:|---:|---:|---|
| `full_AVT` | `clean_only` | 0.7746 | 0.7726 | 0.7739 | +0.0020 | 0.7664 / 0.7632 | 0.79 / 0.03 / 0.18 |
| `full_AVT` | **`mask_aug_cons`** | **0.7809** | **0.7807** | **0.7800** | **+0.0002** | **0.7739 / 0.7696** | 0.71 / 0.11 / 0.18 |
| `full_AVT` | `robust_moddrop_cons` | 0.7767 | 0.7759 | 0.7776 | +0.0008 | 0.7704 / 0.7688 | 0.64 / 0.13 / 0.23 |
| `asr_50pct_text_drop` | `clean_only` | 0.6959 | 0.6953 | 0.6964 | +0.0005 | 0.6389 / 0.6378 | 0.80 / 0.03 / 0.18 |
| `asr_50pct_text_drop` | **`robust_moddrop_cons`** | 0.7023 | 0.7048 | 0.7058 | -0.0025 | **0.6955 / 0.6992** | 0.49 / 0.20 / 0.31 |
| `AV_no_text` | `clean_only` | 0.6100 | 0.6101 | 0.6095 | -0.0001 | 0.5046 / 0.5051 | 0.80 / 0.02 / 0.18 |
| `AV_no_text` | **`robust_moddrop_cons`** | **0.6354** | **0.6400** | **0.6420** | -0.0046 | **0.6276 / 0.6339** | 0.34 / 0.27 / 0.40 |
| `V_only_face` | `clean_only` | 0.6076 | 0.6075 | 0.6075 | +0.0001 | 0.5000 / 0.4999 | 0.86 / 0.02 / 0.12 |
| `V_only_face` | **`robust_moddrop_cons`** | **0.6101** | **0.6194** | **0.6176** | -0.0093 | **0.6026 / 0.6117** | 0.33 / 0.19 / 0.48 |

### 2b. Earlier Late-Fusion Stacker with GPU `wav2vec2-base` (11,778 clips: train 7,469 / test 3,058)
*Source:* [../../experiments/results/sent_w2v.md](../../experiments/results/sent_w2v.md) · Single-modality Acc-2: `MiniLM` 0.7825 | `TF-IDF` 0.6782 | `mel` 0.6118 | `wav2vec2` 0.5840 | `advAudio` 0.3924.

| Feature Stack | Clean Acc-2 | S1 | S2 | S3 | Erase | Gap Clean→S1 | Clean / S1 / S3 UAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `F1` old (TF-IDF + mel + RGB + flow + face) | 0.6802 | 0.6740 | 0.6799 | 0.6802 | 0.6828 | +0.0062 | 0.6571 / 0.6479 / 0.6589 |
| `F6` MiniLM + advAudio + w2v + RGB + flow + face + meta | 0.7587 | 0.7574 | 0.7636 | 0.7603 | 0.7603 | +0.0013 | 0.7533 / 0.7496 / 0.7546 |
| `F7` F6 + upper-224 | 0.7564 | 0.7560 | 0.7600 | 0.7567 | 0.7610 | +0.0003 | 0.7488 / 0.7463 / 0.7490 |
| `F8` MiniLM + w2v + face + meta | 0.7727 | 0.7695 | 0.7753 | 0.7698 | 0.7724 | +0.0033 | 0.7554 / 0.7511 / 0.7533 |
| **`F9` MiniLM + meta (text-only + meta)** | **0.7812** | **0.7812** | **0.7812** | **0.7812** | **0.7812** | **0.0000** | **0.7640 / 0.7640 / 0.7640** |

### 2b. CPU-Only Sentiment Stack Progression (4,274 clips: train 2,694 / test 1,176)
*Source:* [../../experiments/results/sent_full.md](../../experiments/results/sent_full.md) · Text-only Acc-2: `TF-IDF` 0.7058 → `MiniLM` 0.7696.

| Feature Stack | Clean Acc-2 | S1 | S2 | S3 | Erase | Gap Clean→S1 | Clean UAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `F1_old` | 0.6224 | 0.6224 | 0.6224 | 0.6241 | 0.6241 | +0.0000 | 0.6109 |
| `F2_new` (MiniLM + advAudio + RGB + flow + face) | 0.7066 | 0.7058 | 0.7024 | 0.7083 | 0.7015 | +0.0009 | 0.7012 |
| `F3_new+meta` | 0.7279 | 0.7262 | 0.7253 | 0.7236 | **0.7296** | +0.0017 | 0.7114 |
| `F4_new+upper` | 0.7083 | 0.7041 | 0.6990 | 0.7058 | 0.7032 | +0.0043 | 0.7034 |
| **`F5_new+upper+meta`** | **0.7296** | **0.7279** | **0.7287** | **0.7279** | 0.7287 | +0.0017 | **0.7120** |

---

## 3. Phase 1 — Official-Split MOSI, MOSEI & MELD Baselines

*Source:* [../../results/REPORT.md](../../results/REPORT.md) · 3 seeds (42/43/44), CPU PyTorch.

### 3a. Full-Split MOSI Paired Raw-Video Spatial Occlusion (1,284 / 229 / 686)
Cached BERT text + raw-video ResNet18 face features + MFCC audio; pixel occlusion before encoding. Lower MAE is better.

| Model / Training | Clean MAE ↓ | Lower-Face MAE ↓ | Lower-Rect MAE ↓ | Upper Control ↓ | Missing Visual ↓ | Lower−Clean (95% Cluster CI) |
|---|---:|---:|---:|---:|---:|---|
| `LMF` / clean | 1.037 ± 0.023 | 1.022 ± 0.023 | 1.023 ± 0.020 | 1.002 ± 0.013 | 1.035 ± 0.032 | `-0.015 [-0.072, +0.042]` |
| `LMF` / augmented | 1.031 ± 0.017 | 1.032 ± 0.015 | 1.030 ± 0.015 | 1.031 ± 0.015 | 1.028 ± 0.017 | `+0.001 [-0.004, +0.006]` |
| `TFN` / clean | 1.034 ± 0.028 | 1.032 ± 0.057 | 1.003 ± 0.025 | 0.985 ± 0.012 | 1.040 ± 0.021 | `-0.002 [-0.077, +0.070]` |
| `MER_ATTENTION` / clean | 1.001 ± 0.034 | 1.393 ± 0.231 | 1.237 ± 0.275 | 0.971 ± 0.058 | 0.966 ± 0.011 | `+0.391 [+0.216, +0.567]` |
| **`MER_ATTENTION` / augmented** | **0.987 ± 0.015** | **0.981 ± 0.018** | **0.983 ± 0.017** | **0.981 ± 0.014** | **0.981 ± 0.013** | **`-0.006 [-0.012, -0.000]`** |

### 3b. Pre-Extracted Feature Baselines (Not Masked-Face Results)
* **MOSI MMSA BERT features (1,284/229/686):** `MULT` 0.949 MAE / 0.663 Pearson / 79.01% Acc-2; `LMF` 1.037 MAE / 74.75%; `TFN` 1.041 MAE / 74.49%.
* **MOSEI MMSA features (16,326/1,871/4,659):** `LMF` 0.610 ± 0.004 MAE / 0.686 Pearson / 81.80% Acc-2 (excl. zero).
* **MELD full-split text-only TF-IDF + LR (9,989/1,109/2,610):** Emotion 50.00% acc / 28.75% macro-F1 / 46.12% weighted-F1; Sentiment 57.55% acc / 51.26% macro-F1.
