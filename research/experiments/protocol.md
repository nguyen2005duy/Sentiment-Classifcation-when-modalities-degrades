# Standardized Experimental & Evaluation Protocol

Synthesized from [../../docs/experiment_protocol.md](../../docs/experiment_protocol.md) and [../../experiments/research_brief_masked_emotion.md](../../experiments/research_brief_masked_emotion.md). Follow these rules for all new experiments so results remain directly comparable.

---

## 1. Tasks & Primary Metrics

| Task | Target | Primary Metrics | Secondary / Comparability Metrics |
|---|---|---|---|
| **Unified 7-class Emotion** | `canonical_label_id` (`0..6`) | **UAR**, **Macro-F1** | Accuracy, Weighted-F1 (for MELD comparability), per-class recall, ECE |
| **Binary Sentiment** | MOSEI `>0/<0` + MELD pos/neg | **Acc-2**, **UAR** | Weighted-F1 |
| **MOSI / MOSEI Regression** | Continuous `[-3, 3]` | **MAE**, **Pearson r** | Acc-2 (both `>=0` and excl. exact-zero), Acc-7 |

* **Mask-invariance headline metrics:**
  * `mask_gap = metric(clean) - metric(masked)` (smaller / closer to 0 is better; target `≤ 5` pts on macro-F1/UAR).
  * `robustness_ratio = metric(masked) / metric(clean)` (target `≥ 0.90`).
* **Never** combine sentiment polarity and discrete 7-class emotion into a single leaderboard.

---

## 2. Occlusion Conditions (Paired Pixel-Level)

Masks are applied deterministically per `sample_id` **to face pixels before visual encoding**, keeping frames, audio, and transcripts identical across views.

| Condition | Definition | Role |
|---|---|---|
| `clean` | Unmodified face crop / frames | Reference |
| `S1` (surgical) | Landmark-aligned mask covering mouth & chin | Mild/standard surgical mask |
| `S2` (surgical + nose) | Covers mouth, chin, and nose bridge | Standard properly-worn mask |
| `S3` (N95-like) | Higher coverage extending toward lower eye region | Severe mask (dose-response check) |
| `erase` (random erasing) | Random rectangle with **matched occluded area** | Negative control separating occlusion *amount* from mask-specific shortcuts |
| `upper_control` / `missing_visual` | Upper-face block / zeroed visual stream | Phase 1 diagnostic controls (never reported as a face-mask result) |

---

## 3. Training Conditions

* **A (`clean-only`):** Trained strictly on clean views; evaluated on `clean`, `S1`–`S3`, `erase`.
* **B (`mask-augmented`):** Trained with clean + synthetic masked views (random severity per batch/sample).
* **C (`aug + consistency`):** `B` plus an L2/cosine consistency loss aligning the **fused multimodal embeddings** of paired clean and masked views (λ tuned on validation only).
* **D (`aug + modality dropout`):** `B` plus modality dropout (`p = 0.2–0.3`) to prevent text dominance.

---

## 4. Splits, Preprocessing & Statistical Rigor

1. **Zero leakage:** Preserve official source-video/dialogue/actor splits from `unified_multimodal_emotion_v2/metadata/{train,validation,test}.csv`. Never reshuffle clips across splits. Never pool MER2023 with MER2024.
2. **Train-only fitting:** Fit scalers, TF-IDF vocabularies, SVD, imputers, and stacker temperature/calibration strictly on `train`/`validation`.
3. **Detection failure handling:** Never silently fall back to unmasked frames when face detection fails. Record zero visual features (or blacked-out frames in rendered videos) and keep failed clips in the evaluation denominator.
4. **Uncertainty & significance:**
   * Run `≥ 3` independent training seeds for neural models (report mean ± std).
   * Compute **paired** 1,000–2,000-replicate bootstrap 95% CIs (clustered by source video where applicable) on both absolute metrics and `clean - masked` gaps.
5. **Required sanity checks:** Report unimodal `V`-only scores, `AT` vs. `AVT` deltas, per-dataset breakdowns, and the `erase` control alongside `S1`–`S3`.
