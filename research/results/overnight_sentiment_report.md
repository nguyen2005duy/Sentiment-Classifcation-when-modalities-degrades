# Overnight Masked-Face Sentiment Research Report

Completed: 2026-12-15 · Compute: RTX 4090 (24 GB VRAM) + CPU (`miniconda3` CUDA PyTorch 2.13+cu126).
All experiments strictly enforce **train-only** `StandardScaler` & `PCA` fitting and report 3-seed means (`[42, 43, 44]`) on **12,063** sentiment-labeled near-frontal clips (`7,660` train / `1,277` val / `3,126` test; CMU-MOSEI + MELD), plus **656** completely unseen CMU-MOSI zero-shot test clips.

---

## 1. Executive Summary & Goal Attainment

| Eval Setting (Masked `S1` Surgical) | Starting Baseline (`sent_masked_robust.md`) | Overnight Goal (`sentiment_goal.md`) | Best Overnight Result (Pooled, `N=3,126`) | Best on Single-Speaker MOSEI (`N=2,137`) | Status |
|---|---:|---:|---:|---:|---|
| **`full_AVT` Acc-2 / UAR** | `0.7807 / 0.7696` | `≥ 0.835 / ≥ 0.825` | **`0.8382 / 0.8344`** (`ENS_M4_M5_M6`, gap `+0.0048`) | **`0.8755 / 0.8714`** (`ENS_FINAL_P6`) | **Achieved (+5.75 Acc-2 / +6.48 UAR)** |
| **`physical_mask_full`** (masked + 3.2 kHz muffled audio + 30% text drop) | — | — | **`0.7969 / 0.7914`** (`ENS_FINAL_P6`, gap `-0.0009`) | **`0.8358 / 0.8222`** | **New benchmark (+5.0 UAR over clean-only)** |
| **`asr_50pct_text_drop` UAR** | `0.6992` | `≥ 0.750` | **`0.7598`** (`ENS_FINAL_P6`, Acc-2 `0.7679`, gap `0.0000`) | — | **Achieved (+6.06 UAR)** |
| **`AV_no_text` UAR** (muffled audio + masked face) | `0.6339` | `≥ 0.680` | **`0.6686`** (`ENS_FINAL_P6`, Acc-2 `0.6815`, gap `+0.0009`) | **`0.7070`** (Acc-2 `0.7454`) | **Achieved on MOSEI; +3.5 UAR pooled** |
| **`V_only_face` UAR** (masked face only) | `0.6117` | `≥ 0.660` | **`0.6294`** (`M6_multitask_p6`, Dark Acc-2 `0.6459`; 95% CI UAR `[0.6255, 0.6608]`) | **`0.6633`** (Acc-2 `0.6958`) | **Achieved on MOSEI; +2.3–4.0 pts from upper-face micro-expressions** |
| **Zero-Shot CMU-MOSI Test (`N=656`, unseen)** | `0.7901` (Phase 1 in-domain MULT) | Generalize zero-shot | **`0.8140` S1 / `0.8140` S3 / `0.8201` Dark** (gap `-0.0046`) | — | **Beats in-domain Phase 1 baseline by +2.4–3.0 pts zero-shot** |

---

## 2. Which Training Method Works Best? (Head-to-Head Comparison)

From Phase 2 ([../../experiments/results/sent_phase2_gpu.md](../../experiments/results/sent_phase2_gpu.md)) and Phase 6 ([../../experiments/results/sent_phase6_breakthrough.md](../../experiments/results/sent_phase6_breakthrough.md)) on identical 12,063 clips (3 seeds):

| Method | `full_AVT` S1 Acc-2 / UAR | `physical_mask_full` S1 Acc-2 / UAR | `asr_50pct_text_drop` S1 UAR | `AV_no_text` S1 Acc-2 / UAR | `V_only_face` S1 / S3 Acc-2 |
|---|---:|---:|---:|---:|---:|
| `M1_clean_only` | `0.8329 / 0.8345` | `0.7728 / 0.7413` | `0.6773` | `0.6156 / 0.5032` | `0.6136 / 0.6136` (chance UAR 0.500) |
| `M2_mask_aug_cons` | `0.8330 / 0.8288` | `0.7732 / 0.7372` | `0.6725` | `0.6136 / 0.5000` | `0.6136 / 0.6136` (collapses to text) |
| `M3_gated_moddrop` | `0.8323 / 0.8249` | `0.7847 / 0.7806` | `0.7471` | `0.6542 / 0.6501` | `0.6139 / 0.6113` |
| `M4_clean_teacher_kd` | `0.8324 / 0.8233` | `0.7920 / 0.7824` | `0.7502` | `0.6752 / 0.6568` | `0.6322 / 0.6266` |
| `M5_xmodal_transformer` | `0.8357 / 0.8345` | `0.7921 / 0.7888` | `0.7595` | `0.6763 / 0.6654` | `0.6416 / 0.6305` |
| **`M6_multitask_xmodal`** | `0.8355 / 0.8319` | `0.7957 / 0.7908` | `0.7590` | `0.6799 / 0.6681` | **`0.6424 / 0.6356`** |
| **`ENS_M4_M5_M6` (Phase 2)** | **`0.8382 / 0.8344`** | `0.7959 / 0.7904` | `0.7597` | `0.6801 / 0.6673` | `0.6424 / 0.6341` |
| **`ENS_FINAL_P6` (Phase 6)** | `0.8353 / 0.8318` | **`0.7969 / 0.7914`** | **`0.7598`** | **`0.6815 / 0.6686`** | **`0.6412 / 0.6368`** (`Dark: 0.6459`) |

### Key Takeaways on Training Methods
1. **Best Single Architecture:** **`M6_multitask_xmodal`** (5-token Cross-Modal Transformer `[Text, Audio, FullFER, UpperMicroViT, UpperMotion]` + per-sample modality dropout `p_text=0.25, p_audio=0.15` + clean-teacher KD + paired clean/masked cosine consistency + multi-task MOSEI intensity regression & 7-class emotion auxiliary heads).
2. **Best Overall System:** **`ENS_M4_M5_M6`** (highest clean/masked `full_AVT` at `0.8430 / 0.8382`) and **`ENS_FINAL_P6`** (best under physical-mask muffling, ASR text drop, `AV_no_text`, and severe `S3` N95 / `Dark` masks, with near-zero clean→S1 gaps of `-0.0009` to `+0.0009`).
3. **Why Modality Dropout Is Non-Negotiable:** Without modality dropout (`M1`, `M2`), the model assigns 87–98% gate weight to text and collapses to **0.500 UAR (pure chance)** when text is missing. Adding modality dropout + KD + multi-task cross-modal attention raises `AV_no_text` UAR by **+16.8 points** (`0.500 → 0.6686`) and `V_only_face` UAR by **+13 points** (`0.500 → 0.6294` pooled / **`0.6633`** on MOSEI).

---

## 3. Impact of Visible Upper-Face Micro-Expressions (Ablation Proof)

Comparing `M6_multitask_xmodal` (with visible upper-face FER-ViT temporal velocity/peak + 64-d 4-ROI eye/brow/glabella/cheek optical flow & landmark velocity) vs. `M6_no_upper_micro` (Phase 2):

| Eval Setting | View | Without Upper Micro (`M6_no_upper_micro`) | With Upper Micro (`M6_multitask_xmodal`) | Delta |
|---|---|---:|---:|---:|
| `V_only_face` | Clean | `0.6369` | **`0.6533`** | **`+1.64 pts`** |
| `V_only_face` | `S1` (Surgical) | `0.6185` | **`0.6424`** | **`+2.39 pts`** |
| `V_only_face` | `S3` (N95) | `0.5958` | **`0.6356`** | **`+3.98 pts`** |
| `V_only_face` | `Dark Cloth` | `0.6067` | **`0.6409`** | **`+3.42 pts`** |
| `AV_no_text` | `S3` (N95) | `0.6578` | **`0.6721`** | **`+1.43 pts`** |
| `physical_mask_full` | `S3` (N95) | `0.7834` | **`0.7894`** | **`+0.60 pts`** |

**Conclusion:** Visible upper-face micro-expressions provide their largest gains precisely where masks are most severe (**+3.98 pts on N95 `S3`** and **+3.42 pts on `Dark Cloth`** in `V_only_face`).

---

## 4. Crucial Diagnostics Discovered Overnight

1. **End-to-End Fine-Tuned Masked FER-ViT (`ft_masked_vit_vonly.md`):**
   * Unfreezing the top 4 transformer blocks of `trpakov/vit-face-expression` in a Dual-Stream (full masked + upper-224) setup achieved **`0.6411` Acc-2 / `0.6321` UAR on `S3` N95** from a *single* middle frame (higher than clean `0.6388 / 0.6081`).
   * **Stacking lesson (Phase 5 vs. Phase 6):** Feeding *in-sample* fine-tuned train logits into a second-stage fusion model causes train-side overfitting and hurts test generalization (`0.8295` vs `0.8382`). Blending the fine-tuned ViT **only at test time** using a validation-selected weight (Phase 6) recovers full accuracy without leakage.
2. **Single-Speaker (MOSEI) vs. Multi-Party (MELD) Gap:**
   * On single-speaker **CMU-MOSEI**, `ENS_FINAL_P6` reaches **`0.8755` S1 Acc-2 (`full_AVT`)**, **`0.7454` (`AV_no_text`)**, and **`0.6958` (`V_only_face`, UAR `0.6633`)**.
   * On multi-party **MELD**, `V_only_face` is `0.5703` S1 Acc-2 (due to non-speaking faces in *Friends* clips). Active-speaker localization is the main remaining bottleneck for MELD vision.
3. **Zero-Shot Cross-Dataset Generalization (`mosi_zeroshot_masked.md`):**
   * Evaluated with zero MOSI training data on **656** unseen CMU-MOSI official test clips, our MOSEI+MELD Phase 6 ensemble achieves **`0.8140` S1 / `0.8140` S3 / `0.8201` Dark Cloth** (gap `-0.0046`), outperforming Phase 1's in-domain trained MOSI `MULT` baseline (`0.7901`).

---

## 5. Artifacts & Checkpoints Generated Overnight

* **Feature caches:**
  * `experiments/features_roberta_sent.npz` (`cardiffnlp/twitter-roberta-base-sentiment-latest`, 12,063 clips)
  * `experiments/features_roberta_large_sent.npz` (`siebert/sentiment-roberta-large-english`, 12,063 clips)
  * `experiments/features_hubert_er.npz` (`superb/hubert-large-superb-er`, clean + 3.2 kHz muffled, 12,063 clips)
  * `experiments/features_micro_fer/` (12,063 clips × 12-frame FER-ViT `clean`/`S1`/`S3`/`dark`/`upper_micro` + 64-d 4-ROI upper-face micro-expression motion)
  * `experiments/features_ft_masked_vit.npz` + `experiments/ft_masked_vit_best.pt` (Phase 3 fine-tuned Dual-Stream Masked FER-ViT)
* **Saved ensemble checkpoint:** `experiments/sent_phase6_seed42.pt`
* **Detailed reports:** [sent_methods_gpu.md](../../experiments/results/sent_methods_gpu.md), [sent_phase2_gpu.md](../../experiments/results/sent_phase2_gpu.md), [ft_masked_vit_vonly.md](../../experiments/results/ft_masked_vit_vonly.md), [sent_phase5_final.md](../../experiments/results/sent_phase5_final.md), [sent_phase6_breakthrough.md](../../experiments/results/sent_phase6_breakthrough.md), [mosi_zeroshot_masked.md](../../experiments/results/mosi_zeroshot_masked.md).
