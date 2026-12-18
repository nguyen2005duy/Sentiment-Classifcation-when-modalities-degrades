# Goal: Masked-Face Sentiment Classification with Visible Upper-Face Micro-Expressions

Created: 2026-12-15 · Compute: RTX 4090 (24 GB VRAM) + CPU (`miniconda3` CUDA PyTorch 2.13+cu126).

## 1. Baseline to Beat (`sent_masked_robust.md`, 11,778 Sentiment Clips)

| Evaluation Setting | Current Best Clean Acc-2 | Current Best S1 Acc-2 | Current Best S1 UAR |
|---|---:|---:|---:|
| `full_AVT` | 0.7809 | 0.7807 | 0.7696 |
| `asr_50pct_text_drop` | 0.7023 | 0.7048 | 0.6992 |
| `AV_no_text` | 0.6354 | 0.6400 | 0.6339 |
| `V_only_face` (masked face only) | 0.6101 | 0.6194 | 0.6117 |

## 2. Quantitative Target Goals

All results strictly leak-free (train-only scaling/PCA), 3-seed mean (`[42, 43, 44]`), evaluated across realistic synthesized masks (`surgical_blue` S1, `n95_white` S3, `fabric_dark`):

1. **`full_AVT` masked (`S1`–`S3`):** **Acc-2 ≥ `0.835`** and **UAR ≥ `0.825`** with clean→masked gap **`≤ 0.005`**.
2. **`asr_50pct_text_drop` masked (`S1`):** **UAR ≥ `0.750`** (+5.1 pts over baseline).
3. **`AV_no_text` masked (`S1`):** **UAR ≥ `0.680`** (+4.6 pts over baseline).
4. **`V_only_face` masked (`S1`):** **UAR ≥ `0.660`** (+4.8 pts over baseline), proving visible upper-face micro-expressions + FER-pretrained ViT genuinely strengthen masked-face sentiment.

## 3. Core Hypothesis & Method Grid

* **Visible-part micro-expressions:** Under a mask, transient sentiment cues live in the **upper face** (brow furrow `AU4`, inner brow raise `AU1`, Duchenne eye crinkle `AU6`, lid tightening `AU7`, head nod/shake velocity). We extract 12 frames/clip and compute:
  1. **FER-pretrained ViT (`trpakov/vit-face-expression`)** on realistic synthesized masked full-face (`clean`, `surgical_blue`, `n95_white`, `fabric_dark`) AND on the **visible upper-face 224×224 crop**, pooling **mean + std + peak-delta (`max - mean`) + temporal velocity (`mean(|Δf|)`) + 7-class FER logit trajectory stats**.
  2. **Explicit upper-face micro-expression motion:** Dense Farneback optical flow magnitude/orientation histograms partitioned into 4 upper-face regions (left eye/brow, right eye/brow, glabella/forehead, upper cheeks) + head-pose/landmark velocity (`Δpitch`, `Δyaw`, `Δroll`, peak frame-diff energy).
* **Strong sentiment text encoder:** `cardiffnlp/twitter-roberta-base-sentiment-latest` (768-d embedding + 3-class sentiment logits) alongside `MiniLM` and GPU `wav2vec2-base`.
* **Training methods compared head-to-head (6 methods):**
  1. `M1_clean_only` — Gated fusion trained on clean faces only.
  2. `M2_mask_aug_cons` — Realistic mask augmentation + paired clean/masked consistency.
  3. `M3_gated_moddrop` — Text-anchored Gated Residual + modality dropout + consistency.
  4. `M4_clean_teacher_kd` — Clean-Teacher → Masked-Student KD (logits + visual/fused feature alignment) + modality dropout.
  5. `M5_xmodal_transformer` — Cross-Modal Attention Transformer over `[Text, Audio, FullFace, UpperMicroViT, UpperMicroMotion]` + modality dropout + consistency + KD.
  6. `M6_multitask_xmodal` — Multi-Task Cross-Modal Transformer jointly training **Binary Sentiment + MOSEI Intensity Regression + 7-Class Emotion auxiliary head** + KD + consistency + modality dropout.

## 4. 5-Hour Autonomous Overnight Execution Plan (Watcher: every 25 min × 12)

* **Phase 1 (in progress):** Extract visible upper-face micro-expressions + realistic masked FER-ViT (`trpakov/vit-face-expression`) across `clean`, `S1` (`surgical_blue`), `S3` (`n95_white`), `dark` (`fabric_dark`), `upper_micro` for all 12,063 sentiment clips, then run the 6-method GPU benchmark + upper-face micro-expression ablation (`sent_methods_gpu.md`).
* **Phase 2:** Extract emotion-finetuned **HuBERT-large** (`superb/hubert-large-superb-er`) audio embeddings + stronger sentiment text (`siebert/sentiment-roberta-large-english` / `deberta-v3`) on RTX 4090, then re-benchmark the top methods.
* **Phase 3:** End-to-end GPU fine-tuning of the top transformer blocks of **FER-ViT** directly on synthesized masked faces (`S1`/`S3`/`dark`) + visible upper-face crops for sentiment (targeting large `V_only` and `AV_no_text` UAR gains).
* **Phase 4:** Evaluate winning models on the **800 realistic synthesized masked + audio-muffled `.mp4` test clips** (`data/synthetic_test/v2_near_frontal_masked/`) and expand held-out evaluation to **CMU-MOSI test (686 unseen clips)**.
* **Phase 5:** Final hyperparameter/loss/ensemble sweep on the winning feature stack + consolidated overnight report (`research/results/overnight_sentiment_report.md`).
