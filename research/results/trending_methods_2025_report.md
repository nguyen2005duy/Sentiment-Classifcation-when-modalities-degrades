# 2024–2026 Trending Multimodal Methods for Masked-Face Sentiment (Class Project Comparison)

Benchmark run on RTX 4090 (`12,063` sentiment-labeled near-frontal clips: `7,660` train / `1,277` val / `3,126` test; 3-seed mean `[42, 43, 44]`; strict train-only scaling/PCA).
Source table: [../../experiments/results/sent_trending_2025_gpu.md](../../experiments/results/sent_trending_2025_gpu.md) · Script: [../../experiments/train_sent_trending_2025_gpu.py](../../experiments/train_sent_trending_2025_gpu.py).

---

## 1. Trending Methods Benchmarked

| ID | Trending Paradigm (2024–2026) | Key Idea / Reference Inspiration |
|---|---|---|
| **`T1_PromptMER`** | Missing-Modality Prompt Learning (2024–2025) | Prepends learnable condition-routed soft prompts (`clean`, `masked`, `no_text`, `no_audio`) to a shared Multimodal Transformer (cf. *Missing-Modality Prompt Learning*, arXiv:2407.05374). |
| **`T2_SparseMoE`** | Reliability-Routed Sparse Mixture-of-Experts (2024–2026) | Top-2 sparse routing over 6 specialist FFN experts conditioned on modality states + face reliability metadata, with Switch-Transformer load-balancing loss. |
| **`T3_DQF_QFormer`** | Query-Based Adaptive Fusion (WACV 2026 / Q-Former) | Learnable Sentiment Query tokens cross-attend to `[Text, Audio, FullFER, UpperMicro, Motion, Reliability]` so missing/occluded tokens are bypassed naturally (cf. *DQF*, Miyoshi et al., WACV 2026; BLIP-2 Q-Former). |
| **`T4_LatentFlowRecon`** | Conditional Rectified Flow / Latent Diffusion Reconstruction (2025) | Trains a conditional velocity field `v_θ(x_s, s | T, A, V_mask, U_micro)` via Rectified Flow Matching to transport masked visual latents back to clean visual latents in 4 Euler ODE steps (cf. *ADMC*, arXiv:2507.05624). |
| **`T5_InfoNCE_SupCon`** | CLIP-Style InfoNCE + Supervised Contrastive Alignment | Symmetric InfoNCE aligns `(Masked Visual + Upper Micro) ↔ (Text + Audio)` plus SupCon in a shared hyperspherical sentiment space. |
| **`T6_Hybrid_MoE_QFormer_Flow`** | Best-of-Trending Hybrid | Combines Rectified Flow latent reconstruction + Q-Former query cross-attention + Top-2 Sparse MoE routing. |

---

## 2. Head-to-Head Results vs. Our Multi-Task KD Champion (`M6` / `ENS_FINAL_P6`)

| Method | `full_AVT` Clean / S1 Acc-2 (`S1` UAR) | `physical_mask_full` S1 Acc-2 (Gap) | `asr_50pct_text_drop` S1 Acc-2 (`S1` UAR) | `AV_no_text` S1 Acc-2 (`S1` UAR) | `V_only_face` S1 / Dark Acc-2 (Gap) |
|---|---:|---:|---:|---:|---:|
| `T1_PromptMER` | `0.8426 / 0.8318` (`0.8325`) | `0.7776` (`+0.0178`) | `0.7427` (`0.7506`) | `0.6457` (`0.6594`) | `0.6017 / 0.6043` (`+0.0406`) |
| `T2_SparseMoE` | `0.8357 / 0.8311` (`0.8258`) | `0.7799` (**`+0.0034`**) | `0.7475` (`0.7435`) | `0.6505` (`0.6462`) | `0.5907 / 0.5897` (`+0.0247`) |
| `T3_DQF_QFormer` | `0.8424 / 0.8332` (`0.8304`) | `0.7818` (`+0.0143`) | **`0.7494`** (`0.7470`) | **`0.6573`** (`0.6542`) | `0.6146 /` **`0.6225`** (`+0.0351`) |
| `T4_LatentFlowRecon` | `0.8397 / 0.8322` (`0.8279`) | **`0.7819`** (`+0.0067`) | `0.7448` (`0.7458`) | `0.6488` (`0.6528`) | **`0.6153`** `/ 0.6092` (**`+0.0202`**) |
| `T5_InfoNCE_SupCon` | `0.8398 / 0.8329` (`0.8284`) | `0.7769` (`+0.0163`) | `0.7438` (`0.7460`) | `0.6409` (`0.6479`) | `0.6075 / 0.6052` (`+0.0300`) |
| `T6_Hybrid_MoE_QFormer_Flow` | `0.8407 /` **`0.8349`** (**`0.8351`**) | `0.7732` (`+0.0155`) | `0.7374` (`0.7457`) | `0.6421` (`0.6561`) | `0.6004 / 0.6066` (`+0.0333`) |
| `ENS_TRENDING_ALL` | **`0.8445`** `/ 0.8362` (`0.8340`) | `0.7844` (`+0.0129`) | `0.7511` (`0.7547`) | `0.6559` (`0.6635`) | `0.6141 / 0.6142` (`+0.0326`) |
| **`M6_multitask_xmodal` (w/ Clean-Teacher KD)** | `0.8428 / 0.8355` (`0.8319`) | `0.7957` (`+0.0038`) | `0.7660` (`0.7590`) | `0.6799` (`0.6681`) | **`0.6424 / 0.6409`** (`+0.0110`) |
| **`ENS_FINAL_P6` (Phase 6 Champion)** | `0.8412 / 0.8353` (`0.8318`) | **`0.7969`** (**`-0.0009`**) | **`0.7679`** (**`0.7598`**) | **`0.6815`** (**`0.6686`**) | `0.6412 /` **`0.6459`** (**`+0.0084`**) |

---

## 3. Key Insights for Your Class Presentation / Paper

1. **Highest Clean `full_AVT` Acc-2 Overall:** `ENS_TRENDING_ALL` reaches **`0.8445`**, and **`T6_Hybrid_MoE_QFormer_Flow`** achieves the **highest single-model masked `S1` UAR (`0.8351`)**.
2. **Each Trending Paradigm Solves a Different Failure Mode:**
   * **Best Mask Invariance Gap (`T2_SparseMoE`):** Lowest clean→masked drop (`+0.0034` on `physical_mask_full`, `+0.0046` on `full_AVT`) because Top-2 routing isolates masked vs. clean regimes into separate experts.
   * **Best Missing-Text Resilience (`T3_DQF_QFormer`):** Strongest standalone trending model when text is dropped (`AV_no_text` `0.6573` S1 / `0.6613` Dark), confirming WACV 2026 DQF's query cross-attention advantage.
   * **Best Masked-Face Visual Recovery (`T4_LatentFlowRecon`):** Rectified Flow Matching achieves the highest standalone `V_only` `S1` Acc-2 (`0.6153`) and tightest `V_only` gap (`+0.0202`) among trending methods by reconstructing clean visual latents in 4 ODE steps.
   * **Strongest Clean Calibration (`T1_PromptMER`):** Highest clean `full_AVT` UAR (`0.8419`), `AV_no_text` clean UAR (`0.6809`), and `V_only` clean UAR (`0.6515`), though prompts alone leave a larger clean→masked gap under partial occlusion.
3. **The Main Research Conclusion (Architecture vs. Training Objective):**
   * Modern architectures (`Q-Former`, `Sparse MoE`, `Rectified Flow`, `Prompt Learning`) excel on clean/full multimodal inputs (`0.840–0.845`), **but training objective dominates masked-face invariance**: adding **Clean-Teacher Knowledge Distillation + Multi-Task Supervision (`M6` / `ENS_FINAL_P6`)** outperforms standalone trending architectures by **+1.5 to +2.7 pts** under `physical_mask_full`, `AV_no_text`, and `V_only_face`, shrinking the clean→masked gap to near zero (`-0.0009` to `+0.0084`).
   * **Natural Future Work:** Combine **`T3_DQF_QFormer` + `T2_SparseMoE` + `T4_LatentFlowRecon`** *with* Clean-Teacher KD + Multi-Task Supervision.
