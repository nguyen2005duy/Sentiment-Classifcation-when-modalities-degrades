# Literature Synthesis & Novelty Positioning

Synthesized from [../../docs/literature_survey.md](../../docs/literature_survey.md) and [../../experiments/research_brief_masked_emotion.md](../../experiments/research_brief_masked_emotion.md).

---

## 1. Problem Framing: Three Distinct Literatures

1. **Masked / Occluded FER (image-only):** Removes mouth/nose pixels inside an otherwise available visual stream.
   * *Key datasets:* RAN occlusion subsets (FERPlus/RAF-DB/AffectNet, tiny), **MSD-E / MSD-PE** (1,960 real clean/masked 7-class images, 857 pairs — currently paused/unreleased by authors), **EmoHeVRDB** (3,556 HMD-occluded 7-class images, 69.84% EfficientNet-B0), synthetic Masked-FERPlus/RAF-DB (using RMFRD textures), **MEFD** (elicitation film clips, 4 emotions + baseline, no open 7-class protocol).
   * *Key methods:* Occlusion augmentation & Random Erasing; region attention (**RAN**, **SCAN** — best masked acc on MSD-PE at 57.29%); representation invariance via **paired contrastive / KD loss** (MSD-PE recovers ~4 pts on both clean & masked at zero extra parameter cost); flow-domain or pixel restoration.
   * *Critical MSD-E empirical lesson:* Masks cost ~20 accuracy points on 7-class image FER (`65.35 → 45.85`); naive mixed training *hurts clean accuracy* (`65.35 → 55.88`) and Grad-CAM shows models can attend to the mask itself; paired contrastive/KD shifts attention back to eyes/forehead.
2. **Missing-Modality MER (multimodal):** Assumes *whole* modalities vanish rather than partial facial occlusion.
   * *Key methods:* **ModDrop** (modality dropout), feature reconstruction (**TFR-Net**, **MMIN**, **IF-MMIN**, **CM-ARR**, **ADMC**), retrieval augmentation (**RAMER**), prompt learning for missing modalities, and **DQF** (WACV 2026, query-based incomplete-modality fusion).
   * *Closest partial-degradation work:* **AM²-EmoJE** (substitutes body language when face is uninformative) and **MIME** (ACM MM 2026, face blur/detail loss + complete modality loss).
3. **Physical-Mask Multimodal Studies (closest real-world evidence):**
   * **Bujnowski et al. (Interspeech 2023):** Real masks with V+A+ASR text (14 actors, ~400 masked / ~200 unmasked, 7 emotions). New-actor F1 unmasked→masked: V `27.0→16.3`, A `27.4→24.0`, T `43.8→40.8`, AT `42.5→41.0`, VAT `43.7→41.7`. Highlights that physical masks also degrade audio and ASR, making an `AT` baseline essential.
   * **Yang et al. (ICASSP 2022):** Surgical/fabric mask audiovisual emotion study (venue verified; full paper/code not publicly available).

---

## 2. The Novelty Gap

> **No published work found evaluates a 7-class *multimodal* (A+V+T) system under a paired masked-face protocol with spatially localized occlusion.**

Masked-FER papers are image-only; missing-modality MER papers drop entire streams. Treating a face mask as **continuous, spatially localized modality degradation** yields a clean, defensible design:
1. **Landmark-aligned synthetic mask severities (`S1`/`S2`/`S3`) + matched-area random erasing** to separate occlusion amount from mask-specific shortcuts.
2. **Explicit mask-invariant upper-face stream** (eyes/eyebrows/forehead at 224 px).
3. **Paired clean/masked consistency loss on the *fused* multimodal embedding** (extending MSD-PE's unimodal contrastive idea to multimodal fusion).
4. **Calibrated mask-aware reliability gate** using observable face confidence/entropy and detector/pose metadata.

---

## 3. Representation & Benchmark Reference Points

### Published External Reference Ceilings
* **MELD 7-class multimodal (MM-DFN Table 1):** `bc-LSTM` 59.62 acc / 57.29 w-F1; `TFN` 60.77 / 57.74; `LMF` 61.15 / 58.30; `MM-DFN` **62.49 acc / 59.46 w-F1** (sadness F1 ~20–23 while neutral F1 ~77). Anything >62% acc on MELD test warrants a leakage check.
* **CMU-MOSEI regression (MMSA official):** `MulT` 81.15 Has0 Acc-2 / 0.559 MAE; `Self-MM` 83.76 / 0.531; `CENET` 83.52 / 0.526. *(Note: Published MOSEI Acc-7 is 7-bin sentiment, NOT comparable to our 7-class emotion labels.)*
* **MER2024 winning recipe:** Frozen visual extractors (OpenFace + FERplus/MANet/VideoMAE) + openSMILE eGeMAPS/VGGish + ASR + per-modality top-n feature selection and fusion — validates frozen feature caching for CPU-constrained research.

### CPU vs. GPU Representation Ladder
* **CPU-practical (implemented):** Frozen sentence embeddings (`MiniLM`), log-mel + prosody stats, 2 FPS / 8-frame ResNet-18 RGB & face crops (full + 224 px upper), YuNet 5-point landmarks, Farneback optical flow (64×64).
* **GPU upgrades (partially started):** `wav2vec2-base` (extracted on 11.7k clips); next highest-value upgrades are **MAE-DFER** fine-tuned on face crops, **HuBERT/Whisper-large** audio, and **RAFT** optical flow.

---

## 4. Cloned Third-Party Repositories (`../third_party/`)

Cloned for inspection/adaptation (a clone is *not* a reproduced result):
* `MMSA` — LMF, TFN, MulT architectures actively adapted and run in Phase 1.
* `MERTools` — MER2024 attention architecture adapted and run on MOSI/MELD in Phase 1.
* `MMIN`, `IF-MMIN`, `TFR-Net`, `SocialMAE`, `MIME`, `MELD`, `CMU-MultimodalSDK` — cloned, not yet reproduced end-to-end.
* `MissModal` — pinned commit `83713ff9` contains only README/diagrams/requirements (no model/training source).
