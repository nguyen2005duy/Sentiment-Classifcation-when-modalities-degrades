# Key Empirical & Data-Audit Findings

For the latest binary sentiment experiments, see [How speech interference affects multimodal sentiment decisions](sentiment_summary.md).

Consolidated takeaways from Phases 1–3 (Dec 2–8, 2026) across MOSI, MOSEI, MELD, MER2023/2024, RAVDESS, MSP-Face, and MEFD.

---

## 1. Mask-Invariance Findings (7-Class Emotion)

1. **Unmitigated masks cause substantial visual degradation.**
   * On the full near-frontal set (30,581 clips), clean-only training drops from `0.450` (clean) to `0.396` (`S1`), `0.368` (`S2`), and `0.390` (`S3`), with UAR falling from `0.298` to `0.241–0.244`.
   * On full-split MOSI with `MER_ATTENTION`, clean-only training degrades MAE by `+0.391` under lower-face occlusion (95% video-cluster bootstrap CI `[+0.216, +0.567]`).
2. **Mask augmentation + paired clean/masked consistency closes the synthetic gap without hurting clean accuracy.**
   * On the 11,861-clip controlled subset (`C1`: mask augmentation + fused-embedding consistency + 224 px upper-face view), accuracy reaches **`0.4486` clean / `0.4484` S1** (gap `+0.0002`), improving over clean-only full-face (`0.4265` clean / `0.4024` S1) on *both* clean and masked views.
   * On the full 30,581-clip near-frontal set, mask augmentation (`B`) and augmentation + consistency (`C`) eliminate the clean→masked drop (`0.458 → 0.454` for `B`; `0.451 → 0.453` for `C`), with `C` achieving the highest masked UAR/macro-F1 (`0.307–0.310` UAR across `S1`–`S3`).
3. **The lower face carries more emotion signal than the upper face, but an explicit upper-face stream still helps.**
   * Unimodal face probes on 11,861 clips: `lower96` (`0.3551`) > `upper96` (`0.3484`) > `upper224` (`0.3430`) > `full96` (`0.3349`).
   * Because masks destroy the stronger lower-face cues, explicitly feeding a mask-invariant 224 px upper-face view into multimodal fusion adds **`+2.0` pts clean / `+2.2` pts S1** even before mask augmentation.
4. **Reliability-gated late fusion helps only when calibrated on both clean and masked views.**
   * Adding face confidence/entropy/margin + detector/head-pose metadata (`detection_rate`, `near_frontal_ratio`, `frontal_ratio`, `yaw`) to the late-fusion stacker yields **`~+1.0` pt across all views** (`0.3599 → 0.3690` clean; `0.3595 → 0.3707` S1; `0.3605 → 0.3713` S3).
   * Earlier clean-only calibration hurt clean accuracy; calibrating on clean + masked train views fixed the regression.

---

## 2. Sentiment Findings (Binary Acc-2 & Regression)

1. **Representation quality is the dominant lever for sentiment.**
   * Upgrading text from `TF-IDF` to frozen `MiniLM` embeddings raises text-only Acc-2 from `0.7058 → 0.7696` (on 4,274 clips) and `0.6782 → 0.7825` (on 11,778 clips).
   * Overall multimodal late-fusion Acc-2 jumps from `0.6224 → 0.7296` (+10.7 pts, 4,274 clips) and `0.6802 → 0.7727` (11,778 clips with GPU `wav2vec2-base`).
2. **Text dominates sentiment; masks barely move multimodal Acc-2.**
   * Across all sentiment stacks, clean→`S1` Acc-2 gap is `≤0.006` (and `0.000` for `text+meta`, which achieves the highest overall Acc-2 at **`0.7812`** and UAR **`0.7640`** on 11,778 clips).
   * **Important caution:** Near-zero degradation in a text-dominated model (`LMF`/`TFN` on MOSI, or late-fusion sentiment stackers) indicates **weak visual reliance**, not strong masked-face visual reasoning. Always check vision-only probes and `AT` vs. `AVT` deltas.
3. **Audio encoder takeaway:**
   * On 11,778 sentiment clips, unimodal Acc-2 is: `MiniLM` (`0.7825`) > `TF-IDF` (`0.6782`) > `log-mel` (`0.6118`) > `wav2vec2-base` (`0.5840`) > `advAudio` (`0.3924`).

---

## 3. Critical Data-Audit Findings

1. **MER2023 ↔ MER2024 Cross-Year Leakage (100% test overlap):**
   * All **1,657** MER2023 test IDs (`test1`: 411, `test2`: 412, `test3`: 834) exist verbatim inside MER2024's 5,030-clip labeled pool with 0 emotion label disagreements.
   * **Action taken:** Unified datasets v1/v2 keep **only MER2024**, map its train/val/test splits strictly to MER2023's official partitions (with a seed-42 10% validation carve from train), and exclude MER2023 from labeled manifests. Full mapping is in `unified_multimodal_emotion/metadata/duplicate_report.csv`.
2. **MEFD Is Not a Valid 7-Class Masked-FER Benchmark:**
   * MEFD labels are **emotion-elicitation conditions** (which film clip was shown to induce emotion), not per-clip facial expression annotations.
   * Our 146-clip subset (4 classes, neutral dropped) has majority baseline `0.2534`, shuffled-label control `0.2667 ± 0.0516`, and median clip length 274 s with small cinema faces (median 5.7% frame area).
   * **Consequence:** Earlier ~25% accuracy on MEFD is chance-level due to label provenance and domain mismatch, **not** evidence of occlusion failure.
3. **Class Imbalance Makes Accuracy Misleading:**
   * In 7-class emotion (especially MELD and unified sets), neutral dominates. Macro-F1 / UAR typically sits 15–20 points below accuracy (`~0.30` UAR vs `~0.45` acc). Always treat **UAR and macro-F1** as primary metrics alongside accuracy.
4. **MELD Raw Archive Quirks:**
   * 1 expected `dev` clip is missing from the official `MELD.Raw.tar.gz` archive; 141 extra/prefixed auxiliary clips lack official metadata and are excluded from the labeled manifest.
