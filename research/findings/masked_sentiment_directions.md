# Research Directions: Making Sentiment Classification Truly Robust on Masked Faces

**Diagnosis of current bottleneck (from `sent_w2v.md`):**
On 11,778 near-frontal sentiment clips, `MiniLM` text+meta (`F9`) reaches **0.7812 Acc-2**, while adding audio + face features (`F8`: `0.7727`, `F6`: `0.7587`) slightly *hurts* clean and masked Acc-2. Meanwhile, unimodal ResNet18 face sentiment sits at **0.5847**. This exposes two root causes:
1. **Text dominance hides visual fragility:** When human transcripts are clean and complete, a linear stacker does best by ignoring a noisy visual probe — which fails in real-world masked speech where transcripts are noisy (ASR errors), short, sarcastic, or missing.
2. **ImageNet ResNet18 is blind to upper-face affective cues:** Under a mask, sentiment shifts from the mouth to the **eyes, eyebrows, gaze, and head motion** — fine-grained facial action units that generic ImageNet weights barely encode.

Below are **6 concrete research directions**, ordered from immediate/highest-leverage to publication-grade.

---

## Direction 1 — Fix Evaluation First: Stress-Test Beyond Clean Transcripts

If you only evaluate Acc-2 on clean human transcripts, any text-only model looks "100% mask-invariant." To measure *true* masked-face sentiment robustness, evaluate every model on a 4-tier diagnostic grid:
1. **Full `AVT` (clean transcripts)** — standard benchmark comparability.
2. **Simulated ASR / masked-speech text degradation** — drop 30–50% of transcripts (or inject Whisper ASR transcripts on muffled audio) to reflect real physical-mask conditions (Bujnowski et al., Interspeech 2023).
3. **`AV`-only (no text)** — measures whether masked face + prosody can carry sentiment when speech-to-text fails or utterances are non-verbal ("uh-huh", laughter, sighs).
4. **`V`-only (face-only) + `S1`/`S2`/`S3`/`erase` dose-response** — proves the visual encoder itself actually improved on masked faces.

*Status:* Implemented in `experiments/train_sent_masked_robust.py`.

---

## Direction 2 — Replace ImageNet Face Embeddings with Upper-Face Affective Signals (Highest Visual ROI)

Under a surgical/N95 mask, sentiment polarity is concentrated in specific **upper-face FACS Action Units** and head kinematics:
* **Positive sentiment (Duchenne smile):** `AU6` (cheek raiser / crow's feet) + `AU12` residual cheek lift + head nodding.
* **Negative sentiment:** `AU4` (brow lowerer/furrow), `AU1` (inner brow raise in sadness/fear), `AU7` (lid tightener), `AU9` (nose wrinkler in disgust — visible under `S1`, occluded under `S2`/`S3`).

**Concrete upgrades (CPU-feasible → GPU):**
1. **MediaPipe 478-landmark geometric blendshapes / AU proxies (CPU-fast!):** We already run MediaPipe Face Landmarker for head orientation. Extracting **52 ARKit face blendshapes** (`eyeSquintLeft/Right`, `browDownLeft/Right`, `browInnerUp`, `cheekSquintLeft/Right`) + **head-pose velocity** (nodding/shaking `Δpitch`, `Δyaw`) gives an explicit, lighting-invariant, **mask-invariant** upper-face sentiment vector at near-zero compute cost.
2. **FER-pretrained visual backbone on upper-face crops (GPU):** Replace frozen ImageNet ResNet-18 with an **AffectNet / RAF-DB pretrained ViT / HSEmotion (EfficientNet-B2) / MAE-DFER** encoder fine-tuned on clean + `S1`–`S3` masked face crops. Expect unimodal face Acc-2 to jump from ~0.58 toward 0.66–0.72.
3. **Explicit eye-region + brow-region multi-crop attention (RAN/SCAN style):** Instead of a single 50% top-half crop, extract dedicated **left-eye/brow**, **right-eye/brow**, and **forehead/glabella** patches weighted by learned attention.

---

## Direction 3 — Text-Anchored Gated Residual Fusion + Modality Dropout

Naive concatenation or unweighted late-fusion stacking lets a 0.58-acc face probe drag down a 0.78-acc text probe.
* **Architecture:** Use a **gated residual / attention fusion** block (`z = w_t z_t + w_a z_a + w_v z_v`) conditioned on observable reliability signals (`face_detection_rate`, `yaw`, `visible_face_fraction`, `transcript_length`, and per-modality predictive entropy).
* **Training recipe:**
  * **Per-sample modality dropout** (`p_text = 0.25`, `p_audio = 0.15`): forces the visual and audio encoders to learn discriminative sentiment features instead of free-riding on text.
  * **Paired clean/masked consistency loss** on both the *visual* embedding (`z_v(masked) ≈ z_v(clean)`) and the *fused* embedding (`z_f(masked) ≈ z_f(clean)`).
  * **Clean-teacher → masked-student KD:** Train a teacher on clean full-face + audio + text, and distill its logits/embeddings into a student receiving masked faces.
* **Cross-modal contradiction handling:** Add a lightweight **cross-modal bilinear / self-attention layer** (2–4 tokens: `[T, A, V_full, V_upper]`) so the model can detect **sarcasm / tonal contradiction** (positive words + furrowed brow + flat/angry prosody → negative sentiment), which linear stackers cannot represent.

*Status:* Gated residual + modality dropout + consistency baseline implemented in `experiments/train_sent_masked_robust.py`.

---

## Direction 4 — Simulate Physical Mask Acoustics & ASR Noise (Multimodal Realism)

Real face masks do not only occlude pixels — they **attenuate speech frequencies above 2–4 kHz by 3–12 dB** (surgical vs. N95) and degrade ASR transcripts.
* **Acoustic mask augmentation:** Apply a low-pass filter (cutoff 2.5–4 kHz, 6–12 dB/oct rolloff) to training/test waveforms before `wav2vec2` / `HuBERT` / `openSMILE eGeMAPS` extraction.
* **ASR-noise augmentation:** Generate transcripts with **Whisper** on both clean and low-pass-filtered audio, and train/evaluate sentiment on *ASR transcripts* alongside provider ground-truth transcripts.
* **Why this matters:** Models trained with acoustic+ASR mask augmentation will show a genuine, defensible advantage for multimodal `AVT` over text-only `T` under realistic physical-mask conditions.

---

## Direction 5 — Stronger Audio & Text Representations + Temporal Dynamics

1. **Temporal sequence modeling (instead of clip-level mean/std):** Sentiment cues (a brief eye-roll, brow furrow, or sarcastic pitch rise) are localized in time. Replacing mean/std pooling with a 2-layer **temporal attention pooler** or **MulT** over 2 FPS frame features + `wav2vec2` frame states preserves micro-expressions.
2. **Stronger frozen encoders:**
   * **Text:** Upgrade `MiniLM` (384-d) → **`DeBERTa-v3-base`** or **`RoBERTa-large`** (or fine-tune LoRA on sentiment) + include utterance context (previous 1–2 turns in MELD dialogues).
   * **Audio:** Combine **`wav2vec2-large-robust`** / **`HuBERT-large`** (emotion-finetuned, e.g., `superb/hubert-large-superb-er`) with **openSMILE eGeMAPS** prosody (pitch contour, jitter, shimmer, loudness — prosody survives mask muffling far better than high-frequency spectral detail).
3. **Train on continuous sentiment regression + auxiliary emotion multi-tasking:** MOSEI has continuous `[-3, 3]` intensity labels and MELD/MOSEI/MER2024 have 7-class emotion labels. Jointly training a shared encoder on **7-class emotion + binary sentiment + continuous intensity** gives richer visual gradients than binary sentiment alone (especially for weak-sentiment clips near 0).

---

## Direction 6 — Expanding Masked Test Data (Synthesized + New Held-Out Sources)

Because real-masked 7-class benchmarks are scarce (`MSD-E` is paused; `MEFD` is elicitation-only), we can expand masked test coverage in two complementary ways:

1. **Synthesize realistic multi-style masked test videos (`experiments/generate_synthetic_masked_test.py`):**
   * Enforces a **test-only guard** (only accepts `split == test` rows to guarantee zero train/test leakage).
   * Renders **4 realistic landmark-aligned mask styles** with illumination matching, cylindrical shading, and ear loops:
     * `surgical_blue` (pleated surgical mask)
     * `n95_white` (higher-coverage contoured N95 cup)
     * `fabric_dark` (dark cloth mask with woven texture — tests dark-contrast shift)
     * `partial_nose` (improper placement below nose tip)
   * Supports `--muffle-audio` (`ffmpeg` highshelf `-8 dB` at 2.8 kHz + lowpass at 4.2 kHz) to simulate physical-mask speech attenuation alongside visual occlusion.
   * Writes rendered `.mp4` clips + `synthetic_test_manifest.csv` under `data/synthetic_test/` without touching originals.
2. **Add genuinely new held-out test identities (beyond v2 test):**
   * **CMU-MOSI official test split (686 clips):** Already on disk (`data/raw/mosi/`), completely unused in Unified v2 training — adds +686 unseen sentiment utterances immediately when passed through `generate_synthetic_masked_test.py`.
   * **External real-occlusion / textured-mask sets:** Evaluate the visual branch on **EmoHeVRDB** (real HMD occlusion), **Masked-RAFDB / Masked-FERPlus** (RMFRD mask textures), and request **MSD-E / MSD-PE** access.
3. **Statistical rigor rule for synthesized test data:**
   * Synthesizing 4 mask styles per clip gives 4× more *style-variant* test clips (great for measuring cross-style variance), **not** 4× more independent subjects. Always cluster bootstrap confidence intervals by `base_sample_id` / `source_video`.
4. **Strict train-only preprocessing:** Always fit `StandardScaler`, `PCA`, and `TF-IDF`/`SVD` on the training split only (fixed in `train_sent_masked_robust.py` and `train_7class_deep_masked.py`).

---

## Recommended Execution Order

| Priority | Action | Compute | Expected Impact |
|---:|---|---|---|
| 1 | Run `experiments/run_next_stage_pipeline.sh` (finish `upperface_fast`, run `train_7class_deep_masked.py` & `train_sent_masked_robust.py`) | CPU (now) | Establishes leak-free baseline + stress tests (`AVT`, `50% text drop`, `AV`, `V-only`) |
| 2 | Extract **MediaPipe 52 blendshapes + head-pose velocity** (`Δpitch`/`Δyaw`) for all 30.9k clips | CPU (~1–2h) | Strong, explicit mask-invariant upper-face cues (brow/eye/cheek AUs) |
| 3 | Add **acoustic low-pass mask simulation + Whisper ASR stress test** | GPU/CPU | Proves true multimodal physical-mask robustness beyond clean transcripts |
| 4 | Swap ImageNet ResNet18 → **FER-pretrained ViT / HSEmotion / MAE-DFER** on full+upper face | GPU (when free) | Largest jump in unimodal masked-face sentiment (+8–12 pts) |
| 5 | Multi-task **Sentiment + 7-class Emotion** with cross-modal transformer & clean-teacher KD | GPU | Models sarcasm/contradiction and maximizes shared visual supervision |
