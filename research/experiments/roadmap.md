# Research Roadmap & Next Steps

Prioritized next actions based on the Round-10 closure note in [../../experiments/results/FINAL_masked_recognition_report.md](../../experiments/results/FINAL_masked_recognition_report.md) and the literature brief.

---

## 1. Immediate / High-Leverage Next Steps

*(For detailed masked-face sentiment directions, see [../findings/masked_sentiment_directions.md](../findings/masked_sentiment_directions.md).)*

1. **Run the next-stage CPU pipeline (`experiments/run_next_stage_pipeline.sh`):**
   * `features_sent_deep` (`30,949`) and `features_w2v` (`30,938`) are **complete**; only `features_upperface_fast` (`18,655` / ~30,937) remains (~40% left).
   * Running `bash experiments/run_next_stage_pipeline.sh` resumes `upperface_fast` extraction, then runs:
     * `experiments/train_7class_deep_masked.py` (7-class with `MiniLM` + `wav2vec2` + `upper224` + clean-teacher KD + modality dropout + per-dataset breakdown, strict train-only scaling).
     * `experiments/train_sent_masked_robust.py` (gated-residual sentiment + modality dropout + consistency + `AVT` / `50% text drop` / `AV` / `V-only` stress tests).
2. **Extract MediaPipe 52 face blendshapes + head-pose velocity (CPU):**
   * Gives explicit, mask-invariant upper-face affective cues (brow furrow `AU4`, inner brow raise `AU1`, eye squint `AU6`/`AU7`, nodding/shaking) to replace weak ImageNet visual features.
3. **Simulate physical mask acoustics + ASR noise:**
   * Apply low-pass filtering (2.5–4 kHz) + Whisper ASR transcripts to test genuine multimodal `AVT` gains over text-only `T`.

---

## 2. External Real-Masked Evaluation (Closing the Validation Gap)

Synthetic `S1`–`S3` masks are an upper bound on real-world performance. Because `MEFD` is elicitation-only and `MSD-E` distribution is paused:
1. **Option A (fastest):** Evaluate the face branch zero-shot / fine-tuned on **EmoHeVRDB** (7-class HMD occlusion, 3,556 images) and/or **Masked-RAFDB / Masked-FERPlus** (synthetic RMFRD mask textures).
2. **Option B (gold standard):** Submit an academic access request to the **MSD-E / MSD-PE** authors for real clean/masked 7-class pairs.
3. **Option C (multimodal real-mask audio+ASR):** Simulate mask acoustic attenuation / ASR noise on the audio+text branches to test true multimodal physical-mask robustness (motivated by Bujnowski et al., Interspeech 2023).

---

## 3. GPU Upgrade Path (Publication-Grade System)

When dedicated GPU time is available (ordered by expected return):
1. **Visual backbone:** Replace frozen ImageNet ResNet-18 with **MAE-DFER** (or AffectNet-pretrained ViT / CLIP-ViT) fine-tuned on full-face + 224 px upper-face crops.
2. **Audio backbone:** Upgrade `wav2vec2-base` to **HuBERT-large** or **Whisper-large** (Whisper can also backfill the 202 missing MER2024 transcripts).
3. **Motion cue:** Replace Farneback 64×64 flow with **RAFT** optical flow on face/upper-face crops.
4. **End-to-end architecture comparison:** Benchmark `LMF`, `MulT`, `TFR-Net`, `IF-MMIN`, and a **learned mask-aware reliability-gated fusion + paired consistency** model under identical encoders and splits.
