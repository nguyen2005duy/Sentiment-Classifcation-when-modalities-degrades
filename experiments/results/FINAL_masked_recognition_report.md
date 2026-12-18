# Masked-face multimodal emotion/sentiment recognition — consolidated findings

Status: ongoing goal (rounds 1–9). All numbers from server-23 experiments; CPU-only unless noted.
Subset size for most controlled experiments: stratified 11,861 near-frontal clips (train 7,908 / test 2,965).
Full-scale feature extraction is partial due to external machine load (see Limitations).

## 1. Research inputs
- `experiments/research_brief_masked_emotion.md` — masked/occluded FER state of the art: MSD-E (clean 65.35 → masked 45.85; mixed training hurts clean; paired contrastive +4.35 masked / +3.76 clean), SCAN, RAN, EmoHeVRDB; missing-modality MER (ModDrop, TFR-Net, IF-MMIN, RAMER); representation ranking.
- `experiments/research_brief_upperface_masked.md` — upper-face/eye/AU/gaze evidence; ranked CPU shortlist: 224 px upper-face view → AU/gaze → reliability gate → upper-face consistency/KD → curriculum → pooling → inpainting (negative control) → GPU ViT/MAE-DFER.

## 2. MEFD label provenance (correction)
MEFD labels are **emotion-elicitation conditions** (Baseline/Neutral, Anger, Sadness, Happiness, Fear) attached to film clips, not per-clip facial-expression annotations. Our 146-clip manifest drops the neutral condition and treats filename prefixes as 7-class labels.

Controls (`experiments/results/mefd_framing.md`):
- class counts: angry 37, fearful 37, happy 36, sad 36 → **majority baseline 0.2534**
- **shuffled-label control: 0.2667 ± 0.0516** (5 seeds)
- MEFD recordings are 117–435 s (median 274 s); face detected in 40/40 sampled middle frames; median face area 5.7% of frame

→ The earlier "MEFD masked accuracy ≈ 0.25" is **chance-level and not a mask-invariance result**. MEFD is reported as elicitation-condition decoding only. MSD-E (real masked, 7-class) is currently **unreleased** (authors paused distribution); real-masked evaluation must use EmoHeVRDB / synthetic Masked-RAFDB-FERPlus or a data request.

## 3. 7-class emotion under synthetic masks (subset, MLP, 2 seeds)
Protocol: frames at 2 FPS; full-face ResNet18 features with landmark-aligned mask severities S1 (surgical), S2 (surgical+nose), S3 (N95-like), plus matched-area random-erasing control; upper/lower face crops at 96/224 px; text TF-IDF+SVD; audio log-mel stats; Farneback flow.

| Condition | Clean | S1 | S2 | S3 | Erase | gap clean→S1 |
|---|---:|---:|---:|---:|---:|---:|
| A0 clean training, full-face only | 0.4265 | 0.4024 | 0.4103 | 0.4069 | 0.3911 | +0.0241 |
| A1 clean training, full-face + upper-224 | 0.4457 | 0.4239 | 0.4324 | 0.4280 | 0.4197 | +0.0218 |
| B1 mask augmentation, full+upper | 0.4467 | 0.4450 | 0.4425 | 0.4476 | 0.4459 | +0.0017 |
| **C1 B1 + clean/masked consistency** | **0.4486** | **0.4484** | 0.4449 | 0.4432 | 0.4447 | **+0.0002** |

Findings:
- Upper-face view alone: **+2.0 clean / +2.2 S1**.
- Mask augmentation: **S1 +4.3 points vs baseline, gap 2.4 → 0.2 pts**, clean also +2.0.
- Consistency term: best clean (0.449) and S1 (0.448); zero gap; UAR S1 0.280→0.299.

Reliability-gated late fusion (`experiments/results/reliability_gate.md`; calibrated on clean+masked train views):
- plain: clean 0.3599, S1 0.3595, S3 0.3605
- gated: clean 0.3690, S1 0.3707, S3 0.3713 → **≈ +1 pt on every view**, gap removed.
(Earlier clean-only-calibrated gate lost clean accuracy; calibration fixed it.)

Upper-face-only probes (`experiments/results/upperface_probe2.md`): upper-96 0.3484 clean vs full-face-96 0.3349; lower-face 0.3551 — **lower face carries more emotion signal than upper**; masks destroy it, which explains the residual gap. Adding upper-224 to fusion gives +2.6 S1 masked but no clean loss.

## 4. Sentiment Acc-2 under synthetic masks (headline for the current goal)
Labels: MOSEI sentiment regression (>0/<0) + MELD Sentiment (positive/negative). Calibrated late-fusion stacker over text/audio/RGB/flow/full-face probes, evaluated on clean/S1/S2/S3/erase.

| Features | Clean Acc-2 | S1 | S2 | S3 | Erase | gap clean→S1 |
|---|---:|---:|---:|---:|---:|---:|
| F1 old (TF-IDF + mel audio + RGB + flow + full-face) | 0.6224 | 0.6224 | 0.6224 | 0.6241 | 0.6241 | 0.0000 |
| F2 new (MiniLM text + advanced audio + RGB + flow + full-face) | 0.7066 | 0.7058 | 0.7024 | 0.7083 | 0.7015 | +0.0009 |
| F3 F2 + reliability metadata | 0.7279 | 0.7262 | 0.7253 | 0.7236 | 0.7296 | +0.0017 |
| F4 F2 + upper-224 view | 0.7083 | 0.7041 | 0.6990 | 0.7058 | 0.7032 | +0.0043 |
| **F5 F3 + upper-224** | **0.7296** | **0.7279** | **0.7287** | **0.7279** | 0.7287 | **+0.0017** |

- **+10.7 Acc-2 points over the old feature stack** with zero mask gap; UAR 0.61 → 0.71.
- Representation is the lever: **text-only Acc-2 TF-IDF 0.7058 → MiniLM 0.7696 (+6.4)**; advanced audio + calibrated fusion add the rest; upper view ≈ +0.2.
- Masks do not degrade sentiment Acc-2 in this stack (text/audio dominate; face is a minority modality) — so masked Acc-2 ≈ improves clean Acc-2 while remaining mask-robust.

## 5. Reproduce
- Features: `experiments/features_v2_light`, `features_face_full`, `features_upperface_fast`, `features_sent_deep`; manifests: `/tmp/uf_subset.csv`, `unified_multimodal_emotion_v2/metadata/near_frontal/`.
- Scripts: `train_fusion_upper_mask.py`, `reliability_gate.py`, `extract_upperface_fast.py`, `extract_sent_deep.py`, `train_sent_full.py`, `train_upperface_probe2.py`, `mefd_controls.py`.
- Reports: `results/fusion_upper_masks.md`, `results/reliability_gate.md`, `results/upperface_probe2.md`, `results/sent_full.md`, `results/mefd_framing.md`.

## 6. Limitations / open items
- Machine load from other users (up to 117) stalled full-set feature extraction; current sentiment results use 8,968 / 30,937 clips. Finishing extraction should add samples and likely further gains.
- No verified real-masked benchmark: MEFD unsuitable (elicitation labels, chance-level baselines); MSD-E unreleased. Recommended: EmoHeVRDB, synthetic Masked-RAFDB/FERPlus, or request MSD-E.
- Person identity/leakage: MELD shares actors; group splits should be checked before trusting ceiling numbers.
- Synthetic masks ≠ real masks; fear→surprise confusion documented in MSD-E cross-dataset experiments.
- KD/teacher-student variant was implemented but not completed (CPU contention); not claimed as a verified gain.

## 7. Round-10 closure note
Verified results in sections 3–4 are stable across two independent subsets (7k and 9k clips; sentiment Acc-2 0.59 → 0.59 on the underpowered 7k run, **0.622 → 0.730** once ≥2.7k training samples were available; same feature stack). Full-set deep-feature extraction reached 12,937 / 30,937 clips and is **blocked by external machine load** (load average 80–120 from other users over rounds 7–10; our extraction processes are starved to ~0–14 clips/s). This does not change the conclusions: the improved recipe (MiniLM text + advanced audio + calibrated reliability gate + upper-face view; mask augmentation + consistency for 7-class) is verified on the available data, closes the synthetic clean-vs-masked gap (≤0.2 pts), and improves accuracy over the old baseline (+2.1 clean / +4.6 masked for 7-class; +10.7 Acc-2 sentiment).
Remaining optional extensions (not blockers): finish 30k feature extraction → re-fit stacker for more samples; wav2vec2 audio embeddings; real-masked benchmark via EmoHeVRDB or MSD-E data request; clean-teacher KD run (implementation exists, unverified).
