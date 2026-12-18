# Experimental protocol

## Tasks and splits

- MOSI/MOSEI sentiment: regression in [-3,3]. Report MAE, Pearson correlation, clipped/rounded seven-class accuracy and binary accuracy/weighted F1 under both `>=0` and `exclude exact-zero targets` conventions.
- MELD emotion: seven-class accuracy, macro-F1, weighted-F1 and per-class metrics. Report three-class sentiment separately.
- IEMOCAP: explicitly declare 4/6/etc. classes, happy+excited mapping, scripted/improvised inclusion and session-held-out protocol before comparing papers.
- MOSEI emotions: use each release's emotion labels as a multilabel/intensity problem; do not infer these from sentiment scores. Continuous valence/arousal tasks need appropriate regression/CCC reporting.

Keep original source video, dialogue and session groups intact. Preserve provider train/valid/test IDs. Fit normalizers, vocabularies, SVD and imputers on training data only. Select checkpoints/hyperparameters on validation, then evaluate paired clean/masked test clips. No sample-level reshuffling across source groups.

## Conditions

| Condition | Pixels / modalities | What it measures |
|---|---|---|
| Clean | Same decoded frames/crops | Reference |
| Lower-face polygon | Face-local opaque polygon on mouth/nose before encoding | Synthetic visual occlusion |
| Lower rectangle | Gray lower-face block | Sensitivity to mask appearance/shape |
| Upper-face control | Gray upper-face block | Whether remaining upper-face evidence matters |
| Missing visual | Zero normalized visual input | Whole-modality ablation |

Audio and human transcripts are unchanged for these visual-only conditions. A physical-mask study must separately consider muffling, ASR errors and behavior changes. A complete missing-visual vector is never reported as a surgical-mask condition.

## Training comparisons

Report clean-trained→clean and clean-trained→occluded first. Compare with augmented-trained→both conditions. Include T/A/V/AT/AVT ablations and majority/mean references. Use three independent training seeds for stochastic neural models. Ridge regression is deterministic; repeated seed settings do not constitute independent runs.

Current LMF/TFN adapter executes unchanged MMSA architecture modules but uses compact hidden dimensions, project optimization and mean-pooled audio/vision. It is an adapted implementation check, not an exact paper reproduction. It uses MMSA BERT features, which differ from original GloVe-based protocols. The feature-only runs cannot evaluate spatial masking.

Current raw-video pilot uses frozen ImageNet ResNet18, sampled face crops, MFCC statistics and TF-IDF/SVD transcripts. It is a pipeline reference, not an emotion-specific pretrained encoder or a temporal model. Default pilot selection is a seeded, label-independent round-robin over source videos/dialogues, with within-source hash ordering. `--sampling ordered` is available only for debugging and can cover very few speakers. Small subsets should not support full benchmark claims.

## Detection and QA

YuNet largest/nearest-face tracking with smoothed boxes is a low-cost initial detector. It is not validated active-speaker association. Record direct detection and propagated coverage separately. Use the same successful frame crops in paired visual conditions; examples with no usable face receive zero visual features and stay in the denominator. Report missing audio/video, unreadable clips, exclusions and detection coverage. Inspect contact sheets and rendered videos before drawing masked-face conclusions.

For stronger experiments, use YuNet's landmarks for geometric tracking rather than the current box-only overlays, assess face identity through cuts/poses and handle non-speaking faces in MELD. Do not silently switch to unmasked frames when detection fails. Compare detection-on-clean vs detection-on-masked pipelines to quantify detector shift separately from encoder shift.

## Reporting and reproducibility

Save source URLs, local hashes, upstream commits, runtime/package versions, exact commands, label conventions, predictions, validation history and checkpoints. Report mean±standard deviation for stochastic runs; paired bootstrap confidence intervals on test predictions are a useful later addition. Do not pool heterogeneous dataset taxonomies or tune across test sets. Report absolute masked performance and degradation from paired clean performance, plus AT vs AVT benefit. A weak visual encoder or near-zero visual reliance can make degradation misleadingly small.
