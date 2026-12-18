# Experiment Registry & Reproduction Guide

The active manuscript run and its dependencies are recorded in [the submission benchmark reproduction guide](../results/submission_reproducibility.md). The registry also documents the earlier exploratory runs.

Complete map of runnable scripts, cached feature directories, manifests, and commands across the workspace.

**Environment activation (required before all commands):**
```bash
cd /mnt/data/duy-nguyen/additional_data/wav_transcript
source speech/bin/activate
```

---

## 1. Cached Feature Directories (`../experiments/`)

| Directory | Contents | Primary Usage |
|---|---|---|
| `experiments/features/` | Initial 6k-clip pilot features (TF-IDF, log-mel, RGB, flow, face) | Early pilot (`pilot_metrics.md`) |
| `experiments/features_mask/` | Landmark-aligned `S1`/`S2`/`S3`/`erase` face features (pilot) | Phase 2 mask-invariance (`mask_invariance_report.md`) |
| `experiments/features_v2_light/` | Lightweight audio/RGB/flow/text features for v2 near-frontal | Full near-frontal & upper-face fusion |
| `experiments/features_face_full/` | Full-face ResNet18 features across `clean`/`S1`/`S2`/`S3`/`erase` (30,581 clips) | `train_maskinvariant_full.py`, `train_fusion_upper_mask.py` |
| `experiments/features_upperface/` & `features_upperface224/` | 96 px and 224 px upper/lower face crop features | `train_upperface_probe.py` |
| `experiments/features_upperface_fast/` | Fast-extracted 96/224 px upper/lower face crops (`18,655` / ~30,937 extracted; resumable) | `train_upperface_probe2.py`, `train_fusion_upper_mask.py`, `run_next_stage_pipeline.sh` |
| `experiments/features_sent_deep/` | Frozen `MiniLM` text + advanced audio features (**Done: `30,949` files**) | `train_sent_full.py`, `train_sent_w2v.py`, `train_7class_deep_masked.py` |
| `experiments/features_w2v/` | GPU-extracted `wav2vec2-base` audio embeddings (**Done: `30,938` files**) | `train_sent_w2v.py`, `train_7class_deep_masked.py`, `train_sent_masked_robust.py` |
| `experiments/features_mefd/` | MEFD clip features for external zero-shot / control checks | `mefd_controls.py` |
| `data/processed/mosi_full.npz` | All 2,199 MOSI clips, paired ResNet18 + BERT + MFCC across 5 conditions | Phase 1 `run_spatial_neural.py` |
| `data/processed/meld_pilot.npz` | 300-clip (100/split) MELD paired raw-video pilot | Phase 1 `run_meld_pilot.py` |

---

## 2. Phase 3 Experiment Scripts (`../experiments/`)

| Script / Runner | Purpose | Output Report |
|---|---|---|
| `extract_upperface_fast.py` | Extracts 96 px & 224 px upper/lower face crops via YuNet | `experiments/features_upperface_fast/` |
| `extract_sent_deep.py` | Extracts frozen `MiniLM` text + advanced audio features (CPU) | `experiments/features_sent_deep/` |
| `extract_wav2vec_gpu.py` | Extracts `wav2vec2-base` audio embeddings on GPU | `experiments/features_w2v/` |
| `train_maskinvariant_full.py` (`run_maskinv.sh`) | 7-class MLP (`A`/`B`/`C`) on 30,581 near-frontal clips (3 seeds) | `experiments/results/maskinvariant_full_report.md` |
| `train_upperface_probe2.py` (`run_upperprobe2b.sh`) | Upper-96 / upper-224 / lower-96 vs full-face unimodal & fusion probes | `experiments/results/upperface_probe2.md` |
| `train_fusion_upper_mask.py` | 7-class multimodal fusion (`A0`/`A1`/`B1`/`C1`) with upper-224 + consistency | `experiments/results/fusion_upper_masks.md` |
| `reliability_gate.py` | Plain vs. calibrated reliability-gated late fusion stacker | `experiments/results/reliability_gate.md` |
| `train_sent_full.py` (`run_sentfull.sh`, `run_sentfull2.sh`) | Sentiment Acc-2 late-fusion stacker (`F1`–`F5`) | `experiments/results/sent_full.md` |
| `train_sent_w2v.py` | Sentiment Acc-2 with GPU `wav2vec2-base` (`F1`, `F6`–`F9`) | `experiments/results/sent_w2v.md` |
| `train_7class_deep_masked.py` | **Next-stage:** Leak-free 7-class deep fusion (`MiniLM` + `wav2vec2` + `upper224` + KD + modality dropout) | `experiments/results/7class_deep_masked.md` |
| `train_sent_masked_robust.py` | **Next-stage:** Leak-free gated-residual sentiment + modality dropout + `AVT`/`ASR-drop`/`AV`/`V-only` stress tests | `experiments/results/sent_masked_robust.md` |
| `run_next_stage_pipeline.sh` | **One-command runner:** Resumes `upperface_fast` extraction, then runs `train_7class_deep_masked.py` & `train_sent_masked_robust.py` | `experiments/logs/upperface_resume.log` + both reports |
| `generate_synthetic_masked_test.py` | **Synthetic test generator:** Renders realistic `surgical_blue`/`n95_white`/`fabric_dark`/`partial_nose` masked test `.mp4`s + optional `--muffle-audio` | `data/synthetic_test/*/synthetic_test_manifest.csv` |
| `extract_text_roberta_gpu.py` / `extract_roberta_large_sent_gpu.py` | Extracts RoBERTa-twitter + RoBERTa-large sentiment embeddings & logits on RTX 4090 (12,063 clips) | `experiments/features_roberta*.npz` |
| `extract_hubert_er_gpu.py` | Extracts `superb/hubert-large-superb-er` clean + 3.2 kHz muffled physical-mask audio embeddings (12,063 clips) | `experiments/features_hubert_er.npz` |
| `extract_micro_fer_gpu.py` | Extracts 12-frame FER-ViT (`clean`/`S1`/`S3`/`dark`/`upper_micro`) + 64-d 4-ROI upper-face micro-expression motion | `experiments/features_micro_fer/` |
| `finetune_masked_fer_vit_gpu.py` | End-to-end GPU fine-tuning of top 4 FER-ViT blocks on paired clean/masked + upper-224 crops | `experiments/results/ft_masked_vit_vonly.md` |
| `train_sent_phase2_gpu.py` / `train_sent_phase6_breakthrough_gpu.py` | Full 6-method GPU benchmarks + upper-face micro-expression ablation + 95% bootstrap CIs + per-dataset breakdown | `experiments/results/sent_phase2_gpu.md`, `sent_phase6_breakthrough.md` |
| `eval_mosi_zeroshot_masked_gpu.py` | Zero-shot cross-dataset masked-face sentiment transfer on 656 unseen CMU-MOSI test clips | `experiments/results/mosi_zeroshot_masked.md` |
| `train_evidential_noisy_multimodal_gpu.py` | Evidential Multimodal Fusion (`TMC`, `EF-TMC`, `ENS_HYBRID`) + unseen OOD noise ($\sigma=0..3$) + selective uncertainty | `experiments/results/evidential_noisy_study.md` |
| `run_real_masked_asr_eval_gpu.py` | 5-seed benchmark with real `openai/whisper-base.en` ASR on 3.2 kHz muffled & muffled+5 dB test speech | `experiments/results/paper_5seed_real_masked_asr.md` |
| `run_reviewer_proofing_gpu.py` | Component ablation (`EF-TMC`), paired bootstrap significance tests, and MELD diagnostic | `experiments/results/reviewer_proofing.md` |
| `run_push_to_limit_gpu.py` | Causal past-2-turn MELD context + Whisper-base.en ASR-aware Evidential training across 8,937 muffled train+val clips (5 seeds) | `experiments/results/paper_push_to_limit.md` |
| `generate_paper_figures.py` | Generates all 6 publication-ready 300-DPI paper figures (`fig0..fig5`) | `research/figures/fig*.png` |
| `mefd_controls.py` | Majority baseline, shuffled-label control, and video stats on MEFD | `experiments/results/mefd_framing.md` |

---

## 3. Phase 1 & Dataset Build Scripts (`../scripts/`)

| Category | Scripts | Key Commands |
|---|---|---|
| **Status & Env** | `project_status.py`, `record_environment.py`, `check_data.py` | `python scripts/project_status.py` |
| **Data Prep** | `download_parallel.py`, `prepare_meld.py`, `prepare_mosi_video.py`, `prepare_mer2024.py`, `prepare_mer2023_tests.py` | `python scripts/prepare_mer2024.py` |
| **Unified Dataset** | `build_stage2_labels.py`, `build_stage3_manifest.py`, `build_stage5_package.sh`, `face_orientation_scan.py`, `face_count_scan.py` | Builds `unified_multimodal_emotion/` & head-pose CSVs |
| **Video Masking** | `mask_video.py`, `video_features.py`, `merge_video_features.py` | `python scripts/mask_video.py in.mp4 out.mp4 --condition lower_face` |
| **Phase 1 Baselines** | `text_baseline.py`, `run_feature_baselines.py`, `run_spatial_neural.py`, `run_meld_pilot.py`, `analyze_robustness.py`, `summarize_results.py` | `python scripts/run_spatial_neural.py --model MER_ATTENTION --training augmented` |
