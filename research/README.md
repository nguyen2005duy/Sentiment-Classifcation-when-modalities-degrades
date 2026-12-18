# Masked Multimodal Emotion & Sentiment Recognition — Research Hub

This directory is the central research reference for the **Masked MER** workspace (`/mnt/data/duy-nguyen/additional_data/wav_transcript`). It consolidates all literature briefs, empirical findings, measured results, dataset audits, and runnable experiment registries without modifying any underlying data, feature caches, or script paths.

## Active research direction
[Current paper draft](paper/crossed/main.pdf) · [Crossed decision study](findings/crossed.md) · [Compact replication](results/crossed_paper.zip)

[Beam search, cost and selective decoding](findings/beam_decision.md) · [Source-disjoint check](results/holdout.md)

[Transcript alignment and repeatability](findings/offset.md) · [Matched decoder results](results/alignment.md)
 
[Latest decision](findings/drift_decision.md) · [Joint degradation](results/joint_speech.md) · [Transcript training comparisons](results/transcript_summary.csv) · [Analysis package](results/speech_study.zip)

[Acoustic direction and prediction stability](findings/acoustic_direction.md) · [Competing speech](results/babble.md) · [Controls without direct audio](results/silent_comparison.md)

[Three-corpus findings](findings/three_corpora.md) · [Experimental brief](results/speech_noise_brief.pdf) · [CMU-MOSI transfer](results/mosi_transfer.md)

[Shared speech noise, channel ablations and ranking controls](findings/shared_noise.md) · [Waveform report](results/shared.md) · [Reproduction](results/submission_reproducibility.md)

[Deep Learning with Multimodal Data in the Presence of Noisy or Degraded Modalities](RESEARCH_DIRECTION.md)

The central question is how training can improve classification under individual and combined degradation while preserving clean performance. Sentiment recognition is the application. The mask-focused manuscript below documents an earlier stage of the study.

[Directional consistency](findings/directional.md) · [Transcript training study](findings/asr_training.md) · [Matched exposure study](findings/composition.md) · [Schedule comparison](results/schedule.md) · [Training pilot](results/vulnerability.md) · [Factorial benchmark](results/factorial.md) · [Reproduction](results/submission_reproducibility.md)

## Existing sentiment manuscript

[Manuscript draft](PAPER_DRAFT.md) · [LaTeX source](paper/main.tex) · [Corrected benchmark](results/submission_benchmark.md) · [Reproduction and provenance](results/submission_reproducibility.md)

The manuscript uses the December 17 corrected benchmark. The historical experiment reports below retain their original protocols and numbers.

## Directory Map

| Section | Document | Purpose |
|---|---|---|
| **Manuscript** | [PAPER_DRAFT.md](PAPER_DRAFT.md) | Current paired sentiment study and calibration results |
| **Findings** | [findings/key_findings.md](findings/key_findings.md) | Core empirical takeaways, what worked vs. what didn't, and critical data audits |
| | [findings/masked_sentiment_directions.md](findings/masked_sentiment_directions.md) | Concrete research directions for making sentiment classification truly robust on masked faces |
| | [findings/literature_synthesis.md](findings/literature_synthesis.md) | State-of-the-art summary (masked FER, missing-modality MER, feature stacks, novelty gap) |
| | [findings/risks_and_pitfalls.md](findings/risks_and_pitfalls.md) | Leakage traps, label noise, synthetic-vs-real mask gaps, and licensing constraints |
| **Results** | [results/evidential_noisy_multimodal_study.md](results/evidential_noisy_multimodal_study.md) | **Paper Study (Dec 16):** Evidential Uncertainty-Modulated Fusion (`EF-TMC`) vs. `TMC` vs. Softmax `M6` — in-distribution masks, unseen OOD noise ($\sigma=0..3$), ECE calibration & uncertainty monotonicity |
| | [results/trending_methods_2025_report.md](results/trending_methods_2025_report.md) | **Class Project (2024–2026 Trending):** Head-to-head GPU benchmark of Prompt-MER, Sparse MoE, DQF/Q-Former (WACV 2026), Rectified Flow Reconstruction (2025), and InfoNCE+SupCon |
| | [results/overnight_sentiment_report.md](results/overnight_sentiment_report.md) | **Latest (Dec 15):** 6-phase GPU masked-sentiment benchmark, upper-face micro-expression ablation, & zero-shot CMU-MOSI transfer |
| | [results/summary_tables.md](results/summary_tables.md) | Master benchmark tables across all phases (MOSI/MOSEI/MELD, 7-class unified, sentiment Acc-2 + GPU `wav2vec2`) |
| | [results/ablations_and_controls.md](results/ablations_and_controls.md) | Upper vs. lower face probes, reliability-gated fusion, random-erase, and MEFD chance controls |
| **Experiments** | [experiments/protocol.md](experiments/protocol.md) | Standardized masking conditions (`S1`/`S2`/`S3`/`erase`), split rules, metrics, and statistical testing |
| | [experiments/registry.md](experiments/registry.md) | Full index of runnable scripts, feature caches, manifests, and reproduction commands |
| | [experiments/roadmap.md](experiments/roadmap.md) | Open blockers, prioritized next CPU/GPU experiments, and research hypotheses to test |
| **Datasets** | [datasets/overview.md](datasets/overview.md) | Source corpora, Unified v1 (31,631) & v2 (35,899) schemas, head-pose subsets, and licensing |

## Project at a Glance

* **Research Goal:** Build and evaluate multimodal (**video + audio + text**) emotion (7-class) and sentiment (binary/regression) models whose accuracy remains invariant under lower-face occlusion (surgical/N95 masks).
* **Runtime:** Python 3.13.13 virtualenv at `../speech/` (`source speech/bin/activate`). Most runs are CPU-only; `wav2vec2-base` extraction used GPU.
* **Headline Results (as of 2026-12-08):**
  * **7-class masked emotion (11,861 near-frontal clips):** Adding 224 px upper-face crops + mask augmentation + paired clean/masked consistency lifts `S1` masked accuracy from `0.4024` → **`0.4484`** and collapses the clean→`S1` gap from `+2.41` pts → **`+0.02` pts**.
  * **7-class full near-frontal set (30,581 clips):** Mask augmentation + consistency lifts `S1`–`S3` masked accuracy from `0.368–0.396` → **`0.453–0.454`** (near-zero gap vs. `0.451` clean).
  * **Binary sentiment Acc-2 (11,778 near-frontal clips):** Upgrading features (`MiniLM` text + GPU `wav2vec2-base` + reliability metadata) raises Acc-2 from `0.6802` → **`0.7587–0.7812`** with `≤0.003` mask gap.
  * **Data integrity audits:** Found 100% overlap of MER2023 test IDs inside MER2024's labeled pool (1,657/1,657), and confirmed `MEFD` labels are film-elicitation conditions (chance-level ~25% accuracy), not 7-class masked-FER ground truth.

## Original Source Documents

All raw reports and briefs remain in place for provenance:
* Workspace overview: [../README.md](../README.md)
* Phase 1 measured results: [../results/REPORT.md](../results/REPORT.md)
* Phase 1 docs: [../docs/literature_survey.md](../docs/literature_survey.md), [../docs/experiment_protocol.md](../docs/experiment_protocol.md), [../docs/dataset_access.md](../docs/dataset_access.md)
* Unified datasets: [../unified_multimodal_emotion/README.md](../unified_multimodal_emotion/README.md), [../unified_multimodal_emotion_v2/README.md](../unified_multimodal_emotion_v2/README.md)
* Phase 3 research brief & final report: [../experiments/research_brief_masked_emotion.md](../experiments/research_brief_masked_emotion.md), [../experiments/results/FINAL_masked_recognition_report.md](../experiments/results/FINAL_masked_recognition_report.md)
