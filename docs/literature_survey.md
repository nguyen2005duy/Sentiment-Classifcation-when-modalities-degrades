# Masked-face multimodal affect recognition: working survey

Checked 2026-12-02. This is a focused starting survey, not an exhaustive systematic review. Method priorities below are research judgments. Published results are distinguished from this project's measured results in `results/`. Links refer to primary papers or author repositories.

## Define the problem before comparing results

1. **Face occlusion** removes mouth/nose evidence inside otherwise available video. It must be applied to pixels before visual feature extraction. Physical masks can additionally change speech and ASR.
2. **Missing modalities** removes complete streams or feature time steps. It is useful as an extreme control, but does not establish face-mask robustness.
3. **Masked autoencoding** is a representation-learning objective. Its name does not mean it was tested on medical face masks.

Sentiment polarity/intensity and discrete emotion classification need separate targets, output heads, and metrics. Do not combine their scores into one leaderboard.

## Closest evidence: people wearing masks

**Bujnowski et al., Interspeech 2023**, [“Select language, modality or put on a mask!”](https://www.isca-archive.org/interspeech_2023/bujnowski23_interspeech.html). Particularly relevant: video, audio and ASR text with real masks. Their extra English recordings contain approximately 400 masked and 200 unmasked recordings from 14 actors, covering seven emotions. Table 1 reports F1 (%) on new actors: V 27.0→16.3, A 27.4→24.0, T 43.8→40.8, AT 42.5→41.0, VAT 43.7→41.7 (unmasked→masked). The short paper does not specify the F1 averaging convention in that table; do not rename these macro-F1. These are a new-actor transfer test, not official MOSI/MOSEI split results. Their small physical-mask evaluation motivates an AT reference and a separate ASR-noise analysis. Public runnable code/data were not established in this audit. Paper saved locally under `downloads/papers/`.

**Yang et al., ICASSP 2022**, [Multimodal Emotion Recognition with Surgical and Fabric Masks](https://www2.securecms.com/ICASSP2022/view_paper.php?PaperNum=8858), DOI [10.1109/ICASSP43922.2022.9746414](https://doi.org/10.1109/ICASSP43922.2022.9746414). Directly relevant physical-mask audiovisual study. The conference record verifies identity and venue; a complete paper/code release was not verified here, so no numerical result is transcribed. Obtain the paper and permitted data before attempting replication.

## Practical baseline ladder

| Method | Why include it | Code and practical constraint |
|---|---|---|
| TFN, EMNLP 2017 | Explicit multiplicative cross-modal interactions; informative baseline under corrupt visual evidence | [MMSA implementation](https://github.com/thuiar/MMSA); project runs its unchanged architecture with an adapted compact training harness |
| LMF, ACL 2018 | Low-rank tensor interactions offer a cheap comparison to TFN | [Paper](https://aclanthology.org/P18-1209/), [author code](https://github.com/Justin1904/Low-rank-Multimodal-Fusion); MMSA implementation run here |
| MulT, ACL 2019 | Directional cross-modal attention handles temporal nonalignment | [Paper](https://aclanthology.org/P19-1656/), [author code](https://github.com/yaohungt/Multimodal-Transformer); stronger temporal baseline after common encoder protocol is fixed |
| MISA, ACM MM 2020 | Shared/private representations offer a comparison to simple fusion | [Author code](https://github.com/declare-lab/MISA); also included in cloned MMSA, not trained here yet |
| Audio+text reference | Quantifies whether corrupted vision adds anything beyond speech and words | Project provides a lightweight reference. A stronger HuBERT/WavLM + text-encoder reference remains future work |

LMF is inexpensive enough to establish reproducibility first. Its paper's computational-efficiency claim does not establish masked-face robustness. Existing clean pre-extracted visual features are useful only for baseline and feature-ablation runs; re-extract them from masked clips for the actual task.

## Missing-modality methods worth adapting

**MMIN, ACL 2021:** [paper](https://aclanthology.org/2021.acl-long.203/), [official code, master branch](https://github.com/AIM3-RUC/MMIN/tree/master). Predicts representations for absent modalities using joint cross-modal information. Useful reconstruction baseline. Code is cloned; its documented Python 3.7 environment and IEMOCAP feature dependencies differ from this project's runtime. No reproduced score is claimed.

**IF-MMIN:** [paper](https://arxiv.org/abs/2210.15359), [author code](https://github.com/ZhuoYulang/IF-MMIN). Adds modality-invariant representation learning to imagination. A natural comparison if reconstruction is beneficial; verify final publication metadata and exact feature protocol before a paper-level reproduction. Code is cloned, not trained.

**TFR-Net, ACM MM 2021:** [official repository](https://github.com/thuiar/TFR-Net). Transformer feature reconstruction for incomplete multimodal sentiment input. Code is cloned and inspected. Its BERT pipeline, auxiliary reconstruction losses and original data formatting require an adapter. Random missing-feature masks in its original setting must remain separately named from spatial mouth/nose occlusion.

**MissModal, TACL 2023:** [paper](https://aclanthology.org/2023.tacl-1.94/), [author repository](https://github.com/RH-Lin/MissModal). Aligns incomplete and complete representations using geometric, distributional and sentiment constraints, rather than reconstructing missing inputs. Promising low-overhead robustness comparison. Important reproducibility finding: at pinned commit `83713ff92d64084effd4e0f53334bfcc61e31f32`, `git ls-files` lists only a README, two diagrams and old requirements, with no model or training Python source. It cannot be run directly from this release; obtain author code or label a fresh implementation explicitly as a reimplementation.

**DQF, WACV 2026:** [primary paper](https://openaccess.thecvf.com/content/WACV2026/papers/Miyoshi_Robust_Multimodal_Emotion_Recognition_from_Incomplete_Modalities_via_Query-Based_Unimodal_WACV_2026_paper.pdf). Query-based unimodal extraction and adaptive cross-modal fusion allow training from incomplete inputs without a complete-input teacher or explicit reconstruction. Strong conceptual candidate for reliable fusion. A usable official code release was not established here; treat a new implementation as a reimplementation, not author code.

## Recent directions and benchmark implications

**Social-MAE:** [author repository](https://github.com/HuBohy/SocialMAE), [paper](https://arxiv.org/abs/2508.17502). Repository identifies the work as FG 2024 despite the later arXiv posting. Audiovisual masked-autoencoder pretraining on social interaction data is a representation candidate, not evidence of medical-mask robustness. Cloned for inspection. Its pretrained-weight and finetuning requirements must be checked before a substantial run.

**MER2024:** [organizer code](https://github.com/zeroQiaoba/MERTools/tree/master/MER2024). Emphasizes semi-supervised learning, noise robustness and open-vocabulary emotion recognition. Its attention-fusion architecture has now been run on paired MOSI inputs and a small MELD subset, with a documented CPU constant-zero allocation patch and project encoders; these are not reproductions of MER2024 dataset scores. The data are authorized and downloading, but the modification restriction still needs clarification for masks. The original CUDA 10.2 / Python 3.8 stack cannot be installed unchanged into Python 3.13.

**MIME, ACM MM 2026:** [author repository](https://github.com/oiiizhou/MIME), [paper DOI](https://doi.org/10.1145/3767308.3838643). Especially close to facial-evidence degradation: face detail/structure loss and complete modality loss are separate subsets, with emotion and reasoning evaluation. The README describes 2,000 segments but the public repository sample contains 28 clips; the full test set requires a signed license. Its face degradation uses tracked blur, not surgical masks. API-based reasoning evaluation has additional model/version and judge dependence. Do not compare a 28-clip local score with the full paper leaderboard.

These examples indicate increasing attention to partial evidence, incomplete-input training, representation alignment and multimodal reasoning. They do not establish a universal best method. For this project, reliability-aware fusion and clean→occluded feature consistency are promising hypotheses to test against AT, LMF and ordinary augmentation.

## Recommended experiment order

1. Establish official splits, data integrity, paired masking QA and repeatable reference results.
2. Measure T, A, V, AT, AVT on clean / lower-face polygon / lower rectangle / upper-face control / complete visual removal. Keep audio and text identical in synthetic visual-only conditions.
3. Compare clean training with mask-augmented training; quantify the clean-performance tradeoff.
4. Reuse the exact same encoders and splits for LMF, MulT, TFR-Net and MissModal adaptations. Add confidence-aware gating or clean-teacher consistency as explicitly new variants.
5. Repeat on a second raw-video dataset and approved IEMOCAP/MAFW data. Validate with real physical-mask recordings if available; synthetic overlays alone cannot support that claim.

No method should be called superior because it barely uses vision. Inspect vision-only performance, AT vs AVT gains, paired degradation, detection coverage and per-class effects. A single small pilot is insufficient evidence of general robustness.
