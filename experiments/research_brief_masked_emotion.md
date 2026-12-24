# Research brief: mask/occlusion-invariant multimodal emotion recognition

Prepared 2026-12-06 (Asia/Bangkok) for the unified 7-class multimodal emotion project (CMU-MOSEI 13,510 + MELD 13,707 + MER2024 4,414 = 31,631 clips; CPU-only pilot on 20 cores). Evidence is restricted to primary sources: papers, official dataset records, official repositories, official benchmark tables. Anything I could not open is marked **[unverified]** rather than guessed.

## 1. Search question

What is the state of the art in masked/occluded facial emotion recognition, and how should a 7-class text+audio+video system be built and evaluated so its accuracy is invariant to face masks, when pilot experiments must run on CPU? Sub-questions: (Q1) masked-FER datasets, methods, protocols, metrics; (Q2) how multimodal systems handle missing/occluded modalities; (Q3) CPU-practical video/audio/text representations; (Q4) benchmark numbers to target; (Q5) a concrete pilot plan.

## 2. Scope

- **Time window:** no lower bound; prioritised 2019-2026.
- **Sources:** arXiv API and ar5iv full texts; official dataset records (Zenodo, OpenAlex/DataCite); official code repositories (READMEs, result tables); ACM/IEEE DOIs via OpenAlex. No blogs or secondary summaries.
- **Inclusion:** defines a masked/occluded FER dataset, protocol or metric; proposes occlusion-robust FER or missing-modality MER; is a canonical extractor in current MER pipelines; publishes an accessible table on MOSEI/MELD/MER2024.
- **Exclusion:** claims with no accessible table or artefact; face-recognition work with no emotion relevance (kept only where it supplies mask data); surveys as pointers only.
- **Limitation:** paywalled texts could not be read (ScienceDirect 403; the fetch tool rejects PDF content types), so numbers from those papers are marked unverified.

## 3. Query families

All searches run 2026-12-05/06. `arxiv-api` = `https://export.arxiv.org/api/query`; `openalex` = `https://api.openalex.org/works`.

| Family | Exact queries | Source | Filters | Notes |
| --- | --- | --- | --- | --- |
| Masked FER | `all:"masked facial expression"` | arxiv-api | relevance, 30 | Only 2 hits: the phrase is nearly absent from arXiv, so masked-FER lives in journals |
| Occlusion FER | `all:occlusion AND all:"facial expression recognition"` | arxiv-api | relevance, 40 | 43 hits; yielded RAN, VR-headset occlusion, flow reconstruction, EmoHeVRDB |
| Masked datasets | `"MEFD" masked emotion film clip dataset`; `MEFD benchmark masked face emotion recognition film clips dataset paper`; `"Masked Emotion FilmClip Dataset" MEFD paper benchmark tasks genuine emotion` | web | - | Reached the Zenodo record and the JVCIR 2025 protocol paper |
| Missing modality | `abs:"missing modality" AND abs:emotion` | arxiv-api | relevance, 25 | 41 hits; IF-MMIN, RAMER, prompt-learning, CM-ARR, HARDY-MER, ADMC |
| MER benchmarks | `ti:"MER 2024"`; `ti:"MERBench"`; `search=TFR-Net transformer feature reconstruction network multimodal sentiment analysis incomplete` | arxiv-api, openalex | max 5 / per-page 3 | Challenge, unified benchmark, reconstruction baseline |
| Representation IDs | `id_list=2003.12039,2203.12602,1705.07750,1711.11248,1412.0767,2006.11477,2106.07447,2212.04356,1905.00641,1604.02878,2203.02385,2210.15359` and `id_list=1708.03985,2003.09093,1708.04896,1501.00102,2407.05374,2410.02804` | arxiv-api | batch metadata | Confirmed titles/IDs for RAFT, VideoMAE, I3D, R(2+1)D, C3D, wav2vec 2.0, HuBERT, Whisper, RetinaFace, MTCNN, MM-DFN, IF-MMIN, AffectNet, RMFRD, Random Erasing, ModDrop |
| Flow methods | `search=Two-frame motion estimation based on polynomial expansion`; `search=A duality based approach for realtime TV-L1 optical flow` | openalex | per-page 2 | DOI resolution for Farneback and TV-L1 |
| Benchmark tables | `thuiar/MMSA results/result-stat.md`; `zeroQiaoba/MERTools MER2024/README.md` | official repos (raw) | current master | Source of the MOSEI/MOSI table and the MER2024 feature stack |
| Other corpora | `MSP-Face dataset facial expression natural audiovisual corpus`; `RAVDESS ... zenodo official record` | web | - | MSP-Face ICMI 2020 DOI; RAVDESS Zenodo record |

Not searched: Google Scholar (no access), IEEE Xplore full text, Semantic Scholar API (HTTP 429 at query time).

## 4. Included items

### 4.1 Datasets and benchmarks

| Item | Identifier / URL | Why included |
| --- | --- | --- |
| MEFD (Zenodo v1.0, 2020-09-01, 8.9 GB, CC-BY-4.0) | [10.5281/zenodo.8431504](https://zenodo.org/records/8431504) | The masked-face video corpus already in our inventory: 5 film clips (baseline/anger/sadness/happiness/fear), key-moment timestamps, per-subject CSV logs |
| MEFD protocol paper (JVCIR 2025) | [DOI](https://doi.org/10.1016/j.jvcir.2025.104398) | Reportedly defines 4 MEFD tasks incl. a 6-emotion task - **[unverified, paywalled]** |
| MSD-E / MSD-PE | [arXiv:2304.03867](https://arxiv.org/abs/2304.03867), [code](https://github.com/SridharSola/MSD-E) | Real clean/masked 7-class FER, 1,960 images, 857 identity-independent pairs: our clean-vs-masked protocol template |
| RAN + Challenge-condition FER | [arXiv:1905.04075](https://arxiv.org/abs/1905.04075), [data+code](https://github.com/kaiwang960112/Challenge-condition-FER-dataset) | Defines the occlusion subsets (FERPlus / RAF-DB / AffectNet) reused across the field |
| AffectNet | [arXiv:1708.03985](https://arxiv.org/abs/1708.03985) | Parent corpus of the standard occlusion subsets |
| RMFRD / MFDD / SMFRD | [arXiv:2003.09093](https://arxiv.org/abs/2003.09093), [repo](https://github.com/X-zhangyang/Real-World-Masked-Face-Dataset) | Source of mask textures for synthetic masked-FER sets |
| EmoHeVRDB | [arXiv:2410.03331](https://arxiv.org/abs/2410.03331) | HMD-occluded 7-class FER with a published baseline |
| MELD | [site](https://affective-meld.github.io/), [arXiv:1810.02508](https://arxiv.org/abs/1810.02508) | Our 7-class source with the most realistic noise profile |
| CMU-MOSEI | [ACL P18-1208](https://aclanthology.org/P18-1208.pdf) | Largest source; sentiment + emotion intensities, not 7-class emotion |
| MER2024 + toolkit | [arXiv:2404.17113](https://arxiv.org/abs/2404.17113), [toolkit](https://github.com/zeroQiaoba/MERTools/tree/master/MER2024) | Third source; its toolkit defines the de-facto Chinese-MER feature stack |
| MERBench | [arXiv:2401.03429](https://arxiv.org/abs/2401.03429) | Unified evaluation manner for MER-style data |
| RAVDESS / MSP-Face | [Zenodo 1188976](https://zenodo.org/records/1188976), [10.1145/3382507.3418872](https://doi.org/10.1145/3382507.3418872) | Clean acted control (8 emotions) and the natural audiovisual corpus being added |

### 4.2 Methods and representations

| Item | Identifier / URL | Why included |
| --- | --- | --- |
| RAN | [arXiv:1905.04075](https://arxiv.org/abs/1905.04075) | Canonical occlusion-robust single-image baseline |
| SCAN | [10.1016/j.patrec.2021.01.029](https://doi.org/10.1016/j.patrec.2021.01.029), [code](https://github.com/1980x/SCAN-CCI-FER) | Best masked accuracy among methods benchmarked on MSD-PE |
| Occlusion-aware attention CNN | [10.1109/TIP.2018.2886767](https://doi.org/10.1109/TIP.2018.2886767) | Attention over visible regions |
| Lower-half-face training; teacher-student + triplet | [1911.04852](https://arxiv.org/abs/1911.04852), [2008.01003](https://arxiv.org/abs/2008.01003) | Cheap occlusion-simulation and distillation recipes |
| MRP-FER (VR occlusion) | [arXiv:2008.05563](https://arxiv.org/abs/2008.05563), [code](https://github.com/bita-github/MRP-FER) | Geometric occlusion model injected into FER data |
| Flow-domain occlusion reconstruction; expression-aware inpainting | [2012.13217](https://arxiv.org/abs/2012.13217), [2401.14136](https://arxiv.org/abs/2401.14136) | Restore-then-recognise family, pixel and motion domains |
| MulT; Self-MM | [1906.00295](https://arxiv.org/abs/1906.00295), [2102.04830](https://arxiv.org/abs/2102.04830) | Cross-modal attention and strong MOSEI baselines |
| MM-DFN | [arXiv:2203.02385](https://arxiv.org/abs/2203.02385), [code](https://github.com/zerohd4869/MM-DFN) | Source of a comparable MELD 7-class table |
| MMSA / MMSA-FET | [repo](https://github.com/thuiar/MMSA), [results](https://github.com/thuiar/MMSA/blob/master/results/result-stat.md) | Official reproducible MOSEI/MOSI numbers |
| TFR-Net; ModDrop | [10.1145/3474085.3475585](https://doi.org/10.1145/3474085.3475585), [1501.00102](https://arxiv.org/abs/1501.00102) | Canonical missing-modality reconstruction; modality dropout |
| IF-MMIN; RAMER | [2210.15359](https://arxiv.org/abs/2210.15359) + [code](https://github.com/ZhuoYulang/IF-MMIN), [2410.02804](https://arxiv.org/abs/2410.02804) + [code](https://github.com/WooyoohL/Retrieval_Augment_MER) | Small CPU-trainable imagination module; retrieval augmentation |
| Prompt learning; CM-ARR; HARDY-MER; ADMC; AM^2-EmoJE | [2407.05374](https://arxiv.org/abs/2407.05374), [2407.09029](https://arxiv.org/abs/2407.09029), [2508.06800](https://arxiv.org/abs/2508.06800), [2507.05624](https://arxiv.org/abs/2507.05624), [2402.10921](https://arxiv.org/abs/2402.10921) | Parameter-efficient / reconstruction / curriculum / diffusion / test-time variants |
| Random Erasing | [arXiv:1708.04896](https://arxiv.org/abs/1708.04896) | Cheapest occlusion augmentation; required control |
| Farneback flow; TV-L1 flow | [10.1007/3-540-45103-x_50](https://doi.org/10.1007/3-540-45103-x_50), [10.5201/ipol.2013.26](https://doi.org/10.5201/ipol.2013.26) | CPU-feasible classical flow, two cost points |
| RAFT | [arXiv:2003.12039](https://arxiv.org/abs/2003.12039), [code](https://github.com/princeton-vl/RAFT) | Strong learned flow; GPU-bound |
| I3D / R(2+1)D / C3D | [1705.07750](https://arxiv.org/abs/1705.07750), [1711.11248](https://arxiv.org/abs/1711.11248), [1412.0767](https://arxiv.org/abs/1412.0767) | 3D-CNN lineage; accuracy/cost reference points |
| VideoMAE; MAE-DFER | [2203.12602](https://arxiv.org/abs/2203.12602) + [code](https://github.com/MCG-NJU/VideoMAE), [10.1145/3581783.3612365](https://doi.org/10.1145/3581783.3612365) + [code](https://github.com/sunlicai/MAE-DFER) | Masked video modelling; +6.30% UAR on DFEW, +8.34% on MAFW at ~38% of VideoMAE FLOPs |
| wav2vec 2.0 / HuBERT / Whisper | [2006.11477](https://arxiv.org/abs/2006.11477), [2106.07447](https://arxiv.org/abs/2106.07447), [2212.04356](https://arxiv.org/abs/2212.04356) | The three standard speech encoders |
| MTCNN / RetinaFace | [1604.02878](https://arxiv.org/abs/1604.02878), [1905.00641](https://arxiv.org/abs/1905.00641) | Face detection + 5 landmarks for crops and mask placement |

Excluded, representatively: MaskTheFER-style conference classifiers (no accessible table or artefact); M-FER-T / M-LFW-FER / M-KDDI-FER (3-class polarity labels, unmappable to our 7-class schema, per [MSD-E](https://arxiv.org/abs/2304.03867) Table 1); generic FER surveys; commercial API benchmarks.

## 5. Gaps and follow-up queries

1. **MEFD numbers are paywalled.** Treat MEFD as an external masked-domain test set, not a leaderboard.
2. **MEFD label semantics are ambiguous.** The Zenodo record describes both "subjects in the clips wear masks" and per-subject CSVs with neutral/emotion segment start times. Inspect `MEFD.zip` before reporting any MEFD accuracy as 7-class FER.
3. **MER2024/MERBench numeric baselines** not extracted here; pull the MERBench table for our exact mapping.
4. **No paper found that evaluates a 7-class *multimodal* system under a masked-face protocol.** Masked-FER work is single-image; missing-modality MER assumes whole modalities vanish, not part of a face. That is the novelty gap.
5. **CPU cost tiers** in section 8 are engineering estimates, not measurements. Step 0 of the plan fixes this.

## 6. Q1 - Masked/occluded FER: datasets, methods, protocols, metrics

The field has three tiers that do not share a metric.

*Tier 1, occlusion subsets of standard corpora.* RAN carved occluded images out of FERPlus (111), RAF-DB (123) and AffectNet (100), plus pose-variant test sets, and released them with a region-attention model and region-biased loss ([arXiv:1905.04075](https://arxiv.org/abs/1905.04075), [repo](https://github.com/kaiwang960112/Challenge-condition-FER-dataset)). These sets are tiny and, pre-2020, mostly sunglasses/hands/hair. FEDRO adds 234 real occluded images of which only 10 are face masks ([MSD-E Table 1](https://arxiv.org/abs/2304.03867)).

*Tier 2, real masked FER.* MSD-E is the reference: 1,960 real images (964 clean / 996 masked) from 142 subjects, 7 basic emotions, identity-independent 10-fold CV, plus 857 clean/masked pairs ([arXiv:2304.03867](https://arxiv.org/abs/2304.03867)). EmoHeVRDB covers the HMD case: 3,556 labelled images, 7 classes, EfficientNet-B0 baseline at **69.84%** ([arXiv:2410.03331](https://arxiv.org/abs/2410.03331)).

*Tier 3, synthetic masks.* Masked-FERPlus (28,709 train / 3,589 test) and Masked-RAFDB (12,271 / 3,008) composite masks from the [Real-World Masked Face Dataset](https://github.com/X-zhangyang/Real-World-Masked-Face-Dataset) ([arXiv:2003.09093](https://arxiv.org/abs/2003.09093)) onto clean corpora. This is where our pilot starts, and the literature warns it is not a substitute for real masks: MSD-E's cross-dataset study trains on synthetically masked RAF-DB and tests on real masked MSD-E, where only surprise and neutral transfer and fear collapses into surprise ([arXiv:2304.03867](https://arxiv.org/abs/2304.03867), Fig. 7).

**Methods**, cheapest first: (1) occlusion-simulating augmentation during training so the model uses visible regions ([arXiv:1911.04852](https://arxiv.org/abs/1911.04852)); Random Erasing is the generic form ([arXiv:1708.04896](https://arxiv.org/abs/1708.04896)). (2) Region/attention mechanisms - RAN ([arXiv:1905.04075](https://arxiv.org/abs/1905.04075)), SCAN ([10.1016/j.patrec.2021.01.029](https://doi.org/10.1016/j.patrec.2021.01.029)), occlusion-aware attention ([10.1109/TIP.2018.2886767](https://doi.org/10.1109/TIP.2018.2886767)). (3) Invariance by representation matching - contrastive or distillation loss between clean and masked views ([arXiv:2304.03867](https://arxiv.org/abs/2304.03867); [arXiv:2008.01003](https://arxiv.org/abs/2008.01003)); needs paired data, which we can synthesise at scale. (4) Restoration - inpaint then classify, optionally in the flow domain ([arXiv:2401.14136](https://arxiv.org/abs/2401.14136), [arXiv:2012.13217](https://arxiv.org/abs/2012.13217)); risks hallucinated content.

**Protocols and metrics.** No single standard, but the de-facto convention is to report accuracy under clean-only, masked-only, and mixed training with clean/masked test breakdown, plus the gap; paired-subset evaluation (MSD-PE style) is the cleanest design. MSD-E also reports mean per-class diagonal recall from the confusion matrix, the field's stand-in for UAR ([arXiv:2304.03867](https://arxiv.org/abs/2304.03867), Table 6).

**What the numbers say** (MSD-E, 7-class, 10-fold identity-independent CV, ResNet-18 with MS-Celeb-1M init; [arXiv:2304.03867](https://arxiv.org/abs/2304.03867)):

| Condition | Clean acc | Masked acc |
| --- | --- | --- |
| Trained on clean only | 65.35 | - |
| Trained on masked only | - | 45.85 |
| Trained on mixed | 55.88 | 44.15 |
| Mixed + contrastive (MSD-PE) | 60.01 | 48.06 |
| Mixed + knowledge distillation | 57.63 | 45.86 |
| SCAN (AffectNet-pretrained, ~6x params) | 65.01 | 57.29 |
| RAN | 60.89 | 41.54 |

Three transferable facts: masks cost **~20 accuracy points** on a small 7-class problem; naive mixed training *hurts the clean case* (65.35 -> 55.88), so the model forgets clean faces; a paired contrastive term recovers ~4 points on both sides at zero parameter cost - the best cost/benefit available on CPU. Grad-CAM explains why: mixed training sometimes makes the model attend *to the mask itself*, while CL/KD shift attention to eyes and forehead ([arXiv:2304.03867](https://arxiv.org/abs/2304.03867), Fig. 6). That is a failure mode we must test for.

**Where MEFD fits.** MEFD is not a member of this family: it is an emotion-*elicitation* film-clip corpus - 5 clips (baseline/anger/sadness/happiness/fear), key-moment timestamps, per-subject CSV logs with neutral/emotion segment start times, CC-BY-4.0, 8.9 GB ([Zenodo](https://zenodo.org/records/8431504)). It offers masked-face video but only 4 emotions plus a baseline condition, and no open protocol. Use it for domain-shift testing, never as a 7-class training source. AffectNet/RAF-DB occlusion variants sit a tier above and are image-only, mostly synthetic.

## 7. Q2 - How multimodal systems handle missing/occluded modalities

Two literatures that barely cite each other.

**(a) Missing-modality MER** assumes whole channels vanish. Four recurring mechanisms: modality dropout, so the model never depends on one channel - ModDrop's stated goal is predictions "from any number of available modalities" ([arXiv:1501.00102](https://arxiv.org/abs/1501.00102)); reconstruction in feature space - TFR-Net ([10.1145/3474085.3475585](https://doi.org/10.1145/3474085.3475585)), IF-MMIN ([arXiv:2210.15359](https://arxiv.org/abs/2210.15359)), CM-ARR's flows ([arXiv:2407.09029](https://arxiv.org/abs/2407.09029)), ADMC's diffusion completion ([arXiv:2507.05624](https://arxiv.org/abs/2507.05624)); retrieval augmentation when a modality is absent entirely (RAMER, [arXiv:2410.02804](https://arxiv.org/abs/2410.02804)); and parameter-efficient prompt adaptation encoding which modality is missing ([arXiv:2407.05374](https://arxiv.org/abs/2407.05374)), which is the cheapest to train. Curriculum over reconstruction difficulty is a recent refinement ([arXiv:2508.06800](https://arxiv.org/abs/2508.06800)).

**(b) Occlusion inside a modality** is handled by attention over visible regions or by restoration (section 6). AM^2-EmoJE comes closest to our problem in spirit: it substitutes body language for facial expression when the face is uninformative, reporting 2-5% weighted-F1 gains under test-time missing-modality queries ([arXiv:2402.10921](https://arxiv.org/abs/2402.10921)).

**Implication.** Masking is a continuous, spatially-localised modality degradation, not a binary modality loss. The right design is: (i) keep modality dropout to stop text dominance; (ii) add a mask-aware reliability gate predicting per-modality confidence from observable evidence (detector score, visible-pixel fraction under the mask polygon, transcript length); (iii) train a paired clean/masked consistency loss on the *fused* embedding, not just the face embedding. Point (iii) is, as far as this search went, unpublished - a defensible contribution.

Reusable code: [IF-MMIN](https://github.com/ZhuoYulang/IF-MMIN), [RAMER](https://github.com/WooyoohL/Retrieval_Augment_MER), [MM-DFN](https://github.com/zerohd4869/MM-DFN), [MMSA](https://github.com/thuiar/MMSA), [SCAN-CCI-FER](https://github.com/1980x/SCAN-CCI-FER), [MRP-FER](https://github.com/bita-github/MRP-FER), [MSD-E](https://github.com/SridharSola/MSD-E).

## 8. Q3 - Video representations that are effective *and* CPU-practical

The empirical anchor is the MER2024 official toolkit, which is what a competitive MER system actually runs: OpenFace alignment, then FERplus / MANet / MS-Celeb / VideoMAE (VoxCeleb2 and K400 checkpoints) for visual features; openSMILE 2.3.0 (eGeMAPS) and VGGish for audio; wenet-family ASR for text; and per-modality "top-n" feature selection in fusion, controlled by `AUDIO_RANK_LOW2HIGH` / `TEXT_RANK_LOW2HIGH` / `IMAGR_RANK_LOW2HIGH` ([MER2024 README](https://github.com/zeroQiaoba/MERTools/tree/master/MER2024)). The winning recipes are feature ensembles with selection, not single end-to-end video models - good news for a CPU pilot.

| Representation | What it buys | CPU cost tier | Evidence |
| --- | --- | --- | --- |
| Frozen frame embeddings, K frames | Strong cheap baseline; K=8 covers a 3-5 s clip | Low | MER2024 uses frozen visual extractors ([toolkit](https://github.com/zeroQiaoba/MERTools/tree/master/MER2024)) |
| Face crops + 5 landmarks | Removes background/speaker confusion; prerequisite for mask synthesis | Low (detector dominates) | [RetinaFace](https://arxiv.org/abs/1905.00641), [MTCNN](https://arxiv.org/abs/1604.02878) |
| Farneback flow | Motion cue that survives texture occlusion | Medium | [10.1007/3-540-45103-x_50](https://doi.org/10.1007/3-540-45103-x_50) |
| TV-L1 flow | Better boundaries, ~2-4x cost | Medium-high | [10.5201/ipol.2013.26](https://doi.org/10.5201/ipol.2013.26) |
| RAFT flow | Best quality; iterative correlation volumes | Very high (GPU) | [arXiv:2003.12039](https://arxiv.org/abs/2003.12039) |
| 3D CNN (I3D / R(2+1)D) | Joint space-time features; needs pretraining | High | [1705.07750](https://arxiv.org/abs/1705.07750), [1711.11248](https://arxiv.org/abs/1711.11248) |
| VideoMAE / MAE-DFER | Best DFER numbers; masked pretraining is occlusion-robust by construction | GPU-only in practice | [2203.12602](https://arxiv.org/abs/2203.12602), [10.1145/3581783.3612365](https://doi.org/10.1145/3581783.3612365) |
| wav2vec 2.0 / HuBERT / Whisper | Strongest audio; Whisper also backfills missing transcripts | Medium (small/base on CPU) | [2006.11477](https://arxiv.org/abs/2006.11477), [2106.07447](https://arxiv.org/abs/2106.07447), [2212.04356](https://arxiv.org/abs/2212.04356) |
| openSMILE eGeMAPS | Standardised low-level prosody descriptors + functionals; milliseconds per clip | Very low | [MER2024 toolkit](https://github.com/zeroQiaoba/MERTools/tree/master/MER2024) |
| Sentence-embedding text encoder | Usually the strongest single cue in MSA/MER work (MELD's text branch beats audio by ~17% on sentiment); near-free here | Very low | [MMSA tables](https://github.com/thuiar/MMSA/blob/master/results/result-stat.md), [arXiv:1810.02508](https://arxiv.org/abs/1810.02508) |

Cost tiers are engineering judgements, not measurements (gap 5).

**Recommended CPU pilot feature set, in order:** (1) text - frozen 384-d sentence embeddings, mean pooling, linear/GBM head; expect the strongest single modality and the floor fusion must beat. (2) audio - eGeMAPS-style functionals plus log-mel statistics, optionally a wav2vec 2.0 `base` embedding. (3) RGB - 8 frames/clip at 112-224 px through a frozen ResNet-18 or CLIP-ViT-B/32, mean+std pooling. (4) face - RetinaFace crop through the same encoder, keeping face-count and detector score as features *and* reliability signals. (5) flow - Farneback at 64x64, pooled magnitude and orientation histograms; include it because occlusion removes texture but not motion, and flow-domain reconstruction is shown to beat appearance-domain reconstruction under occlusion ([arXiv:2012.13217](https://arxiv.org/abs/2012.13217)). (6) no 3D CNN, no RAFT, no VideoMAE on CPU.

**Later GPU upgrades, in value order:** MAE-DFER fine-tuned on face crops (best reported accuracy/FLOPs trade-off); RAFT replacing Farneback; Whisper/HuBERT-large audio; end-to-end video transformer with mask augmentation.

## 9. Q4 - Benchmark numbers to target

**CMU-MOSEI / MOSI** - official MMSA reproduction, regression setting, unaligned features ([`result-stat.md`](https://github.com/thuiar/MMSA/blob/master/results/result-stat.md)):

| Model | Has0 Acc-2 | Mult Acc-5 | Mult Acc-7 | MAE | Corr |
| --- | --- | --- | --- | --- | --- |
| EF-LSTM | 77.84 | 51.16 | 50.01 | 60.05 | 68.25 |
| MulT | 81.15 | 54.18 | 52.84 | 55.93 | 73.31 |
| MISA | 80.67 | 53.63 | 52.05 | 55.75 | 75.15 |
| Self-MM | 83.76 | 55.53 | 53.87 | 53.09 | 76.49 |
| CENET | 83.52 | 56.15 | **54.26** | 52.59 | 77.75 |

**Critical caveat:** MOSEI's "Acc-7" is a 7-class *sentiment* bin (very negative ... very positive), not our 7-class emotion schema. Our MOSEI labels were derived from the source corpus's six emotion-intensity annotations, so **published MOSEI Acc-7 is not comparable to our MOSEI 7-class emotion accuracy**. Use it only as a ceiling for "how much signal is in MOSEI at all" (~50-54% for 7-way sentiment). MOSI reference: Self-MM Has0 Acc-2 83.44, Mult Acc-7 46.67, MAE 70.80, Corr 79.63 ([same table](https://github.com/thuiar/MMSA/blob/master/results/result-stat.md)).

**MELD** - true 7-class emotion, schema-compatible, multimodal A+V+T, MELD test ([MM-DFN](https://arxiv.org/abs/2203.02385) Table 1):

| Model | Acc | w-F1 | Neutral F1 | Surprise F1 | Sadness F1 | Happy F1 | Anger F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bc-LSTM | 59.62 | 57.29 | 75.66 | 48.57 | 22.06 | 52.10 | 44.39 |
| DialogueRNN | 60.31 | 57.66 | 76.97 | 47.69 | 20.41 | 50.92 | 45.52 |
| DialogueGCN | 58.62 | 56.36 | 75.97 | 46.05 | 19.60 | 51.20 | 40.83 |
| TFN | 60.77 | 57.74 | 77.43 | 47.89 | 18.06 | 51.28 | 44.15 |
| LMF | 61.15 | 58.30 | 76.97 | 47.06 | 21.15 | 54.20 | 46.64 |
| MM-DFN | **62.49** | **59.46** | 77.76 | 50.69 | 22.93 | 54.78 | 47.82 |

Two things to internalise: the realistic 7-class MELD band is **57-60 w-F1 / 60-62 accuracy**, so anything above ~62 accuracy on MELD test should trigger a leakage review; and **sadness F1 ~20 while accuracy ~60** means accuracy is dominated by neutral, so macro-F1/UAR will sit 15-25 points below accuracy. MELD's own paper reports Fleiss kappa 0.43 and 42% of utterances shorter than five words ([arXiv:1810.02508](https://arxiv.org/abs/1810.02508)), so a high irreducible error floor is expected.

**MER2024 / MERBench.** Official numbers live in the [challenge paper](https://arxiv.org/abs/2404.17113) and [MERBench](https://arxiv.org/abs/2401.03429); not extracted here (gap 3). What is verifiable is the motivation: MERBench exists because results were incomparable "due to inconsistencies in feature extractors, evaluation manners, and experimental settings", and it unifies feature selection, fusion, robustness, fine-tuning and pretraining. Adopt its evaluation manner and the MER2024 feature conventions; do not invent a fourth protocol.

**Masked benchmarks.** MSD-E/MSD-PE numbers as in section 6; EmoHeVRDB 69.84% 7-class test accuracy with EfficientNet-B0 ([arXiv:2410.03331](https://arxiv.org/abs/2410.03331)); MEFD has no public protocol I could verify.

**Targets.** MELD test accuracy >= 62 and macro-F1 >= 40 (text-only should approach this); MOSEI 7-class emotion reported only as an internal number with no external comparator; and for the mask protocol, **mask gap (clean minus masked macro-F1) <= 5 points** with masked macro-F1 at least 90% of clean. Given the ~20-point unmitigated gap in image-only MSD-E work, a <=5-point gap would be a real result.

## 10. Q5 - Pilot experiment plan (CPU, 20 cores)

Principles: paired comparisons on identical clips, one metric family, no new data collection, every step shippable as a table.

**Step 0 - micro-benchmark first (half a day).** On 200 clips, measure per-clip latency for decode-only, MTCNN vs RetinaFace, frozen ResNet-18 at 112 and 224 px, Farneback at 64 and 128 px, eGeMAPS, sentence encoder, wav2vec2-base. Write `experiments/cpu_cost_table.md`. This turns section 8's cost tiers into numbers and fixes K and resolution. Do not skip: the plan's feasibility rests on it.

**Step 1 - frozen-encoder feature extraction, cached.** One pass over 31,631 clips producing `text_emb`, `audio_egemaps`, `audio_mel_stats`, `rgb_pool`, `face_pool`, `flow_pool`, plus metadata (`n_faces`, `max_face_area`, `detector_score`, `duration`, `has_transcript`). One parquet/npz per dataset under `experiments/features/`; raw media untouched.

**Step 2 - unimodal baselines.** Logistic regression and LightGBM heads per modality per dataset: accuracy, macro-F1, UAR, per-class recall, 5 seeds. Expected ordering from prior work: text > audio ~ face > RGB > flow on MELD/MER2024; flatter on MOSEI.

**Step 3 - synthetic mask protocol (core contribution).** A mask synthesiser driven by RetinaFace landmarks at three severities: S1 surgical mask (mouth-chin), S2 surgical mask plus nose bridge, S3 N95 plus part of the eye region. Applied deterministically per clip id so clean and masked versions are perfectly paired, plus a Random-Erasing control with the same occluded area but random location - this separates "occlusion amount" from "occlusion location". Evaluation grid: {clean, S1, S2, S3, random-erase} x {train-clean, train-mask-aug, train-mask-aug+consistency} x {per-modality, late fusion, early fusion}. Training conditions: **A** clean-only; **B** mask-augmented (random severity per batch); **C** B plus paired consistency - an L2 term between the fused embeddings of a clip's clean and masked views, following MSD-E's CL recipe ([arXiv:2304.03867](https://arxiv.org/abs/2304.03867)), lambda tuned on validation only; **D** B plus modality dropout p=0.2 ([arXiv:1501.00102](https://arxiv.org/abs/1501.00102)) to simulate total occlusion.

**Step 4 - fusion.** Late fusion: temperature-scale each modality's logits on validation, then a logistic-regression stacker over per-modality probabilities plus reliability metadata; the stacker weights *are* the "who compensates for the masked face" result. Early fusion: concatenated pooled features into a 2-layer MLP. Report both; their delta is a finding. Add a drop-one ablation at test time, on clean and masked sets.

**Step 5 - metrics and statistics.** Per dataset x condition x model: accuracy, UAR, macro-F1, weighted-F1 (for MELD comparability), per-class recall, ECE. Uncertainty: 1,000-replicate stratified bootstrap over clips giving 95% CIs on every number *and every gap*. Significance: paired bootstrap or McNemar on the clean/masked pairing, never an unpaired test. Headline: `mask_gap = macroF1(clean) - macroF1(masked)`; secondary: `robustness_ratio = macroF1(masked)/macroF1(clean)`.

**Step 6 - external masked-domain check.** Zero-shot evaluation on MEFD (4-class subset only, after resolving gap 2) and on MSD-E masked images through our face branch (7-class, schema-compatible). Report as transfer numbers, clearly labelled, never mixed into the main table.

**Step 7 - ablations reviewers will demand.** K in {4, 8, 16}; 112 vs 224 px; face crop vs full frame; flow on/off; Farneback vs TV-L1; text encoder size; mask severity S1-S3 (a dose-response curve - if the gap does not grow with severity, the protocol is broken); class weighting on/off; per-dataset heads vs one shared head.

**Step 8 - path to a mask-invariant system (GPU).** Replace the frozen frame encoder with MAE-DFER fine-tuned on face crops ([10.1145/3581783.3612365](https://doi.org/10.1145/3581783.3612365)); add a learned mask-aware reliability gate feeding fusion; add missing-modality recovery (IF-MMIN or prompt learning) *only after* the gate shows which modality actually loses signal ([2210.15359](https://arxiv.org/abs/2210.15359), [2407.05374](https://arxiv.org/abs/2407.05374)); optionally use flow-domain reconstruction rather than pixel inpainting to avoid hallucinating identity ([2012.13217](https://arxiv.org/abs/2012.13217)).

**Alignment with the in-flight pilot code (as of 2026-12-06).** `experiments/build_subset.py`, `extract_features.py` and `train_eval.py` already implement a stratified ~6,000-clip pilot and the feature set recommended above (TF-IDF text, log-mel stats, ResNet-18 RGB over ~8 frames, Farneback flow at 64x64, YuNet largest-face crops plus a synthetic-masked variant), with a clean-train vs mask-augmented comparison on the face modality. That matches steps 1-3. Five deltas would materially strengthen it, in cost order: (i) report **UAR and macro-F1** alongside accuracy, since neutral dominates; (ii) make the mask overlay **landmark-aligned** from YuNet's 5 points and sweep **three severities** rather than one, to get a dose-response curve; (iii) add the **random-erasing control** at matched occluded area, to prove the model learned invariance rather than the mask; (iv) add training condition **C** (paired clean/masked consistency on the fused embedding) - this is the actual novelty and is a few lines of loss; (v) add **bootstrap CIs** and a **paired** test on the clean/masked pairing. Steps 6 (MEFD/MSD-E external check) and 8 (GPU path) are not in the code yet.

## 11. Risks and pitfalls

1. **MELD is multi-party; the face crop may be the wrong person.** The MELD authors excluded visual features from their baselines because "video-based speaker identification and localization is an open problem" ([arXiv:1810.02508](https://arxiv.org/abs/1810.02508), sec. 4.1). Log `n_faces`, use largest-face and centrality heuristics, ablate them, and expect the video branch to underperform on MELD.
2. **Label noise differs by corpus.** MELD 7-class kappa 0.43 ([arXiv:1810.02508](https://arxiv.org/abs/1810.02508)); our MOSEI labels are thresholded from emotion intensities, which is a modelling choice, not gold. Never pool corpora without a per-dataset breakdown.
3. **Leakage via source video / actor identity.** MELD is drawn from a single sitcom; MOSEI YouTube videos may repeat speakers; MER2024 is drawn from Chinese drama. Group splits by source episode/video/actor and check `metadata/duplicate_report.csv` before trusting any number. This is the most likely cause of an implausibly high MELD score.
4. **Synthetic masks are not real masks.** Training on synthetically masked RAF-DB transfers poorly to real masked MSD-E, with fear -> surprise confusion ([arXiv:2304.03867](https://arxiv.org/abs/2304.03867)). Treat S1-S3 results as an upper bound on real-world invariance and say so.
5. **Mask augmentation can backfire on clean data.** MSD-E mixed training dropped clean accuracy 65.35 -> 55.88 ([arXiv:2304.03867](https://arxiv.org/abs/2304.03867)). Always report clean and masked side by side; a "mask-invariant" model that is worse everywhere is not a result.
6. **Attention on the mask itself.** Grad-CAM shows models trained on mixed data sometimes classify *from the mask* ([arXiv:2304.03867](https://arxiv.org/abs/2304.03867), Fig. 6). Test it: high masked accuracy with poor accuracy on a different occluder (random erase, sunglasses patch) means the model learned the mask, not invariance.
7. **Acted vs natural, elicited vs annotated.** RAVDESS (acted) and MEFD (elicited) have different priors from MELD/MER2024 in-the-wild data; MEFD labels are elicitation conditions on a continuous recording, not per-clip 7-class annotations. Do not pool.
8. **Class imbalance makes accuracy lie.** MELD sadness F1 ~20 at ~60 accuracy ([arXiv:2203.02385](https://arxiv.org/abs/2203.02385)). UAR/macro-F1 primary; accuracy only for comparability.
9. **CPU-only means fewer seeds, so noisier conclusions.** Pre-register the comparisons (conditions, metric, test) before running and buy power with paired designs rather than more seeds.
10. **Licensing.** Corpora are research-access and non-redistributable; derived features and synthesized masked frames inherit that. Keep artefacts under `experiments/`, out of version control.

## 12. Key citations

1. MSD-E, real masked 7-class FER + CL/KD protocol - https://arxiv.org/abs/2304.03867
2. RAN, occlusion subsets + region attention - https://arxiv.org/abs/1905.04075
3. SCAN (best masked accuracy on MSD-PE) - https://doi.org/10.1016/j.patrec.2021.01.029
4. MEFD dataset record - https://zenodo.org/records/8431504 ; protocol paper (paywalled) - https://doi.org/10.1016/j.jvcir.2025.104398
5. EmoHeVRDB, HMD-occluded FER - https://arxiv.org/abs/2410.03331
6. MELD dataset + paper - https://affective-meld.github.io/ ; https://arxiv.org/abs/1810.02508
7. MM-DFN, source of the MELD 7-class table - https://arxiv.org/abs/2203.02385
8. MMSA official MOSEI/MOSI tables - https://github.com/thuiar/MMSA/blob/master/results/result-stat.md
9. MER2024 toolkit + feature stack - https://github.com/zeroQiaoba/MERTools/tree/master/MER2024
10. ModDrop (modality dropout) - https://arxiv.org/abs/1501.00102
11. IF-MMIN (missing-modality MER, small model) - https://arxiv.org/abs/2210.15359
12. MAE-DFER (video representation to grow into) - https://doi.org/10.1145/3581783.3612365
13. RAFT (flow, GPU) - https://arxiv.org/abs/2003.12039
14. Random Erasing (occlusion control) - https://arxiv.org/abs/1708.04896
