# Measured project results

Generated from local experiment JSON files. Published paper scores are not mixed into these tables.

## Full-split MOSI: adapted upstream architectures

Three neural training seeds (42/43/44); official 1,284/229/686 split; MMSA BERT features; compact project hyperparameters. Mean ± population standard deviation. Binary accuracy below excludes targets with exact-zero sentiment.

| Model / training | Clean MAE ↓ | Pearson ↑ | Binary accuracy ↑ | Missing-visual MAE ↓ |
|---|---:|---:|---:|---:|
| LMF / clean | 1.037 ± 0.023 | 0.619 ± 0.017 | 74.746 ± 1.443% | 1.039 ± 0.019 |
| LMF / dropout | 1.039 ± 0.015 | 0.622 ± 0.029 | 75.152 ± 1.765% | 1.041 ± 0.014 |
| MULT / clean | 0.949 ± 0.014 | 0.663 ± 0.009 | 79.014 ± 0.259% | 0.948 ± 0.011 |
| TFN / clean | 1.041 ± 0.030 | 0.609 ± 0.021 | 74.492 ± 0.998% | 1.047 ± 0.023 |

These run unchanged MMSA architecture code with an adapted training harness. LMF/TFN pool audio/vision; MulT retains temporal sequences. They are not exact reproductions of published paper scores. Missing visual here means zeroed normalized features, not a face mask. Small ablation differences indicate weak visual reliance and cannot demonstrate face-mask robustness. Checkpoints, predictions and validation histories accompany each run.

## MELD: full-split text references

TF-IDF + logistic regression; training-only vocabulary, validation macro-F1 selects C; official 9,989/1,109/2,610 split.

| Task | Accuracy | Macro-F1 | Weighted-F1 | Majority accuracy |
|---|---:|---:|---:|---:|
| emotion | 50.00% | 28.75% | 46.12% | 48.12% |
| sentiment | 57.55% | 51.26% | 55.40% | 48.12% |

These are text-only references, not multimodal or masked-face results.

## Paired raw-video spatial-occlusion pilot

Counts: {'train': 40, 'valid': 40, 'test': 40}. Mean direct face-detection coverage: 0.999. Unavailable visual/audio examples: 0/0.

Frozen ImageNet ResNet18 face features + MFCC statistics + TF-IDF/SVD transcripts; ridge fusion. Each mask acts on pixels before encoding. Same source frames/audio/text are paired across conditions. Limited-subset engineering pilot, not a full benchmark.

| Inputs / training | Clean MAE ↓ | Lower-face polygon MAE ↓ | Lower rectangle MAE ↓ | Upper control MAE ↓ | Missing visual MAE ↓ |
|---|---:|---:|---:|---:|---:|
| T / clean | 1.510 | 1.510 | 1.510 | 1.510 | 1.510 |
| A / clean | 1.609 | 1.609 | 1.609 | 1.609 | 1.609 |
| V / clean | 1.552 | 1.464 | 1.452 | 1.728 | 1.409 |
| V / augmented | 1.663 | 1.508 | 1.487 | 1.548 | 1.409 |
| AT / clean | 1.466 | 1.466 | 1.466 | 1.466 | 1.466 |
| AVT / clean | 1.571 | 1.562 | 1.526 | 1.793 | 1.425 |
| AVT / augmented | 1.466 | 1.465 | 1.465 | 1.465 | 1.466 |

Sampling configuration and source coverage are recorded in the feature metadata; small subsets remain uncertain. YuNet tracking is not validated active-speaker ground truth. Ridge is deterministic; repeated seed values would not measure independent training variability. Inspect the QA contact sheet before interpreting occlusion scores. Synthetic visual overlays do not reproduce physical-mask speech attenuation.

## Full-split MOSI: paired raw-video neural evaluation

Official 1,284/229/686 split. Cached BERT text + raw-video ResNet18 face features + MFCC audio; paired pixel occlusion before encoding. Mean MAE across three training seeds; lower is better. These are adapted baselines, not paper reproductions.

| Model / training | Clean | Lower face | Lower rectangle | Upper control | Missing visual |
|---|---:|---:|---:|---:|---:|
| LMF / augmented | 1.031 ± 0.017 | 1.032 ± 0.015 | 1.030 ± 0.015 | 1.031 ± 0.015 | 1.028 ± 0.017 |
| LMF / clean | 1.037 ± 0.023 | 1.022 ± 0.023 | 1.023 ± 0.020 | 1.002 ± 0.013 | 1.035 ± 0.032 |
| MER_ATTENTION / augmented | 0.987 ± 0.015 | 0.981 ± 0.018 | 0.983 ± 0.017 | 0.981 ± 0.014 | 0.981 ± 0.013 |
| MER_ATTENTION / clean | 1.001 ± 0.034 | 1.393 ± 0.231 | 1.237 ± 0.275 | 0.971 ± 0.058 | 0.966 ± 0.011 |
| TFN / clean | 1.034 ± 0.028 | 1.032 ± 0.057 | 1.003 ± 0.025 | 0.985 ± 0.012 | 1.040 ± 0.021 |

Detection coverage, exact feature metadata, per-condition classification metrics, validation histories and per-example predictions are saved beside each spatial summary. No physical-mask claim is made.

## MOSEI feature baseline

Official release counts: {'train': 16326, 'valid': 1871, 'test': 4659}. Adapted LMF, three seeds; clean MAE 0.610 ± 0.004, Pearson 0.686, binary accuracy excluding exact-zero targets 81.80%. This is a feature baseline, not a masked-face result.

## Paired robustness analysis

Source-video cluster bootstrap (2,000 resamples of 31 held-out videos / 686 clips), averaging per-clip MAE effects across three trained seeds. These intervals condition on the trained runs and synthetic occlusion protocol.

| Run | Lower-face minus clean MAE | 95% cluster interval |
|---|---:|---:|
| mosi_spatial_lmf_augmented | +0.001 | [-0.004, +0.006] |
| mosi_spatial_lmf_clean | -0.015 | [-0.072, +0.042] |
| mosi_spatial_mer_attention_augmented | -0.006 | [-0.012, -0.000] |
| mosi_spatial_mer_attention_clean | +0.391 | [+0.216, +0.567] |
| mosi_spatial_tfn_clean | -0.002 | [-0.077, +0.070] |

Augmentation comparisons use the same test examples and error definition:
- mosi_spatial_lmf: augmented minus clean training on masked test MAE = +0.010, 95% cluster interval [-0.047, +0.064].
- mosi_spatial_mer_attention: augmented minus clean training on masked test MAE = -0.412, 95% cluster interval [-0.607, -0.209].

MER2024 attention architecture is evaluated on MOSI, not on the MER2024 dataset. The adapter pools BERT text and changes only a constant auxiliary-loss CUDA allocation for CPU compatibility. Its augmented result may reflect reduced visual reliance; compare with AT and missing-visual controls before attributing improved facial reasoning.


## MELD paired emotion pilot

Limited source-balanced subset: {'train': 100, 'dev': 100, 'test': 100}; three seeds, validation macro-F1 selects checkpoints. Official split membership is retained. This is not a full benchmark.

| Inputs / training | Clean macro-F1 | Lower-face macro-F1 | Clean accuracy |
|---|---:|---:|---:|
| T / clean | 10.44% | 10.44% | 47.67% |
| A / clean | 11.63% | 11.63% | 47.33% |
| AT / clean | 10.40% | 10.40% | 51.33% |
| AVT / clean | 11.59% | 8.37% | 40.00% |
| AVT / augmented | 12.86% | 13.61% | 38.00% |

Direct face detection coverage: 0.969; visual input available for 298 of 300 examples. Results are weak and cannot establish cross-dataset robustness. Generic encoders, small training data, class imbalance, and unvalidated speaking-face association are limitations. QA contact sheets and per-example predictions are retained.

## Data preparation findings

- MER2024 labeled subset: 5030 clips matched to emotion labels and official subtitles; 834 missing valence labels remain null. The observed nonmissing valence range is [-5.0, 4.25]; no MOSI-scale assumption is imposed. No MER masks were generated.
- MELD archive extracted; missing expected clips by official split: {'train': 0, 'dev': 1, 'test': 0}. macOS metadata files are skipped. Prefixed auxiliary clips retain their source names because some differ from unprefixed clips with the same apparent ID; they are not silently substituted.
- MER2023 test1/test2 media and labels are independently checksum-verified and extracted: {'test3': 0, 'test1': 411, 'test2': 412}. Test3 has labels only in these small archives; the large training/unlabeled release is still downloading.
- Cross-year leakage risk: all 1657 MER2023 test IDs occur in the MER2024 labeled pool ({'test3': 834, 'test1': 411, 'test2': 412}); emotion disagreements: 0. Never train on the entire MER2024 labeled pool and claim MER2023 tests are independent held-out samples. The complete overlap list is saved locally.

## What remains

- Finish MER2023/MER2024 large archive transfers and whole-release verification; tmux session `mer-downloads` keeps them running.
- Resume MOSEI raw video after Google Drive quota clears; existing chunks are retained and tmux retries every 30 minutes.
- Connect authorized IEMOCAP/MAFW archives when provider approval and locations are available.
- Full protocol reproductions of MMIN/IF-MMIN/TFR-Net/MissModal/Social-MAE/MIME have not been run; cloned releases are for inspection. MissModal at the pinned commit contains no model/training source.
- Strengthen encoders, validate tracking, and compare recent methods under identical features.
