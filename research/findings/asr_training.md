# Does preserving reference text improve robustness to transcription errors?

**Decision.** Keep the existing paired classifier. The development-selected method did not improve noisy classification on either test corpus. None of the nine alternatives had higher mean noisy UAR than the paired baseline on both corpora. This is an exploratory comparison on previously inspected tests.

## Experiment

We trained ten variants for two architectures, three seeds and 12 epochs. The original paired baseline drops text with probability 0.25 on both passes. All alternatives preserve the reference text on the clean pass and change only how the degraded pass handles text. The HuBERT input remains filtered when Whisper receives extra noise. This isolates downstream transcript changes. It does not establish robustness to direct additive noise in the classifier audio branch.

We generated 2,048 ASR outputs from 768 MOSEI fit clips and 256 development clips with and without added noise. Both versions used 3.2 kHz filtering, the same audio prefix, and greedy INT8 Whisper base.en. At 5 dB SNR, word error rate rose from 33.35% to 48.13% on fit clips and from 32.95% to 45.25% on development clips. The official test predictions used the separate archived Whisper pipeline. Decoder precision and duration limits differ, so the development-to-test gap can have multiple causes.

The leading candidate took one of the eight closest filtered transcript embeddings from another training source video. It added half of that neighbor's noisy-minus-filtered embedding difference to the current ASR embedding during training. Retrieval, projection fitting and augmentation used model-fit clips only. No inference parameters changed.

We fixed the selection rule before test scoring. Eligible candidates had to preserve clean development UAR within 0.5 points of baseline or improve it. The neighbor method ranked first by mean clean, filtered and noisy development UAR (85.66% versus 85.15% baseline). Its noisy development UAR was 81.77% versus 80.77%. The noisy development sample contained only 256 clips, and selecting among multiple candidates can inflate apparent gains.

## Held-out results

Mean over TMC, Softmax and three training seeds. Noisy UAR averages three mask styles with filtered audio and noisy ASR. Differences use unrounded values and paired source-group intervals.

| Corpus | Baseline clean | Selected clean | Baseline noisy | Selected noisy | Noisy change (points, 95% CI) |
|---|---:|---:|---:|---:|---:|
| MOSEI | 87.24 | 86.99 | 79.57 | 79.53 | −0.03 [−0.33, +0.27] |
| MELD | 75.70 | 75.51 | 64.23 | 64.15 | −0.09 [−0.78, +0.57] |

The neighbor method also lacked a clear advantage over random training-pair differences. Direct substitution of real noisy transcripts on 768 fit examples compared with fresh filtered transcripts gave +0.13 points on MOSEI [−0.06, +0.34] and −0.04 on MELD [−0.46, +0.38]. These intervals apply to the tested sample size, severity and training recipe.

The baseline's noisy transcript changed a correct decision to an error for 7.29% of MOSEI and 11.31% of MELD predictions. With the neighbor method those rates were 7.32% and 11.26%. MELD also showed 7.31% recoveries under the baseline. A useful future objective should preserve correct decisions while allowing recoveries, since an unconditional consistency term could suppress both. That mechanism has not been established experimentally.

## Positioning and next test

[Modality robustness studies](https://aclanthology.org/2022.naacl-main.50/) have already investigated training with noisy modalities. [ASR-aware sentiment refinement](https://aclanthology.org/2022.findings-acl.109/) focuses on sentiment-bearing errors. [Feature-space augmentation research](https://link.springer.com/article/10.1186/s40537-021-00419-9) includes interpolation, extrapolation and difference vectors. The controlled comparison is more defensible than claiming a new augmentation family.

The next training hypothesis is a directional consistency loss. For a matched less-degraded and more-degraded training pair, penalize only a decrease in the true-class margin when the less-degraded pass is correct. Retain the classification loss on both views. Test against symmetric consistency, ungated margin loss and the baseline at equal training cost. Evaluate separate audio, video and transcript changes, then simultaneous changes. Require improvements in absolute noisy UAR and macro-F1 with a clean-performance safeguard, and confirm the frozen choice on new data.

[Protocol](../experiments/asr_protocol.md) · [Full results](../results/asr_training.md) · [Prediction changes](../results/asr_transitions.md) · [Figure](../figures/asr_training.png) · [Reproduction](../results/submission_reproducibility.md)
