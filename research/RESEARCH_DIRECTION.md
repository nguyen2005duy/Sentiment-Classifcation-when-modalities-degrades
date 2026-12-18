# Deep Learning with Multimodal Data in the Presence of Noisy or Degraded Modalities

## Central question

Can a training strategy preserve clean classification performance while improving predictions when one or more modalities deteriorate? Binary sentiment recognition on CMU-MOSEI and MELD is the application. The inputs are vision, audio and text. Facial occlusion is one visual stressor. Failure prediction supplies an optional training signal. The project evaluates a classifier that runs without an extra inference module.

## Criteria for a contribution

Use paired clean and degraded training as the reference. Report clean, individual, pairwise and simultaneous degradation, including conditions withheld from training. Assess UAR and macro-F1 alongside Acc-2, calibration error and the clean-to-degraded gap. A gain on clean examples or high recall in a separate failure audit does not establish robustness. Check transfer, paired uncertainty, simpler alternatives and any loss of clean performance before adopting a method.

## Vulnerability-guided training pilot

The original TMC loss includes clean and combined examples. The new auxiliary objective uses only model-fit training clips in their clean and individually perturbed views. After a one-epoch warm-up, consider clips still classified correctly on all four views with dropout off. Let L be the true-class log odds. Rank each clip by L(V) + L(A) + L(T) − 2L(C). Select the lowest scores up to floor(batch size / 20) and add 0.05 times mean negative log likelihood on their four views. The controls replace the ranking with either the lowest single or clean confidence, or random order. Each used 9,999 selections over three seeds. Inference stays identical.

| Change in UAR vs paired training, points | CMU-MOSEI | MELD transfer |
|---|---:|---:|
| Clean | −0.14 | +0.69 |
| Mean of single degradations | −0.27 | +0.04 |
| Mean of paired degradations | −0.18 | +0.45 |
| All three together | −0.17 | −0.04 |
| Unseen combined stress | −0.25 | +0.23 |

**Decision.** Keep the paired baseline. Under simultaneous degradation the paired 95% intervals were [−0.52, +0.16] and [−0.66, +0.63] respectively. Neither comparison against simpler selection gave a clear gain. Clean MELD improved while its clean-to-combined gap widened from 7.60 to 8.32 points. These exploratory results use previously inspected tests. Unseen stress means withheld during training. The noise experiment changes only the waveform decoded by Whisper, so direct acoustic robustness to additive noise remains untested.

[Full report](results/vulnerability.md) · [Per-seed metrics](results/vulnerability_metrics.csv) · [Paired intervals](results/vulnerability_contrasts.csv) · [Reproduction](results/submission_reproducibility.md) · [Training code](experiments/train_vulnerability.py)

## Prior work

[Robust-MSA](https://arxiv.org/abs/2211.13484) studies modality noise. [Analyzing Modality Robustness in Multimodal Sentiment Analysis](https://raw.githubusercontent.com/declare-lab/MSA-Robustness/main/Modality_Analysis_NAACL2022_FINAL.pdf) examines training with missing and noisy modalities. [Modality-balanced sample selection](https://www.mdpi.com/2504-4990/8/1/17) uses confidence differences to prioritize training samples. A claim of novelty based solely on perturbation or confidence ranking would be too broad.

## Completed comparison of training schedules

Can a model improve by experiencing each nonempty combination of degraded modalities during training? We trained five TMC schedules across three seeds with identical optimizer steps, network passes and modality dropout draws. The balanced rotation assigned all seven patterns to every training clip by epoch seven. A shuffled control preserved the exact counts of every pattern per epoch. Independent random sampling and an adaptive schedule driven by excess training loss tested two alternatives. Checkpoint selection used MOSEI development data alone.

| UAR in percent | MOSEI paired | MOSEI balanced | MELD paired | MELD balanced |
|---|---:|---:|---:|---:|
| Clean | 87.06 | 86.94 | 75.88 | 76.18 |
| All three degraded | 84.19 | 84.22 | 68.28 | 68.29 |
| Combined stresses held out of training | 81.29 | 81.17 | 65.84 | 66.13 |

**Decision.** Retain paired training. The change under all three degradations was +0.03 points on MOSEI (95% interval −0.40 to +0.46) and +0.01 on MELD (−0.74 to +0.79). The matched shuffle comparison also left the effect unresolved. These estimates do not establish equivalence. Held-out stresses used other mask styles and noisier transcripts. Noise was applied to the speech recognizer input only.

[Schedule report](results/schedule.md) · [Uncertainty plot](figures/schedule.png)

## Matched exposure and noisy transcripts

The [latest study](findings/composition.md) completed 42 runs comparing matched pair-only and mixed exposure, modality dropout and transcript replacement. Pair-only exposure fell short of the exploratory tolerance on Softmax transfer to MELD. Transcript replacement reduced the measured loss from added ASR noise while degrading clean performance. Keep the paired baseline and prioritize absolute noisy performance alongside clean performance. The subsequent ASR experiment tested preservation of reference text during training.

[Full results](results/composition.md) · [Per-seed scores](results/composition_metrics.csv) · [Paired contrasts](results/composition_contrasts.csv) · [Training exposure](results/composition_exposure.csv)

## Training with real and simulated transcript errors

The [60-run study](findings/asr_training.md) preserved clean reference text and compared real ASR errors with controlled changes in transcript embeddings. The development winner failed to improve noisy UAR on either test corpus. The following experiment tested a one-sided true-class margin penalty. Retain the paired baseline until a new method improves absolute degraded performance without a meaningful clean loss.

[Results](results/asr_training.md) · [Development scores](results/asr_development.csv) · [Test metrics](results/asr_metrics.csv) · [Paired contrasts](results/asr_contrasts.csv)

## Directional consistency

The [96-run comparison](findings/directional.md) showed an opposing shift in positive and negative recall. Class weighting reduced that trade-off but did not establish an advantage over the simpler weighted Brier control. Keep the baseline. The next study should isolate the acoustic and transcription consequences of the same waveform noise, with all methods frozen before evaluation.

[Results](results/directional.md) · [Training script](experiments/train_directional.py) · [Metrics](results/directional_metrics.csv)

## Shared waveform noise and feature filtering

The [shared-noise and filtering experiments](findings/shared_noise.md) directly corrupt acoustic and transcript inputs. Matching noise during training failed to outperform crossed realizations. The main transfer issue in the filter study was a clean MELD loss associated with visual filtering. Keep paired training as the baseline and report both absolute degraded UAR and clean performance. The next independent transfer check uses the [CMU-MOSI protocol](experiments/mosi_protocol.md).

## Three-corpus transfer check

The [CMU-MOSI transfer study](results/mosi_transfer.md) reproduced the higher loss through the transcript path seen on MELD. See [three-corpus findings](findings/three_corpora.md) and the [brief](results/speech_noise_brief.pdf). The linear audio filter shows positive average UAR changes in all three shared-waveform tests, with uncertain effects and an opposing shift in class recall. Treat this as an exploratory signal.

## Noise type and sentiment prediction stability

The clearest mechanism so far is a reproducible change in sentiment predictions under different interference types at the same SNR. A one-dimensional acoustic intervention reduced individual probability changes across all three corpora, while mean UAR under joint corruption did not improve. Keep the original paired reference. See the [mechanism study](findings/acoustic_direction.md), [accuracy and stability decision](findings/drift_decision.md) and [three-page summary](results/speech_noise_brief.pdf).

The [internal replication](results/replication.md) found lower class switching on 586 other foreground sources with different background recordings. Mean UAR differences remained uncertain. See the [severity check](results/severity.md), [phase control](results/phase.md) and [decision including ablations](findings/drift_decision.md).

## Joint acoustic and transcript errors

The [joint test](results/joint_speech.md) and [path decomposition](experiments/path_balance_protocol.md) show why improving direct acoustic stability can leave joint accuracy unchanged. Focus the paper on how changing one waveform affects two inputs to a multimodal classifier. Evaluate [matched transcript changes](results/paired_probe.md) and [directional changes](results/orient_probe.md) against the [same baseline and simple controls](results/transcript_summary.csv). Retain the paired baseline until a method consistently improves clean and degraded tradeoffs. [Evidence and limitations](findings/drift_decision.md).

## Multiple decodes of the observed waveform

A 320 ms alignment change reveals transcript-dependent decisions without requiring the clean waveform. Test whether averaging two embeddings adds value over equally expensive repeated decoding and probability averaging. Preserve the full negative result for using the other modalities to break ties. The [repeatability audit and controlled comparisons](findings/offset.md) separate waveform identity from decoder behavior.

## Decision criteria for two transcripts

The [beam and cost comparison](findings/beam_decision.md) distinguishes lower error against one greedy transcript from stronger claims about inference efficiency or improvements over conventional hypotheses. A source-disjoint validation check uses fixed classifier and calibration weights. Keep its results separate from the exploratory test probe. The [validation design](experiments/holdout_protocol.md) specifies a 0.5-point guardrail on unperturbed ASR and benchmarks against averaging prediction scores as well as beam embeddings.

## Current paper

The [four-page paper](paper/crossed/main.pdf) centers on whether the change in a noisy waveform reaches binary sentiment decisions primarily through its transcript or direct acoustic features. The [decision-level analysis](findings/crossed.md) reproduces the asymmetry in a form insensitive to probability rescaling that preserves the predicted class. The study supports a measurement contribution. Neither the shifted transcript method nor its confidence policy has established an advantage over the stronger controls. The mask-focused manuscript remains available as the earlier study.
