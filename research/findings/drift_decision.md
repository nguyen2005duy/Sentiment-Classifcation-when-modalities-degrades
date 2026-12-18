# Does stability translate into better sentiment recognition?

**Keep the paired classifier as the primary accuracy baseline.** Removing the acoustic direction reduced the change in predictions between interference types. It failed the accuracy criterion for adopting a new method.

## Individual examples

Under acoustic-only corruption, the class-balanced mean absolute change in positive probability fell by 2.50 points on MOSEI, 2.95 on MELD and 2.52 on MOSI. The paired seed and source intervals were [−3.57, −1.55], [−3.83, −2.14] and [−3.76, −1.53]. The effect survives taking the absolute value for each clip before averaging, so opposing changes alone cannot explain it.

The predicted class changed less often, from 5.51% to 3.63% on MOSEI, 7.69% to 5.15% on MELD and 4.69% to 2.26% on MOSI. In the acoustic-only condition, balanced recall requiring a correct answer under both noise types rose by 0.86, 1.41 and 1.03 points. These secondary endpoints were added after observing the aggregate shift. When the same disturbance also reached Whisper, the gains in both-correct recall were inconsistent and mean UAR fell slightly in every corpus.

## Audio controls

Muting audio in the baseline at inference improved joint MELD UAR by 3.55 [0.47, 6.92] points. Training the same architecture with the acoustic input fixed to zero gave +1.81 [−0.85, 4.46] on MELD, +0.44 [−2.75, 4.06] on MOSEI and −0.81 [−3.32, 1.55] on MOSI. In the original full MOSEI archive, the zero-audio training control lost 1.27 points on noisy ASR, where the direct acoustic channel is low-pass filtered. Always removing audio is not a reliable strategy. All these methods still use speech through Whisper.

## Paper scope

A defensible research question is whether two interference types of equal SNR induce a reproducible directional change in multimodal sentiment decisions, and whether that direction can be removed while preserving useful information. The experiments support a reproducible shift in these data and its partial removal. They do not establish a robust accuracy improvement, a universal direction across encoders, or a first use of linear projection. The intervention was developed after examining the same three test corpora. Independent sources, other signal-to-noise ratios and different interference recordings are needed for confirmation.

[Mechanism](acoustic_direction.md) · [Per-clip stability](../results/drift_switch.csv) · [Audio ablations](../results/silent_comparison.md) · [All controls](../results/drift_probe.md) · [Reproduce](../results/submission_reproducibility.md)

## Sensitivity to noise level and score compression

The same correction trained with 5 dB mixtures reduced mean absolute changes in positive probability and class switches at all three noise levels on all three datasets. These nine settings reuse the same 384 clips. Average each clip over 0, 5 and 10 dB before resampling to avoid treating these measurements as independent.

| Corpus | Probability change Δ | Decision switches Δ | Mean UAR Δ | Correct under both Δ |
|---|---:|---:|---:|---:|
| CMU-MOSEI | −2.42 [−3.31, −1.64] | −2.19 [−3.94, −0.75] | −0.04 [−0.77, 0.55] | +1.06 [0.20, 2.08] |
| MELD | −2.68 [−3.44, −2.00] | −2.45 [−4.22, −1.05] | −0.24 [−1.01, 0.44] | +0.98 [−0.02, 2.17] |
| CMU-MOSI | −2.40 [−3.42, −1.60] | −2.40 [−4.36, −0.93] | −0.20 [−0.94, 0.41] | +1.00 [0.34, 1.85] |

The outcomes are related. In binary classification, recall requiring correctness under both conditions equals mean recall minus half the rate of changed decisions, using identical class weights. These are complementary descriptions of the same paired data. When requiring correctness on all six noise and severity combinations, no clear advantage remained.

Probability stability persisted after calibrating a separate temperature on the reserved MOSEI training calibration partition for every seed and architecture. The reductions were 1.91 to 2.87 points across the nine settings. Matching each model's logit standard deviation to the baseline on the same calibration partition also preserved the pattern. The simpler control using a competing-speech versus clean direction reduced switches in all nine settings as well, so improvement versus the baseline alone does not prove that contrasting noise types is necessary.

[Severity results](../results/severity.md) · [Averaged controls](../results/severity_compare.csv) · [Calibration](../results/confidence_effects.csv)

## Source-disjoint internal replication

We withheld the fitting of any new parameter, used 439 other MOSEI test videos and 147 other MELD dialogues, and drew interference from distinct training sources in the calibration partition. This replication samples one utterance per foreground source. It reuses official corpora and earlier archive test clips. Only the new paired acoustic contrasts are fresh.

| Fixed transcript | Source groups | Switch change | Mean UAR change | Correct under both change |
|---|---:|---:|---:|---:|
| MOSEI reference | 439 | −1.94 [−3.22, −0.76] | −0.23 [−0.72, 0.22] | +0.74 [0.09, 1.48] |
| MOSEI Whisper | 439 | −2.31 [−3.54, −1.15] | +0.18 [−0.50, 0.85] | +1.33 [0.40, 2.39] |
| MELD reference | 147 | −2.51 [−4.20, −0.98] | +0.18 [−0.74, 1.07] | +1.44 [0.43, 2.64] |
| MELD Whisper | 147 | −2.70 [−4.54, −1.06] | +0.72 [−0.19, 1.70] | +2.06 [0.76, 3.64] |

All 586 acoustic differences had positive projections onto the earlier direction. Halving the acoustic features was less effective at preventing switches. Averaging the probabilities from the original and muted networks required two passes and performed at least competitively. Muting direct audio ensures invariance when transcripts are fixed and was competitive on accuracy. A stability method needs to demonstrate a benefit from retaining useful acoustic information.

The phase-randomized surrogate retained the competing-speech magnitude spectrum but produced only 33.0% to 35.6% of the acoustic displacement from white noise along this direction. Temporal structure and other higher-order properties may contribute. This test does not establish a semantic explanation.

[Replication](../results/replication.md) · [Attenuation controls](../results/attenuation.csv) · [Phase control](../results/phase.md)

## When interference also changes the transcript

On the same 586 sources, feed each 5 dB mixture to both encoders and hold the surgical mask fixed. Relative to paired training, the acoustic projection changed joint UAR by −0.26 [−0.99, +0.41] points on MOSEI and +0.32 [−0.59, +1.25] on MELD. The intervals for correct decisions under both mixtures also included zero. [Joint results](../results/joint_speech.md).

An exploratory decomposition helps explain this. Cross the two noisy audio inputs with the two noisy transcripts. For each clip and fitted model, change only the transcript from white noise to competing speech, averaging the change in predicted positive probability over the two possible acoustic inputs. Square that average. Repeat with the acoustic and transcript roles reversed. Weight the classes equally and average over models. The following ratio divides the first mean square by the second. It measures sensitivity to these two backgrounds.

| Corpus | Transcript / audio [95%] | Audio before → after | Transcript before → after |
|---|---:|---:|---:|
| MOSEI | 6.43 [4.34, 9.42] | 95.61 → 30.65 | 615.09 → 620.50 |
| MELD | 5.19 [3.04, 8.75] | 118.96 → 53.43 | 617.60 → 625.61 |

The component values are squared percentage points. The correction reduced acoustic sensitivity by about 68% and 55% respectively and left transcript sensitivity largely unchanged. Matching versus crossing interference types did not clearly affect switching. This comparison concerns sensitivity, not the relative number of errors caused by each encoder. [Definition](../experiments/path_balance_protocol.md) · [All contrasts](../results/path_balance.csv).

## Learning from transcript changes

A bank of 256 MOSEI fit clips from 232 videos supplied matched changes between original and noisy transcript embeddings. White and competing speech changes had a normalized inner product of 0.406, falling to −0.006 after shuffling. Both matched changes subtract the same original decode. Averaging the changes and injecting them during training with random signs gave −0.02 and −0.11 joint UAR points against baseline. Gains over mismatched changes were +0.15 [−0.23, +0.57] and +0.11 [−0.54, +0.80]. Matching has no clear advantage. [Protocol](../experiments/paired_protocol.md) · [Joint test](../results/paired_probe.md) · [Archive](../results/paired.md).

One white-noise change per donor was the most promising simple control on the noisy archive. After averaging architectures, noisy UAR improved in all six seeds on both corpora. A follow-up resampling both seeds and sources gave +0.30 [+0.04, +0.57] on MOSEI and +0.39 [−0.06, +0.83] on MELD. Gains against Gaussian noise were +0.17 [−0.12, +0.46] and +0.24 [−0.34, +0.82]. Neither clean-to-noisy gap reduction was conclusive. These exploratory intervals account for seed variation excluded by the fixed-model archive table. The joint test uses some of the same foreground clips as the archive. [Follow-up estimates](../results/single_check.csv).

Prior work already covers [embedding perturbation](https://arxiv.org/abs/1605.07725), [augmentation for ASR errors](https://aclanthology.org/2020.nlp4convai-1.8/) and [multimodal sentiment robustness under simulated ASR errors](https://link.springer.com/article/10.1007/s12559-026-10670-y). The specific empirical question here is how the same physical disturbance propagates through two encoders and which part a training intervention changes. The literature check cannot establish priority.

## Does orientation matter?

Forcing the same perturbation to point toward the midpoint of the two sentiment classes changed joint UAR by +0.20 [−0.54, +0.93] and −0.05 [−1.32, +1.15] relative to baseline. Against random signs the effects were +0.23 [−0.31, +0.78] and +0.06 [−1.14, +1.27]. Correctness under both backgrounds fell 0.11 points on MOSEI and rose 0.42 on MELD. The proposed method fails the joint criteria. Across the two experiments, ten training conditions, two architectures and six seeds yielded 120 new fits. Keep the original paired reference. A fresh test of single-draw augmentation against matched-energy Gaussian noise is justified before developing more elaborate orientation rules.

[Orientation protocol](../experiments/orient_protocol.md) · [Joint test](../results/orient_probe.md) · [Archive](../results/orient.md) · [Both architectures and clean guardrails](../results/transcript_summary.csv)

## MOSI transfer check

Applying the frozen models to all 656 non-neutral clips from 31 MOSI test videos gave a joint UAR difference of −0.007 [−0.579, +0.635] points for the single white draw versus baseline and +0.068 [−0.548, +0.766] versus Gaussian noise. Clean UAR changed by −0.048 points against baseline. Removing either duplicate left the conclusion unchanged. The masked ASR to joint gap narrowed by 0.34 points because unperturbed masked UAR fell, while joint UAR stayed essentially unchanged. This weakens the case for advancing the single-draw control. The MOSI test uses white noise alone and had previously been examined with other interventions.

[Transfer protocol](../experiments/transfer_asr_protocol.md) · [Scores](../results/transfer_asr_metrics.csv) · [Paired effects](../results/transfer_asr_effects.csv)

## A second decode of the same input

[The alignment study](offset.md) tested moving the waveform within the recognizer window, allowing the frozen multimodal model to process two plausible transcripts. The text-free tie-breaker failed. Averaging embeddings showed a stronger result than training with synthetic transcript perturbations on the same joint probe. This remains a candidate with additional inference cost. The appropriate controls include the shifted transcript alone, a second unshifted decode and averaging the two predictions. [Same-batch transfer](../results/alignment_mosi.md).
