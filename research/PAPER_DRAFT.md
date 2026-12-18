# Does Masked Video Still Help When Speech Is Degraded? A Paired Study of Multimodal Sentiment and Calibration

Duy Nguyen

## Abstract

We evaluate how simulated lower-face occlusion changes the value of video for binary sentiment recognition when the audio and its automatic transcript are already degraded. Our protocol varies video, audio and transcripts separately on the same utterances. We train on CMU-MOSEI and evaluate 2,137 CMU-MOSEI clips and 989 MELD transfer clips across three seeds. For trusted multi-view classification (TMC), adding surgical-mask video to filtered audio and Whisper text improves pooled unweighted average recall (UAR) by 0.91 percentage points (95% source-group bootstrap CI [0.26, 1.57]). The masked-video gain is 1.06 points on CMU-MOSEI, while the MELD estimate is −1.36 points. TMC lowers pooled expected calibration error relative to uncalibrated softmax, from 0.086 to 0.022. Temperature scaling reduces softmax ECE to 0.033, and pooled negative log-likelihood provides no clear advantage for TMC over temperature-scaled softmax. These comparisons quantify when visible facial evidence remains useful and show why calibration should be evaluated against a calibrated baseline.

## 1. Introduction

A face covering can alter both the visual signal and the acoustic signal used by an automatic speech recognizer. Prior work has studied these three channels jointly using recordings of actors wearing masks and has established that acoustic attenuation depends on the covering. Multimodal sentiment benchmarks have also shown sensitivity to modality-specific corruptions. We study a narrower question using paired inputs from the same utterance. When audio and transcripts are already degraded, how much sentiment information does masked video add, and does that contribution persist on a different corpus? [Real masked multimodal emotion recognition](https://www.isca-archive.org/interspeech_2023/bujnowski23_interspeech.html) · [Face mask acoustics](https://doi.org/10.1121/10.0002279) · [Robust-MSA](https://arxiv.org/abs/2211.13484)

## 2. Protocol and models

We draw binary positive and negative utterances from the near-frontal cached subset, excluding neutral or zero-sentiment examples. Of 7,660 official CMU-MOSEI training utterances, 6,478 train the models and 1,182 from disjoint source videos fit the temperature. Another 813 CMU-MOSEI validation clips select epochs. Test clips comprise 2,137 CMU-MOSEI and 989 MELD utterances. MELD contributes no samples to fitting, calibration, or checkpoint selection. Source-video or dialogue identities define the resampling units. [CMU-MOSEI](https://aclanthology.org/P18-1208/) · [MELD](https://aclanthology.org/P19-1050/)

We derive text representations from RoBERTa-large, Twitter RoBERTa, and MiniLM. Audio uses HuBERT emotion features extracted from the original or 3.2 kHz low-pass-filtered waveform. Vision uses a frozen facial-expression ViT from the full-face view for the designated condition. The protocol uses landmark-aligned surgical, N95-style, and dark-cloth overlays, plus an absent-face control. No reference-transcript length, clean face crop, or clean audio backup feeds the degraded conditions. Feature scaling and PCA use the model-fit subset. PCA produces 256 text, 192 audio and 128 vision components.

The softmax transformer, TMC, and an uncertainty-gated evidential transformer use shared input features. All train with paired clean/reference and surgical-mask/filtered-audio/Whisper views. The N95 and dark-cloth views are held out of training. Training uses modality dropout and a paired feature-consistency penalty. The evidential losses use inverse-frequency sentiment class weights. The benchmark also evaluates a fixed three-model mixture and temperature-scaled softmax, with one temperature per seed estimated by minimizing negative log-likelihood on the training-only calibration subset. We use width 64, 12 epochs, and seeds 42, 43 and 44. [Trusted multi-view classification](https://arxiv.org/abs/2102.02051) · [Temperature scaling](https://proceedings.mlr.press/v70/guo17a.html)

## 3. Results

### How much does filtering affect Whisper?

An independent clean-audio control used the same greedy INT8 Whisper base.en decoder for paired versions of 256 clips, with 128 randomly selected per dataset. Pooled WER rose from 33.22% on clean speech to 35.19% after filtering, a change of 1.97 points (95% CI [1.23, 2.77]). It reached 43.80% with 5 dB noise alone and 48.10% with filtering and noise. This audit measures transcription sensitivity under a matched decoder. The sentiment runs below use the separate embedded-transcript cache. [Paired Whisper control](results/paired_whisper_wer.md)

### What does the remaining face contribute?

Holding filtered audio and Whisper text fixed, TMC achieves 79.12% pooled UAR without video, 80.03% with surgical-mask video, and 80.61% with clean video. The clean-to-masked change is −0.58 points (95% CI [−1.08, −0.10]). Masked video improves CMU-MOSEI UAR by 1.06 points over absent video (95% CI [0.14, 1.94]). On MELD the same contrast is −1.36 points (95% CI [−2.80, 0.03]). On MELD, swapping clean video for the masked version reduces UAR by 1.93 points (95% CI [−3.12, −0.82]). These estimates apply to feature substitutions under simulated occlusion. [Paired contrasts](results/submission_contrasts.md)

For TMC, the benefit of masked video over absent video was 2.42 UAR points larger on CMU-MOSEI than on MELD (95% CI [0.76, 4.09]). We estimated this difference by resampling source groups independently within each corpus 2,000 times, keeping conditions paired. The corresponding gaps were 0.25 points for softmax, 1.00 for EF-TMC and 0.87 for the mixture. All three intervals included zero. The evidence for a transfer gap is strongest for TMC. Corpus differences in recording conditions and label distributions preclude attributing the gap to a specific cause.

### Does patch location matter?
Earlier facial expression studies compared eye and mouth occlusion in [region-based recognition](https://doi.org/10.1587/transinf.E97.D.928). We tested whether patch location matters for sentiment with filtered audio and Whisper text held fixed. We sampled 160 test clips per corpus and re-encoded up to three frames per clip for all views. We centered the same 144 × 56 pixel rectangle on either the eye or mouth landmarks in a 224 × 224 crop, using blue pleated and solid dark versions. All 320 clips yielded usable crops.

Averaged over appearances, TMC scored 1.06 UAR points lower with the mouth covered than with the eyes covered (95% CI [−2.39, +0.17]). Both corpora showed the same direction. Relative to the same-frame clean baseline, mouth occlusion changed pooled UAR by −0.27 points and eye occlusion by +0.78 points. These estimates leave the role of mouth information unresolved. The rectangles can cover neighboring features, and the sample gives each corpus equal representation. [Equal-area results](results/equal_area_faces.md)

### Exploratory feature selection

A separate lightweight probe ranks facial dimensions by sentiment separation and change between clean and surgical-mask training pairs. Selecting 64 dimensions improves pooled visual-only UAR under the dark-cloth simulation from .531 with all features to .617. Selecting 64 by sentiment separation alone reaches .606. The UAR gain over that size-matched baseline does not repeat within each dataset, and fusion gains are inconclusive. This test motivates further analysis of the remaining visual signal rather than an accuracy claim for a new architecture. [Visual probe](results/stable_signal_probe.md) · [Fusion probe](results/stable_signal_fusion.md)

## 4. Scope and reproducibility

The overlays and common low-pass filter simulate selected mask effects. Face detection happens before the overlay, so the results concern recognition after a successful face crop. Changes in speech production, material-specific acoustics, and detector performance on real masked footage remain outside the study. The primary benchmark uses existing filtered Whisper transcripts. It contrasts them with reference text, so that difference includes ordinary ASR errors. Its 5 dB row changes the waveform used for transcription while keeping the classifier audio at the filtered condition. The cached HuBERT and Whisper pipelines cap clips at 10 and 12 seconds, respectively. The analysis is exploratory and the paired intervals are unadjusted.

[Reproduction commands and provenance](results/submission_reproducibility.md) · [Benchmark code](../experiments/run_submission_benchmark.py) · [Machine-readable metrics](results/submission_benchmark.json) · [Saved test probabilities](results/submission_benchmark.npz)

## Appendix. Calibration and supporting benchmarks

| Model in the surgical-mask, filtered-audio and Whisper condition | Pooled UAR / macro-F1 / ECE | CMU-MOSEI UAR / macro-F1 / ECE | MELD UAR / macro-F1 / ECE |
|---|---:|---:|---:|
| Softmax | .798 / .795 / .086 | .841 / .827 / .057 | .677 / .675 / .149 |
| Temperature-scaled softmax | .798 / .795 / .033 | .841 / .827 / .014 | .677 / .675 / .089 |
| TMC | .800 / .797 / .022 | .842 / .827 / .014 | .683 / .681 / .079 |
| EF-TMC | .798 / .795 / .080 | .840 / .826 / .047 | .681 / .679 / .149 |
| Evidential hybrid | .801 / .798 / .052 | .842 / .828 / .024 | .681 / .680 / .112 |

Temperature scaling leaves the class predictions unchanged. In the primary condition, the pooled TMC-minus-temperature-scaled-softmax NLL is +0.003 (95% CI [−0.005, +0.011]). CMU-MOSEI favors temperature scaling on NLL (+0.014, 95% CI [0.005, 0.023]), while MELD favors TMC (−0.021, 95% CI [−0.036, −0.006]). We report Acc-2, balanced recall, macro-F1, ten-bin ECE, NLL, Brier score, and seed standard deviations for each condition. All intervals use paired resampling of source groups with differences averaged over the three seeds. [Full benchmark](results/submission_benchmark.md) · [Paired contrasts](results/submission_contrasts.md)
