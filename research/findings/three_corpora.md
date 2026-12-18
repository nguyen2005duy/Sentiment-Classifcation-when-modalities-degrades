# Where speech noise hurts multimodal sentiment recognition

The clearest result is **greater sensitivity to transcript corruption than to direct acoustic corruption**. On all three corpora, each of six training seeds showed this pattern when averaging the two architectures. The magnitude was uncertain on MOSEI. This motivates a paper about noise propagation and the limits of current robustness methods. It does not establish a new classifier.

![Transcript loss and audio filter effects](../figures/three_corpora.png)

## Main comparison

Keep the surgical face overlay fixed. Start from unperturbed speech and its machine transcript. For a given noise draw, corrupt either the signal reaching HuBERT or the signal reaching Whisper, holding the other channel unchanged. Subtract the UAR loss caused by the acoustic change from the loss caused by the transcript change. A positive value means the transcript path caused greater loss. Both paths receive the same 5 dB white-noise realization in their respective interventions.

| Test set | Clips | Sources | Extra transcript loss | Below ten seconds | Negative recall difference | Positive recall difference |
|---|---:|---:|---:|---:|---:|---:|
| CMU-MOSEI | 128 | 109 | +3.47 [−1.09, 8.08] | +4.36 | +6.58 | +0.37 |
| MELD | 128 | 96 | +9.29 [3.17, 15.25] | +8.74 | +18.85 | −0.27 |
| CMU-MOSI | 656 | 31 | +6.08 [3.94, 8.34] | +5.85 | +9.72 | +2.44 |

Differences are percentage points. Each corpus is analyzed separately. The 95% intervals independently resample six training seeds and whole source videos or dialogues 8,000 times while pairing the methods and retaining both architectures. MOSEI and MELD use two noise draws per clip and MOSI uses one. Below ten seconds excludes 23, 3 and 51 clips respectively. Excluding the duplicate MOSI video changed joint UAR method contrasts by at most 0.003 points. All three test sets had been used in prior project work. These are exploratory comparisons without multiplicity correction.

## Which intervention helps?

Restricting the linear filter to audio increased masked shared-noise UAR by 0.59 points on MOSEI, 0.53 on MELD and 0.37 on MOSI. With seed and source uncertainty all three intervals include zero. Negative recall increased on all three corpora while positive recall decreased. The visual filter reduced clean MELD UAR consistently. Matching background noise during training failed to beat a control that exposed both streams to the same number of perturbations in different pairings.

The speech interventions use fixed encoders and synthetic white noise. The results do not identify which words changed the sentiment decision. A claim about natural noise, other ASR systems or the effects of negation would require further evidence. The common sign across seeds measures training stability on the same observations. It cannot substitute for new test sources.

## Supporting records

[Per-class effects](../results/three_corpora.csv) · [MOSI transfer](../results/mosi_transfer.md) · [Shared-noise controls](../results/shared.md) · [Training experiments](shared_noise.md) · [Reproduction](../results/submission_reproducibility.md)

## Training with a fixed dropout budget

Reference versus filtered-transcript embedding distance on the 256 paired training clips correlated with the embedding change under white noise (Spearman 0.41), with disagreement between independent noisy transcripts (0.29), and weakly with additional word error rate (−0.008). This signal measures feature instability more directly than the rise in word errors.

All four dropout treatments used 233,120 text drops apiece across 12 models. Each minibatch retained exactly the original number within each class and combination of other modality masks. Prioritizing unstable transcripts raised mean disagreement among dropped examples from 0.214 to 0.364. Against paired training, masked shared-noise UAR changed by +0.41 [−0.74, 1.76] on MOSEI, −0.43 [−1.73, 0.81] on MELD and +0.22 [−0.44, 0.83] on MOSI. No reliable gain emerged against random reassignment.

[Dropout design](../experiments/drop_protocol.md) · [Trial scores](../results/drop.md) · [Shared-noise comparisons](../results/drop_probe_effects.csv) · [Counts](../results/drop_exposure.csv)

## What changes under competing speech?

The same 128 clips per corpus received interference from four other source videos drawn from the MOSEI model-fit split. MOSI here is a uniform subset of its earlier 656 clips. Positive values below measure a shift toward positive predictions when switching from white noise to competing speech in the acoustic encoder alone. Video and the transcript from unperturbed speech stay fixed. The rates give equal weight to both sentiment classes.

| Corpus | Positive decisions, points | Mean positive probability, points | Extra transcript loss under competing speech, UAR points |
|---|---:|---:|---:|
| CMU-MOSEI | +5.29 [2.32, 8.95] | +5.32 [3.93, 6.82] | +6.73 [−0.79, 14.35] |
| MELD | +7.60 [4.28, 11.36] | +6.58 [5.10, 8.13] | +10.53 [3.47, 17.71] |
| CMU-MOSI | +4.54 [2.20, 7.41] | +5.72 [4.25, 7.49] | +6.70 [−0.34, 14.08] |

Every seed shifted toward positive sentiment under the acoustic change, and both true classes shifted in the same direction. However, changing the transcript alone produced less consistent shifts. The earlier negative-class disadvantage under white noise did not generalize to competing speech. This distinction is important because a higher positive prediction rate can hide lost negative recall when reporting aggregate accuracy.

The donors are drawn from distinct training videos. This simulation does not guarantee distinct speakers or reproduce a particular real acoustic environment. Each clip received only one such mixture. Confidence intervals condition on the generated mixtures and the two architectures.

[Paired effects](../results/babble.md) · [Class interaction](../results/babble_class.csv) · [Prediction shifts](../results/babble_drift.csv) · [Training hypothesis](../experiments/drift_protocol.md)
