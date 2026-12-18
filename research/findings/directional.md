# Directional consistency under multimodal degradation

## Decision

Keep the paired baseline. The directional penalty reduced some harmful prediction changes, but opposite changes in class recall offset one another. A class-balanced extension mitigated the trade-off. Its advantage over a much simpler weighted classification loss remains uncertain.

## Design

We ran 96 fixed-epoch fits on MOSEI using TMC and Softmax, six seeds (42–47) and eight training objectives. Seeds 45–47 extend the training replication on the same test clips. The main experiment varied whether the penalty requires a correct clean prediction and whether it activates only for a drop in true-label probability. Only the extra penalty uses a detached reference. The original classification and paired feature objectives remain active. Two additional class-weighted arms followed inspection of class recall. No test information was used to fit parameters. The analysis is exploratory because the test corpora informed earlier hypotheses and the follow-up design.

With both restrictions, the additional per-example loss is the squared positive part of the clean minus degraded true-label probability, multiplied by an indicator that clean probability exceeds 0.5. Both training views are subject to shared modality dropout and stochastic network dropout. For the class-balanced version, we multiply by 6478 divided by twice the fit count of the true class (1,848 negative, 4,630 positive). The simpler control uses those same weights with squared error on the degraded true-label probability alone.

## Interpretation

On MOSEI with three degraded inputs, the original directional objective increased positive recall by 0.91 points and reduced negative recall by 1.07. On MELD it increased positive recall by 2.44 points and reduced negative recall by 2.33. This explains why the MOSEI reduction in harmful flips (−0.28 points across all predictions) did not improve the primary balanced metric. Class weighting reduced these opposing shifts.

| Balanced directional vs paired, UAR points | MOSEI | MELD |
|---|---:|---:|
| Clean | −0.08 [−0.19, +0.03] | −0.11 [−0.31, +0.08] |
| Three degraded inputs | +0.11 [−0.03, +0.25] | +0.10 [−0.18, +0.38] |
| Three mask styles with noisier ASR | +0.15 [+0.02, +0.29] | +0.02 [−0.20, +0.24] |

The small MOSEI gain with noisy transcripts was positive in each of six seed averages over both architectures. Its estimate on MELD was close to zero. On the primary three-input test, balanced directional minus weighted Brier was +0.05 points on MOSEI [−0.10, +0.21] and −0.10 on MELD [−0.36, +0.16]. The intervals use source-group resampling and are unadjusted for the exploratory comparisons. The 5 dB perturbation affects the transcription input only. Direct noise in the classifier audio branch remains untested.

## Prior work and next hypothesis

[Positive-congruent training](https://openaccess.thecvf.com/content/CVPR2021/papers/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.pdf) emphasizes preserving correct decisions across model updates. [Multimodal sentiment work](https://www.mdpi.com/2079-9292/15/16/3624) already uses clean–corrupted consistency. The current controls isolate the direction of the loss and the class trade-off. They do not justify claiming a new general principle of consistency training.

A stronger confirmation would freeze the balanced penalty, weighted Brier and baseline and vary whether the same acoustic noise reaches the audio encoder, ASR, or both. Use matched waveform prefixes and decoders. This distinguishes shared upstream corruption from independent feature substitutions. Reserve new source groups for confirmation before claiming a general improvement.

[Full report](../results/directional.md) · [Per-seed effects](../results/directional_effects.csv) · [Protocol](../experiments/directional_protocol.md) · [Figure](../figures/directional.png) · [Reproduction](../results/submission_reproducibility.md)
