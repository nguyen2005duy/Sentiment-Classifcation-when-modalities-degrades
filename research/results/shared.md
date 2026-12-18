# When background noise changes both sound and transcript

The 72 training runs used TMC and Softmax, six fixed seeds and the same 12 epochs. The shared-noise arm changed the degraded pass for 256 of 6,478 fit clips. Each selected clip appeared six times with each noise draw in each channel before dropout. The crossed arm reversed the association between draws. The original arm used the unperturbed waveform for these clips. The base arm retained filtered audio and its Whisper transcript. Balanced and Brier use the previous loss controls.

Each test subset contains 128 clips. HuBERT and Whisper received identical waveform bytes for each matched pair. The unperturbed condition uses Whisper too. The two independent white noise draws have 5 dB SNR each and share source speech. Scores average over draws after calculating each metric. All probe contrasts below hold the synthetic surgical mask fixed. Intervals use 4,000 paired source bootstrap draws conditional on the fitted models. All comparisons are exploratory.

![Shared noise effects](../figures/shared.png)

## CMU-MOSEI

109 sources. Normalized transcripts differed between the two noisy draws on 94 clips. Word error rate was 30.5% on unperturbed speech and 40.4% averaged over noisy draws. The 23 clips at the ten-second cap may have incomplete speech relative to the full transcript.

| Matched test noise | UAR | Macro-F1 | Acc-2 | ECE | Gap |
|---|---:|---:|---:|---:|---:|
| base | 79.64 | 79.21 | 82.42 | 6.55 | 2.60 |
| balanced | 79.81 | 79.35 | 82.52 | 6.36 | 2.41 |
| brier | 79.65 | 79.19 | 82.39 | 6.46 | 2.50 |
| original | 79.76 | 79.29 | 82.45 | 6.40 | 2.49 |
| crossed | 81.07 | 79.64 | 82.29 | 6.53 | 1.55 |
| matched | 80.94 | 79.53 | 82.19 | 6.46 | 1.42 |

Gap uses unperturbed speech, Whisper and unobstructed video as the reference. Reported scores are percentages. The first three contrasts measure UAR lost relative to masked video with unperturbed speech. Remaining contrasts are signed UAR differences.

| Contrast | UAR points | Paired 95% interval |
|---|---:|---:|
| Only sound degraded | -1.09 | [-3.92, +1.23] |
| Only transcript degraded | +2.39 | [-1.43, +6.57] |
| Both degraded | +2.42 | [-2.27, +7.23] |
| Shared vs crossed at test | -0.44 | [-1.24, +0.11] |
| Matched vs crossed training | -0.13 | [-0.47, +0.20] |
| Matched vs paired training | +1.30 | [-0.20, +3.07] |

## MELD

96 sources. Normalized transcripts differed between the two noisy draws on 89 clips. Word error rate was 36.5% on unperturbed speech and 53.0% averaged over noisy draws. The 3 clips at the ten-second cap may have incomplete speech relative to the full transcript.

| Matched test noise | UAR | Macro-F1 | Acc-2 | ECE | Gap |
|---|---:|---:|---:|---:|---:|
| base | 60.46 | 60.22 | 63.02 | 16.94 | 11.09 |
| balanced | 60.65 | 60.43 | 63.31 | 16.20 | 11.06 |
| brier | 60.70 | 60.51 | 63.51 | 16.08 | 10.63 |
| original | 60.71 | 60.46 | 63.31 | 16.77 | 11.33 |
| crossed | 59.74 | 59.78 | 64.42 | 15.72 | 11.31 |
| matched | 59.62 | 59.64 | 64.29 | 15.56 | 11.19 |

Gap uses unperturbed speech, Whisper and unobstructed video as the reference. Reported scores are percentages. The first three contrasts measure UAR lost relative to masked video with unperturbed speech. Remaining contrasts are signed UAR differences.

| Contrast | UAR points | Paired 95% interval |
|---|---:|---:|
| Only sound degraded | -0.48 | [-2.42, +1.57] |
| Only transcript degraded | +8.81 | [+3.23, +14.41] |
| Both degraded | +8.23 | [+2.95, +13.50] |
| Shared vs crossed at test | -0.28 | [-0.75, +0.19] |
| Matched vs crossed training | -0.12 | [-0.40, +0.14] |
| Matched vs paired training | -0.84 | [-2.84, +1.13] |

## Interpretation

On MELD, replacing only the transcript cost 9.29 more UAR points than changing only the acoustic features [3.10, 15.28]. The corresponding estimate on MOSEI was 3.47 [−0.83, 7.99]. The noise realization itself had an uncertain effect on both corpora. These comparisons cannot establish equivalence.

Excluding clips that reached the duration cap left matched minus crossed training at −0.15 on MOSEI and −0.12 on MELD. On all 3,126 archive test clips, matched minus base clean UAR changed by −0.03 on MOSEI and +0.03 on MELD. The matched schedule has no demonstrated advantage. Only about 4% of training clips received new waveforms. Larger exposure and other noise types remain open questions.

## Did sentiment ranking improve?

Compared with paired training, matched training increased negative recall by 5.04 points on MOSEI and 6.66 on MELD while decreasing positive recall by 2.45 and 8.33 points. Predicted positive frequency fell by 3.22 points [−4.75, −1.94] and 7.26 points [−9.15, −5.45]. ROC AUC changed by +0.01 [−0.66, +0.70] and +0.33 [−0.87, +1.55]. These data are consistent with a shift toward negative predictions. The intervals still allow modest changes in ranking. [AUC and prediction rates](shared_rank_effects.csv).

Prior work already studied [noisy speech and text with one modality held clean](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2023.1039261/full). The more specific comparison here fixes both channel marginals and changes their pairing. It provides a control for future methods.

[Protocol](../experiments/shared_protocol.md) · [Metrics](shared_metrics.csv) · [Contrasts](shared_effects.csv) · [Class diagnostics](shared_class.csv) · [Sensitivity](shared_sensitivity.csv) · [Waveform audit](shared_audit.csv) · [Reproduce](submission_reproducibility.md)
