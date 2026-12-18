# How speech interference affects multimodal sentiment decisions

**The transcript was the most sensitive of the two speech inputs.** On both CMU-MOSEI and MELD, changing the transcript while holding the audio features fixed reversed more sentiment decisions than changing the audio features while holding the transcript fixed. On MOSEI, the transcript also accounted for most of the performance loss. On MELD, many reversals corrected an earlier error, leaving more uncertainty about the net loss.

## 1. What louder competing speech changed

We tested the same 409 MOSEI clips and 196 MELD clips at two levels of competing speech. Moving from 10 to 0 dB signal-to-noise ratio made the interference louder. We kept the foreground recording, background speakers, visual mask and classifier fixed. We paired each transcript with the direct audio features from each noise level. This gave four predictions per clip for each model and first transcript alignment.

The table gives equal weight to positive and negative sentiment. **Switches** count all reversals. **Harm** counts correct decisions that became wrong. **Fixes** count wrong decisions that became correct. Subtracting fixes from harm gives the loss in unweighted average recall (UAR), the mean of the two class recalls. Each row averages over both settings of the other input.

| Dataset | Input changed | Switches (%) | Harm (points) | Fixes (points) | Net UAR loss (points) |
|---|---|---:|---:|---:|---:|
| MOSEI | Transcript | 27.68 | 20.21 | 7.47 | 12.74 |
| MOSEI | Direct audio | 5.18 | 2.93 | 2.25 | 0.68 |
| MELD | Transcript | 32.16 | 18.53 | 13.63 | 4.90 |
| MELD | Direct audio | 5.72 | 2.75 | 2.97 | −0.22 |

On **MOSEI**, first-pass UAR fell from 78.31% to 64.89%. The transcript contributed 12.74 of the 13.42 points lost. The difference between the two contributions was 12.06 points, with a 97.5% paired interval of [6.77, 17.08].

On **MELD**, UAR fell from 65.13% to 60.45%. Changing the transcript fixed nearly twice as many errors in balanced terms as on MOSEI. The estimated difference between the two loss contributions was 5.13 points [−2.11, 12.44]. The interval includes zero. The small negative estimate for direct audio is also consistent with no effect.

The excess switch rate for the transcript was clear on both datasets. It was 22.50 points [18.55, 26.62] on MOSEI and 26.44 [21.48, 31.68] on MELD. The practical lesson is to count both the mistakes and the corrections behind a switch rate.

[Paired experiment](paired_severity.md) · [Path estimates](../results/severity_paths_effects.csv) · [Per-run metrics](../results/severity_paths_metrics.csv)

## 2. Does the pattern hold when the kind of noise changes?

A separate experiment kept the signal-to-noise ratio at 5 dB and switched the background between white noise and competing speech. The primary comparison used an unshifted greedy transcript and a fixed simulated surgical mask. The transcript produced more reversals in all four groups.

| Dataset and split | Clips | Transcript switches | Direct audio switches | Difference in points [98.75% interval] |
|---|---:|---:|---:|---:|
| MOSEI test | 439 | 17.26% | 6.41% | 10.85 [6.41, 15.81] |
| MOSEI validation | 241 | 13.42% | 5.88% | 7.54 [1.97, 13.65] |
| MELD test | 147 | 19.97% | 7.18% | 12.79 [5.64, 20.62] |
| MELD validation | 101 | 22.44% | 7.68% | 14.77 [5.73, 24.64] |

The direction held in all 60 combinations of dataset split, video setting and transcript method, and in 718 of 720 individual architecture-by-seed comparisons. These checks share models and clips. They measure consistency across settings and should not be counted as independent replications.

[Noise-type experiment](crossed.md) · [Estimates](../results/crossed_effects.csv) · [Decision patterns](../results/crossed_patterns.csv)

## 3. Can a second transcript repair the damage?

The control requests a second greedy decode for the least confident quarter of clips, shifts the start of the recording by 320 ms of silence, and averages the two transcript embeddings before fusion. On the 605-clip cohort at 5 dB, this raised MOSEI UAR by 1.00 point and lowered MELD UAR by 0.75 points relative to the first pass. These are point estimates.

| Alternative at 5 dB | MOSEI change vs control | MELD change vs control |
|---|---:|---:|
| Use beam search on the same requests | −2.00 | +0.92 |
| Correct words that differ between transcripts | −0.02 | +0.09 |
| Schedule requests by predicted loss of sentiment words | +0.01 | +0.09 |
| Keep the first label when shared words support it | −0.44 | −0.16 |

None reliably improved both datasets. The shared-word rule also reduced UAR on unperturbed MELD test audio by 0.67 points relative to the first pass, exceeding the 0.5-point safeguard. The lexical correction and scheduling rule stayed within that safeguard. On the separate MOSI transfer group, their 5 dB changes were +0.04 and −0.06 points. Equal numbers of requests do not ensure equal computing cost.

At 0 dB on MELD, the confidence schedule fixed 2.89 balanced recall points and lost 3.28. A second transcript can change the model's mind while making the result worse. **The open question is whether a model can predict which reversals will correct an error.**

[Decoder comparisons](quota.md) · [Lexical controls](edittrust.md) · [Fixes and harms](../results/edittrust_ceiling.csv) · [Decoder uncertainty](../results/severity_decode_boot.csv)

## 4. Scope and evidence limits

- The study concerns binary sentiment under simulated interference. Automatic speech recognition and the visual mask remain active in the original-audio comparison. The experiments do not establish robustness to natural background noise or unrestricted video conditions.
- TMC and Softmax used six paired training seeds each. Paired intervals resample foreground sources and training seeds. The severity study used 12,000 draws. The 97.5% and 98.75% intervals adjust for two and four comparisons respectively, without accounting for every exploratory hypothesis tested over the project.
- Fitting and calibration used training data. The newer clips reuse source videos or dialogues seen in earlier experiments. Some early mixtures used calibration clips as background interference. The severity study used background donors from the separate classifier-fit pool. These details limit claims of independent transfer.
- The recognizer-confidence pilot stopped after the training analysis. It supplies no held-out evidence for a new method.

For the 605-clip cohort, the table below shows first-pass performance. All entries are percentages. Acc-2 is binary accuracy. ECE is ten-bin expected calibration error, where lower values are better.

| Dataset | Audio | UAR | Macro-F1 | Acc-2 | ECE |
|---|---|---:|---:|---:|---:|
| MOSEI | Original | 80.09 | 80.11 | 83.93 | 5.53 |
| MOSEI | 10 dB | 78.31 | 79.35 | 83.94 | 6.04 |
| MOSEI | 5 dB | 73.63 | 74.44 | 80.09 | 7.53 |
| MOSEI | 0 dB | 64.89 | 64.75 | 71.37 | 9.82 |
| MELD | Original | 67.39 | 67.36 | 68.32 | 14.94 |
| MELD | 10 dB | 65.13 | 65.16 | 65.71 | 15.16 |
| MELD | 5 dB | 65.22 | 65.18 | 65.43 | 14.93 |
| MELD | 0 dB | 60.45 | 60.41 | 60.93 | 18.75 |

[Full metrics](../results/severity_decode_summary.csv) · [Training-only pilot](../results/asrscore_training.csv)
