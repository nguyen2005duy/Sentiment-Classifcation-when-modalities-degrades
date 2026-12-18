# Is shifting speech more useful than conventional beam search?

**The alignment approach improved the point estimates, but its advantage over beam search is uncertain and it cost more.** The project should describe a controlled study of how acoustic degradation reaches sentiment through transcription. A claim of a superior decoder or fusion algorithm exceeds the evidence.

## Paired comparison

All models use two frozen architectures and six training seeds. Each of 439 MOSEI videos and 147 MELD dialogues supplies one foreground clip, with a fixed visual mask and the same noise reaching the audio encoder and speech recognizer. Joint UAR averages 5 dB white noise and competing speech. The standard comparator averages embeddings from the two candidates of one width-two beam search. The proposed intervention averages embeddings from two greedy decodes, one shifted by 320 ms. There is no extra speech content.

| Corpus | One greedy | Beam average | Alignment average | Alignment minus beam [95%] |
|---|---:|---:|---:|---:|
| MOSEI | 75.77 | 76.83 | 77.39 | +0.56 [−1.29, +2.38] |
| MELD | 63.52 | 65.24 | 65.91 | +0.67 [−2.35, +3.65] |

Relative to beam search, correctness under both backgrounds changed by +1.01 [−1.89, +3.86] and +1.03 [−3.69, +5.78] points. Unperturbed ASR differences were −0.03 and +0.03. The beam pair and alignment pair differed in normalized word sequence at similar rates under noise. For example, with white noise the rates were 64.69% and 65.38% on MOSEI. Simple diversity counts provide little explanation. Intervals independently resample training seeds and foreground sources, conditional on cached decodes. The same clips had already motivated the approach.

[Protocol](../experiments/beam_protocol.md) · [Full comparison](../results/beam.md) · [Per-seed metrics](../results/beam_metrics.csv)

## Decoder cost

Across eight warmed batches of 24 waveforms, the two greedy passes consumed 1,278 CPU ms per waveform versus 720 for beam search, a ratio of 1.77. The corresponding elapsed times per waveform in a batch were 1,372 and 782 ms. The CPU ratio ranged from 1.40 to 2.17 across batches. These are throughput measurements on shared CPU hardware. They include mel extraction and speech recognition and exclude file access, text encoders and multimodal classification. They do not estimate single-request latency. [Timing summary](../results/beam_cost.csv).

## Selective decoding

A new rule divided the score change after muting text by the original distance to the class boundary. This ratio lost to simple low confidence in every corpus, even after equalizing the number of requests. The equal-count UAR differences were −0.24 points on MOSEI, −0.92 on MELD and −0.34 on MOSI. All three intervals include zero.

The low-confidence control used a fixed threshold for each model. It targeted 25% of 1,182 held-out MOSEI training calibration clips. Domain shift raised the actual rates substantially, particularly on MELD. No threshold was fitted to a test distribution.

| Corpus | Second requests | Noisy UAR Δ vs single [95%] | Noisy UAR Δ vs always [95%] |
|---|---:|---:|---:|
| MOSEI | 29.97% | +1.55 [0.38, 2.79] | −0.07 [−0.49, 0.28] |
| MELD | 49.60% | +1.91 [−0.12, 4.11] | −0.48 [−1.40, 0.28] |
| MOSI | 33.31% | +0.95 [−0.46, 2.42] | −0.29 [−0.67, 0.08] |

These request rates simulate conditional execution from cached hypotheses. They do not prove a reduction in elapsed time or equivalence to always decoding twice. MOSI uses white noise alone. A post-hoc comparison to averaging beam embeddings gave +0.48 [−1.28, +2.32] on MOSEI and +0.19 [−2.84, +3.14] on MELD. The extra sensitivity calculation is unsupported. Keep plain confidence as the selective reference.

[Selective protocol](../experiments/redecode_protocol.md) · [Budget controls](../results/redecode.md) · [Secondary contrasts](../results/beam_selective.csv)

## Novelty boundary

[Multi-pass speech recognition](https://www.isca-archive.org/interspeech_2005/vanhoucke05_interspeech.html) already uses runtime decisions about a second pass. [N-best ASR work](https://aclanthology.org/2021.acl-short.14/) explores multiple transcription hypotheses in downstream language understanding. [Selective test-time augmentation](https://www.sciencedirect.com/science/article/pii/S0020025523007338) also predates this study. An [engineering benchmark of speech padding](https://github.com/MSKazemi/yazses/blob/main/docs/benchmarks.md) investigated leading silence for initial-word recognition. A [multimodal emotion study](https://ejournal.uinbukittinggi.ac.id/ijokid/article/view/11652) reports limited gains from acoustic test-time augmentation. This review does not establish priority for a particular combination.

The defensible contribution is a test of how input alignment changes transcript-dependent sentiment decisions under two matched disturbances, with repeatability, conventional decoding and inference-cost controls. A separate validation experiment tests whether the improvement transfers to source groups outside the discovery probe.

## Validation outcome

The frozen comparison on 241 additional MOSEI validation videos and 101 MELD validation dialogues failed both accuracy criteria. The unperturbed guardrail passed on point estimates. Both methods retained the existing MOSEI-only model and calibration parameters. These sources were disjoint from the discovery probe. The MOSEI validation pool had earlier development use.

| Dataset | Joint UAR change vs greedy | vs beam embeddings | vs prediction average |
|---|---:|---:|---:|
| MOSEI | +0.91 [−1.17, +3.19] | +1.40 [−0.58, +3.56] | +0.62 [−0.37, +1.87] |
| MELD | −0.21 [−3.27, +2.78] | −0.94 [−5.13, +3.43] | −0.33 [−2.05, +1.05] |

The confidence rule requested a second transcript on 26.33% and 43.48% of noisy examples respectively, gaining +0.86 [−0.97, +2.85] and +0.45 [−2.05, +2.98] against one greedy decode. The evidence supports neither a general accuracy gain nor a claim of superior efficiency.

A secondary check repeated the crossed input analysis. Switching noise type in the transcript path produced 4.91 [2.75, 8.36] times the mean squared change in positive probability of switching direct audio on MOSEI, and 5.82 [3.51, 9.82] times on MELD. This repeats the direction of the earlier 6.43 and 5.19 results. All four validation contrasts for additional UAR loss through the transcript path included zero. Sensitivity to the interference type is more reproducible here than a difference in classification error.

[Validation scores](../results/holdout.md) · [Checks](../results/holdout_decision.csv) · [Source comparisons](../results/holdout_summary.csv) · [Crossed paths](../results/holdout_paths.csv)
