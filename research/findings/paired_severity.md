# Paired competing-speech stress test

## Question and controls

The intervention chooses between asking for a shifted greedy transcript and running width-two beam search on the unshifted input. The standard alignment method averages the two greedy embeddings before fusion. The beam fallback averages the two beam candidate embeddings. Both policies start with one greedy transcript and schedule the least confident quarter of clips, rounded to a whole clip. They use the same number of extra requests. Their computing costs differ. Results are conditional on cached decodes. Both first alignments are averaged as alternative policies.

The primary experiment reuses 409 MOSEI clips and 196 MELD clips across unperturbed ASR, 10, 5 and 0 dB. A lower SNR means louder competing speech. Each original and 5 dB waveform is verified by hash before rescaling the archived mixture residual to make the new levels. Four distinct training source videos supply background clips per mixture. The same new waveform feeds both Whisper and HuBERT. The visual mask stays fixed. Each foreground source occurs once in this cohort. These sources and 5 dB outcomes have been examined before. New severities test generalization on the same utterances. No original recording enters the proposed routing policies. Fixing a queue from the original recording and crossing two severities are diagnostic interventions only.

The classifiers use six paired training seeds and two architectures. Scalers and projections use training data. No evaluation calibration. UAR is in percentage points. Confidence intervals use 12,000 paired resamples of foreground sources and training seeds, conditional on fixed weights and mixtures. Schedules are rebuilt per draw. The 97.5% intervals for the primary interaction adjust for two datasets. The polarity experiment uses 98.75% intervals across four 5 dB cohorts. These adjustments do not cover all historical explorations. Metrics include macro-F1, Acc-2, ten-bin ECE, and original-minus-degraded UAR gaps where available.

## Related work

[Sentiment Word Aware Multimodal Refinement](https://aclanthology.org/2022.findings-acl.109/) studies sentiment errors in automatic transcripts. [One Head, Three Transcripts](https://aclanthology.org/2026.mmlow-main.4/) compares transcript substitutions with a fixed classifier and reports gains from threshold adjustment. These studies motivate controlling the speech pathway and checking both recall directions. They preclude a broad novelty claim about studying ASR errors in multimodal sentiment. [Cascade deferral](https://arxiv.org/abs/2307.02764) motivates comparing to a simple confidence scheduler.

## Early controls at 5 dB

A scalar acoustic projection trained on MOSEI measures displacement along the competing-speech direction. The routing rule requests beam above one training displacement unit. At identical 5 dB SNR the score exceeded one on 60% of MOSEI test and 22% of MELD test. The test improvement over randomly choosing a decoder at the same expected beam share was +0.03 and +0.31 UAR points respectively. All nine archived speech groups had intervals containing zero. The early test mixtures reuse some calibration clips as background. Separate validation, lock and sibling mixtures use classifier-fit donors. Lock provides the MOSI transfer result at 5 dB only.

## Polarity agreement as a reliability signal

SiEBERT and CardiffNLP already produce sentiment scores for each transcript. We weighted a change in fused log odds using the difference in how much the two pretrained heads disagree on each transcript. The correction is zero when the fused score is insensitive to transcript choice. A unit correction favoring greater agreement changed 5 dB UAR against ordinary averaging by −0.05 on MOSEI test, +0.09 on MELD test, +0.04 on MOSEI sibling clips and +0.21 on MELD sibling clips. Every adjusted interval crossed zero. The validation differences were −0.16 and −0.32.

One optional coefficient minimized class-balanced logistic loss on the low-confidence quarter of 284 held-out MOSEI training videos across all three training conditions, seeds, architectures and orders. This yielded −0.991 on a scale bounded by −1 and 1. Removing the one video with the largest absolute loss gradient at zero changed the estimate to −0.166. Removing the five largest changed it to −0.024. This sensitivity analysis holds scheduling fixed. A stable preference for disagreement is unsupported. Only the original frozen variants are evaluated outside training.

## Word errors

We compared lowercase word sequences after removing punctuation except apostrophes. Reference transcripts enter this audit only. The corpus word error rate averages edit counts across the two greedy alignments before dividing by total reference words. A 12,000-draw paired source bootstrap gave the changes below. Word error includes mismatches with the annotated transcript for any reason, including the fixed audio window. It does not measure sentiment accuracy.

| Dataset | Original | 10 dB | 5 dB | 0 dB | Increase from 10 to 0 [95%] |
|---|---:|---:|---:|---:|---:|
| MOSEI |36.75|42.37|55.12|82.93|40.56 [36.83, 44.20]|
| MELD |40.54|46.16|56.15|80.04|33.88 [29.10, 38.67]|

The fraction of clips where shifting changed the normalized word sequence increased by 21.27 points on MOSEI and 26.53 on MELD. For a separate diagnostic we group requests by the sum of edit counts for the two beam candidates versus the two greedy candidates. Each group contributes to full-cohort UAR. Intervals for this decomposition fix the observed request queues. The candidate average does not correspond to a single decoded transcript.

## What changed when interference got louder?

For each clip we crossed direct audio from 10 and 0 dB with transcripts from each level, keeping vision and the classifier fixed. Each input's contribution is its mean UAR drop when switching from 10 to 0 dB, averaged over both settings of the other input. The two contributions sum to the total change. A negative loss indicates an improvement. Decision switches give each class equal weight.

| Greedy first pass | Total loss | Transcript contribution | Direct audio contribution | Difference [97.5%] | Transcript vs audio switches |
|---|---:|---:|---:|---:|---:|
| MOSEI |13.42|12.74|0.68|12.06 [6.77, 17.08]|27.68% vs 5.18%|
| MELD |4.68|4.90|−0.22|5.13 [−2.11, 12.44]|32.16% vs 5.72%|

The transcript path changed more decisions on both corpora. Switch-rate differences were 22.50 [18.55, 26.62] and 26.44 [21.48, 31.68] points. Only MOSEI clearly showed a larger net UAR loss through the transcript. A switch may correct an existing error. This attribution applies to these classifiers and simulated mixtures with a fixed mask.

## Choosing the decoder

| Dataset | SNR | First | Shifted midpoint | Beam fallback | Audio-based choice |
|---|---|---:|---:|---:|---:|
| MOSEI | Original |80.09|80.04|80.67|80.04|
| MOSEI | 10 dB |78.31|78.44|78.44|77.80|
| MOSEI | 5 dB |73.63|74.63|72.63|73.33|
| MOSEI | 0 dB |64.89|65.46|66.77|66.87|
| MELD | Original |67.39|67.16|66.63|67.16|
| MELD | 10 dB |65.13|66.30|65.77|66.30|
| MELD | 5 dB |65.22|64.47|65.39|64.62|
| MELD | 0 dB |60.45|60.05|59.97|58.23|

The primary effect is the change in beam advantage over the shifted midpoint from 10 to 0 dB. It was +1.30 [−1.73, +4.38] on MOSEI and +0.45 [−2.94, +3.97] on MELD. Keeping the original request queue fixed gave +0.89 [−1.93, +3.78] and +1.83 [−1.93, +6.00]. Neither comparison establishes that a louder background makes beam the better choice. Only 31% and 33% of original requests stayed in the 0 dB queue.

The acoustic score increased from 10 to 0 dB on 96.8% of MOSEI clips and 80.1% of MELD clips. Despite this, choosing beam above the frozen threshold lost 1.78 UAR points [−2.96, −0.56] against the expected performance of random routing at equal beam share on MELD at 0 dB. This is a secondary finding across many exploratory checks. On original audio the choice stayed within 0.5 points of the first and midpoint on both datasets. Beam fallback alone lost 0.76 points against first on MELD. The polarity rule changed 0 dB UAR by −0.18 on MOSEI and −0.01 on MELD relative to the midpoint, and at 10 dB by +0.07 and −0.03.

At 0 dB the subset with fewer beam word errors contributed +1.24 points to the MOSEI beam advantage and approximately zero on MELD. At 5 dB it contributed −0.80 and −0.19 respectively. Word accuracy and model sensitivity alone cannot be assumed to identify beneficial sentiment corrections. Do not adopt either routing rule. Prioritize predictors that can distinguish a sentiment fix from a harmful switch on noisy transcripts, with controls for confidence and decoder cost.

## Replay

The package includes frozen probabilities, per-clip training and evaluation signals, edit counts, scripts and tables. It excludes raw media, transcript strings and neural weights. From the extracted root with NumPy, pandas, SciPy, scikit-learn and tmux, run the following.

    sha256sum -c SHA256SUMS
    tmux new-session -d -s replay_severity 'bash research/experiments/severity_replay.sh'

The replay uses saved probabilities. Some extraction scripts require the full project caches. Local generation runs severity_run.sh launch and then severity_run.sh project in a detached session from the project root. After projection, run severity_run.sh features cross words, then polarity_inputs.py with utility beam holdout lock sibling severity as arguments before the replay. Use single-threaded CPU settings and the project's cached models. The shared severity_prior files contain the earlier 5 dB groups. Use severity_decode for the complete combined analysis. The duplicate archived sibling conditions must not be pooled. All 605 foreground IDs, waveform hashes and training donor lists were checked. Both diagonal entries of the crossed design were checked against their original predictions. Independent calculations recovered the 552 routed metric rows and 372 bootstrap point estimates.
