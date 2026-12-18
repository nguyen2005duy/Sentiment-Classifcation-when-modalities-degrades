# Can a second decode improve decisions without changing class frequencies?

These are exploratory analyses of cached paired predictions, with no new classifier training. Six training seeds (42–47), TMC and Softmax, and two first-alignment orders are paired. Every scheduled rule requests round(N/4) extra decodes per corpus, condition, model, seed and first alignment. The baseline requests the lowest-confidence clips and averages the two greedy transcript embeddings before fusion. The two passes differ by 320 ms of leading silence. The masked video is fixed. Original means unperturbed ASR input. Speech and white refer to 5 dB mixtures.

## Separating class bias from ranking

The agreement veto accepts an acoustic correction only if both corrected transcript predictions and their midpoint agree on sentiment. Prior unrestricted changes predominantly moved toward negative. To remove that advantage, reassign the baseline scores within the requested set in order of the candidate scores. This leaves every unrequested score and the entire score histogram unchanged. The number of positive decisions is identical. Each extra true positive then gives one extra true negative. This batch diagnostic relates to [Accuracy at the Top](https://web.stanford.edu/~boyd/papers/aatp.html). It cannot be applied one clip at a time.

| Competing speech | Baseline UAR | Fixed-count veto change [98.75% interval] | Extra midpoint deviation |
|---|---:|---:|---:|
| MOSEI test |74.47|−0.07 [−0.81, +0.74]|−0.11|
| MELD test |65.69|−0.06 [−0.81, +0.70]|−0.13|
| MOSEI additional clips |74.63|−0.15 [−0.66, +0.51]|+0.33|
| MELD additional clips |64.47|+0.21 [−0.64, +1.03]|+0.15|

At fixed positive counts, averaging endpoint probabilities ranked clips less effectively by UAR than averaging embeddings on all nine speech groups. The unconstrained result favored embeddings on eight of nine. We then added the difference between midpoint log odds and average endpoint log odds to the midpoint log odds. The extra deviation failed on both test cohorts and lost 0.27 points on MOSI speech. The veto gained 0.40 on that MOSI cohort, with interval [−0.69, +1.63]. Both interventions stayed within the original 0.5 point mean safeguard versus first and ordinary averaging across cohorts with original measurements. Neither met the efficacy criterion. Muting direct audio also lost at fixed count on both tests. The diagnostic reference requires access to unperturbed audio. These checks do not rule out small effects.

## Conventional decoding on the same clips

Replace the requested prediction by the embedding mean of two candidates from unshifted width-two beam search. Relative to the alignment midpoint, speech UAR changes were −0.47, −1.25, −0.66 and −2.00 on MOSEI and +0.17, +0.52, +2.73 and +0.92 on MELD, in order of test, validation, additional source pool and additional clips from previous sources. MOSI gained 2.38 points [−0.33, +5.55]. All nine adjusted intervals include zero. Averaging beam and first log odds showed the same sign pattern on speech. The pattern changes under white noise. Treat it as a hypothesis about corpus differences.

Request counts match. Costs differ. Earlier CPU measurements averaged 720 ms per waveform for one beam pass and 1,278 ms for two greedy passes. Those measurements do not directly time these cascades or include text encoding and fusion.

## Short-transcript routing

Use the median of 1,704 first-pass word counts from 284 held-out MOSEI training videos, covering two orders and three conditions. If the first transcript has 18 words or fewer, request beam. Otherwise request the other alignment. No dataset label is used. Under speech this routed 57% of selected MOSEI test clips and 89% of MELD test clips to beam. Compared with the midpoint it lost on all four MOSEI groups and gained on all four MELD groups. The test differences were −0.78 and +0.33. The original safeguard failed on additional MELD clips, with −0.54 versus midpoint and −0.77 versus first. MOSI speech gained 2.03 [0.43, 4.04] versus midpoint but lost 0.36 [−2.37, +1.41] versus beam replacement. The MOSI contrast was exploratory and outside the four primary comparisons. Length alone is insufficient for choosing the decoder.

## Scope and replay

All intervals resample foreground sources and training seeds together across methods for 12,000 draws with rebuilt request sets and, where applicable, positive counts. The 98.75% intervals adjust for four primary cohorts per hypothesis. They do not adjust for the full history of exploratory analyses. Background donors and trained weights stay fixed. Earlier test mixtures reuse some training calibration clips as background. Additional sibling clips reuse previous sources. Validation is a development set. The lock pool has speech only. MOSI white and speech cohorts can overlap. No test fitting or new probability calibration. Metric tables give UAR, macro-F1, Acc-2, ten-bin ECE, original-minus-degraded UAR gaps and request counts. The random queue uses one seeded schedule per run. The random mix contrast is the expected value of a fair coin choice per request.

From the unpacked archive use NumPy, pandas, SciPy, scikit-learn and tmux.

    sha256sum -c SHA256SUMS
    mkdir -p experiments/logs
    tmux new-session -d -s replay_decoding 'bash research/experiments/redecode_run.sh quota quota_check selective_beam length_check'

The included word counts and frozen probabilities allow replay without recordings, transcript text or neural weights. Only the optional length_extract script needs the full project caches. Reproduction checks verified 1,008 metric rows against independent calculations, 81 bootstrap point estimates, every selective beam contrast and 456 routed predictions at the run level. Keep confidence plus embedding averaging as the default experimental control. A useful next experiment would vary competing speech strength within the same foreground clip with fixed donors and evaluate the interaction between decoder choice and noise level.
