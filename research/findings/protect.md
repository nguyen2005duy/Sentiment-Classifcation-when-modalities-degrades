# Preserving acoustic variation during correction

Research only. This study uses six paired training seeds, two frozen classifiers, and both orders of the two audio alignments. The first sentiment prediction schedules the lowest-confidence quarter of each condition and dataset. Selected examples use the mean transcript embedding. Only their direct audio features change. Conventional beam is a full-coverage comparator with different cost. The reference transcript bypass is unchanged.

## Main test

The 44 leading clean acoustic components explain 80% of variance in the 6,478 model-fit examples. The first intervention protects these components exactly. It removes the remaining portion of a mean competing-speech shift estimated on 284 separate training clips. The linear detector rejects the mean white-noise direction and starts applying corrections above a 95th percentile from the fit bank. Independent of this experiment, [signal subspace speech enhancement](https://people-ece.vse.gmu.edu/~yephraim/Papers/sap%201995%20sig%20subspace.pdf) and [paired speech compensation](https://www.microsoft.com/en-us/research/publication/high-performance-robust-speech-recognition-using-stereo-training-data/) have long precedents.

Protecting high-variance directions was counterproductive. The class-balanced mean absolute deviation from the classifier with matched unperturbed audio increased by 1.19–2.11 probability points in all four competing-speech cohorts. The reference holds the same corrupted transcript midpoint and masked video. This diagnostic uses every clip. Reaching the reference prediction does not imply sentiment correctness.

## Follow-up

The second intervention requires agreement between two linear estimates from complementary subspaces. It takes half the smaller clipped estimate and subtracts that fraction of the entire mean shift. Both vectors, offsets and thresholds come from training sources. This adds two dot products and a scaled subtraction to each selected second pass.

Competing-speech UAR changes in percentage points versus ordinary averaging on the same 25% of clips are shown below. Intervals use 12,000 paired seed and source draws with new request queues on each draw. The 98.75% intervals adjust over four primary cohorts. The follow-up was motivated by the first results. The intervals do not correct for the wider exploratory search.

| Cohort | Protected residual | Agreement half step [interval] | Change on original ASR vs first only |
|---|---:|---:|---:|
| MOSEI test |−1.17|+0.62 [−0.40, 1.75]|+0.40|
| MELD test |−0.28|+0.32 [−0.96, 1.72]|+0.08|
| MOSEI validation |−1.07|+0.02 [−0.98, 1.33]|+0.38|
| MELD validation |+0.58|−0.25 [−2.88, 1.94]|−0.01|

The agreement half step passed the original-ASR and white-noise safeguards. Its white-noise differences against ordinary averaging were within 0.02 points, including MOSI. On unperturbed MELD the fraction of scores above 0.5 fell from about 29–30% under the previous full correction to 3.4–5.0% before multiplying by half. Small nonzero adjustments remained common at 33–40%. The average change toward the unperturbed audio prediction on competing speech was +0.90 and +0.74 probability points for MOSEI and +0.29 and +0.44 for MELD. Simpler half steps or random subspaces often gave similar results. These data do not isolate a special value of the clean subspace.

## Transfer design

The frozen transfer comparison uses 128 test clips per corpus with four-source 5 dB competing speech. Earlier work used these clips for other diagnostics. All MOSEI and MELD foreground sources are separate from the first study's evaluation cohorts. MOSI reuses a subset of the white-noise study under a new interference type for these policies. Earlier primary test mixtures reuse some correction-training clips in their background. The validation and additional mixtures have no overlap with those 284 background sources used for correction fitting. Every new mixture hash was checked against the archived direct audio input. Existing model-fit sources supplied the interference. No new model fitting or cutoff choices use the additional pool. The transfer gap column compares against the archived unperturbed single decode, so it includes policy differences. The paired accuracy contrasts compare newly decoded inputs using the same settings.

## Transfer results and decision

Each schedule spends 32 second decodes per 128 clips. The source bootstrap groups all clips from the same video or dialogue. The three source counts are 109, 96 and 31 respectively. The probability diagnostic uses all 128 clips per corpus to isolate the action. It measures a different quantity from the scheduled UAR contrast.

| Corpus | Agreement vs ordinary UAR [98.75% interval] | Agreement UAR | Beam UAR | Absolute deviation before → after | Simple half-step deviation reduction |
|---|---:|---:|---:|---:|---:|
| MOSEI |+0.44 [−0.57, 2.00]|75.86|73.49|7.33 → 6.66|0.70|
| MELD |+0.05 [−1.50, 1.46]|63.30|67.82|5.29 → 4.87|0.47|
| MOSI |−0.12 [−1.84, 1.53]|75.71|78.58|9.32 → 7.90|1.52|

All six paired seeds gave a positive mean probability recovery in each corpus, averaging the architectures. The 98.75% intervals for the probability recovery were [0.12, 1.29], [−0.04, 1.00], and [0.64, 2.34] respectively. The simpler one-score half step gave a slightly larger point estimate on every corpus. Full correction improved consistency more than the half step on MOSEI and MOSI but increased deviation on MELD. The original protected residual worsened deviation across all three additional pools, repeating the direction of the earlier four cohorts. Ordinary averaging remains the primary accuracy baseline. No promotion of the added complexity is warranted. A future experiment should isolate when moving toward the clean-audio classifier actually corrects sentiment errors, including cases where its original decision was wrong.

## Replay

The portable archive includes cached model scores, methods, protocols and metrics, without media, transcripts or neural weights. It requires Python, NumPy, pandas, SciPy and scikit-learn. From the unpacked directory run the following commands.

    sha256sum -c SHA256SUMS
    mkdir -p experiments/logs
    tmux new-session -d -s replay_clean 'bash research/experiments/redecode_run.sh protect_analysis protect_boot agree_analysis agree_boot agree_check lock_analysis lock_check'

The separate preservation tables for the first five cohorts need the original feature caches. In the full local project run protect_run, protect_preserve, agree_run and agree_preserve through redecode_run.sh inside detached sessions in that order. The additional-pool feature job uses bash research/experiments/lock_run.sh launch, then the same launcher with project analysis check in a detached session. The 384 input waveforms were checked against cached hashes. The checkers validated 356 resampled point estimates and independently reconstructed 1,032 metric rows, including UAR, macro-F1, binary accuracy and ECE.
