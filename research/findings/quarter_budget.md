# Second transcripts at a fixed request budget

Decision for the research pipeline — keep low confidence and equal embedding averaging as controls. Retire both learned variants for now. Evidence is exploratory because these cohorts have been examined before. No manuscript edits.

Each schedule requests round(N/4) additional transcripts per dataset, condition, architecture and seed. The first and shifted decodes differ by 320 ms of leading versus trailing padding. These are simulations with precomputed predictions. A fixed number of calls does not guarantee fixed latency. Each estimate averages TMC and Softmax over seeds 42–47, with video masked and speech at 5 dB under white noise and competing speech. MOSI has white noise only. The reference condition for gaps is unperturbed ASR with the same mask. All differences are UAR points.

| Cohort | Clips | Learned request ranking vs confidence | Learned blend vs equal | Confidence vs expected random, both orders | Adjusted interval for last column |
|---|---:|---:|---:|---:|---:|
| MOSEI test |439|−0.12|−0.18|+0.61|[−0.05, 1.38]|
| MELD test |147|−0.56|+0.39|+0.07|[−1.05, 1.12]|
| MOSEI validation |241|+0.17|−0.47|+0.64|[−0.38, 1.67]|
| MELD validation |101|−0.80|−0.32|+0.91|[−0.94, 2.77]|
| MOSI transfer |656|−0.03|−0.28|+0.36|[−0.39, 1.09]|

The learned ranking estimates a correction from one transcript. The learned blend scores the difference between two transcript embeddings on the confidence-selected requests. Both use only 256 MOSEI fit donors. The latter identifies unperturbed versus corrupted transcripts 57–59% of the time in source-group cross-validation with half credit on ties. Even using reference word errors to pick the better single transcript and averaging ties trailed equal averaging on all four primary cohorts. This specific diagnostic cannot bound every possible weighting rule. Pairwise ASR reranking itself has [prior work](https://ttmt001.github.io/pdfs/interspeech2021_parsing_asr.pdf). The [confidence cascade literature](https://arxiv.org/abs/2307.02764) motivates testing incremental benefit at equal workload.

With the original alignment first, confidence captures 63–86% of available balanced fixes but breaks 1.65–2.16 UAR points of correct decisions. MELD test changes from +0.70 to −0.57 versus expected random when order reverses. Averaging orders is an evaluation over two policies. It is not an inference ensemble. Its original-ASR differences versus a single decode range from −0.17 to +0.40 points.

The accounting identity in mechanism_protocol.md isolates the contribution from requesting more often on the wrong side of a disagreement. This contributes +0.19 to +0.71 points across cohorts. The contribution from concentrating requests where mixing helps ranges from −0.18 to +0.45. Neither clears adjusted uncertainty. The side term is class weighted and is not a probability of correction. Its noisy minus original value is slightly negative on MOSEI validation, so a noise-specific effect remains unproven.

Use queue_bootstrap.csv for order-averaged noisy contrasts. Each of 12,000 paired draws resamples source groups and seeds and rebuilds the queue, with 98.75% percentile intervals for four primary cohorts. MOSI is secondary and shown at the same confidence level. Other tables condition on observed queues. Multiple exploratory hypotheses and reused cohorts limit inference beyond that adjustment. No test-set calibration. Oracle rows are diagnostic only.

## Reproduction

Run from the project root with the existing local model and feature caches for full fitting. The portable archive includes prediction arrays and analysis inputs, excluding raw media and model weights. For cached analysis use Python with NumPy, pandas and scikit-learn. Create experiments/logs before launching. Run in a detached session with the existing launcher.

    mkdir -p experiments/logs
    tmux new-session -d -s replay_quarter 'bash research/experiments/redecode_run.sh repair_analysis preference_analysis order_analysis mechanism queue_bootstrap repair_check'

For full local replay insert repair_run and preference_run before repair_analysis. The split check against submission_benchmark.npz runs in the full workspace. File stem beam denotes test, holdout denotes validation. Per-run metrics include macro-F1, Acc-2, UAR, calibration error, and paired gaps. The independent checker inspected 4,656 metric rows and recomputed 672 rows against raw predictions. It verified 959 distinct source identifiers. The original MOSI test has 31 groups.

Next test a training-only estimate of the chance that another decode corrects an error minus the chance that it breaks a correct prediction. Use disjoint training sources for classifier fitting and utility estimation. Freeze the policy before evaluating new sources. Compare both orders against confidence and expected random. Avoid further tuning on these five cohorts.
