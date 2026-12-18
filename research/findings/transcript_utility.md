# Research log — testing the value of a second transcript

The request policy sees the first transcript, audio and masked video only. It projects the local gradient of sentiment log odds onto directions from actual within-utterance transcript changes. A small logistic model trained on 284 MOSEI training videos estimates the chance of a correction minus the chance of losing a correct decision. The scheduler takes round(N/4) clips per condition and batch. Both possible first alignments are evaluated separately and averaged as policies. They are never combined to schedule a request. The 1,704 training decodes cover unperturbed, white noise and competing speech in both alignments. The 12 frozen classifiers cover two architectures and six matched seeds. The held-out training videos are disjoint from classifier fitting and all evaluation foregrounds.

The empirical question is whether transcript-specific directions improve the allocation of a fixed number of ASR calls. [Confidence-based cascade deferral](https://arxiv.org/abs/2307.02764) and [margin-based neural classification](https://arxiv.org/abs/1803.05598) provide related baselines and concepts. [ASR error robustness for downstream language understanding](https://www.isca-archive.org/interspeech_2020/ruan20_interspeech.pdf) is an established line of research. These comparisons do not establish priority.

## Scope

Test mixtures reuse training audio as interference. The foreground has no overlap, but at least one of the 284 policy-training clips is present as interference on 403 of 439 MOSEI test mixtures and 133 of 147 MELD test mixtures. All test competing-speech mixtures include a training source in this role. Both validation cohorts have zero such overlap with policy-training sources. Their background clips come from the separate classifier-fit pool. White noise has no speech donor. Treat the test competing-speech results as a sensitivity analysis. All five cohorts were previously examined. MOSEI validation is part of the earlier classifier development process. MOSI has 656 clips from 31 source groups and white noise only.

The original condition uses unperturbed speech and masked video. Reference text bypasses redecoding. Absolute claims about clean unmasked video are outside this experiment. The noisy endpoint averages 5 dB white and competing speech equally except on MOSI. The confidence and learned queues have identical ASR call counts. Beam is a conventional full decoding comparator with different cost. Results describe simulated allocation on cached predictions. No claim of end-to-end latency equivalence.

## Secondary hypotheses

Using the interference changes in 256 fit donors as a proxy for alignment changes improved the point estimate of switch AUROC by 0.62 to 2.13 percentage points over confidence. In 4,000 paired source and seed draws each interval included zero. The largest advantage over an isotropic approximation was 0.26 points. Noisy UAR versus confidence ranged from −0.20 to +0.29 points. Weighting each transcript score inversely to its gradient norm after a request lost to equal embedding averaging in four cohorts. All adjusted intervals crossed zero. These are exploratory checks. See utility_pilot_metrics.csv, utility_switch_boot.csv and stability_effects.csv.

## Reproduction

From the unpacked archive root use Python 3.13, NumPy 2.2.6, pandas 3.0.3, SciPy 1.17.1 and scikit-learn 1.9.0. The portable replay refits the policy from saved feature rows, checks predicted scores and recomputes the primary evaluation. It excludes raw recordings, transcripts and neural weights. In the full project the checker also compares projected gradients with explicit dot products and checks source membership. Bootstraps condition on the saved fitted model and reuse paired source and seed draws. The main queue bootstrap rebuilds rankings in every draw. Pilot and stability UAR intervals condition on observed queues.

    sha256sum -c SHA256SUMS
    mkdir -p experiments/logs
    tmux new-session -d -s replay_utility 'bash research/experiments/redecode_run.sh utility_replay utility_analysis utility_boot utility_check utility_summary utility_diagnostic'

Full extraction uses the existing local project, dataset, models and caches. Run utility_run.sh launch through bash and use utility_run.sh with the grad and project stages in detached sessions. After both finish, run utility_run.sh with fit analysis boot check diagnostic cost summary pilot switch_boot audit in sequence. For stability.py use redecode_run.sh stability. Run from the project root. Utility_run.sh sets the local Hugging Face cache and single-thread CPU settings. Each stage logs under experiments/logs.

## Main decision

Keep the confidence baseline. The learned rule passed the original-ASR guard but failed the required accuracy comparisons. Differences below are UAR points. The intervals use 12,000 draws with Bonferroni adjustment across four primary cohorts. MOSI is secondary and shown at the same confidence level. White and speech columns compare with confidence separately.

| Cohort | Noisy UAR | vs confidence [98.75% interval] | White | Speech | vs isotropic | vs random | vs beam | Original vs first |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MOSEI test |77.09|−0.02 [−0.30, 0.25]|−0.001|−0.05|−0.01|+0.57|+0.26|+0.43|
| MELD test |64.83|+0.32 [−0.17, 0.81]|+0.37|+0.28|+0.05|+0.45|−0.41|+0.02|
| MOSEI validation |78.99|+0.09 [−0.21, 0.46]|+0.02|+0.15|+0.03|+0.67|+1.20|+0.39|
| MELD validation |64.52|−0.18 [−1.04, 0.70]|−0.06|−0.30|−0.06|+1.12|−0.80|+0.06|
| MOSI transfer |76.89|+0.05 [−0.15, 0.30]|+0.05|—|−0.01|+0.27|—|−0.15|

Of 20,448 correlated training decisions, 296 improved, 300 broke and the rest stayed unchanged. Only 81 of 284 source clips supplied any switch. Of those 81, 48 supplied both a fix and a break across configurations. Utility and confidence agreed on 80.56–89.64% of requests. The fraction of all noisy decisions affected by different scheduling choices ranged from 0.25% to 0.72%. Conditional on a decision switch, the learned rule's mean AUROC for separating fixes from harms ranged from 0.376 to 0.549. This diagnostic averages defined cells only. It cannot establish that any score is reliably below chance.

The CPU median per batch of 128 increased from 0.47 to 1.17 ms on TMC and 1.97 to 4.84 ms on Softmax for the classifier and scheduler only. The score's small extra cost still lacks evidence of added value. Gradient direction information barely moved the result over an isotropic variance model. The next hypothesis should change what is observed when requesting a correction. For instance, obtain a second transcript after a targeted speech enhancement step with the same ASR call count, and account for front-end cost. Evaluate both identical-waveform realignment and the enhanced transcript against unchanged confidence scheduling. Freeze the enhancement before acquiring a new cohort. Avoid tuning further queue scores on these examples.

## Integrity checks

All 284 triples were verified against waveform hashes, donor IDs and clip IDs. Two optional reverse-order extraction workers detected non-bitwise equality for redundant audio features on clips 225 and 235. The inputs matched. Relative L2 differences were below 0.000004. Both primary outputs exist and were used. The alternative files were excluded. See utility_duplicates.csv. Primary extraction needs no optional helpers. Both learned policies refit from saved features and reproduced their scores. The checker validated 2,976 main metric rows, reconstructed 672 from model outputs including macro-F1, Acc-2 and ECE, and matched all 40 bootstrap point estimates. No manuscript work.
