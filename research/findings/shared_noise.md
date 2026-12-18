# What changes when speech noise reaches both channels?

## Decision

Retain paired training as the reference. The strongest finding so far concerns how transcript errors and visual filtering affect transfer. The controls do not support a new training-method claim.

## Shared waveform noise

On 128 test clips per corpus under a synthetic surgical mask, changing the Whisper input alone cost 8.81 UAR points on MELD. Changing the direct acoustic input alone produced an estimated gain of 0.48 points. The paired difference in losses was 9.29 points [3.10, 15.28]. The corresponding MOSEI difference was 3.47 [−0.83, 7.99]. These estimates use matched signal-to-noise ratios and identical source clips. They do not establish that transcript errors dominate other types of noise.

The two realizations of noise changed the decoded word sequence on 94 MOSEI and 89 MELD clips. Despite this variation, matching acoustic and transcript noise draws during training relative to crossing them changed UAR by −0.13 [−0.47, 0.20] and −0.12 [−0.40, 0.14]. Changing only the pairing at evaluation also had uncertain effects. The original paired baseline and the shared-noise arm differed in how often they predicted negative sentiment. The change in ROC AUC was uncertain on both corpora.

[Waveform experiment](../results/shared.md) · [Class recall](../results/shared_class.csv) · [Ranking](../results/shared_rank_effects.csv)

## Attenuating feature changes

A linear filter fitted to within-clip changes across paired views can be absorbed into the first layer. An exact constrained solution preserves class mean differences for both clean and degraded training examples. Across three seeds, that extra constraint changed simultaneous-degradation UAR relative to the unconstrained filter by −0.07 on MOSEI and −0.06 on MELD. Shuffling labels in the constraint performed comparably. On matched speech noise, the constrained filter gained 0.78 points on MOSEI and 1.87 on MELD versus paired training. Both source intervals included zero.

The six-seed comparison traced the transfer trade-off to vision. Averaged over all four audio and text settings, enabling the visual filter raised MOSEI triple UAR by 0.28 [0.02, 0.55] but lowered clean MELD UAR by 1.04 [−1.63, −0.48]. Enabling the audio filter changed clean MELD UAR by +0.01 and enabling the text filter changed it by −0.02. The all-channel filter gained 0.46 [0.07, 0.87] on MOSEI triple UAR while losing 1.06 [−1.94, −0.25] on clean MELD. On the small shared-waveform probes, it gained 1.65 [−0.30, 3.97] and 0.98 [−1.05, 3.17]. The estimates do not justify replacing the baseline.

[Filter derivation](../experiments/noise_protocol.md) · [Initial comparison](../results/noise.md) · [Exact constraints](../results/exact.md) · [Six-seed channel study](../results/channel.md) · [Waveform transfer](../results/channel_probe_effects.csv)

## A shift-invariant training loss

The final comparison penalized a shortfall in the degraded log-odds gap between positive and negative examples, capped by the detached clean gap or one logit unit. It changed triple UAR by +0.01 on MOSEI and +0.07 on MELD. Under noisy ASR the changes were +0.05 and −0.02. AUC changes were also small. The controls include unit-margin ranking and shuffled clean targets.

[Loss and controls](../experiments/rank_protocol.md) · [Results](../results/rank.md) · [Waveform results](../results/rank_probe_effects.csv)

## Scope

These findings come from sequential exploratory experiments on previously examined corpora. All reported intervals use paired source groups, conditional on fitted models, with no adjustment for multiple comparisons. Training uses 6,478 MOSEI clips. MELD supplies evaluation examples only. The archive uses filtered acoustic features during the noisy ASR test, whereas the new waveform study corrupts the acoustic features directly. The two settings have different baselines and should be reported separately.

[Reproduction instructions](../results/submission_reproducibility.md)

## Sensitivity to training seeds

![Effect of paired filtering on each modality](../figures/channel_transfer.png)

The [joint bootstrap](../results/seed_source.csv) independently resamples six training seeds and whole sources, pairing the same draws across methods and averaging both architectures. Across 8,000 draws the clean MELD effect from enabling visual filtering was −1.04 UAR points [−1.69, −0.39]. All six seed averages were negative. Omitting one dialogue at a time left estimates from −1.11 to −0.97. The MOSEI triple gain of +0.28 [−0.01, +0.59] was positive for every seed but less certain after source resampling. On MELD the extra loss from transcript corruption relative to direct acoustic corruption was +9.29 [3.09, 15.23]. With only six seeds, these intervals provide a sensitivity check. The architectures are fixed.

## Can a smaller correction help?

The rank-one correction minimized paired feature changes while penalizing distortion to clean inputs. It reduced the squared change from masking by 49.3% on MOSEI development clips while altering clean visual features by 2.1% of their squared magnitude. Nevertheless, triple test UAR changed by +0.03 points on MOSEI and −0.06 on MELD. On the shared acoustic noise probes the corresponding gains were +0.56 [−0.19, 1.46] and +0.41 [−0.68, 1.49]. The full-rank control gained +1.83 [0.02, 3.83] on the small MELD probe but lost 0.61 clean points on the full MELD test. The prespecified clean tolerance was 0.5 points. Retain the original paired baseline.

[Rank-one derivation](../experiments/anchor_protocol.md) · [Train and validation diagnostics](../results/anchor_fit.csv) · [Validation and test comparisons](../results/anchor.md) · [Matched speech probe](../results/anchor_probe_effects.csv)
