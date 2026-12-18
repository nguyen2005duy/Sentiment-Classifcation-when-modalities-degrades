# Can transcript agreement distinguish useful edits from harmful ones?

## Frozen rule

Use the ordinary first prediction to schedule the least confident quarter of clips in each batch. Selected clips receive a second greedy transcript under a 320 ms shift in leading padding. Apply the previously tested single-score half correction to direct audio. Keep its corrected midpoint prediction only when both constituent transcripts under that corrected audio give the same binary label as the corrected midpoint. Otherwise retain the ordinary midpoint with the original audio. Midpoint means averaging embeddings before nonlinear fusion. An implementation can make the second corrected endpoint check conditional on passing the first one. This policy uses more classifier calls than ordinary averaging. All scheduled rules have the same ASR request budget. Beam is a separate full-coverage decoding baseline with a different cost.

A matched unperturbed direct audio input is used only for diagnostic comparisons. The noisy transcript midpoint and masked video remain fixed. Even this reference can convert correct decisions into errors. Prior work on [test-time augmentation and aggregation](https://arxiv.org/abs/2011.11156) has examined such transitions. [Cascade deferral](https://arxiv.org/abs/2307.02764) also motivates testing against ordinary confidence. The agreement principle itself is not a priority claim.

## Earlier cohorts

The original seven competing-speech groups produced small positive UAR differences against equal averaging, from +0.004 to +0.629 percentage points. Each adjusted interval included zero. Only four groups favored the veto over the unfiltered correction. The additional MOSI pool changed decisions on just five distinct clips. All seven groups improved negative recall and lost positive recall. Of 236 changes over repeated seeds, models and orders, 224 were positive to negative. The same utterance can contribute more than once. This does not represent 236 independent observations.

Compare the accepted edits against randomly accepting exactly as many eligible binary changes within each model, condition and order. The UAR advantage ranged from −0.11 to +0.20 points. All seven conditional intervals included zero. In a second control matching both the number and direction of edits, take the predictions nearest the decision boundary. The veto beat this margin control on six earlier groups and tied it on one. However, AUROC fell on five groups. These post hoc checks use realized counts without labels and cannot themselves serve as independent policies.

The matched clean reference shows why restoration can fail. Against ordinary averaging, the reference fixed 4.70 and broke 1.98 balanced recall points on MOSEI test. On MELD test it fixed 1.99 and broke 1.98. On the additional MELD pool it fixed 1.78 and broke 3.39. The four contributions in the components tables separate changes toward a correct or incorrect reference from changes away from one. All are class-balanced contributions to full-cohort UAR.

## Evaluation

Use 12,000 paired bootstrap draws over foreground sources and six paired training seeds. Keep both architectures and both possible first alignments, averaging the orders as two alternative schedules. The main intervals rebuild the queue within each sample, conditional on the frozen models. The supplementary random edit and margin comparisons keep observed queues fixed. Each corpus and split is reported separately. Original ASR uses unperturbed audio and the same masked video. The earlier additional pools have competing speech only and no within-pool original gap. MOSEI and MELD test mixtures in the early discovery study reused some acoustic correction training clips in the background. The new mixtures use only donors from the separate classifier-fit pool.

## Frozen additional-clip results

All 605 clip identifiers are new to this paired comparison. All 409 source videos and 196 dialogues had other clips in previous experiments. This is a within-source generalization check. It does not establish independent transfer. The previous seven positive signs did not reproduce on both datasets.

| Dataset | Veto UAR | vs averaging [98.75% interval] | vs unfiltered [98.75% interval] | Scalar UAR | Beam UAR |
|---|---:|---:|---:|---:|---:|
| MOSEI |74.76|+0.13 [−0.41, +0.89]|−0.11 [−0.77, +0.44]|74.91|71.83|
| MELD |64.39|−0.08 [−1.03, +0.80]|+0.24 [−0.60, +1.30]|64.59|65.64|

The four planned efficacy contrasts failed the positive lower bound. Unperturbed differences versus first alone were −0.06 and −0.37 points respectively, within the 0.5 point safeguard. The scalar control estimates a constant displacement using paired training log odds. It scales that offset by the interference coordinate at inference. Its small point advantage does not establish superiority.

The veto changed 50 repeated decisions on 14 distinct MOSEI clips and 48 on 16 MELD clips. Of those 98 changes, 96 went from positive to negative. Negative recall increased by 0.65 and 0.94 points and positive recall decreased by 0.40 and 1.11 respectively. The veto lost 0.025 UAR points against direction-matched nearest-boundary selection on MOSEI and tied on MELD. Against accepting randomly selected flips of equal count, the differences were −0.015 and +0.094 points. Both intervals cross zero. The veto provides little evidence that transcript agreement selects genuinely better changes. Keep ordinary averaging as a control and keep the scalar offset as a check for future class bias.

Even replacing direct audio with the original recording while retaining the noisy transcripts fixed 3.09 and broke 2.06 balanced recall points on MOSEI, and fixed 2.01 and broke 2.17 on MELD. This establishes that recovering the original classifier response is an imperfect target. It cannot be interpreted as an upper bound on downstream accuracy.

## Reproduction

From the portable archive root run the commands below with Python, SciPy, NumPy, pandas and scikit-learn. Frozen probabilities, the fitted scalar, detector coefficients, protocols and results are included. The additional scoring scripts read only cached quantities. The independent checks cover 2,016 recomputed metric rows, 168 main bootstrap point estimates and 1,512 direction-control rows. All 605 waveform pairs matched the audio and text feature identifiers and hashes. No raw footage, audio, text or neural weights are included.

    sha256sum -c SHA256SUMS
    mkdir -p experiments/logs
    tmux new-session -d -s replay_veto 'bash research/experiments/redecode_run.sh veto_analysis veto_boot veto_match veto_check veto_direction sibling_analysis sibling_check sibling_direction veto_scalar veto_audit'

For full local replay use the existing project caches and weights. Start veto_run using redecode_run.sh inside a detached session. Once it finishes, use bash research/experiments/sibling_run.sh launch, followed by the same launcher with project analysis check in a detached session. Then run veto_scalar_run before the portable scoring sequence. The matched additional examples use four independent training video sources per mixture, without speaker identity guarantees. All policies use the same 5 dB waveform and masked video. No manuscript changes.
