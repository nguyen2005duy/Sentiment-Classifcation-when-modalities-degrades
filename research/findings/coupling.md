# Can the audio branch help resolve uncertain transcripts?

## Research decision

Retain low confidence and ordinary embedding averaging as controls. Neither adaptive intervention cleared the planned criteria. The clearest finding is a transfer failure. Recovering the geometry of clean acoustic features did not guarantee recovery of the original classifier behavior on another corpus. The results are exploratory because the same foreground cohorts have supported previous work.

All scheduled comparisons request the lowest-confidence quarter separately per dataset, condition, first alignment, architecture and seed. Unselected decisions stay unchanged. Report both orders as the mean of two schedules, with six paired seeds and two architectures. Unperturbed means original speech with masked video and ASR. The reference-text bypass is unchanged. Joint noisy UAR averages 5 dB white and competing speech. MOSI covers white noise only.

## What direct audio changes

The first intervention measures the log-odds change between transcripts with and without audio. It attenuates the audio contribution at the averaged embedding only if it amplifies that change. Against ordinary averaging, noisy UAR differences ranged from −0.03 to +0.07 points. It changed only 4 of 7,536 noisy requested decisions on TMC and 49 of 7,536 on Softmax. Repeated model decisions on the same clip are correlated.

Removing the audio input on every requested second decision gave positive noisy point estimates across the five cohorts. The adjusted intervals crossed zero. A factorial check showed that audio removal also helped on four unperturbed cohorts. The interaction with redecoding ranged from −0.64 to +0.36 points and had no consistent sign. Muting the audio branch still allows speech information through the transcript. Substituting the unperturbed acoustic features on the same noisy transcripts is a diagnostic that requires a clean reference. It yielded +2.72 UAR points on MOSEI test competing speech and +1.94 on MOSEI validation. The latter interval crossed zero.

## A single-input correction and its limits

Using the held-out training portion of MOSEI, estimate one average acoustic displacement for white noise and another for competing speech. Measure the competing-speech component after accounting for the white component and typical within-condition variation. Subtract the estimated share of the competing-speech displacement. This is an affine score with clipping and one vector subtraction. No evaluation labels, clean reference or test fitting are required. Related work includes [SPLICE feature compensation using paired speech](https://www.microsoft.com/en-us/research/publication/high-performance-robust-speech-recognition-using-stereo-training-data/) and [research on fusion with low-quality modalities](https://www.sciencedirect.com/science/article/pii/S1566253526003179). The experiment does not establish algorithmic priority.

Each speech row below uses four competing speakers. UAR compares the scheduled correction with the same requests and ordinary transcript average. Adjusted intervals use paired seeds, source groups and rebuilt schedules in 12,000 draws, with a four-cohort adjustment. Distance and probability comparisons use every clip with its transcript midpoint fixed for diagnosis. Positive probability recovery means the corrected prediction is closer to the classifier's output with matched original direct audio. This target may itself be wrong.

| Cohort | UAR change [98.75% interval] | Mean feature distance reduction | Absolute probability deviation before → after |
|---|---:|---:|---:|
| MOSEI test |+1.00 [−0.89, +3.39]|55.0%|7.37 → 5.75|
| MELD test |−0.05 [−2.87, +2.52]|21.8%|5.47 → 6.25|
| MOSEI validation |+0.80 [−1.13, +3.42]|53.8%|7.39 → 5.80|
| MELD validation |−0.32 [−4.26, +2.80]|26.4%|6.35 → 7.10|

MOSI white UAR shifted −0.06 points versus ordinary averaging. On unperturbed MELD validation the change versus first alone was −0.53, exceeding the 0.5 point guard. Score values above 0.5 occurred on 29–30% of original MELD clips versus 3–4% on MOSEI. The coordinate is not a calibrated probability.

In a post hoc comparison, probability recovery favored MOSEI over MELD by 2.41 points [1.10, 3.87] on test and 2.33 [0.50, 4.17] on validation. These 97.5% intervals resample independent foreground groups with shared seeds and adjust across the two splits only. After subtracting the gap on original audio the differences fell to 0.59 [−0.60, 1.79] and 0.20 [−1.59, 1.88]. A corpus difference on unperturbed inputs could explain much of the apparent transfer penalty. The corpus contrast does not isolate interference as the cause. Constant translation gave nearly identical probability recovery on MOSEI competing speech. The more complex covariance estimate has no demonstrated advantage here.

The 284 training-only videos are separate from classifier fitting and all evaluation foregrounds. Earlier test competing-speech mixtures reused some of these clips as interferers. Both validation sets avoid overlap with correction-training sources. The earlier classifier development used MOSEI validation. All bootstrap intervals condition on the trained models. The analysis does not treat the multiple follow-ups as independent confirmations. An appropriate next test is a clean-preserving correction with a negative control for pre-existing corpus differences, evaluated on fresh source groups.

## Reproduction

From the portable archive root use Python with NumPy, SciPy, pandas and scikit-learn. The archive contains frozen numeric predictions, scripts and results. No raw media or transcript strings are included.

    sha256sum -c SHA256SUMS
    mkdir -p experiments/logs
    tmux new-session -d -s replay_coupling 'bash research/experiments/redecode_run.sh coupling_analysis coupling_boot coupling_factor coupling_factor_boot coupling_check coupling_restore coupling_restore_boot coupling_shift_analysis coupling_shift_boot coupling_shift_check coupling_transfer'

Full local replay uses the same launcher with coupling_run, coupling_clean and coupling_shift before the analysis stages, plus coupling_distance and coupling_preserve for feature diagnostics. Those stages need the existing neural checkpoints, training bank and feature caches. The checkers independently reconstructed 1,680 metric rows and validated 263 bootstrap point estimates. Per-run tables include balanced recall, macro-F1, Acc-2, ECE, gaps and fix/harm counts.
