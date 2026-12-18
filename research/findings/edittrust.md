# Can the words that change between two decodes tell us when to intervene?

## Decision

Keep the low-confidence quarter and ordinary embedding averaging as the experimental control. All three lexical interventions missed the efficacy criterion. The shared-word rule also breached the original-audio safeguard. No parameter was chosen on evaluation outcomes.

At 5 dB competing speech the table gives UAR differences in percentage points against this control. Each interval uses 12,000 paired foreground-source and seed resamples with queue reconstruction and 98.75% coverage for four planned groups per intervention. Earlier test sets and the additional sibling clips have previously been studied. Sibling clips reuse foreground sources. These intervals do not account for all prior exploratory work.

| Group | Correct disputed terms | Schedule by expected term loss | Protect shared words |
|---|---:|---:|---:|
| MOSEI test |−0.17 [−0.83, +0.48]|−0.04 [−0.28, +0.10]|−0.25 [−1.34, +0.73]|
| MELD test |−0.15 [−1.16, +0.87]|−0.03 [−0.57, +0.22]|+0.09 [−1.12, +1.30]|
| MOSEI sibling |−0.02 [−0.55, +0.61]|+0.01 [−0.15, +0.16]|−0.44 [−1.61, +0.57]|
| MELD sibling |+0.09 [−0.39, +0.79]|+0.09 [−0.21, +0.44]|−0.16 [−1.41, +1.13]|

## How the comparisons work

The first transcript and masked visual and acoustic inputs give an initial binary sentiment prediction. Each scheduled policy requests round(N/4) additional greedy transcripts with a 320 ms change in leading silence. Both orders are alternative schedules. The ordinary policy averages transcript embeddings before fusion. TMC and Softmax each use the same six paired training seeds. One request per chosen utterance holds ASR calls fixed across scheduled rules. Conventional beam fallback has different computational cost. Full beam where recorded is an additional comparator.

A balanced logistic sentiment model on 6,478 model-fit MOSEI reference transcripts supplied 10,558 unigram and bigram weights. A separate sample of 284 held-out training videos supplied paired greedy transcripts for reliability fitting. No model-fit predictions are stacked. The test-set mixtures from the early experiment sometimes reuse these calibration videos as interference. The sibling and validation mixtures draw donors from the separate model-fit set. All results use simulated noise. The original condition retains ASR and a visual mask.

1. For terms present in just one transcript, estimate whether they appear in the reference. Add each term's sentiment weight times the estimated probability minus one half, summed in log odds. Reference matches are used only for training and diagnostics. The estimated match AUROC at 5 dB was 0.608 on MOSEI test and 0.563 on MELD test. The diagnostic using actual reference matches improved the two test means but lost on both validation cohorts. This diagnostic is not an upper bound. Reference wording and the truncated recording may differ.
2. Before requesting, estimate which terms may disappear. Move clips up the queue if the likely losses support the current prediction. The queue overlapped confidence by 96.6% to 98.1% across the four primary groups. The change versus confidence was +0.07 on MOSEI and +0.08 on MELD at 0 dB, and −0.06 on the MOSI 5 dB transfer group. Intervals include zero.
3. When the midpoint reverses the initial decision, keep the initial prediction if the terms shared by both transcripts support it. At 5 dB this lost 0.80 points on MOSI. On unperturbed MELD test it lost 0.60 against midpoint and 0.67 against first, exceeding the 0.5 point safeguard. Both other interventions stayed within the safeguard across observed original groups.

## Why predicting a switch is insufficient

For diagnosis only, let the scheduler see the second prediction before requesting. Give priority to every clip whose label would change, breaking ties by lower first confidence. On MOSEI and MELD test its gains above the confidence queue were +0.46 and +1.26. On sibling clips they were +0.19 and −0.13. Even exact foreknowledge of a switch does not tell whether the switch helps. At 0 dB on MELD, confidence scheduling fixed 2.89 and broke 3.28 balanced recall points. The unavailable label-informed scheduler could recover 6.28 points over first alone. The switch and label diagnostics have conditional intervals with observed rankings held fixed. They cannot be used for deployment.

[Sentiment Word Aware Multimodal Refinement](https://aclanthology.org/2022.findings-acl.109/) already addresses misrecognized sentiment words in multimodal models. These experiments test whether two alignments and a small training lexicon suffice. The results give no reason to claim a new superior refinement method.

## Replay

From the archive root with NumPy, SciPy, scikit-learn, pandas and tmux installed, run the following.

    sha256sum -c SHA256SUMS
    mkdir -p experiments/logs
    tmux new-session -d -s replay_edits 'bash research/experiments/redecode_run.sh edittrust_run editqueue_run sharedterm_run edittrust_ceiling edittrust_check sharedterm_verify'

The replay refits the reliability classifiers using numeric feature rows and the fixed lexical coefficients. The local extraction stages edittrust_extract, editqueue_inputs and sharedterm_inputs require the full project and original transcripts. No raw text, audio, video or neural weights are bundled. Per-run tables include UAR, macro-F1, Acc-2, ECE, AUROC, recalls and paired original gaps where available. Independent checks recovered 1,800 primary metric rows and 600 common controls. For 0 and 10 dB the original comparison uses the same sibling clip. Lock has no original comparison. The MOSI groups overlap across conditions.
