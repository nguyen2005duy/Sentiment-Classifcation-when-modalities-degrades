# Second-decode speech enhancement

Decision — retire the flatness rule as a candidate accuracy improvement. Preserve it as a control for distinguishing acoustic improvement, transcript accuracy and downstream utility. No manuscript changes.

## Design

The first transcript and frozen audio and masked-video inputs are unchanged. Rank clips by low sentiment confidence, select round(N/4), and average their first and second transcript embeddings. A single spectral statistic from the selected waveform determines whether to suppress estimated background noise on the second pass. Both alternatives use 320 ms leading padding on the second decode. The policy changes neither the call count nor the classifier weights. Preprocessing costs extra. The offline experiment computes all alternatives to simulate several policies.

[Switching between enhanced and observed speech](https://arxiv.org/abs/2106.00949) already has precedent in ASR. [Feature fusion for enhancement and recognition](https://www.nature.com/articles/s41598-025-05057-2) is also established. This experiment asks whether a simple decision based on noise characteristics improves downstream multimodal sentiment under an equal decoding budget. It cannot support a novelty claim about speech filtering.

## Results

Six matched seeds, TMC and Softmax, with the same grouping and splits as the previous quarter-budget study. Primary values are UAR differences in percentage points against plain realignment using the same first transcript and request queue. Noisy UAR averages 5 dB white and competing speech, with white only for MOSI. Queue reconstruction uses 12,000 paired bootstrap draws over source videos or dialogues and training seeds, adjusted for the four primary cohorts. MOSI is secondary. All foreground cohorts have been studied before.

| Cohort | Noisy vs plain [98.75% interval] | Noisy vs enhancing every request | Mixed queue vs plain | Original vs first |
|---|---:|---:|---:|---:|
| MOSEI test |+0.08 [−1.02, +1.12]|−0.10|+0.06|−0.18|
| MELD test |+0.45 [−0.84, +1.96]|−0.11|+0.44|−0.24|
| MOSEI validation |+0.22 [−0.72, +1.14]|+0.59|+0.22|+0.58|
| MELD validation |−0.36 [−2.89, +2.02]|−0.30|−0.33|−1.81|
| MOSI transfer |+0.40 [−1.48, +2.25]|0.00|+0.40|−0.24|

The validation MELD loss on unperturbed ASR exceeded the 0.5 point guard. Against plain realignment, one original clip changed decisions for a loss of 1.58 points. The small validation cohort amplifies the influence of individual examples. The reference-text bypass remains unchanged. No claims for unmasked video follow from these checks.

The rule activated on all 1,584 white-noise clips. Among 928 competing-speech waveforms it activated on four. For three primary cohorts and MOSI, randomizing branch assignment among equal-count requests within each noisy condition therefore gave identical mean UAR. On MELD test random assignment performed 0.12 points better. Mixed queues give one budget across all conditions per dataset without using a condition label. Point estimates retained the same signs.

On white-noise inputs the second transcript's full-coverage word error rate decreased by 0.50–2.08 points across the five cohorts. Only MOSI cleared the 99% source interval against the archived shifted decode. These are offline comparisons of second transcripts. On the requested MELD validation subset, weighted over repeated selection, word error fell from 57.18% to 49.86%, yet fewer word errors accounted for no net UAR gain. Cases with more errors cost 1.04 points and ties gained 0.32. This is descriptive. Selection and word errors are not randomized. See enhance_detail.csv for the decomposition.

## Audit and limitations

All 4,096 supplied waveform hashes matched. Repeating the shifted decode in every tenth batch matched the archived normalized text on 120/120 validation, 167/168 test and 116/128 MOSI waveforms. MOSI uses different original batch composition, so decoder differences could confound the archived comparison. Median CPU filtering time was 24 ms per waveform, versus 635 ms per waveform for the batched enhanced decode under concurrent load. These timings exclude text embedding and are not a production latency benchmark. The main checker inspected 3,648 metric rows, independently recomputed 1,008 rows and matched all 57 bootstrap contrasts.

A separate 64-source training diagnostic showed that spectral flatness missed every low-pass and brown-noise example at 5 dB even when filtering improved signal-to-distortion ratio by about 3.7 dB. A second, disjoint 64-source check used the estimated background fraction instead. This improved mean distortion reduction at equal selection count at 0 and 5 dB but lost at 10 dB. Its fixed cutoff also triggered on 17.2% of unperturbed clips versus 7.8% for flatness. Neither signal warrants promotion. No sentiment results were inferred from this training-only engineering diagnostic.

## Reproduction

The archive contains frozen predictions and score arrays, scripts, audits and metrics. It excludes raw media, transcript text and pretrained weights. From its root run the following with NumPy, pandas and scikit-learn installed.

    sha256sum -c SHA256SUMS
    mkdir -p experiments/logs
    tmux new-session -d -s replay_enhance 'bash research/experiments/redecode_run.sh enhance_analysis enhance_boot enhance_check enhance_detail enhance_wer_boot'

Full local extraction also requires the project data and model caches. Use bash research/experiments/enhance_run.sh launch from the project root. In a detached session use the same launcher with project analysis boot check detail wer_boot repeat stress power. The launcher sets the local Hugging Face cache and CPU thread limits. The optional helpers only accelerate encoding. Use enhance_mosi.sh through bash in a detached session for the separate matched MOSI word-error audit. The portable utility score files include only columns needed for this experiment.

## Matched MOSI check

Recomputed all 1,312 plain shifted transcripts with identical batch size, ordering, waveform hashes and decoder code as the enhanced arm. At full coverage, white-noise word error fell from 44.63% to 42.54%, a −2.09 point difference with a 99% paired source interval of [−5.00, −0.30]. Unperturbed word error changed by −0.15 [−0.73, +0.39]. This check addresses word error only. The sentiment comparison retains the archived shifted baseline. The 0.40 point MOSI UAR estimate does not clear uncertainty. This secondary signal does not establish improvement in multimodal sentiment.
