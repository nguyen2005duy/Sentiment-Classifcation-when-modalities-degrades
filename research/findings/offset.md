# Does shifting the same speech help sentiment?

The initial tie-breaking rule failed. Relative to simply averaging the two scores, letting audio and video decide conflicts changed joint UAR by −0.63 points on MOSEI and −2.43 on MELD. On MELD, the text-free classifier was close to chance under noise. The two-score average won more of the disagreements on both corpora. [Original comparison](../results/offset.md).

The strongest initial alternative averaged transcript embeddings before nonlinear fusion. The initial results mixed execution settings. This follow-up compares that approach with a second unshifted decode, using the same one-thread setting as the shifted decode. Both models use six paired training seeds. The same 439 MOSEI videos and 147 MELD dialogues were used in both studies. No new calibration was fitted.

## Matched decoder settings

Each cell is the UAR change in points with a 95% paired seed and source interval. Joint averages white noise and competing speech at 5 dB with the mask held fixed. Original uses unperturbed audio with the mask and greedy transcription. A supplied reference transcript bypasses decoding.

| Contrast | MOSEI | MELD |
|---|---:|---:|
| Embedding mean vs original decode | +1.62 [+0.33, +2.98] | +2.39 [-0.10, +4.96] |
| Embedding mean vs shifted decode | +0.72 [-0.50, +2.01] | +1.54 [-1.34, +4.44] |
| Embedding mean vs prediction mean | +0.34 [-0.40, +1.17] | +0.83 [-0.20, +1.93] |
| Embedding mean vs two unshifted transcripts | +1.53 [+0.23, +2.91] | +2.12 [-0.31, +4.55] |
| Shift vs repeat added to archived decode | +1.63 [+0.37, +3.00] | +1.80 [-0.57, +4.26] |
| Unperturbed ASR guardrail vs original decode | -0.25 [-1.10, +0.65] | +0.81 [-0.86, +3.08] |
| Correct under both vs original decode | +2.32 [+0.45, +4.38] | +3.31 [+0.06, +6.84] |

## Decoder repeatability

All 1,758 waveform hashes matched. These checks establish input identity. Decoder execution can still vary. These spot checks use 192 unperturbed or noisy recordings from 64 foreground clips. The same-batch test uses eight waveforms per batch with two identical copies and one shifted copy each.

| Comparison | Exact string matches out of 192 |
|---|---:|
| Archived vs first repeat | 147 |
| Two separate one-thread repeats | 139 |
| First repeat vs full rerun | 165 |
| Second repeat vs full rerun | 166 |
| Identical mel features in one batch | 192 |
| Same batch submitted twice | 192 |
| Shifted copy in the same batch | 69 |

## Can disagreement identify an error?

At the same number of flagged examples per run, the following percentages of alerts were genuine classification errors. These are means across both noise types and all fitted models. The equal-count ranking is retrospective.

| Corpus | Decision disagreement | Low confidence | Absolute score change |
|---|---:|---:|---:|
| CMU-MOSEI | 55.40 | 47.36 | 48.73 |
| MELD | 53.07 | 50.33 | 46.53 |

Low confidence had better overall error-detection AUROC than absolute score change on both corpora. A difference in precision at one flagging rate does not establish a superior ranking.

## Same-batch transfer and decision

On 656 non-neutral MOSI test clips, embedding averaging changed joint UAR by +1.23 [−0.28, +2.81] points versus one unshifted transcript. After averaging architectures, all six seeds improved under white noise and all six lost some unperturbed ASR performance. The mean unperturbed change was −0.29 points. Removing either duplicate left the noisy estimate at about +1.23. Relative to averaging predictions the gain was +0.14 [−0.49, +0.76]. [MOSI comparison](../results/alignment_mosi.md).

Cases where the two single-transcript decisions differed contributed 1.52, 2.37 and 1.14 points of the overall MOSEI, MELD and MOSI gains of 1.62, 2.39 and 1.23. Cases where word errors stayed the same or increased contributed about +0.48, +1.70 and −0.02 points. These groups are descriptive. [Agreement decomposition](../results/alignment_mechanism.csv) · [Word errors](../results/alignment_words.csv).

Resampling whole decoder batches gave +1.62 [0.34, 3.00] on MOSEI and +2.39 [0.12, 4.79] on MELD. The primary foreground-source interval on MELD includes zero. This secondary check uses only 20 batches on MELD. [Sensitivity estimates](../results/alignment_batch.csv).

Keep two alignments as a candidate for independent testing. Across all three corpora, the point estimates met the 0.5-point unperturbed guardrail. Uncertainty still allows larger losses. The advantage over probability averaging remains unresolved. A strong next control uses two hypotheses from conventional beam search, recording both accuracy and inference cost on independent sources.

## Scope and prior work

Research on [semantic assessment of ASR errors](https://www.isca-archive.org/interspeech_2023/rugayan23_interspeech.html) has examined downstream sentiment beyond word error rate. Using multiple ASR hypotheses for downstream prediction has precedent in [N-Best ASR Transformer](https://aclanthology.org/2021.acl-short.14/). The specific question is whether moving the observed waveform inside the recognition window adds useful diversity relative to decoding the same recording again. The extra decode and text encoding increase inference cost. Neither averaging nor taking a median establishes novelty. These intervals describe the cached decodes and omit variability from regenerating them. All comparisons are exploratory and intervals are unadjusted.

[Study design](../experiments/offset_protocol.md) · [Matched comparison](../results/alignment.md) · [Architecture breakdown](../results/alignment_summary.csv) · [Screening](../results/offset_screen.csv) · [Reproduction](../results/submission_reproducibility.md)
