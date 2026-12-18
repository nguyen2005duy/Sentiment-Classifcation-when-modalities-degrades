# Stability-selected face features with Whisper and audio

Three seeds. Text is TF-IDF trained on CMU-MOSEI reference transcripts and evaluated on the cached Whisper output. Audio uses muffled HuBERT with 64 PCA components. The same 64-feature face selection rules are applied to a common text+audio baseline.
Each fusion model trains on paired clean and surgical-mask face views. N95 and dark cloth are held out of fitting. MELD is transfer evaluation.

## Pooled (3,126 clips)

| Model | Face view | Acc-2 | UAR (seed SD) | Macro-F1 | ECE |
|---|---|---:|---:|---:|---:|
| Text + audio | none | 0.719 | 0.682 (0.004) | 0.688 | 0.061 |
| Sentiment alone (64) | clean | 0.728 | 0.693 (0.007) | 0.699 | 0.091 |
| Sentiment alone (64) | s1 | 0.722 | 0.687 (0.008) | 0.693 | 0.090 |
| Sentiment alone (64) | s3 | 0.721 | 0.689 (0.005) | 0.694 | 0.088 |
| Sentiment alone (64) | dark | 0.718 | 0.686 (0.002) | 0.691 | 0.088 |
| Sentiment and stability (64) | clean | 0.732 | 0.700 (0.005) | 0.705 | 0.086 |
| Sentiment and stability (64) | s1 | 0.721 | 0.689 (0.005) | 0.694 | 0.089 |
| Sentiment and stability (64) | s3 | 0.723 | 0.694 (0.004) | 0.698 | 0.085 |
| Sentiment and stability (64) | dark | 0.721 | 0.690 (0.006) | 0.694 | 0.087 |

| Test view and comparator | UAR difference in points | Accuracy difference in points (95% CI) |
|---|---:|---:|
| s3 vs. Sentiment alone (64) | +0.53 | +0.19 [-0.19, +0.55] |
| s3 vs. Text + audio | +1.21 | +0.39 [-0.34, +1.11] |
| dark vs. Sentiment alone (64) | +0.36 | +0.31 [-0.12, +0.77] |
| dark vs. Text + audio | +0.73 | +0.22 [-0.50, +0.91] |

## CMU-MOSEI (2,137 clips)

| Model | Face view | Acc-2 | UAR (seed SD) | Macro-F1 | ECE |
|---|---|---:|---:|---:|---:|
| Text + audio | none | 0.796 | 0.735 (0.006) | 0.740 | 0.010 |
| Sentiment alone (64) | clean | 0.801 | 0.740 (0.005) | 0.746 | 0.038 |
| Sentiment alone (64) | s1 | 0.801 | 0.739 (0.004) | 0.745 | 0.035 |
| Sentiment alone (64) | s3 | 0.793 | 0.735 (0.005) | 0.738 | 0.037 |
| Sentiment alone (64) | dark | 0.791 | 0.734 (0.007) | 0.737 | 0.035 |
| Sentiment and stability (64) | clean | 0.801 | 0.740 (0.004) | 0.746 | 0.038 |
| Sentiment and stability (64) | s1 | 0.800 | 0.738 (0.011) | 0.744 | 0.037 |
| Sentiment and stability (64) | s3 | 0.794 | 0.738 (0.010) | 0.741 | 0.036 |
| Sentiment and stability (64) | dark | 0.795 | 0.733 (0.006) | 0.738 | 0.035 |

| Test view and comparator | UAR difference in points | Accuracy difference in points (95% CI) |
|---|---:|---:|
| s3 vs. Sentiment alone (64) | +0.33 | +0.08 [-0.29, +0.47] |
| s3 vs. Text + audio | +0.32 | -0.20 [-0.87, +0.47] |
| dark vs. Sentiment alone (64) | -0.12 | +0.34 [-0.18, +0.85] |
| dark vs. Text + audio | -0.21 | -0.16 [-0.88, +0.64] |

## MELD (989 clips)

| Model | Face view | Acc-2 | UAR (seed SD) | Macro-F1 | ECE |
|---|---|---:|---:|---:|---:|
| Text + audio | none | 0.551 | 0.583 (0.004) | 0.551 | 0.183 |
| Sentiment alone (64) | clean | 0.570 | 0.599 (0.010) | 0.570 | 0.207 |
| Sentiment alone (64) | s1 | 0.551 | 0.576 (0.011) | 0.551 | 0.215 |
| Sentiment alone (64) | s3 | 0.564 | 0.584 (0.005) | 0.562 | 0.202 |
| Sentiment alone (64) | dark | 0.559 | 0.581 (0.003) | 0.558 | 0.203 |
| Sentiment and stability (64) | clean | 0.583 | 0.605 (0.003) | 0.582 | 0.190 |
| Sentiment and stability (64) | s1 | 0.551 | 0.570 (0.009) | 0.550 | 0.210 |
| Sentiment and stability (64) | s3 | 0.568 | 0.580 (0.003) | 0.565 | 0.194 |
| Sentiment and stability (64) | dark | 0.562 | 0.577 (0.003) | 0.559 | 0.200 |

| Test view and comparator | UAR difference in points | Accuracy difference in points (95% CI) |
|---|---:|---:|
| s3 vs. Sentiment alone (64) | -0.40 | +0.44 [-0.42, +1.34] |
| s3 vs. Text + audio | -0.29 | +1.69 [-0.14, +3.27] |
| dark vs. Sentiment alone (64) | -0.41 | +0.24 [-0.54, +1.08] |
| dark vs. Text + audio | -0.58 | +1.04 [-0.47, +2.48] |
