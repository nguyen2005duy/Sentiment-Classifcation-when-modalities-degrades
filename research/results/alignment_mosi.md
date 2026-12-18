# Same-batch transfer to CMU-MOSI

The two alignments were decoded in a single batch for each waveform. The first alignment alternates by clip. The 656 non-neutral test clips belong to 31 source videos. The baseline and shifted variant use one transcript each. Blend averages their embeddings. Mean averages their predictions. Repeat_blend averages the same-batch unshifted embedding with the earlier unshifted embedding. The other arms use the same definitions as the [matched comparison](alignment.md).

Original uses unperturbed speech and a surgical overlay. Joint uses the same overlay with 5 dB white noise reaching the audio and text encoders. Clean bypasses the recognizer and uses visible faces. Percentages average both architectures and six seeds. Paired intervals resample seeds and entire source videos. [Protocol](../experiments/alignment_transfer_protocol.md).

| Method | Clean UAR | Original UAR | Joint UAR | Joint Δ vs matched [95%] |
|---|---:|---:|---:|---:|
| matched | 80.55 | 81.83 | 75.97 | +0.00 [+0.00, +0.00] |
| blend | 80.55 | 81.54 | 77.20 | +1.23 [-0.28, +2.81] |
| shift | 80.55 | 81.58 | 76.51 | +0.54 [-1.67, +2.70] |
| mean | 80.55 | 81.47 | 77.06 | +1.09 [-0.37, +2.61] |
| archived | 80.55 | 81.71 | 76.14 | +0.17 [-0.54, +1.05] |
| repeat_blend | 80.55 | 81.59 | 76.00 | +0.03 [-0.44, +0.57] |
| archive_shift | 80.55 | 81.62 | 77.18 | +1.21 [-0.30, +2.79] |
| repeat_mean | 80.55 | 81.61 | 75.94 | -0.03 [-0.51, +0.51] |

[Metrics](alignment_mosi_metrics.csv) · [Contrasts and duplicate exclusions](alignment_mosi_effects.csv) · [Waveform and word errors](alignment_mosi_audit.csv)
