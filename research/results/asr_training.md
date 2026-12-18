# Preserving reference text during multimodal training

The development rule selected **nearest** before test scoring. No model was fitted on MELD or either test split. All entries are percentages or differences in percentage points. Development selection uses mean clean, filtered and noisy UAR averaged over two architectures and seeds 42–44. Only methods within 0.5 points of baseline clean development UAR or better qualify.

## Paired ASR quality

| Split | Clips | Filtered WER | Noisy WER | Hypothesis changed |
|---|---:|---:|---:|---:|
| fit_ids | 768 | 33.35 | 48.13 | 701 |
| validation_ids | 256 | 32.95 | 45.25 | 231 |

Both decodes use the same filtered waveform prefix of up to ten seconds and the same greedy INT8 Whisper base.en decoder. White noise is added at 5 dB SNR for the noisy version. WER uses normalized words against full references. The changed count compares exact decoder strings. The test set uses previously cached ASR features. Only the transcript branch changes under added noise.

## Development ranking

| Method | Clean | Filtered | Noisy | Mean | Eligible |
|---|---:|---:|---:|---:|---|
| nearest | 88.37 | 86.83 | 81.77 | 85.66 | True |
| isotropic | 88.43 | 86.83 | 81.42 | 85.56 | True |
| noise | 88.55 | 86.66 | 81.18 | 85.46 | True |
| blend | 88.58 | 86.01 | 81.79 | 85.46 | True |
| random | 88.49 | 86.62 | 81.07 | 85.39 | True |
| extend | 87.98 | 86.18 | 81.57 | 85.24 | False |
| filtered | 88.57 | 86.04 | 81.11 | 85.24 | True |
| zero | 88.46 | 86.26 | 80.90 | 85.21 | True |
| base | 88.58 | 86.08 | 80.77 | 85.15 | True |
| swap | 88.54 | 83.22 | 79.84 | 83.86 | True |

## Held-out comparisons

Noisy combined averages surgical, N95-style and dark-cloth masks with filtered HuBERT features and transcripts from filtered speech plus noise. Triple uses surgical masking, filtered audio and a transcript decoded without additional noise. Gap subtracts noisy combined UAR from clean UAR. ECE uses ten bins. Each interval is an exploratory 95% paired percentile interval over 4,000 source-group resamples, conditional on the three training seeds. The same test corpora informed earlier research.


### CMU-MOSEI · Average

| Training | Clean UAR | Triple UAR | Noisy combined UAR | Macro-F1 | Acc-2 | ECE | Gap | Δ noisy vs base (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nearest | 86.99 | 84.09 | 79.53 | 77.85 | 81.24 | 6.31 | 7.45 | -0.03 [-0.33, +0.27] |
| isotropic | 87.18 | 84.24 | 79.57 | 77.91 | 81.30 | 6.08 | 7.61 | -0.00 [-0.20, +0.20] |
| noise | 87.12 | 84.08 | 79.53 | 77.94 | 81.37 | 5.85 | 7.59 | -0.04 [-0.32, +0.25] |
| blend | 87.04 | 84.24 | 79.09 | 77.64 | 81.18 | 6.46 | 7.95 | -0.47 [-0.85, -0.10] |
| random | 87.04 | 84.05 | 79.48 | 77.88 | 81.31 | 6.03 | 7.56 | -0.09 [-0.34, +0.17] |
| extend | 87.10 | 84.29 | 79.56 | 77.78 | 81.13 | 5.69 | 7.55 | -0.01 [-0.25, +0.23] |
| filtered | 87.19 | 84.24 | 79.40 | 77.85 | 81.30 | 6.20 | 7.78 | -0.17 [-0.38, +0.05] |
| zero | 87.13 | 84.21 | 79.32 | 77.76 | 81.22 | 6.22 | 7.80 | -0.24 [-0.46, -0.03] |
| base | 87.24 | 84.06 | 79.57 | 77.95 | 81.36 | 5.74 | 7.68 | +0.00 [+0.00, +0.00] |
| swap | 87.18 | 83.30 | 79.70 | 77.71 | 80.94 | 2.96 | 7.47 | +0.14 [-0.50, +0.78] |

Selected nearest vs random on noisy combined UAR +0.05 [-0.17, +0.28]. Clean change vs base -0.26 [-0.61, +0.06].

### CMU-MOSEI · TMC

| Training | Clean UAR | Triple UAR | Noisy combined UAR | Macro-F1 | Acc-2 | ECE | Gap | Δ noisy vs base (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nearest | 86.87 | 83.88 | 79.01 | 77.50 | 81.02 | 3.36 | 7.87 | -0.29 [-0.68, +0.09] |
| isotropic | 87.10 | 84.18 | 79.32 | 77.79 | 81.27 | 3.02 | 7.78 | +0.02 [-0.25, +0.33] |
| noise | 86.93 | 84.13 | 79.25 | 77.82 | 81.34 | 2.77 | 7.67 | -0.04 [-0.39, +0.31] |
| blend | 86.92 | 84.06 | 78.85 | 77.52 | 81.13 | 3.43 | 8.08 | -0.45 [-0.95, +0.03] |
| random | 86.84 | 84.18 | 79.14 | 77.73 | 81.27 | 3.10 | 7.70 | -0.16 [-0.51, +0.21] |
| extend | 86.96 | 84.35 | 79.33 | 77.78 | 81.24 | 2.68 | 7.62 | +0.04 [-0.24, +0.33] |
| filtered | 87.15 | 84.27 | 79.23 | 77.77 | 81.28 | 3.02 | 7.92 | -0.07 [-0.36, +0.23] |
| zero | 87.03 | 84.18 | 79.13 | 77.69 | 81.22 | 3.07 | 7.89 | -0.16 [-0.47, +0.14] |
| base | 87.09 | 83.93 | 79.30 | 77.82 | 81.31 | 2.91 | 7.79 | +0.00 [+0.00, +0.00] |
| swap | 86.83 | 84.00 | 80.16 | 78.56 | 81.89 | 1.32 | 6.67 | +0.86 [+0.32, +1.41] |

Selected nearest vs random on noisy combined UAR -0.13 [-0.45, +0.18]. Clean change vs base -0.21 [-0.70, +0.23].

### CMU-MOSEI · Softmax

| Training | Clean UAR | Triple UAR | Noisy combined UAR | Macro-F1 | Acc-2 | ECE | Gap | Δ noisy vs base (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nearest | 87.10 | 84.30 | 80.06 | 78.21 | 81.46 | 9.26 | 7.04 | +0.22 [-0.11, +0.56] |
| isotropic | 87.27 | 84.30 | 79.82 | 78.02 | 81.32 | 9.15 | 7.45 | -0.02 [-0.29, +0.22] |
| noise | 87.31 | 84.04 | 79.81 | 78.07 | 81.40 | 8.94 | 7.50 | -0.03 [-0.33, +0.26] |
| blend | 87.17 | 84.42 | 79.34 | 77.77 | 81.22 | 9.48 | 7.82 | -0.50 [-0.95, -0.07] |
| random | 87.25 | 83.91 | 79.82 | 78.04 | 81.35 | 8.96 | 7.42 | -0.02 [-0.30, +0.27] |
| extend | 87.25 | 84.22 | 79.78 | 77.79 | 81.03 | 8.71 | 7.47 | -0.06 [-0.40, +0.27] |
| filtered | 87.23 | 84.22 | 79.58 | 77.93 | 81.32 | 9.39 | 7.65 | -0.26 [-0.53, -0.01] |
| zero | 87.23 | 84.24 | 79.52 | 77.83 | 81.21 | 9.38 | 7.71 | -0.32 [-0.57, -0.08] |
| base | 87.40 | 84.18 | 79.84 | 78.09 | 81.41 | 8.58 | 7.56 | +0.00 [+0.00, +0.00] |
| swap | 87.53 | 82.59 | 79.25 | 76.86 | 79.99 | 4.60 | 8.28 | -0.59 [-1.51, +0.33] |

Selected nearest vs random on noisy combined UAR +0.24 [+0.01, +0.48]. Clean change vs base -0.30 [-0.75, +0.13].

### MELD · Average

| Training | Clean UAR | Triple UAR | Noisy combined UAR | Macro-F1 | Acc-2 | ECE | Gap | Δ noisy vs base (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nearest | 75.51 | 67.88 | 64.15 | 64.04 | 65.94 | 15.40 | 11.36 | -0.09 [-0.78, +0.57] |
| isotropic | 76.00 | 68.23 | 64.20 | 64.02 | 65.79 | 15.38 | 11.80 | -0.03 [-0.43, +0.37] |
| noise | 75.56 | 67.98 | 64.17 | 63.96 | 65.69 | 15.03 | 11.39 | -0.07 [-0.64, +0.50] |
| blend | 75.62 | 67.73 | 64.11 | 63.68 | 65.08 | 16.03 | 11.51 | -0.12 [-0.61, +0.36] |
| random | 75.51 | 67.72 | 64.01 | 63.86 | 65.69 | 15.02 | 11.50 | -0.22 [-0.74, +0.29] |
| extend | 75.74 | 67.56 | 64.06 | 63.94 | 65.86 | 13.87 | 11.68 | -0.17 [-0.87, +0.49] |
| filtered | 75.55 | 68.13 | 64.21 | 63.92 | 65.53 | 15.60 | 11.34 | -0.02 [-0.39, +0.35] |
| zero | 75.74 | 67.81 | 64.08 | 63.78 | 65.37 | 15.65 | 11.66 | -0.15 [-0.48, +0.16] |
| base | 75.70 | 68.11 | 64.23 | 63.93 | 65.52 | 14.78 | 11.47 | +0.00 [+0.00, +0.00] |
| swap | 75.22 | 66.77 | 63.16 | 63.08 | 65.42 | 11.27 | 12.07 | -1.08 [-1.94, -0.26] |

Selected nearest vs random on noisy combined UAR +0.13 [-0.26, +0.52]. Clean change vs base -0.19 [-0.76, +0.41].

### MELD · TMC

| Training | Clean UAR | Triple UAR | Noisy combined UAR | Macro-F1 | Acc-2 | ECE | Gap | Δ noisy vs base (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nearest | 75.32 | 68.26 | 64.68 | 64.46 | 66.09 | 12.24 | 10.64 | -0.02 [-1.06, +0.91] |
| isotropic | 75.61 | 68.50 | 64.44 | 64.10 | 65.57 | 12.50 | 11.18 | -0.27 [-0.78, +0.25] |
| noise | 75.39 | 68.50 | 64.77 | 64.37 | 65.73 | 11.93 | 10.62 | +0.07 [-0.72, +0.87] |
| blend | 75.44 | 68.50 | 64.15 | 63.54 | 64.67 | 13.42 | 11.29 | -0.55 [-1.18, +0.09] |
| random | 75.60 | 67.98 | 64.45 | 64.14 | 65.62 | 12.02 | 11.15 | -0.25 [-1.02, +0.47] |
| extend | 75.85 | 67.98 | 64.77 | 64.49 | 66.05 | 10.81 | 11.08 | +0.07 [-0.91, +0.99] |
| filtered | 75.43 | 68.79 | 64.65 | 64.16 | 65.41 | 12.46 | 10.78 | -0.05 [-0.50, +0.43] |
| zero | 75.66 | 68.17 | 64.31 | 63.81 | 65.06 | 12.86 | 11.35 | -0.39 [-0.86, +0.07] |
| base | 75.80 | 68.44 | 64.70 | 64.23 | 65.50 | 12.00 | 11.10 | +0.00 [+0.00, +0.00] |
| swap | 75.39 | 67.87 | 64.56 | 64.33 | 65.95 | 9.25 | 10.83 | -0.15 [-0.92, +0.62] |

Selected nearest vs random on noisy combined UAR +0.23 [-0.36, +0.79]. Clean change vs base -0.49 [-1.24, +0.31].

### MELD · Softmax

| Training | Clean UAR | Triple UAR | Noisy combined UAR | Macro-F1 | Acc-2 | ECE | Gap | Δ noisy vs base (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nearest | 75.70 | 67.49 | 63.61 | 63.61 | 65.79 | 18.56 | 12.09 | -0.15 [-0.85, +0.55] |
| isotropic | 76.39 | 67.95 | 63.97 | 63.93 | 66.02 | 18.25 | 12.42 | +0.21 [-0.34, +0.79] |
| noise | 75.72 | 67.46 | 63.56 | 63.54 | 65.66 | 18.12 | 12.16 | -0.20 [-0.85, +0.47] |
| blend | 75.81 | 66.96 | 64.08 | 63.82 | 65.50 | 18.65 | 11.73 | +0.32 [-0.36, +0.96] |
| random | 75.42 | 67.46 | 63.57 | 63.57 | 65.76 | 18.02 | 11.84 | -0.19 [-0.75, +0.36] |
| extend | 75.63 | 67.14 | 63.36 | 63.38 | 65.68 | 16.93 | 12.27 | -0.41 [-1.13, +0.27] |
| filtered | 75.67 | 67.48 | 63.77 | 63.68 | 65.64 | 18.75 | 11.90 | +0.01 [-0.53, +0.55] |
| zero | 75.81 | 67.45 | 63.85 | 63.74 | 65.68 | 18.45 | 11.97 | +0.09 [-0.36, +0.54] |
| base | 75.60 | 67.77 | 63.76 | 63.64 | 65.54 | 17.57 | 11.83 | +0.00 [+0.00, +0.00] |
| swap | 75.06 | 65.68 | 61.76 | 61.83 | 64.89 | 13.30 | 13.31 | -2.01 [-3.32, -0.81] |

Selected nearest vs random on noisy combined UAR +0.04 [-0.37, +0.45]. Clean change vs base +0.11 [-0.62, +0.86].
