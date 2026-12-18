# Training on pairs and testing on three simultaneous changes

All runs used the final epoch (12), identical optimizer steps and dropout streams, no validation selection, and MOSEI training only. Both passes have shared modality dropout except in the nodrop extension, which retains ordinary network dropout. The swap follow-up replaces dropped text with another training clip’s text on both passes. Active counts refer to retained original modalities. The first pass uses clean inputs before dropout or swapping. The second uses only pairs, a mix of singles and triples, always a triple (full), or clean inputs again. The mixed and pairs arms have exactly matched per-epoch counts for each changed input before dropout.

V = surgical overlay, A = low-pass audio, T = reference replaced by Whisper decoded on filtered audio. Other masks averages N95-style and dark cloth with AT. Noisy ASR averages all three mask styles with A and noisier Whisper text (5 dB SNR). The classifier audio stays filtered. Triple vs clean measures the change in retained UAR, with positive values indicating less loss. The noise contrast subtracts the same three mask conditions with standard Whisper.

All scores are percentages. Gap is clean UAR minus condition UAR. Intervals are exploratory 95% paired source-group percentiles from 4,000 draws, conditional on three fitted seeds. Reported means give equal weight to conditions within each row and to seeds. Positive differences favor the first arm. The noise contrast measures how much extra UAR is preserved on changing the transcript alone.

## TMC on CMU-MOSEI

| Condition | Training | UAR | Macro-F1 | Acc-2 | ECE | Gap |
|---|---|---:|---:|---:|---:|---:|
| Clean | pairs | 87.08 | 85.99 | 88.41 | 2.04 | 0.00 |
| Clean | mixed | 87.04 | 85.96 | 88.39 | 2.00 | 0.00 |
| Clean | full | 87.09 | 85.84 | 88.24 | 2.10 | 0.00 |
| Clean | clean | 86.75 | 86.11 | 88.64 | 1.94 | 0.00 |
| Clean | full_nodrop | 86.98 | 85.89 | 88.33 | 1.67 | 0.00 |
| Clean | clean_nodrop | 86.62 | 86.02 | 88.58 | 1.36 | 0.00 |
| Clean | swap | 85.43 | 83.92 | 86.54 | 4.23 | 0.00 |
| Singles | pairs | 86.19 | 85.11 | 87.68 | 1.75 | 0.89 |
| Singles | mixed | 86.26 | 85.16 | 87.72 | 1.73 | 0.78 |
| Singles | full | 86.23 | 85.02 | 87.57 | 1.83 | 0.85 |
| Singles | clean | 86.19 | 84.60 | 87.11 | 1.85 | 0.56 |
| Singles | full_nodrop | 86.10 | 85.00 | 87.59 | 1.60 | 0.88 |
| Singles | clean_nodrop | 85.86 | 84.63 | 87.25 | 1.79 | 0.76 |
| Singles | swap | 84.89 | 83.35 | 86.05 | 3.87 | 0.54 |
| Pairs | pairs | 85.16 | 84.01 | 86.74 | 1.58 | 1.92 |
| Pairs | mixed | 85.24 | 84.05 | 86.76 | 1.55 | 1.80 |
| Pairs | full | 85.11 | 83.91 | 86.63 | 1.48 | 1.97 |
| Pairs | clean | 85.12 | 82.78 | 85.28 | 2.55 | 1.62 |
| Pairs | full_nodrop | 84.98 | 83.83 | 86.59 | 1.54 | 2.00 |
| Pairs | clean_nodrop | 84.98 | 83.17 | 85.80 | 1.86 | 1.64 |
| Pairs | swap | 83.91 | 82.39 | 85.23 | 3.60 | 1.52 |
| Triple | pairs | 83.95 | 82.74 | 85.65 | 1.10 | 3.13 |
| Triple | mixed | 84.11 | 82.84 | 85.71 | 0.96 | 2.93 |
| Triple | full | 83.93 | 82.74 | 85.65 | 0.90 | 3.15 |
| Triple | clean | 84.31 | 80.99 | 83.34 | 4.17 | 2.44 |
| Triple | full_nodrop | 83.92 | 82.79 | 85.71 | 1.54 | 3.05 |
| Triple | clean_nodrop | 84.04 | 81.55 | 84.14 | 2.77 | 2.58 |
| Triple | swap | 82.68 | 81.25 | 84.29 | 3.47 | 2.74 |
| Other masks | pairs | 84.01 | 82.34 | 85.13 | 1.28 | 3.08 |
| Other masks | mixed | 84.09 | 82.35 | 85.12 | 1.10 | 2.95 |
| Other masks | full | 84.22 | 82.51 | 85.27 | 0.95 | 2.87 |
| Other masks | clean | 84.21 | 81.21 | 83.65 | 3.42 | 2.54 |
| Other masks | full_nodrop | 84.09 | 82.59 | 85.41 | 1.69 | 2.89 |
| Other masks | clean_nodrop | 83.82 | 81.56 | 84.24 | 1.94 | 2.80 |
| Other masks | swap | 82.96 | 80.88 | 83.71 | 3.45 | 2.46 |
| Noisy ASR | pairs | 79.31 | 77.85 | 81.34 | 2.87 | 7.77 |
| Noisy ASR | mixed | 79.44 | 77.93 | 81.39 | 2.81 | 7.60 |
| Noisy ASR | full | 79.30 | 77.82 | 81.31 | 2.91 | 7.79 |
| Noisy ASR | clean | 79.46 | 76.38 | 79.22 | 4.79 | 7.29 |
| Noisy ASR | full_nodrop | 78.65 | 77.41 | 81.09 | 3.71 | 8.32 |
| Noisy ASR | clean_nodrop | 78.60 | 76.44 | 79.73 | 3.33 | 8.02 |
| Noisy ASR | swap | 79.75 | 77.98 | 81.31 | 1.94 | 5.68 |

| UAR difference (points) | Pairs − mixed | Pairs − full | Mixed − full | Full − clean | Swap − full |
|---|---:|---:|---:|---:|---:|
| Clean | +0.05 [-0.12, +0.23] | -0.00 [-0.23, +0.23] | -0.05 [-0.34, +0.24] | +0.34 [-0.22, +0.91] | -1.66 [-2.67, -0.71] |
| Singles | -0.07 [-0.17, +0.02] | -0.04 [-0.25, +0.15] | +0.03 [-0.17, +0.22] | +0.04 [-0.48, +0.55] | -1.34 [-2.19, -0.57] |
| Pairs | -0.08 [-0.19, +0.03] | +0.05 [-0.17, +0.26] | +0.12 [-0.07, +0.32] | -0.01 [-0.69, +0.63] | -1.20 [-2.00, -0.47] |
| Triple | -0.16 [-0.36, +0.01] | +0.02 [-0.32, +0.35] | +0.18 [-0.15, +0.52] | -0.38 [-1.48, +0.63] | -1.25 [-2.24, -0.30] |
| Other masks | -0.08 [-0.26, +0.08] | -0.21 [-0.47, +0.04] | -0.13 [-0.40, +0.14] | +0.01 [-0.77, +0.79] | -1.25 [-2.11, -0.43] |
| Noisy ASR | -0.13 [-0.28, +0.01] | +0.01 [-0.25, +0.30] | +0.15 [-0.11, +0.42] | -0.16 [-1.08, +0.73] | +0.45 [-0.50, +1.38] |
| Noise contrast | -0.02 [-0.21, +0.16] | +0.15 [-0.17, +0.49] | +0.17 [-0.14, +0.49] | -0.04 [-0.89, +0.88] | +1.70 [+0.87, +2.55] |
| Triple vs clean | -0.21 [-0.47, +0.04] | +0.02 [-0.36, +0.39] | +0.23 [-0.18, +0.64] | -0.72 [-2.03, +0.48] | +0.41 [-0.68, +1.56] |

### Exploratory 2 × 2 training ablation

Dropout means random removal of entire input modalities. Corruption means using VAT on the second pass rather than a clean repeat. Each main effect averages its two matched contrasts. Interaction is the dropout benefit with VAT minus its benefit with clean repeats.

| View | Dropout main effect | Corruption main effect | Interaction | Dropout given VAT | Dropout given clean |
|---|---:|---:|---:|---:|---:|
| Clean | +0.12 [-0.33, +0.56] | +0.35 [-0.17, +0.90] | -0.02 [-0.56, +0.53] | +0.11 [-0.41, +0.61] | +0.13 [-0.40, +0.68] |
| Singles | +0.23 [-0.10, +0.56] | +0.14 [-0.30, +0.59] | -0.20 [-0.56, +0.15] | +0.13 [-0.30, +0.53] | +0.33 [+0.01, +0.68] |
| Pairs | +0.14 [-0.21, +0.48] | -0.01 [-0.55, +0.52] | -0.01 [-0.51, +0.44] | +0.14 [-0.36, +0.56] | +0.14 [-0.22, +0.51] |
| Triple | +0.14 [-0.27, +0.57] | -0.25 [-1.17, +0.63] | -0.27 [-1.04, +0.45] | +0.01 [-0.55, +0.54] | +0.27 [-0.30, +0.85] |
| Other masks | +0.26 [-0.10, +0.62] | +0.14 [-0.56, +0.83] | -0.26 [-0.77, +0.24] | +0.13 [-0.30, +0.55] | +0.39 [-0.06, +0.86] |
| Noisy ASR | +0.75 [+0.28, +1.22] | -0.05 [-0.83, +0.70] | -0.21 [-0.92, +0.50] | +0.64 [+0.11, +1.19] | +0.85 [+0.22, +1.49] |
| Noise contrast | +0.53 [+0.07, +0.99] | -0.06 [-0.80, +0.68] | +0.05 [-0.75, +0.87] | +0.55 [+0.02, +1.08] | +0.51 [-0.19, +1.17] |
| Triple vs clean | +0.02 [-0.50, +0.54] | -0.59 [-1.74, +0.48] | -0.24 [-1.19, +0.65] | -0.10 [-0.75, +0.52] | +0.15 [-0.58, +0.90] |

## TMC on MELD

| Condition | Training | UAR | Macro-F1 | Acc-2 | ECE | Gap |
|---|---|---:|---:|---:|---:|---:|
| Clean | pairs | 75.54 | 74.26 | 74.86 | 5.15 | 0.00 |
| Clean | mixed | 75.84 | 74.54 | 75.13 | 4.45 | 0.00 |
| Clean | full | 75.80 | 74.36 | 74.89 | 5.18 | 0.00 |
| Clean | clean | 75.73 | 74.29 | 74.82 | 5.27 | 0.00 |
| Clean | full_nodrop | 75.37 | 73.61 | 74.01 | 6.86 | 0.00 |
| Clean | clean_nodrop | 75.25 | 73.58 | 74.01 | 7.31 | 0.00 |
| Clean | swap | 74.71 | 73.66 | 74.38 | 1.93 | 0.00 |
| Singles | pairs | 73.30 | 72.43 | 73.30 | 6.15 | 2.23 |
| Singles | mixed | 73.27 | 72.38 | 73.23 | 6.08 | 2.57 |
| Singles | full | 73.06 | 72.07 | 72.86 | 6.26 | 2.74 |
| Singles | clean | 73.45 | 72.81 | 73.81 | 6.18 | 2.28 |
| Singles | full_nodrop | 73.17 | 71.78 | 72.36 | 7.72 | 2.20 |
| Singles | clean_nodrop | 73.42 | 72.38 | 73.14 | 7.31 | 1.83 |
| Singles | swap | 72.00 | 71.39 | 72.45 | 2.65 | 2.71 |
| Pairs | pairs | 70.91 | 70.32 | 71.43 | 7.43 | 4.63 |
| Pairs | mixed | 70.83 | 70.26 | 71.39 | 7.41 | 5.01 |
| Pairs | full | 70.84 | 70.14 | 71.16 | 7.53 | 4.96 |
| Pairs | clean | 70.57 | 70.57 | 72.37 | 7.01 | 5.16 |
| Pairs | full_nodrop | 71.20 | 70.15 | 70.92 | 8.90 | 4.17 |
| Pairs | clean_nodrop | 70.73 | 70.36 | 71.71 | 8.15 | 4.52 |
| Pairs | swap | 69.29 | 69.00 | 70.45 | 3.65 | 5.42 |
| Triple | pairs | 68.58 | 68.30 | 69.73 | 8.60 | 6.96 |
| Triple | mixed | 68.44 | 68.19 | 69.67 | 8.67 | 7.40 |
| Triple | full | 68.44 | 67.99 | 69.23 | 8.98 | 7.36 |
| Triple | clean | 67.39 | 67.83 | 70.81 | 8.43 | 8.34 |
| Triple | full_nodrop | 68.98 | 68.28 | 69.30 | 9.90 | 6.39 |
| Triple | clean_nodrop | 67.74 | 67.93 | 70.14 | 9.56 | 7.51 |
| Triple | swap | 66.43 | 66.42 | 68.39 | 4.87 | 8.28 |
| Other masks | pairs | 67.98 | 67.87 | 69.53 | 9.09 | 7.55 |
| Other masks | mixed | 67.87 | 67.80 | 69.55 | 9.10 | 7.97 |
| Other masks | full | 68.51 | 68.29 | 69.80 | 9.07 | 7.29 |
| Other masks | clean | 67.95 | 68.27 | 70.81 | 9.37 | 7.79 |
| Other masks | full_nodrop | 68.71 | 68.14 | 69.26 | 10.08 | 6.66 |
| Other masks | clean_nodrop | 67.96 | 67.97 | 69.87 | 10.25 | 7.29 |
| Other masks | swap | 66.27 | 66.46 | 68.86 | 4.79 | 8.44 |
| Noisy ASR | pairs | 64.92 | 64.62 | 66.14 | 11.67 | 10.62 |
| Noisy ASR | mixed | 64.80 | 64.53 | 66.09 | 11.60 | 11.03 |
| Noisy ASR | full | 64.70 | 64.23 | 65.50 | 12.00 | 11.10 |
| Noisy ASR | clean | 64.60 | 64.79 | 67.41 | 10.89 | 11.13 |
| Noisy ASR | full_nodrop | 64.60 | 63.79 | 64.72 | 13.78 | 10.77 |
| Noisy ASR | clean_nodrop | 64.81 | 64.73 | 66.63 | 12.04 | 10.44 |
| Noisy ASR | swap | 64.10 | 64.08 | 66.15 | 6.84 | 10.61 |

| UAR difference (points) | Pairs − mixed | Pairs − full | Mixed − full | Full − clean | Swap − full |
|---|---:|---:|---:|---:|---:|
| Clean | -0.30 [-0.66, +0.03] | -0.27 [-0.89, +0.33] | +0.04 [-0.55, +0.61] | +0.07 [-1.00, +1.15] | -1.09 [-2.58, +0.32] |
| Singles | +0.03 [-0.17, +0.25] | +0.24 [-0.11, +0.60] | +0.21 [-0.14, +0.57] | -0.39 [-1.18, +0.39] | -1.06 [-2.24, +0.06] |
| Pairs | +0.08 [-0.17, +0.32] | +0.07 [-0.33, +0.44] | -0.01 [-0.41, +0.39] | +0.27 [-0.75, +1.30] | -1.55 [-2.80, -0.36] |
| Triple | +0.14 [-0.19, +0.51] | +0.13 [-0.66, +0.90] | -0.01 [-0.82, +0.78] | +1.05 [-0.61, +2.77] | -2.02 [-3.53, -0.57] |
| Other masks | +0.11 [-0.19, +0.44] | -0.53 [-1.17, +0.07] | -0.64 [-1.36, +0.03] | +0.56 [-0.64, +1.82] | -2.24 [-3.63, -0.97] |
| Noisy ASR | +0.11 [-0.14, +0.37] | +0.21 [-0.45, +0.84] | +0.10 [-0.61, +0.79] | +0.10 [-1.13, +1.38] | -0.61 [-1.94, +0.71] |
| Noise contrast | -0.01 [-0.29, +0.26] | +0.52 [-0.06, +1.13] | +0.53 [-0.06, +1.13] | -0.62 [-1.92, +0.67] | +1.56 [+0.31, +2.81] |
| Triple vs clean | +0.44 [-0.03, +0.92] | +0.40 [-0.49, +1.32] | -0.04 [-0.94, +0.87] | +0.98 [-0.91, +2.96] | -0.92 [-2.46, +0.59] |

### Exploratory 2 × 2 training ablation

Dropout means random removal of entire input modalities. Corruption means using VAT on the second pass rather than a clean repeat. Each main effect averages its two matched contrasts. Interaction is the dropout benefit with VAT minus its benefit with clean repeats.

| View | Dropout main effect | Corruption main effect | Interaction | Dropout given VAT | Dropout given clean |
|---|---:|---:|---:|---:|---:|
| Clean | +0.46 [-0.09, +1.03] | +0.10 [-0.85, +1.00] | -0.05 [-0.92, +0.81] | +0.43 [-0.21, +1.06] | +0.48 [-0.28, +1.26] |
| Singles | -0.04 [-0.58, +0.51] | -0.32 [-1.09, +0.43] | -0.14 [-0.76, +0.50] | -0.11 [-0.71, +0.51] | +0.03 [-0.57, +0.65] |
| Pairs | -0.26 [-0.80, +0.26] | +0.37 [-0.59, +1.36] | -0.21 [-0.86, +0.47] | -0.36 [-0.96, +0.24] | -0.16 [-0.81, +0.48] |
| Triple | -0.44 [-1.13, +0.23] | +1.15 [-0.36, +2.66] | -0.19 [-1.58, +1.17] | -0.53 [-1.66, +0.44] | -0.35 [-1.22, +0.51] |
| Other masks | -0.10 [-0.79, +0.58] | +0.66 [-0.48, +1.88] | -0.19 [-1.24, +0.86] | -0.20 [-1.09, +0.61] | -0.01 [-0.87, +0.85] |
| Noisy ASR | -0.05 [-0.69, +0.53] | -0.05 [-1.25, +1.21] | +0.31 [-0.68, +1.37] | +0.10 [-0.68, +0.84] | -0.21 [-1.09, +0.59] |
| Noise contrast | +0.16 [-0.52, +0.83] | -0.87 [-2.03, +0.28] | +0.50 [-0.60, +1.64] | +0.41 [-0.34, +1.20] | -0.09 [-1.08, +0.86] |
| Triple vs clean | -0.90 [-1.64, -0.16] | +1.05 [-0.54, +2.72] | -0.14 [-1.82, +1.45] | -0.97 [-2.16, +0.11] | -0.83 [-1.93, +0.25] |

## Softmax on CMU-MOSEI

| Condition | Training | UAR | Macro-F1 | Acc-2 | ECE | Gap |
|---|---|---:|---:|---:|---:|---:|
| Clean | pairs | 87.52 | 86.08 | 88.39 | 4.79 | 0.00 |
| Clean | mixed | 87.42 | 85.95 | 88.27 | 4.76 | 0.00 |
| Clean | full | 87.40 | 85.90 | 88.22 | 4.99 | 0.00 |
| Clean | clean | 87.53 | 86.14 | 88.46 | 5.50 | 0.00 |
| Clean | full_nodrop | 87.14 | 85.77 | 88.15 | 6.26 | 0.00 |
| Clean | clean_nodrop | 87.60 | 86.34 | 88.66 | 7.18 | 0.00 |
| Clean | swap | 85.20 | 83.15 | 85.70 | 1.74 | 0.00 |
| Singles | pairs | 86.64 | 85.09 | 87.53 | 5.24 | 0.88 |
| Singles | mixed | 86.55 | 85.00 | 87.45 | 5.22 | 0.87 |
| Singles | full | 86.56 | 85.00 | 87.44 | 5.20 | 0.84 |
| Singles | clean | 86.35 | 84.39 | 86.81 | 6.37 | 1.18 |
| Singles | full_nodrop | 86.21 | 84.85 | 87.38 | 6.60 | 0.93 |
| Singles | clean_nodrop | 86.10 | 84.64 | 87.18 | 8.17 | 1.50 |
| Singles | swap | 84.21 | 82.17 | 84.85 | 1.88 | 0.99 |
| Pairs | pairs | 85.43 | 83.82 | 86.42 | 5.80 | 2.09 |
| Pairs | mixed | 85.45 | 83.80 | 86.39 | 5.65 | 1.96 |
| Pairs | full | 85.42 | 83.77 | 86.36 | 5.76 | 1.98 |
| Pairs | clean | 85.30 | 82.63 | 85.04 | 7.49 | 2.23 |
| Pairs | full_nodrop | 85.32 | 83.90 | 86.55 | 6.96 | 1.82 |
| Pairs | clean_nodrop | 85.03 | 83.18 | 85.79 | 9.26 | 2.57 |
| Pairs | swap | 83.32 | 81.21 | 83.99 | 2.37 | 1.88 |
| Triple | pairs | 84.39 | 82.69 | 85.42 | 6.20 | 3.13 |
| Triple | mixed | 84.20 | 82.49 | 85.24 | 6.26 | 3.22 |
| Triple | full | 84.18 | 82.46 | 85.21 | 6.25 | 3.22 |
| Triple | clean | 84.06 | 80.65 | 83.00 | 8.71 | 3.47 |
| Triple | full_nodrop | 84.56 | 83.15 | 85.91 | 7.36 | 2.58 |
| Triple | clean_nodrop | 84.14 | 81.85 | 84.48 | 10.32 | 3.46 |
| Triple | swap | 82.42 | 80.33 | 83.22 | 2.18 | 2.79 |
| Other masks | pairs | 84.20 | 82.15 | 84.82 | 6.50 | 3.32 |
| Other masks | mixed | 84.06 | 81.94 | 84.61 | 6.44 | 3.36 |
| Other masks | full | 84.20 | 82.12 | 84.78 | 6.46 | 3.20 |
| Other masks | clean | 83.94 | 80.71 | 83.12 | 8.65 | 3.58 |
| Other masks | full_nodrop | 84.14 | 82.49 | 85.27 | 7.63 | 3.00 |
| Other masks | clean_nodrop | 83.63 | 81.47 | 84.20 | 10.46 | 3.97 |
| Other masks | swap | 82.25 | 79.37 | 82.03 | 2.40 | 2.95 |
| Noisy ASR | pairs | 79.53 | 77.87 | 81.26 | 8.93 | 7.99 |
| Noisy ASR | mixed | 79.62 | 77.86 | 81.21 | 8.61 | 7.79 |
| Noisy ASR | full | 79.84 | 78.09 | 81.41 | 8.58 | 7.56 |
| Noisy ASR | clean | 78.59 | 75.54 | 78.46 | 11.87 | 8.94 |
| Noisy ASR | full_nodrop | 79.19 | 77.79 | 81.33 | 10.55 | 7.95 |
| Noisy ASR | clean_nodrop | 78.11 | 76.30 | 79.80 | 13.81 | 9.49 |
| Noisy ASR | swap | 79.25 | 76.76 | 79.84 | 4.11 | 5.95 |

| UAR difference (points) | Pairs − mixed | Pairs − full | Mixed − full | Full − clean | Swap − full |
|---|---:|---:|---:|---:|---:|
| Clean | +0.10 [-0.14, +0.36] | +0.12 [-0.17, +0.41] | +0.02 [-0.31, +0.33] | -0.13 [-0.66, +0.38] | -2.20 [-3.36, -1.10] |
| Singles | +0.10 [-0.03, +0.23] | +0.08 [-0.11, +0.27] | -0.02 [-0.21, +0.18] | +0.21 [-0.24, +0.66] | -2.36 [-3.34, -1.43] |
| Pairs | -0.02 [-0.15, +0.11] | +0.01 [-0.21, +0.24] | +0.03 [-0.18, +0.25] | +0.13 [-0.43, +0.67] | -2.11 [-3.00, -1.24] |
| Triple | +0.19 [-0.05, +0.45] | +0.21 [-0.16, +0.60] | +0.02 [-0.29, +0.35] | +0.12 [-0.82, +1.02] | -1.76 [-2.65, -0.86] |
| Other masks | +0.15 [-0.03, +0.32] | +0.00 [-0.30, +0.31] | -0.14 [-0.44, +0.16] | +0.26 [-0.55, +1.02] | -1.95 [-2.77, -1.19] |
| Noisy ASR | -0.09 [-0.30, +0.11] | -0.31 [-0.59, -0.02] | -0.22 [-0.47, +0.04] | +1.25 [+0.37, +2.13] | -0.59 [-1.52, +0.35] |
| Noise contrast | -0.25 [-0.48, -0.03] | -0.38 [-0.72, -0.05] | -0.13 [-0.45, +0.20] | +1.04 [+0.31, +1.80] | +1.30 [+0.59, +2.01] |
| Triple vs clean | +0.08 [-0.28, +0.44] | +0.09 [-0.37, +0.55] | +0.01 [-0.43, +0.46] | +0.25 [-0.81, +1.24] | +0.44 [-0.55, +1.48] |

### Exploratory 2 × 2 training ablation

Dropout means random removal of entire input modalities. Corruption means using VAT on the second pass rather than a clean repeat. Each main effect averages its two matched contrasts. Interaction is the dropout benefit with VAT minus its benefit with clean repeats.

| View | Dropout main effect | Corruption main effect | Interaction | Dropout given VAT | Dropout given clean |
|---|---:|---:|---:|---:|---:|
| Clean | +0.09 [-0.45, +0.66] | -0.29 [-0.80, +0.20] | +0.33 [-0.26, +0.93] | +0.26 [-0.29, +0.81] | -0.07 [-0.74, +0.65] |
| Singles | +0.30 [-0.13, +0.73] | +0.16 [-0.26, +0.59] | +0.10 [-0.30, +0.50] | +0.36 [-0.09, +0.78] | +0.25 [-0.26, +0.78] |
| Pairs | +0.18 [-0.22, +0.59] | +0.21 [-0.31, +0.71] | -0.16 [-0.56, +0.24] | +0.10 [-0.31, +0.51] | +0.26 [-0.20, +0.75] |
| Triple | -0.23 [-0.73, +0.27] | +0.28 [-0.55, +1.03] | -0.30 [-1.02, +0.37] | -0.38 [-0.97, +0.18] | -0.08 [-0.71, +0.56] |
| Other masks | +0.19 [-0.27, +0.66] | +0.38 [-0.35, +1.08] | -0.25 [-0.84, +0.33] | +0.06 [-0.37, +0.50] | +0.31 [-0.30, +0.98] |
| Noisy ASR | +0.56 [+0.09, +1.04] | +1.17 [+0.34, +1.95] | +0.17 [-0.48, +0.84] | +0.64 [+0.21, +1.10] | +0.48 [-0.23, +1.17] |
| Noise contrast | +0.51 [+0.05, +1.00] | +0.82 [+0.16, +1.51] | +0.44 [-0.28, +1.17] | +0.73 [+0.26, +1.21] | +0.29 [-0.40, +1.00] |
| Triple vs clean | -0.33 [-0.94, +0.29] | +0.57 [-0.37, +1.41] | -0.63 [-1.60, +0.26] | -0.64 [-1.37, +0.06] | -0.01 [-0.84, +0.81] |

## Softmax on MELD

| Condition | Training | UAR | Macro-F1 | Acc-2 | ECE | Gap |
|---|---|---:|---:|---:|---:|---:|
| Clean | pairs | 75.77 | 74.69 | 75.40 | 11.80 | 0.00 |
| Clean | mixed | 76.06 | 74.99 | 75.70 | 12.19 | 0.00 |
| Clean | full | 75.60 | 74.41 | 75.06 | 11.82 | 0.00 |
| Clean | clean | 76.71 | 75.56 | 76.20 | 13.35 | 0.00 |
| Clean | full_nodrop | 75.60 | 73.98 | 74.45 | 14.94 | 0.00 |
| Clean | clean_nodrop | 76.18 | 74.64 | 75.13 | 17.41 | 0.00 |
| Clean | swap | 73.36 | 72.51 | 73.37 | 7.27 | 0.00 |
| Singles | pairs | 73.34 | 72.60 | 73.55 | 13.04 | 2.43 |
| Singles | mixed | 73.37 | 72.62 | 73.56 | 12.97 | 2.69 |
| Singles | full | 73.20 | 72.40 | 73.31 | 12.93 | 2.40 |
| Singles | clean | 73.93 | 73.37 | 74.44 | 14.36 | 2.78 |
| Singles | full_nodrop | 73.03 | 71.81 | 72.49 | 15.59 | 2.57 |
| Singles | clean_nodrop | 73.96 | 72.95 | 73.74 | 18.50 | 2.22 |
| Singles | swap | 70.49 | 70.01 | 71.23 | 8.09 | 2.87 |
| Pairs | pairs | 70.81 | 70.37 | 71.62 | 14.09 | 4.96 |
| Pairs | mixed | 70.76 | 70.29 | 71.51 | 14.07 | 5.31 |
| Pairs | full | 70.68 | 70.22 | 71.45 | 13.68 | 4.91 |
| Pairs | clean | 71.31 | 71.24 | 72.90 | 15.52 | 5.40 |
| Pairs | full_nodrop | 70.32 | 69.49 | 70.48 | 16.76 | 5.28 |
| Pairs | clean_nodrop | 71.22 | 70.71 | 71.94 | 19.76 | 4.96 |
| Pairs | swap | 68.08 | 67.90 | 69.58 | 9.28 | 5.28 |
| Triple | pairs | 67.42 | 67.22 | 68.79 | 16.08 | 8.35 |
| Triple | mixed | 67.87 | 67.68 | 69.26 | 15.39 | 8.19 |
| Triple | full | 67.77 | 67.62 | 69.23 | 15.05 | 7.82 |
| Triple | clean | 67.61 | 67.98 | 70.68 | 17.15 | 9.10 |
| Triple | full_nodrop | 67.29 | 66.91 | 68.25 | 18.08 | 8.31 |
| Triple | clean_nodrop | 67.74 | 67.68 | 69.46 | 21.59 | 8.44 |
| Triple | swap | 65.95 | 65.96 | 67.95 | 10.14 | 7.41 |
| Other masks | pairs | 67.59 | 67.62 | 69.58 | 15.61 | 8.18 |
| Other masks | mixed | 67.62 | 67.66 | 69.63 | 15.41 | 8.44 |
| Other masks | full | 67.50 | 67.55 | 69.55 | 15.04 | 8.10 |
| Other masks | clean | 67.91 | 68.13 | 70.51 | 17.18 | 8.80 |
| Other masks | full_nodrop | 67.20 | 66.98 | 68.57 | 18.08 | 8.40 |
| Other masks | clean_nodrop | 67.81 | 67.66 | 69.41 | 21.75 | 8.37 |
| Other masks | swap | 65.06 | 65.30 | 68.39 | 10.49 | 8.30 |
| Noisy ASR | pairs | 63.74 | 63.60 | 65.49 | 18.38 | 12.03 |
| Noisy ASR | mixed | 63.81 | 63.66 | 65.54 | 17.96 | 12.25 |
| Noisy ASR | full | 63.76 | 63.64 | 65.54 | 17.57 | 11.83 |
| Noisy ASR | clean | 64.04 | 64.14 | 66.61 | 20.21 | 12.67 |
| Noisy ASR | full_nodrop | 63.68 | 63.27 | 64.71 | 20.68 | 11.92 |
| Noisy ASR | clean_nodrop | 64.42 | 64.18 | 65.93 | 24.34 | 11.76 |
| Noisy ASR | swap | 62.54 | 62.57 | 65.27 | 12.38 | 10.82 |

| UAR difference (points) | Pairs − mixed | Pairs − full | Mixed − full | Full − clean | Swap − full |
|---|---:|---:|---:|---:|---:|
| Clean | -0.30 [-0.68, +0.06] | +0.17 [-0.37, +0.68] | +0.47 [-0.03, +0.97] | -1.11 [-2.14, -0.09] | -2.23 [-3.74, -0.79] |
| Singles | -0.03 [-0.29, +0.22] | +0.14 [-0.19, +0.47] | +0.17 [-0.16, +0.50] | -0.73 [-1.43, -0.06] | -2.70 [-3.81, -1.62] |
| Pairs | +0.05 [-0.20, +0.29] | +0.12 [-0.22, +0.46] | +0.07 [-0.24, +0.39] | -0.63 [-1.34, +0.14] | -2.60 [-3.68, -1.54] |
| Triple | -0.45 [-0.92, -0.02] | -0.35 [-0.92, +0.21] | +0.10 [-0.40, +0.60] | +0.17 [-0.98, +1.36] | -1.82 [-3.28, -0.39] |
| Other masks | -0.03 [-0.36, +0.29] | +0.09 [-0.44, +0.61] | +0.12 [-0.34, +0.54] | -0.41 [-1.38, +0.58] | -2.44 [-3.70, -1.18] |
| Noisy ASR | -0.07 [-0.40, +0.25] | -0.02 [-0.52, +0.51] | +0.05 [-0.39, +0.52] | -0.28 [-1.32, +0.80] | -1.22 [-2.43, -0.09] |
| Noise contrast | +0.10 [-0.26, +0.46] | +0.04 [-0.56, +0.64] | -0.06 [-0.57, +0.47] | -0.06 [-1.17, +1.04] | +1.01 [+0.01, +1.94] |
| Triple vs clean | -0.15 [-0.74, +0.40] | -0.52 [-1.28, +0.25] | -0.37 [-1.11, +0.37] | +1.28 [-0.22, +2.76] | +0.41 [-1.36, +2.19] |

### Exploratory 2 × 2 training ablation

Dropout means random removal of entire input modalities. Corruption means using VAT on the second pass rather than a clean repeat. Each main effect averages its two matched contrasts. Interaction is the dropout benefit with VAT minus its benefit with clean repeats.

| View | Dropout main effect | Corruption main effect | Interaction | Dropout given VAT | Dropout given clean |
|---|---:|---:|---:|---:|---:|
| Clean | +0.26 [-0.42, +0.92] | -0.85 [-1.75, +0.06] | -0.53 [-1.42, +0.37] | -0.01 [-0.83, +0.77] | +0.53 [-0.28, +1.35] |
| Singles | +0.07 [-0.55, +0.70] | -0.83 [-1.54, -0.13] | +0.20 [-0.38, +0.77] | +0.17 [-0.46, +0.80] | -0.03 [-0.76, +0.70] |
| Pairs | +0.22 [-0.35, +0.78] | -0.76 [-1.48, -0.01] | +0.27 [-0.42, +0.96] | +0.36 [-0.26, +1.00] | +0.09 [-0.60, +0.78] |
| Triple | +0.17 [-0.64, +0.97] | -0.14 [-1.18, +0.89] | +0.62 [-0.56, +1.84] | +0.48 [-0.52, +1.43] | -0.14 [-1.18, +0.87] |
| Other masks | +0.20 [-0.53, +0.93] | -0.51 [-1.43, +0.38] | +0.20 [-0.70, +1.13] | +0.30 [-0.48, +1.10] | +0.10 [-0.85, +1.03] |
| Noisy ASR | -0.15 [-0.85, +0.53] | -0.51 [-1.55, +0.56] | +0.46 [-0.53, +1.45] | +0.08 [-0.74, +0.90] | -0.38 [-1.27, +0.49] |
| Noise contrast | -0.34 [-1.05, +0.44] | -0.12 [-1.05, +0.83] | +0.12 [-0.99, +1.23] | -0.28 [-1.12, +0.58] | -0.40 [-1.40, +0.65] |
| Triple vs clean | -0.09 [-1.00, +0.79] | +0.71 [-0.53, +1.89] | +1.15 [-0.39, +2.74] | +0.49 [-0.66, +1.64] | -0.66 [-1.92, +0.49] |

