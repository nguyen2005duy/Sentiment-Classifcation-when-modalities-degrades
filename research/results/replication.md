# Additional test sources and independent background donors

One new utterance per remaining test source. No foreground source appeared in the original 256-clip paired waveform probe. The background videos are from the training calibration partition and disjoint from the earlier donor pool. No temperature scaling is used. All models and directions were frozen before extracting these noise pairs. The test sets have prior archive results. [Protocol](../experiments/replication_protocol.md).

Decision drift measures the class-balanced increase in positive predictions under competing speech versus white noise. Probability shift is the class-balanced mean absolute change in positive probability. Switch is the percentage of decisions that change. UAR averages both noise types. Both correct requires correctness under both. Intervals resample training seeds and sources independently 8,000 times. The mask stays fixed. Both speech paths below refer to different fixed transcript choices. Only acoustic inputs change.

## CMU-MOSEI

439 sources. 439 paired acoustic changes projected positively on the earlier direction. Cosine agreement of the average change was 0.993.

### Fixed reference transcript

Each entry gives the score, followed by its difference from the baseline and a 95% interval.

| Method | Drift | Probability shift | Switch | Mean UAR | Both correct |
|---|---:|---:|---:|---:|---:|
| base | 4.49 | 5.63 | 4.52 | 84.69 | 82.43 |
| contrast | 1.27 (-3.23 [-4.71, -1.95]) | 2.94 (-2.69 [-3.49, -1.96]) | 2.58 (-1.94 [-3.22, -0.76]) | 84.47 (-0.23 [-0.72, +0.22]) | 83.18 (+0.74 [+0.09, +1.48]) |
| white | 5.06 (+0.56 [-0.64, +1.75]) | 6.10 (+0.47 [-0.06, +1.00]) | 5.15 (+0.63 [-0.55, +1.78]) | 84.36 (-0.34 [-0.85, +0.15]) | 81.78 (-0.65 [-1.48, +0.04]) |
| speech | 2.46 (-2.03 [-3.55, -0.76]) | 4.35 (-1.27 [-1.99, -0.64]) | 3.52 (-1.00 [-2.52, +0.34]) | 84.91 (+0.22 [-0.60, +1.23]) | 83.15 (+0.72 [-0.56, +2.32]) |
| span | 0.85 (-3.64 [-5.60, -2.00]) | 3.82 (-1.81 [-2.58, -1.08]) | 3.19 (-1.33 [-2.74, -0.04]) | 84.62 (-0.08 [-0.80, +0.77]) | 83.02 (+0.59 [-0.38, +1.89]) |
| random | 4.70 (+0.20 [-0.15, +0.59]) | 5.85 (+0.22 [+0.11, +0.34]) | 4.70 (+0.18 [-0.17, +0.55]) | 84.65 (-0.05 [-0.23, +0.12]) | 82.30 (-0.14 [-0.45, +0.09]) |
| muted | 0.00 (-4.49 [-6.39, -2.83]) | 0.00 (-5.63 [-6.59, -4.77]) | 0.00 (-4.52 [-6.40, -2.86]) | 84.91 (+0.21 [-1.20, +1.80]) | 84.91 (+2.47 [+0.74, +4.44]) |

### Fixed whisper transcript

Each entry gives the score, followed by its difference from the baseline and a 95% interval.

| Method | Drift | Probability shift | Switch | Mean UAR | Both correct |
|---|---:|---:|---:|---:|---:|
| base | 5.13 | 5.95 | 5.21 | 82.10 | 79.50 |
| contrast | 1.11 (-4.03 [-5.54, -2.68]) | 3.13 (-2.82 [-3.67, -2.04]) | 2.91 (-2.31 [-3.54, -1.15]) | 82.28 (+0.18 [-0.50, +0.85]) | 80.83 (+1.33 [+0.40, +2.39]) |
| white | 5.82 (+0.69 [-0.44, +1.91]) | 6.49 (+0.54 [-0.02, +1.10]) | 6.30 (+1.08 [-0.01, +2.29]) | 82.00 (-0.11 [-0.65, +0.41]) | 78.85 (-0.65 [-1.53, +0.11]) |
| speech | 2.38 (-2.75 [-4.48, -1.22]) | 4.57 (-1.38 [-2.15, -0.69]) | 4.00 (-1.21 [-2.83, +0.20]) | 82.48 (+0.37 [-0.53, +1.46]) | 80.48 (+0.98 [-0.34, +2.60]) |
| span | 0.91 (-4.22 [-6.22, -2.45]) | 4.07 (-1.88 [-2.73, -1.09]) | 3.95 (-1.26 [-2.94, +0.28]) | 82.33 (+0.23 [-0.65, +1.20]) | 80.36 (+0.86 [-0.46, +2.38]) |
| random | 5.22 (+0.09 [-0.38, +0.56]) | 6.18 (+0.23 [+0.11, +0.35]) | 5.33 (+0.11 [-0.37, +0.62]) | 82.06 (-0.05 [-0.28, +0.15]) | 79.39 (-0.10 [-0.41, +0.14]) |
| muted | 0.00 (-5.13 [-7.13, -3.39]) | 0.00 (-5.95 [-6.99, -5.02]) | 0.00 (-5.21 [-7.19, -3.48]) | 82.24 (+0.13 [-0.98, +1.36]) | 82.24 (+2.74 [+1.17, +4.53]) |

## MELD

147 sources. 147 paired acoustic changes projected positively on the earlier direction. Cosine agreement of the average change was 0.918.

### Fixed reference transcript

Each entry gives the score, followed by its difference from the baseline and a 95% interval.

| Method | Drift | Probability shift | Switch | Mean UAR | Both correct |
|---|---:|---:|---:|---:|---:|
| base | 4.21 | 6.04 | 4.87 | 75.35 | 72.92 |
| contrast | 0.60 (-3.60 [-6.00, -1.66]) | 3.62 (-2.42 [-3.24, -1.66]) | 2.36 (-2.51 [-4.20, -0.98]) | 75.54 (+0.18 [-0.74, +1.07]) | 74.36 (+1.44 [+0.43, +2.64]) |
| white | 5.46 (+1.26 [-0.04, +2.67]) | 7.03 (+0.99 [+0.51, +1.53]) | 6.22 (+1.35 [+0.06, +2.81]) | 74.94 (-0.41 [-1.16, +0.28]) | 71.83 (-1.09 [-2.31, +0.00]) |
| speech | 1.39 (-2.82 [-5.48, -0.54]) | 4.64 (-1.40 [-2.25, -0.58]) | 3.37 (-1.49 [-3.64, +0.60]) | 75.37 (+0.02 [-1.70, +1.60]) | 73.68 (+0.76 [-1.10, +2.66]) |
| span | -0.12 (-4.33 [-6.87, -2.07]) | 4.24 (-1.80 [-2.71, -0.92]) | 2.53 (-2.34 [-4.45, -0.35]) | 75.28 (-0.07 [-1.63, +1.38]) | 74.02 (+1.10 [-0.66, +2.85]) |
| random | 4.73 (+0.52 [-0.21, +1.37]) | 6.22 (+0.18 [+0.10, +0.29]) | 5.20 (+0.33 [-0.38, +1.16]) | 75.38 (+0.03 [-0.43, +0.61]) | 72.78 (-0.14 [-0.80, +0.54]) |
| muted | 0.00 (-4.21 [-6.71, -2.03]) | 0.00 (-6.04 [-7.13, -5.00]) | 0.00 (-4.87 [-7.28, -2.80]) | 75.11 (-0.25 [-2.36, +1.81]) | 75.11 (+2.19 [-0.01, +4.57]) |

### Fixed whisper transcript

Each entry gives the score, followed by its difference from the baseline and a 95% interval.

| Method | Drift | Probability shift | Switch | Mean UAR | Both correct |
|---|---:|---:|---:|---:|---:|
| base | 5.98 | 6.67 | 7.07 | 70.45 | 66.91 |
| contrast | 2.25 (-3.73 [-5.67, -2.03]) | 4.20 (-2.47 [-3.29, -1.72]) | 4.37 (-2.70 [-4.54, -1.06]) | 71.16 (+0.72 [-0.19, +1.70]) | 68.98 (+2.06 [+0.76, +3.64]) |
| white | 7.15 (+1.16 [-0.34, +3.01]) | 7.75 (+1.08 [+0.63, +1.59]) | 8.00 (+0.93 [-0.51, +2.64]) | 70.61 (+0.16 [-0.73, +1.05]) | 66.61 (-0.30 [-1.67, +0.88]) |
| speech | 3.71 (-2.27 [-4.53, -0.20]) | 5.14 (-1.53 [-2.34, -0.75]) | 6.17 (-0.90 [-2.92, +1.05]) | 70.07 (-0.37 [-2.42, +1.40]) | 66.98 (+0.07 [-2.32, +2.22]) |
| span | 2.31 (-3.67 [-6.36, -1.43]) | 4.81 (-1.86 [-2.77, -1.01]) | 5.97 (-1.10 [-3.42, +1.34]) | 70.28 (-0.17 [-1.95, +1.49]) | 67.30 (+0.39 [-2.00, +2.65]) |
| random | 6.15 (+0.17 [-0.50, +0.90]) | 6.84 (+0.17 [+0.09, +0.28]) | 7.14 (+0.07 [-0.67, +0.85]) | 70.58 (+0.13 [-0.32, +0.56]) | 67.01 (+0.10 [-0.35, +0.64]) |
| muted | 0.00 (-5.98 [-9.37, -3.05]) | 0.00 (-6.67 [-8.08, -5.42]) | 0.00 (-7.07 [-10.36, -4.22]) | 72.77 (+2.32 [-0.25, +5.12]) | 72.77 (+5.86 [+2.62, +9.38]) |

Methods remove one direction between noise types (contrast), from clean audio to one noise type (white or speech), the span of both, or one random direction. Muted sets the direct audio input to zero. Its perfect invariance follows by construction.

[Per-seed scores](replication_metrics.csv) · [Effects](replication_effects.csv) · [Source and donor audit](replication_audit.csv)
