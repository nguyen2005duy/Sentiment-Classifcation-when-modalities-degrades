# Does the direct acoustic input help?

The paired baseline uses all inputs. Contrast removes the direction between interference types. Muted uses the paired network with acoustic input set to zero at test time. Silent uses the same architecture trained and tested with zero acoustic input. Whisper still receives speech. Clean UAR uses all available test clips per dataset. Joint UAR averages performance across competing speech and white noise for 128 paired clips per corpus. Both correct is balanced recall for clips classified correctly under both noise types. Switching measures how often the predicted sentiment changes between noise types, weighting the two true classes equally. Intervals resample source groups and training seeds, retaining both architectures. All comparisons are exploratory.

## CMU-MOSEI

| Input | Clean UAR | Joint UAR | Joint Δ [95% interval] | Both correct | Switching |
|---|---:|---:|---:|---:|---:|
| base | 87.06 | 77.74 | +0.00 [+0.00, +0.00] | 69.77 | 15.94 |
| contrast | 87.14 | 77.37 | -0.37 [-1.62, +0.70] | 69.45 | 15.84 |
| muted | 86.76 | 77.26 | -0.47 [-3.79, +3.23] | 69.74 | 15.05 |
| silent | 87.00 | 78.18 | +0.44 [-2.75, +4.06] | 71.49 | 13.37 |

## MELD

| Input | Clean UAR | Joint UAR | Joint Δ [95% interval] | Both correct | Switching |
|---|---:|---:|---:|---:|---:|
| base | 75.73 | 61.79 | +0.00 [+0.00, +0.00] | 47.15 | 29.27 |
| contrast | 75.66 | 61.60 | -0.18 [-1.32, +0.94] | 47.44 | 28.33 |
| muted | 76.27 | 65.33 | +3.55 [+0.47, +6.92] | 52.41 | 25.85 |
| silent | 76.09 | 63.59 | +1.81 [-0.85, +4.46] | 50.46 | 26.27 |

## CMU-MOSI

| Input | Clean UAR | Joint UAR | Joint Δ [95% interval] | Both correct | Switching |
|---|---:|---:|---:|---:|---:|
| base | 80.55 | 76.42 | +0.00 [+0.00, +0.00] | 67.62 | 17.61 |
| contrast | 80.18 | 76.19 | -0.23 [-1.31, +0.78] | 67.92 | 16.56 |
| muted | 81.24 | 76.14 | -0.28 [-2.74, +2.19] | 67.58 | 17.11 |
| silent | 79.88 | 75.61 | -0.81 [-3.32, +1.55] | 67.39 | 16.45 |

