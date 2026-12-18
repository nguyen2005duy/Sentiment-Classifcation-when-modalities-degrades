# Paired differences in screening recall

All three log-odds changes minus the comparator in percentage points. The mean gives equal weight to datasets, models, mask styles, ASR settings and seeds. The 4,000 bootstrap draws resample whole source groups separately by corpus and use common weights across every repeated observation. Selections remain fixed. Intervals are exploratory and conditional on fitted models and rankings.

| Dataset | vs two worst | vs min confidence | vs probability addition |
|---|---:|---:|---:|
| CMU-MOSEI | +7.12 [+5.35, +9.02] | +34.58 [+29.48, +39.72] | +10.90 [+8.35, +13.58] |
| MELD | +11.18 [+8.72, +13.63] | +50.81 [+45.83, +55.37] | +15.74 [+11.41, +19.89] |
| Equal mean | +9.15 [+7.63, +10.73] | +42.69 [+39.11, +46.15] | +13.32 [+10.81, +15.80] |

Number of excluded draws: 1. Excluded draws had no failures for at least one setting, where recall is undefined.
