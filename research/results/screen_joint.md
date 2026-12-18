# Can isolated tests prioritize combined stress tests?

On each seed and corpus, retain clips classified correctly on clean (C), vision-only (V), audio-only (A) and text-only (T) tests. Rank those clips by ascending estimated true-label probability. Spend 5% of this eligible set, rounded up, on combined tests. A hit is a wrong VAT prediction. This is a labeled offline audit. No joint outcome is used to compute a score.

Additive score = p(V) + p(A) + p(T) − 2p(C), a first-order estimate without clipping. Minimum uses the smallest of the four probabilities. Mean averages the three single tests. Logit sum applies the additive formula to log odds. Lower scores indicate higher risk. Recall is the fraction of missed failures captured. Precision is the fraction of selected tests that fail. Each seed is scored separately. Intervals resample source groups with selected sets fixed, averaging paired seed differences. They are conditional on the rankings, exploratory and unadjusted.

| Corpus | Model | Eligible per seed | Failures per seed | Clean recall | Min recall | Mean recall | Additive recall | Logit sum recall | Additive minus min (pp, 95% CI) | Additive precision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CMU-MOSEI | TMC | 1758 | 21.0 | 16.1% | 75.9% | 47.0% | 96.0% | 100.0% | +20.1 [+9.4, +33.3] | 22.5% |
| MELD | TMC | 620 | 24.3 | 1.4% | 32.9% | 17.8% | 86.2% | 100.0% | +53.3 [+42.9, +64.4] | 67.0% |
| CMU-MOSEI | Softmax | 1747 | 26.3 | 20.8% | 61.2% | 46.6% | 90.2% | 98.8% | +29.1 [+17.8, +41.5] | 26.9% |
| MELD | Softmax | 606 | 32.0 | 4.2% | 23.2% | 26.7% | 55.3% | 88.9% | +32.0 [+22.4, +41.7] | 57.6% |
| CMU-MOSEI | EF-TMC | 1740 | 23.3 | 35.6% | 79.8% | 74.1% | 89.9% | 94.3% | +10.1 [+1.7, +19.6] | 24.0% |
| MELD | EF-TMC | 604 | 28.7 | 4.8% | 35.9% | 32.3% | 55.0% | 60.1% | +19.1 [+11.1, +27.6] | 51.0% |
