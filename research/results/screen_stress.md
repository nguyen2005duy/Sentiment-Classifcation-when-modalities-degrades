# Prioritizing combined tests from isolated tests

The budget is 5% (rounded up) of labeled clips correct on clean and all three individual tests per seed. The denominator for recall is the number of combined failures among these eligible clips. No ranking uses combined outputs or test-fitted parameters. Precision counts failures per selected test. These are diagnostic metrics, not improved sentiment scores. All single tests must already be available.

For true-label log odds L, rank ascending by L(V) + L(A) + L(T) − 2L(C). Two worst uses the two smallest single-view log odds minus L(C). Min uses the lowest confidence among C,V,A,T. Prob uses the full additive formula on probability. A random ranking has expected recall near 5%. Intervals for paired recall differences resample source groups 4,000 times holding rankings fixed. They average the three seed differences and are exploratory and unadjusted.

S1 is the original surgical overlay, S3 is N95-style. All ASR uses filtered speech. Noise adds 5 dB SNR noise to the ASR input only. All combinations reuse the same test clips and models. The original S1 condition informed this follow-up.

## TMC

| Corpus | Mask | ASR | Mean failures | Min | Prob | Two worst | Log odds | Log odds minus min (pp, 95% CI) | Log odds precision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CMU-MOSEI | S1 | Filtered | 21.0 | 75.9% | 96.0% | 98.7% | 100.0% | +24.1 [+12.7, +37.2] | 23.6% |
| CMU-MOSEI | S1 | Noise | 40.3 | 55.1% | 88.0% | 95.5% | 100.0% | +44.9 [+34.3, +55.1] | 48.0% |
| CMU-MOSEI | S3 | Filtered | 26.0 | 67.4% | 90.8% | 99.0% | 100.0% | +32.6 [+20.3, +45.0] | 29.5% |
| CMU-MOSEI | S3 | Noise | 54.7 | 48.6% | 80.2% | 93.7% | 100.0% | +51.4 [+42.6, +59.5] | 65.6% |
| CMU-MOSEI | Dark | Filtered | 23.3 | 70.5% | 93.6% | 97.0% | 100.0% | +29.5 [+17.8, +42.0] | 26.5% |
| CMU-MOSEI | Dark | Noise | 46.3 | 52.6% | 85.9% | 94.1% | 100.0% | +47.4 [+38.0, +56.1] | 55.6% |
| MELD | S1 | Filtered | 24.3 | 32.9% | 86.2% | 90.4% | 100.0% | +67.1 [+56.6, +77.3] | 77.7% |
| MELD | S1 | Noise | 21.7 | 29.5% | 92.4% | 89.8% | 100.0% | +70.5 [+55.9, +83.2] | 74.7% |
| MELD | S3 | Filtered | 27.0 | 30.7% | 75.1% | 88.9% | 100.0% | +69.3 [+57.7, +80.6] | 86.3% |
| MELD | S3 | Noise | 22.7 | 30.5% | 83.6% | 87.0% | 98.9% | +68.3 [+53.9, +81.6] | 78.0% |
| MELD | Dark | Filtered | 26.7 | 30.3% | 81.4% | 92.6% | 100.0% | +69.7 [+58.6, +80.7] | 85.0% |
| MELD | Dark | Noise | 21.3 | 29.9% | 92.1% | 93.3% | 100.0% | +70.1 [+56.6, +82.2] | 73.6% |

## Softmax

| Corpus | Mask | ASR | Mean failures | Min | Prob | Two worst | Log odds | Log odds minus min (pp, 95% CI) | Log odds precision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CMU-MOSEI | S1 | Filtered | 26.3 | 61.2% | 90.2% | 90.0% | 98.8% | +37.6 [+25.4, +51.0] | 29.5% |
| CMU-MOSEI | S1 | Noise | 41.7 | 50.9% | 76.3% | 83.8% | 93.4% | +42.4 [+32.1, +52.6] | 46.0% |
| CMU-MOSEI | S3 | Filtered | 29.3 | 57.1% | 87.5% | 93.2% | 99.0% | +41.9 [+31.5, +52.9] | 33.2% |
| CMU-MOSEI | S3 | Noise | 50.0 | 41.7% | 68.2% | 83.4% | 94.0% | +52.3 [+43.2, +61.0] | 56.5% |
| CMU-MOSEI | Dark | Filtered | 27.3 | 58.1% | 89.2% | 91.4% | 99.0% | +40.9 [+29.6, +52.5] | 30.8% |
| CMU-MOSEI | Dark | Noise | 44.0 | 50.2% | 73.7% | 86.3% | 93.8% | +43.6 [+33.7, +53.5] | 49.4% |
| MELD | S1 | Filtered | 32.0 | 23.2% | 55.3% | 73.6% | 88.9% | +65.6 [+54.7, +75.3] | 92.4% |
| MELD | S1 | Noise | 39.3 | 26.8% | 54.6% | 53.9% | 69.3% | +42.5 [+30.2, +53.2] | 95.4% |
| MELD | S3 | Filtered | 33.0 | 19.8% | 54.8% | 75.4% | 86.0% | +66.3 [+56.3, +75.3] | 91.4% |
| MELD | S3 | Noise | 38.7 | 18.7% | 47.6% | 57.9% | 70.4% | +51.7 [+39.5, +62.4] | 95.2% |
| MELD | Dark | Filtered | 35.7 | 18.4% | 53.5% | 69.7% | 80.3% | +61.9 [+52.5, +70.6] | 92.5% |
| MELD | Dark | Noise | 41.0 | 20.3% | 49.5% | 60.3% | 69.0% | +48.7 [+35.8, +59.5] | 97.7% |

## EF-TMC

| Corpus | Mask | ASR | Mean failures | Min | Prob | Two worst | Log odds | Log odds minus min (pp, 95% CI) | Log odds precision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CMU-MOSEI | S1 | Filtered | 23.3 | 79.8% | 89.9% | 88.6% | 94.3% | +14.5 [+5.1, +24.8] | 25.2% |
| CMU-MOSEI | S1 | Noise | 42.0 | 57.1% | 73.1% | 67.5% | 79.4% | +22.3 [+15.0, +30.2] | 40.2% |
| CMU-MOSEI | S3 | Filtered | 27.0 | 65.3% | 82.6% | 78.5% | 85.9% | +20.6 [+10.6, +31.4] | 26.3% |
| CMU-MOSEI | S3 | Noise | 46.0 | 45.4% | 63.8% | 60.4% | 74.7% | +29.3 [+21.8, +37.6] | 41.5% |
| CMU-MOSEI | Dark | Filtered | 26.3 | 71.1% | 88.8% | 86.1% | 92.5% | +21.4 [+12.3, +31.7] | 27.9% |
| CMU-MOSEI | Dark | Noise | 47.0 | 46.9% | 63.3% | 61.8% | 72.5% | +25.6 [+18.5, +33.1] | 41.1% |
| MELD | S1 | Filtered | 28.7 | 35.9% | 55.0% | 49.8% | 60.1% | +24.2 [+14.8, +33.6] | 55.4% |
| MELD | S1 | Noise | 32.0 | 26.0% | 46.9% | 45.9% | 57.5% | +31.5 [+20.9, +43.2] | 64.8% |
| MELD | S3 | Filtered | 32.0 | 29.0% | 47.8% | 45.6% | 54.4% | +25.4 [+16.0, +35.9] | 55.4% |
| MELD | S3 | Noise | 36.3 | 23.7% | 45.9% | 39.5% | 53.2% | +29.5 [+19.6, +39.8] | 69.0% |
| MELD | Dark | Filtered | 32.3 | 34.1% | 49.9% | 48.6% | 58.3% | +24.2 [+15.0, +33.1] | 61.0% |
| MELD | Dark | Noise | 36.7 | 27.7% | 46.8% | 38.4% | 55.6% | +27.9 [+19.3, +37.4] | 71.9% |

