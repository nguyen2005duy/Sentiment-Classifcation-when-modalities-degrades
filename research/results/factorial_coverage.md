# Joint failure coverage

Each column gives the percentage of clean-correct predictions that fail under VAT and escape the specified tests, divided by all clean-correct predictions that fail under VAT. Counts pool seeds within a model. This measures coverage of VAT failures only. Adding a pair to all three single tests is an exploratory comparison on the same clips.

| Corpus | Model | Failures | Singles | + VA | + VT | + AT | All pairs and singles |
|---|---|---:|---:|---:|---:|---:|---:|
| CMU-MOSEI | TMC | 362 | 17.40% | 15.19% | 6.91% | 13.81% | 3.04% |
| MELD | TMC | 387 | 18.86% | 17.57% | 4.91% | 14.73% | 2.33% |
| CMU-MOSEI | Softmax | 387 | 20.41% | 17.57% | 7.75% | 15.50% | 4.39% |
| MELD | Softmax | 407 | 23.59% | 19.90% | 8.11% | 18.43% | 3.19% |
| CMU-MOSEI | EF-TMC | 363 | 19.28% | 15.15% | 6.34% | 15.70% | 2.75% |
| MELD | EF-TMC | 396 | 21.72% | 18.69% | 8.33% | 15.40% | 2.78% |
