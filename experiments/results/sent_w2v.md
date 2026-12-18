# Final sentiment Acc-2 with GPU wav2vec2 audio (near-frontal)

Samples: 11778 sentiment-labeled clips (train 7469 / test 3058).
F1 old features; F6 MiniLM + advanced audio + wav2vec2-base + RGB + flow + full-face + reliability meta; F7 F6 + upper-224.

Single-modality Acc-2: TF-IDF 0.6782 | MiniLM 0.7825 | mel 0.6118 | advAudio 0.3924 | wav2vec2 0.5840

## Acc-2
| features | clean | S1 | S2 | S3 | erase | gap clean→S1 |
|---|---:|---:|---:|---:|---:|---:|
| F1 old | 0.6802 | 0.6740 | 0.6799 | 0.6802 | 0.6828 | +0.0062 |
| F6 new+w2v | 0.7587 | 0.7574 | 0.7636 | 0.7603 | 0.7603 | +0.0013 |
| F7 new+w2v+upper | 0.7564 | 0.7560 | 0.7600 | 0.7567 | 0.7610 | +0.0003 |
| F8 text+w2v+face+meta | 0.7727 | 0.7695 | 0.7753 | 0.7698 | 0.7724 | +0.0033 |
| F9 text+meta | 0.7812 | 0.7812 | 0.7812 | 0.7812 | 0.7812 | +0.0000 |

## UAR
| features | clean | S1 | S3 |
|---|---:|---:|---:|
| F1 old | 0.6571 | 0.6479 | 0.6589 |
| F6 new+w2v | 0.7533 | 0.7496 | 0.7546 |
| F7 new+w2v+upper | 0.7488 | 0.7463 | 0.7490 |
| F8 text+w2v+face+meta | 0.7554 | 0.7511 | 0.7533 |
| F9 text+meta | 0.7640 | 0.7640 | 0.7640 |
