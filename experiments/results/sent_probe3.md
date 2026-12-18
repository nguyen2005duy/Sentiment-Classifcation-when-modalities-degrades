# Sentiment Acc-2 under synthetic masks — stronger features + gated fusion

Samples: 2668 sentiment-labeled clips (train 1527 / test 860).
F1: old features (TF-IDF text, mel-stats audio, RGB, flow, full-face 96 with masks).
F2: MiniLM text embeddings + advanced audio + RGB + flow + full-face + upper-face 224 view.
F3: F2 + reliability metadata. Late-fusion stackers calibrated on clean+masked train views.

## Acc-2
| features | clean | S1 | S2 | S3 | erase | gap clean→S1 |
|---|---:|---:|---:|---:|---:|---:|
| F1 old | 0.5907 | 0.5907 | 0.5907 | 0.5907 | 0.5907 | +0.0000 |
| F2 new | 0.5919 | 0.5919 | 0.5919 | 0.5919 | 0.5919 | +0.0000 |
| F3 new+meta | 0.5919 | 0.5919 | 0.5919 | 0.5919 | 0.5919 | +0.0000 |

## UAR
| features | clean | S1 | S3 |
|---|---:|---:|---:|
| F1 old | 0.5285 | 0.5285 | 0.5285 |
| F2 new | 0.5295 | 0.5295 | 0.5295 |
| F3 new+meta | 0.5295 | 0.5295 | 0.5295 |
