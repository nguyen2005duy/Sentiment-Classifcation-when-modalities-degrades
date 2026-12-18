# Sentiment probe under synthetic face masks

Samples: 10990 sentiment-labeled clips (MOSEI+MELD, near-frontal, with face crops)
Train 7469 / test 3058; binary sentiment (positive vs negative, neutral dropped).
Probes trained on CLEAN features; at test time only the face block is replaced by masked variants.

## Acc-2 (binary accuracy)
| probe | clean | S1 | S2 | S3 | erase | gap clean→S1 | gap clean→S3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| text | 0.6972 | 0.6972 | 0.6972 | 0.6972 | 0.6972 | +0.0000 | +0.0000 |
| audio | 0.6109 | 0.6109 | 0.6109 | 0.6109 | 0.6109 | +0.0000 | +0.0000 |
| rgb | 0.5883 | 0.5883 | 0.5883 | 0.5883 | 0.5883 | +0.0000 | +0.0000 |
| flow | 0.5307 | 0.5307 | 0.5307 | 0.5307 | 0.5307 | +0.0000 | +0.0000 |
| face | 0.6203 | 0.6010 | 0.5948 | 0.5991 | 0.6027 | +0.0193 | +0.0213 |
| fusion(text+audio+rgb+flow+face) | 0.5981 | 0.5824 | 0.5788 | 0.5824 | 0.5762 | +0.0157 | +0.0157 |

## UAR
| probe | clean | S1 | S3 |
|---|---:|---:|---:|
| text | 0.6682 | 0.6682 | 0.6682 |
| audio | 0.5774 | 0.5774 | 0.5774 |
| rgb | 0.5650 | 0.5650 | 0.5650 |
| flow | 0.5161 | 0.5161 | 0.5161 |
| face | 0.6166 | 0.5058 | 0.5023 |
| fusion(text+audio+rgb+flow+face) | 0.5672 | 0.5343 | 0.5311 |
