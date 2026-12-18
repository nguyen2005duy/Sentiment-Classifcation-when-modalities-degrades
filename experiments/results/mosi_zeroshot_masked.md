# Phase 4: Zero-Shot Cross-Dataset Masked-Face Sentiment on CMU-MOSI Test

Clips: 656 unseen CMU-MOSI official test clips (non-zero sentiment; 0 MOSI clips in training).
Models: MOSEI+MELD-trained Phase 6 ensemble (`M5_xmodal_p6` + `M6_multitask_p6` + `M8_deep_sup_xmodal`, seed 42).

| Eval Setting | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR |
|---|---:|---:|---:|---:|---:|---:|
| full_AVT | 0.8095 | 0.8140 | 0.8140 | 0.8201 | -0.0046 | 0.7846 / 0.7885 / 0.7885 |
| physical_mask_full | 0.7378 | 0.7454 | 0.7500 | 0.7439 | -0.0076 | 0.7124 / 0.7209 / 0.7244 |
| asr_50pct_text_drop | 0.7012 | 0.7027 | 0.7088 | 0.6966 | -0.0015 | 0.6729 / 0.6762 / 0.6800 |
| AV_no_text | 0.5869 | 0.5854 | 0.5960 | 0.5808 | +0.0015 | 0.5473 / 0.5464 / 0.5523 |
| V_only_face | 0.5655 | 0.5412 | 0.5655 | 0.5198 | +0.0244 | 0.5385 / 0.5116 / 0.5283 |
