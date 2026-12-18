# 7-Class Deep Multimodal Masked-Emotion Results

Clips: 30581 (train 21600 / val 2545 / test 6436); with upper-224: 30581.
Features: MiniLM text (128 PCA) + GPU wav2vec2-base (128 PCA) + RGB/flow + full-face (clean/S1/S2/S3/erase) + upper-224 + reliability meta.
All scalers/PCA fit on train only. Mean over 3 seeds ([42, 43, 44]).

## Test Accuracy & UAR
| Condition | Clean Acc | S1 Acc | S2 Acc | S3 Acc | Erase Acc | Gap Clean→S1 | Clean / S1 / S3 UAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0_clean_full | 0.5053 | 0.4760 | 0.4802 | 0.4777 | 0.4902 | +0.0293 | 0.4041 / 0.3878 / 0.3865 |
| B1_aug_full_up | 0.5128 | 0.5069 | 0.5056 | 0.5064 | 0.5154 | +0.0059 | 0.4086 / 0.4075 / 0.4100 |
| C1_cons_full_up | 0.5193 | 0.5104 | 0.5093 | 0.5110 | 0.5211 | +0.0089 | 0.4120 / 0.4084 / 0.4113 |
| C2_kd_full_up | 0.5245 | 0.5162 | 0.5194 | 0.5175 | 0.5238 | +0.0083 | 0.4177 / 0.4075 / 0.4110 |
| C3_kd_moddrop_meta | 0.5213 | 0.5196 | 0.5169 | 0.5185 | 0.5227 | +0.0018 | 0.4153 / 0.4126 / 0.4102 |
