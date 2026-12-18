# Famous Foundation VLM Encoders: CLIP (ViT-L/14) & SigLIP (Base) on Masked-Face Sentiment

Evaluated on 3126 held-out test clips (MOSEI + MELD).

| Foundation Model | Mode | Clean Acc-2 (UAR) | S1 Surgical Acc-2 (UAR) | S3 N95 Acc-2 (UAR) | Dark Cloth Acc-2 (UAR) | Gap Clean→S1 |
|---|---|---:|---:|---:|---:|---:|
| CLIP-ViT-L/14 | zero_shot_V | 0.5563 (0.5957) | 0.4245 (0.5266) | 0.4354 (0.5362) | 0.4619 (0.5519) | +0.1318 |
| CLIP-ViT-L/14 | zero_shot_VT | 0.7083 (0.6768) | 0.6836 (0.7023) | 0.6900 (0.7043) | 0.7169 (0.7088) | +0.0246 |
| CLIP-ViT-L/14 | adapted_V_mask_aug | 0.6216 (0.6070) | 0.6187 (0.6010) | 0.6235 (0.6104) | 0.6116 (0.5911) | +0.0029 |
| CLIP-ViT-L/14 | adapted_VT_mask_aug | 0.7556 (0.7399) | 0.7457 (0.7244) | 0.7514 (0.7337) | 0.7530 (0.7333) | +0.0099 |
| SigLIP-Base | zero_shot_V | 0.3864 (0.4998) | 0.3868 (0.5003) | 0.3864 (0.4998) | 0.3864 (0.5000) | -0.0003 |
| SigLIP-Base | zero_shot_VT | 0.3864 (0.5000) | 0.3864 (0.5000) | 0.3864 (0.5000) | 0.3864 (0.5000) | +0.0000 |
| SigLIP-Base | adapted_V_mask_aug | 0.6248 (0.6130) | 0.6244 (0.6201) | 0.6228 (0.6193) | 0.6324 (0.6216) | +0.0003 |
| SigLIP-Base | adapted_VT_mask_aug | 0.6759 (0.6494) | 0.6686 (0.6404) | 0.6695 (0.6431) | 0.6667 (0.6358) | +0.0074 |
