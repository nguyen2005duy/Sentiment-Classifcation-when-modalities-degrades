# Push-to-the-Limit 5-Seed Benchmark: Causal MELD Context + Real Whisper ASR-Aware Evidential Training

Clips: 12063 (train 7660 / val 1277 / test 3126). Mean ± std over 5 seeds ([42, 43, 44, 45, 46]).
Train+Val muffled Whisper WER: **29.53%** | Test muffled WER: **31.00%** | Test muffled+5dB WER: **46.92%**.

| Condition | `M6_Softmax_XModal` Acc2 / UAR (ECE) | `TMC_Evidential` Acc2 / UAR (ECE) | `EF_TMC_Proposed` Acc2 / UAR (ECE) | **`ENS_EVIDENTIAL_HYBRID`** Acc2 / UAR (ECE) |
|---|---:|---:|---:|---:|
| Clean_AVT (Causal Context) | 0.8375±0.004 / 0.8354 (0.057) | 0.8354±0.004 / 0.8412 (0.039) | 0.8381±0.005 / 0.8396 (0.052) | 0.8416±0.003 / 0.8437 (0.018) |
| Masked_S1 (Causal Context) | 0.8293±0.002 / 0.8280 (0.060) | 0.8306±0.004 / 0.8363 (0.036) | 0.8277±0.005 / 0.8314 (0.055) | 0.8313±0.001 / 0.8350 (0.021) |
| Masked_S3_N95 (Causal Context) | 0.8266±0.004 / 0.8263 (0.060) | 0.8303±0.004 / 0.8363 (0.037) | 0.8273±0.006 / 0.8306 (0.056) | 0.8302±0.001 / 0.8339 (0.022) |
| Real_PhysicalMask_S1 (Muffled + Whisper 31% WER) | 0.8081±0.002 / 0.8028 (0.081) | 0.8063±0.002 / 0.8051 (0.020) | 0.8058±0.003 / 0.8054 (0.074) | 0.8109±0.001 / 0.8096 (0.028) |
| Real_PhysicalMask_S3 (Muffled + Whisper 31% WER) | 0.8054±0.003 / 0.8012 (0.082) | 0.8050±0.003 / 0.8038 (0.022) | 0.8060±0.004 / 0.8052 (0.074) | 0.8085±0.001 / 0.8074 (0.030) |
| Real_NoisyMask_5dB_S1 (Muffled+5dB + Whisper 47% WER) | 0.7669±0.003 / 0.7574 (0.107) | 0.7631±0.004 / 0.7588 (0.021) | 0.7685±0.004 / 0.7642 (0.097) | 0.7715±0.002 / 0.7658 (0.056) |
| AV_NoText_S1 (Muffled Audio + Masked Face) | 0.6472±0.017 / 0.6380 (0.079) | 0.6591±0.016 / 0.6608 (0.020) | 0.6616±0.015 / 0.6602 (0.038) | 0.6646±0.009 / 0.6608 (0.019) |
| V_Only_S1 (Masked Face + Upper Micro Only) | 0.6163±0.025 / 0.6026 (0.088) | 0.6272±0.007 / 0.6054 (0.032) | 0.6305±0.016 / 0.6240 (0.034) | 0.6351±0.007 / 0.6201 (0.024) |

## Per-Dataset Breakdown (5-Seed `ENS_EVIDENTIAL_HYBRID`)
| Condition | CMU-MOSEI Acc2 / UAR (ECE) | MELD Acc2 / UAR (ECE) |
|---|---:|---:|
| Clean_AVT (Causal Context) | 0.8769 / 0.8740 (0.021) | 0.7786 / 0.7540 (0.029) |
| Masked_S1 (Causal Context) | 0.8718 / 0.8688 (0.027) | 0.7543 / 0.7231 (0.039) |
| Real_PhysicalMask_S1 (Muffled + Whisper 31% WER) | 0.8521 / 0.8403 (0.018) | 0.7189 / 0.6956 (0.069) |
| Real_NoisyMask_5dB_S1 (Muffled+5dB + Whisper 47% WER) | 0.8128 / 0.7903 (0.031) | 0.6764 / 0.6562 (0.099) |
