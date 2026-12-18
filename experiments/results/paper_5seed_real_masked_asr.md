# 5-Seed Final Paper Benchmark: Real Physical-Mask Conditions (Masked Face + Muffled Audio + Real Whisper ASR)

Clips: 12063 (train 7660 / val 1277 / test 3126). Mean ± std over 5 seeds ([42, 43, 44, 45, 46]).
Real Whisper (`openai/whisper-base.en`) WER on test speech: **Muffled Mask (3.2 kHz LPF) = 31.00%** | **Muffled Mask + 5 dB Noise = 46.92%**.

| Condition | `M6_Softmax_XModal` Acc2 / UAR (ECE) | `TMC_Evidential` Acc2 / UAR (ECE) | `EF_TMC_Proposed` Acc2 / UAR (ECE) | **`ENS_EVIDENTIAL_HYBRID`** Acc2 / UAR (ECE) |
|---|---:|---:|---:|---:|
| Clean_AVT (Oracle Text) | 0.8386±0.005 / 0.8342 (0.072) | 0.8349±0.003 / 0.8346 (0.038) | 0.8390±0.005 / 0.8374 (0.063) | 0.8429±0.004 / 0.8416 (0.015) |
| Masked_S1 (Oracle Text) | 0.8308±0.007 / 0.8277 (0.077) | 0.8331±0.004 / 0.8329 (0.038) | 0.8324±0.005 / 0.8318 (0.065) | 0.8363±0.005 / 0.8353 (0.019) |
| Masked_S3_N95 (Oracle Text) | 0.8289±0.007 / 0.8267 (0.079) | 0.8319±0.003 / 0.8311 (0.037) | 0.8313±0.005 / 0.8300 (0.065) | 0.8350±0.005 / 0.8335 (0.021) |
| Real_PhysicalMask_S1 (Muffled + Whisper ASR) | 0.8068±0.008 / 0.8015 (0.099) | 0.8069±0.001 / 0.8035 (0.020) | 0.8063±0.004 / 0.8042 (0.087) | 0.8101±0.005 / 0.8069 (0.038) |
| Real_PhysicalMask_S3 (Muffled + Whisper ASR) | 0.8042±0.008 / 0.7994 (0.099) | 0.8066±0.003 / 0.8030 (0.021) | 0.8058±0.003 / 0.8024 (0.087) | 0.8084±0.004 / 0.8047 (0.039) |
| Real_NoisyMask_5dB_S1 (Muffled+5dB + Whisper ASR) | 0.7667±0.007 / 0.7570 (0.125) | 0.7647±0.001 / 0.7582 (0.022) | 0.7658±0.005 / 0.7603 (0.114) | 0.7701±0.007 / 0.7629 (0.067) |
| AV_NoText_S1 (Muffled Audio + Masked Face) | 0.6496±0.038 / 0.6455 (0.101) | 0.6672±0.006 / 0.6582 (0.020) | 0.6517±0.018 / 0.6639 (0.046) | 0.6636±0.015 / 0.6637 (0.024) |
| V_Only_S1 (Masked Face + Upper Micro Only) | 0.5992±0.074 / 0.6040 (0.125) | 0.6266±0.009 / 0.6052 (0.030) | 0.6075±0.030 / 0.6293 (0.047) | 0.6234±0.027 / 0.6256 (0.034) |
