# Reviewer-Proofing Suite: Component Ablation, MELD Multi-Face Diagnostic & Significance Tests

3 seeds ([42, 43, 44]), 3126 held-out test clips, strict train-only scaling/PCA.

## 1. `EF-TMC` Component Ablation (Mean UAR / Acc-2 / ECE)
| Variant | Masked S1 UAR (ECE) | Real Whisper S1 UAR (ECE) | AV_NoText S1 UAR | V_Only S1 UAR | OOD Text σ=3 UAR (`u_T`) |
|---|---:|---:|---:|---:|---:|
| `EF_TMC_Full` | 0.8316 (0.064) | 0.8063 (0.084) | 0.6641 | 0.6264 | 0.8136 (`0.447`) |
| `EF_wo_ClassBal` | 0.8127 (0.087) | 0.7810 (0.112) | 0.6320 | 0.5940 | 0.7766 (`0.374`) |
| `EF_wo_OOD_Decay` | 0.8312 (0.054) | 0.8046 (0.074) | 0.6599 | 0.6277 | 0.8145 (`0.460`) |
| `EF_wo_UGating` | 0.8317 (0.040) | 0.8012 (0.063) | 0.6592 | 0.6314 | 0.8207 (`0.498`) |
| `EF_wo_UpperMicro` | 0.8373 (0.062) | 0.8070 (0.081) | 0.6745 | 0.6587 | 0.8155 (`0.408`) |

## 2. MELD Single-Face vs. Multi-Face Diagnostic (`ENS_HYBRID`)
| Subset | N | Masked S1 Acc-2 (UAR) | Real Whisper S1 Acc-2 (UAR) | V_Only S1 Acc-2 (UAR) |
|---|---:|---:|---:|---:|
| CMU-MOSEI (single-speaker) | 2137 | 0.8662 (0.8639) | 0.8531 (0.8424) | 0.6533 (0.6534) |
| MELD — Single-Face Clips (`max_faces <= 1`) | 989 | 0.7644 (0.7498) | 0.7169 (0.6960) | 0.5834 (0.5616) |

## 3. Formal Paired Statistical Significance vs. `M6_Softmax` (3-Seed Averaged Predictions)
| Comparison | Condition | ΔUAR (95% Paired Boot CI) | Boot p-val | McNemar p-val (Acc-2) |
|---|---|---:|---:|---:|
| `ENS_HYBRID` vs `M6` | Masked_S1 | +0.0014 `[-0.0043, 0.0071]` | 0.6390 | 0.6567 |
| `ENS_HYBRID` vs `M6` | Real_Whisper_S1 | +0.0026 `[-0.0038, 0.0092]` | 0.4260 | 0.6815 |
| `ENS_HYBRID` vs `M6` | AV_NoText_S1 | +0.0046 `[-0.0046, 0.0142]` | 0.3360 | 0.6339 |
| `ENS_HYBRID` vs `M6` | OOD_Text_sig3 | +0.0087 `[0.0009, 0.0163]` | 0.0320 | 0.1984 |
| `TMC_Evidential` vs `M6` | Masked_S1 | +0.0027 `[-0.0062, 0.0108]` | 0.5190 | 1.0000 |
| `TMC_Evidential` vs `M6` | Real_Whisper_S1 | -0.0032 `[-0.0124, 0.0058]` | 0.4750 | 0.3210 |
| `TMC_Evidential` vs `M6` | AV_NoText_S1 | -0.0029 `[-0.0162, 0.0115]` | 0.6700 | 0.6693 |
| `TMC_Evidential` vs `M6` | OOD_Text_sig3 | +0.0076 `[-0.0031, 0.0183]` | 0.1650 | 0.4237 |
