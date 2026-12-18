# Ablations, Probes & Negative Controls

Detailed diagnostic runs supporting the headline findings in [summary_tables.md](summary_tables.md).

---

## 1. Upper-Face vs. Lower-Face Unimodal Probes (11,861 Clips)

*Source:* [../../experiments/results/upperface_probe2.md](../../experiments/results/upperface_probe2.md) · YuNet face crops at 96 px and 224 px. Mask views modify only the `full96` block; `upper` and `lower` blocks are evaluated cleanly to measure intrinsic regional signal.

### 7-Class Emotion
| Probe | Clean Acc | S1 Acc | S2 Acc | S3 Acc | Erase Acc | Gap Clean→S1 | Clean / S1 UAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `face_full96` | 0.3349 | 0.3089 | 0.3312 | 0.3332 | 0.3059 | +0.0260 | 0.2302 / 0.2183 |
| `face_upper96` | 0.3484 | 0.3484 | 0.3484 | 0.3484 | 0.3484 | 0.0000 | 0.2383 / 0.2383 |
| `face_upper224` | 0.3430 | 0.3430 | 0.3430 | 0.3430 | 0.3430 | 0.0000 | 0.2345 / 0.2345 |
| **`face_lower96`** | **0.3551** | 0.3551 | 0.3551 | 0.3551 | 0.3551 | 0.0000 | **0.2440** / 0.2440 |
| `fusion_full96+upper96` | **0.3609** | 0.3204 | 0.3497 | 0.3383 | 0.3319 | +0.0405 | 0.2317 / 0.2336 |
| `fusion_full96+upper224` | 0.3585 | **0.3352** | **0.3524** | **0.3518** | **0.3332** | +0.0233 | **0.2398** / 0.2281 |

**Takeaway:** The lower face carries the strongest single-region emotion signal (`0.3551` vs `0.3484` upper). Combining `full96 + upper224` improves clean accuracy (`+2.36` pts) and retains `+2.63` pts under `S1` masking compared to `full96` alone.

---

## 2. Mask-Aware Reliability-Gated Late Fusion (11,861 Clips)

*Source:* [../../experiments/results/reliability_gate.md](../../experiments/results/reliability_gate.md) · Base probes (text, audio, RGB, flow, full-face) trained clean; stacker calibrated on clean + masked train views. Gated stacker adds face confidence/entropy/margin + detector/head-pose metadata (`detection_rate`, `near_frontal_ratio`, `frontal_ratio`, `yaw`).

| Fusion | Clean Acc | S1 Acc | S2 Acc | S3 Acc | Erase Acc | Gap Clean→S1 | Clean / S1 / S3 UAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain late fusion | 0.3599 | 0.3595 | 0.3622 | 0.3605 | 0.3578 | +0.0003 | 0.2774 / 0.2737 / 0.2760 |
| **Reliability-gated** | **0.3690** | **0.3707** | **0.3710** | **0.3713** | **0.3669** | **-0.0017** | 0.2750 / 0.2732 / 0.2753 |

**Takeaway:** Consistently adds `~+0.9 to +1.1` accuracy points across every clean and occluded view once calibrated on clean + masked views.

---

## 3. Initial Pilot Unimodal & Modality-Combination Ranking (5,997 Clips)

*Source:* [../../experiments/results/pilot_metrics.md](../../experiments/results/pilot_metrics.md) · Early Phase 3 baseline (TF-IDF, log-mel, ResNet18 RGB/face, Farneback flow).

| Modality / Subset | Test Acc | UAR | Macro-F1 |
|---|---:|---:|---:|
| `text` (TF-IDF) | **0.4300** | **0.3398** | **0.3138** |
| `text+audio` | 0.4092 | 0.3056 | 0.2839 |
| `text+rgb` | 0.3725 | 0.2893 | 0.2622 |
| `text+audio+rgb+face` | 0.3617 | 0.2831 | 0.2584 |
| `audio` | 0.3242 | 0.2676 | 0.2395 |
| `rgb` | 0.2733 | 0.2370 | 0.2044 |
| `face_clean_only` | 0.2567 | 0.1913 | 0.1833 |
| `face_clean_train__masked_test` | 0.1750 | 0.1498 | 0.1344 |
| `flow` | 0.1492 | 0.1645 | 0.1249 |

**Takeaway:** Naive concatenation of weak/noisy visual features with strong text degrades early fusion; stronger representations (`MiniLM`, upper-224) and calibrated gating/consistency were required to make multimodal fusion beat or match unimodal baselines cleanly.

---

## 4. MEFD External Control Audit (146 Clips)

*Source:* [../../experiments/results/mefd_framing.md](../../experiments/results/mefd_framing.md)

* **Class counts (4-way, neutral dropped):** `angry` 37, `fearful` 37, `happy` 36, `sad` 36.
* **Majority-class baseline:** `0.2534` (balanced 4-way chance = `0.2500`).
* **Shuffled-label control (5 seeds):** `0.2667 ± 0.0516`.
* **External zero-shot test (Condition C):** 4-class acc `0.253` / UAR `0.257` / macro-F1 `0.113`.
* **Video properties:** 117–435 s duration (median 274 s); face detected in 40/40 sampled middle frames; median face area `5.7%` of frame.

**Conclusion:** MEFD performance is indistinguishable from chance due to elicitation-condition labeling and domain mismatch, not occlusion failure.
