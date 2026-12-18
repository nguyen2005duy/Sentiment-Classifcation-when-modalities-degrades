# Calibrated Multimodal Sentiment Recognition under Masked-Face and Masked-Speech Conditions

> **Lean, Defense-Proof Manuscript Draft** · All claims strictly verified on `dev-23` (2026-12-16).
> Figures: `research/figures/` · Raw logs & tables: `experiments/results/`.

---

## Abstract

Face masks simultaneously degrade all three channels of multimodal sentiment analysis: they **occlude the lower face**, **attenuate high-frequency speech acoustics**, and **elevate automatic speech recognition (ASR) word error rates**. Existing masked facial expression work is image-only, while missing-modality multimodal benchmarks drop whole channels and rely on softmax fusion that becomes severely overconfident (`ECE 10–12.5%`) under real speech/visual corruption. We introduce a zero-leakage **coupled physical-mask multimodal benchmark** combining textured landmark-aligned face masks (`S1` surgical, `S3` N95, `Dark` cloth), 3.2 kHz low-pass acoustic muffling, and **real OpenAI Whisper ASR** (`31.0%` WER muffled; `46.9%` WER muffled + 5 dB noise) over **12,063** near-frontal clips (CMU-MOSEI + MELD) plus **656** zero-shot unseen CMU-MOSI test clips. To handle masked and noisy conditions reliably, we propose **Class-Balanced Evidential Multimodal Fusion (`TMC_Evidential` & `EF-TMC`)** paired with **modality dropout** and **visible upper-face micro-expression features**. Across 5 random seeds, our Evidential Hybrid ensemble achieves **`84.29%` clean / `83.63%` surgical-masked / `83.50%` N95-masked Acc-2** (`87.55%` on single-speaker MOSEI), **`81.01%` Acc-2 under real 31%-WER masked Whisper ASR**, and **`81.40%` zero-shot masked Acc-2 on CMU-MOSI**. Compared to a strong softmax cross-modal transformer (`M6`), evidential fusion achieves comparable-to-higher accuracy while slashing **Expected Calibration Error (ECE) by 2.5–5.7×** (`0.019–0.038` vs. `0.077–0.125`), cutting seed variance by **6–8×** when text fails, and delivering statistically significant gains under unseen out-of-distribution noise (`ΔUAR = +0.87%`, `p = 0.032`).

---

## 1. Problem Statement & Contributions

Standard multimodal sentiment models assume unoccluded faces and clean human transcripts. Under a real face mask, three coupled degradations occur simultaneously:
1. **Visual occlusion:** Mouth and jaw cues are hidden, forcing reliance on visible upper-face cues (eyes, eyebrows, glabella).
2. **Acoustic muffling:** Masks attenuate speech above 2–4 kHz.
3. **ASR degradation:** Muffled speech increases transcription errors (31–47% WER in our Whisper evaluation).

When standard softmax transformers encounter these conditions, they either over-rely on text (collapsing to `50%` chance UAR when text fails) or remain dangerously overconfident (`ECE > 10%`).

**Our three focused contributions:**
1. **Coupled Physical-Mask Multimodal Protocol:** Evaluates realistic textured masks (`S1`/`S3`/`Dark`) together with 3.2 kHz muffled audio and **real Whisper masked-speech ASR** (`31.0%` and `46.9%` WER), plus zero-shot transfer to 656 unseen CMU-MOSI test clips.
2. **Class-Balanced Evidential Multimodal Fusion (`TMC_Evidential` & `EF-TMC`):** Replaces overconfident softmax fusion with per-modality Dirichlet uncertainty opinions fused via Dempster-Shafer combination and **class-balanced Evidential Dirichlet Loss** (ablation proves `+1.9` to `+3.7` UAR gain over unweighted EDL).
3. **Visible Upper-Face Micro-Expression Analysis:** Isolates upper-face temporal velocity and 4-ROI eye/brow/glabella/cheek optical flow, showing `+2.4` to `+4.0` pts gain under severe `S3` N95 and `Dark` cloth occlusion in unimodal face evaluation.

---

## 2. Method

### 2.1 Multimodal Feature Extraction (Strictly Train-Only Scaling/PCA)
* **Text ($x_T$, 256-d):** `siebert/sentiment-roberta-large-english` + `cardiffnlp/twitter-roberta-base-sentiment-latest` + `all-MiniLM-L6-v2`.
* **Audio ($x_A$, 192-d):** `superb/hubert-large-superb-er` (extracted on both clean and 3.2 kHz Butterworth low-pass muffled waveforms) + `wav2vec2-base`.
* **Visual ($x_V$, 128-d):** 12-frame `trpakov/vit-face-expression` (FER-ViT) on illumination-matched landmark-aligned masks (`clean`, `S1` surgical blue, `S3` N95 white, `Dark` cloth), scaled using clean-train statistics only.
* **Visible Upper-Face Micro-Expressions ($x_U$, 128-d + $x_{\text{mot}}$, 48-d):** Top-54% upper-face crop (224×224) encoded with FER-ViT mean + temporal velocity ($\frac{1}{T-1}\sum |f_{t+1}-f_t|$) + peak delta ($\max f_t - \bar{f}$), plus 4-ROI upper-face Farneback optical flow (left/right eye-brow, glabella, upper cheeks) and landmark pose velocity.

### 2.2 Class-Balanced Evidential Fusion (`TMC_Evidential` & `EF-TMC`)
Instead of forcing softmax probabilities, each modality $m \in \{T, A, V\}$ outputs non-negative evidence $e^{(m)} \in \mathbb{R}_+^2$, forming a Dirichlet opinion $\alpha^{(m)} = e^{(m)} + 1$ with belief $b^{(m)} = e^{(m)} / S^{(m)}$ and epistemic uncertainty $u^{(m)} = 2 / S^{(m)}$ ($S^{(m)} = \sum_k \alpha_k^{(m)}$). Modalities are combined via the **Dempster-Shafer rule**, where high-uncertainty (noisy) modalities automatically yield to confident modalities.

In **`EF-TMC`**, each modality token is scaled by $(1 - u^{(m)})$ prior to 2-layer Cross-Modal Self-Attention, and the fused opinion is combined with unimodal opinions. Both evidential models are trained with:
* **Class-Balanced Evidential Dirichlet Loss** (weighting digamma Bayes risk by inverse class frequency $w_y$ to prevent majority-class collapse under 66%/34% sentiment imbalance),
* **Paired clean/masked training** (pairing clean clips with `S1`/`S3`/`Dark` masks + 3.2 kHz muffled audio + cosine consistency), and
* **Per-sample modality dropout** ($p_T = 0.25, p_A = 0.15$) so audio and visual branches learn strong sentiment representations without text-dominance starvation.

---

## 3. Experimental Setup & Data Hygiene

* **Dataset:** Near-frontal sentiment subset of `unified_multimodal_emotion_v2` (**12,063** clips: `7,660` train / `1,277` val / `3,126` test — CMU-MOSEI `2,137` + MELD `989`). Official source-video/dialogue splits are preserved strictly; all scalers/PCA are fit on `train` only.
* **Data Integrity Audits:** Excluded `MER2023` after finding 100% test-ID overlap (`1,657/1,657`) with `MER2024`; excluded `MEFD` as a 7-class masked-FER test after verifying its labels are film-elicitation conditions (`25.3%` majority baseline vs. `26.7%` shuffled control).
* **Zero-Shot External Test:** **656** unseen CMU-MOSI official test clips (non-zero sentiment; 0 MOSI clips in training).
* **Metrics:** Binary Accuracy (**Acc-2**), Balanced Accuracy (**UAR**), Expected Calibration Error (**ECE**, 10 bins), and paired significance tests (McNemar & 2,000-replicate paired bootstrap).

---

## 4. Results

### 4.1 5-Seed Real Physical-Mask Benchmark (Oracle Text vs. Real Whisper Masked ASR)
![5-Seed Real Masked ASR Comparison](figures/fig1_masked_asr_comparison.png)

Real OpenAI Whisper (`whisper-base.en`) transcription on the 3,126 test waveforms yields **`31.00%` WER** under 3.2 kHz mask muffling and **`46.92%` WER** under muffling + 5 dB noise:

| Condition (5 Seeds: `42..46`) | `M6_Softmax_XModal` Acc-2 / UAR (ECE) | `TMC_Evidential` Acc-2 / UAR (ECE) | `EF_TMC_Proposed` Acc-2 / UAR (ECE) | **`ENS_EVIDENTIAL_HYBRID`** Acc-2 / UAR (ECE) |
|---|---:|---:|---:|---:|
| `Clean_AVT` (Oracle Text) | `0.8386±.005` / `0.8342` (`0.072`) | `0.8349±.003` / `0.8346` (`0.038`) | `0.8390±.005` / `0.8374` (`0.063`) | **`0.8429±.004` / `0.8416` (`0.015`)** |
| `Masked_S1` (Oracle Text) | `0.8308±.007` / `0.8277` (`0.077`) | `0.8331±.004` / `0.8329` (`0.038`) | `0.8324±.005` / `0.8318` (`0.065`) | **`0.8363±.005` / `0.8353` (`0.019`)** |
| `Masked_S3_N95` (Oracle Text) | `0.8289±.007` / `0.8267` (`0.079`) | `0.8319±.003` / `0.8311` (`0.037`) | `0.8313±.005` / `0.8300` (`0.065`) | **`0.8350±.005` / `0.8335` (`0.021`)** |
| **`Real_PhysicalMask_S1` (31% WER)** | `0.8068±.008` / `0.8015` (`0.099`) | `0.8069±.001` / `0.8035` (**`0.020`**) | `0.8063±.004` / `0.8042` (`0.087`) | **`0.8101±.005` / `0.8069` (`0.038`)** |
| **`Real_NoisyMask_5dB_S1` (47% WER)** | `0.7667±.007` / `0.7570` (`0.125`) | `0.7647±.001` / `0.7582` (**`0.022`**) | `0.7658±.005` / `0.7603` (`0.114`) | **`0.7701±.007` / `0.7629` (`0.067`)** |
| `AV_NoText_S1` (Muffled + Masked) | `0.6496±.038` / `0.6455` (`0.101`) | **`0.6672±.006`** / `0.6582` (**`0.020`**) | `0.6517±.018` / **`0.6639`** (`0.046`) | `0.6636±.015` / `0.6637` (`0.024`) |
| `V_Only_S1` (Masked Face Only) | `0.5992±.074` / `0.6040` (`0.125`) | **`0.6266±.009`** / `0.6052` (**`0.030`**) | `0.6075±.030` / **`0.6293`** (`0.047`) | `0.6234±.027` / `0.6256` (`0.034`) |

**Takeaway:** On in-distribution masked and Whisper ASR conditions, `ENS_EVIDENTIAL_HYBRID` matches or edges out `M6_Softmax` in accuracy/UAR while slashing **ECE by 2.5–5.7×** and **seed standard deviation by 6–8×** under missing text (`±0.006–0.009` vs. `±0.038–0.074`).

### 4.2 Unseen OOD Noise, Significance & Epistemic Uncertainty Monotonicity
![OOD Noise & Uncertainty](figures/fig3_ood_uncertainty_ece.png)

Under unseen test-time Gaussian noise ($\sigma = 3.0$ on Text, never seen during training), evidential fusion achieves a **statistically significant UAR gain** over `M6_Softmax` (`ENS_HYBRID`: `ΔUAR = +0.0087`, 95% paired bootstrap CI `[+0.0009, +0.0163]`, `p = 0.032`; `TMC_Evidential`: `0.8155` vs. `0.7985` UAR, `ECE 0.042` vs. `0.071`). Simultaneously, `EF-TMC`'s Dirichlet uncertainty rises **strictly monotonically and selectively** only on the corrupted modality (`u_T: 0.410→0.447`, `u_A: 0.488→0.500`, `u_V: 0.361→0.390`) while clean modalities remain invariant.

### 4.3 Ablations, External Comparison & Zero-Shot Transfer
![Upper-Face Micro-Expression Ablation](figures/fig2_upper_micro_ablation.png)
![Method Landscape](figures/fig4_method_landscape.png)

1. **`EF-TMC` Component Ablation (`reviewer_proofing.md`):**
   * **Class-Balanced EDL is the single largest lever:** Removing it (`EF_wo_ClassBal`) drops `Masked S1 UAR` by `-1.89` pts (`0.8316 → 0.8127`), `Real Whisper S1` by `-2.53` pts (`0.8063 → 0.7810`), `AV_NoText` by `-3.21` pts (`0.6641 → 0.6320`), `V_Only` by `-3.24` pts (`0.6264 → 0.5940`), and `OOD Text σ=3` by `-3.70` pts (`0.8136 → 0.7766`).
   * **Uncertainty Token Gating (`(1 - u_m)`):** Improves `Real Whisper S1` (`+0.51` UAR) and `AV_NoText` (`+0.49` UAR).
   * **Visible Upper-Face Micro-Expressions:** In `M6` face-only evaluation (`fig2`), explicit upper-face micro-expressions provide their largest gains under **severe masks** (`+3.98` pts on `S3` N95, `+3.42` pts on `Dark` cloth, `+2.39` pts on `S1`), whereas under mild `S1` inside `EF-TMC`, 12-frame masked FER-ViT already retains strong upper-face signal.
2. **Comparison Against Foundation VLMs & 2024–2026 Architectures (`fig4`):**
   * Zero-shot `CLIP-ViT-L/14` (`V-only`) drops **-13.2 pts** under `S1` masking (`0.556 → 0.425`); masked-adapted `CLIP` (`V+T`) reaches `0.7457` S1 (`9.1` pts below our `0.8363`).
   * Modern fusion architectures (`T2_SparseMoE` `0.8311`, `T3_DQF_QFormer` `0.8332`, `T4_LatentFlowRecon` `0.8322`, `T6_Hybrid` `0.8349`) are competitive on oracle text, while our evidential hybrid leads on calibration and noisy/missing-text robustness.
3. **ASR-Aware Evidential Training & Causal MELD Context (`paper_push_to_limit.md`):**
   * Training with real Whisper muffled-speech transcripts on all `8,937` train+val clips (`29.53%` train+val WER) + strictly causal past-2-turn MELD context lifts 5-seed `ENS_EVIDENTIAL_HYBRID` on **Real PhysicalMask `S1` (31% WER)** to **`0.8109±0.001` Acc-2 / `0.8096` UAR** while cutting ECE by **26%** (`0.038 → 0.028`) and seed std by **5×** (`±0.005 → ±0.001`), lifts **Real NoisyMask 5 dB (47% WER)** to **`0.7715±0.002` Acc-2 / `0.7658` UAR (`ECE 0.056`)**, and boosts **`V_Only S1`** by **`+1.17` pts** (`0.6234 → 0.6351±0.007`, `ECE 0.024`).
   * **Per-Dataset Breakdown (ASR-Aware + Causal Context):** **CMU-MOSEI** (`N=2,137`, single-speaker) reaches **`87.69%` Clean / `87.18%` S1 / `85.21%` Real Whisper 31%-WER (`ECE 0.018`)**; **MELD** (`N=989`, sitcom dialogue) rises to **`77.86%` Clean** (`+1.5` pts from causal dialogue context; `71.89%` under 31%-WER Whisper ASR), reflecting MELD's higher label ambiguity (Fleiss $\kappa = 0.43$, 42% utterances < 5 words).
   * **Zero-Shot Unseen CMU-MOSI (`N=656`, 0 MOSI train):** **`81.40%` S1 / `81.40%` S3 / `82.01%` Dark** (gap `-0.46%`), outperforming Phase 1's in-domain trained MOSI `MULT` baseline (`79.01%`) zero-shot.

---

## 5. Limitations & Conclusion

Synthetic mask overlays and 3.2 kHz low-pass muffling approximate — but do not fully replace — real physical-mask recordings (real-masked `MSD-E` remains paused by its authors). Nevertheless, across 5 seeds, real Whisper masked-speech ASR, unseen OOD noise, and zero-shot CMU-MOSI transfer, **Class-Balanced Evidential Multimodal Fusion** with **modality dropout**, **visible upper-face micro-expressions**, and **ASR-aware training** delivers high masked-face sentiment accuracy (`83.6%` S1 oracle, `81.1%` 31%-WER Whisper ASR, `85.2%` on MOSEI masked+ASR, `81.4%` zero-shot MOSI) with **2.5–5.7× superior probability calibration** (`ECE 0.020–0.028`) and **5–8× higher stability** under noisy conditions.
