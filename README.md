# Calibrated Multimodal Sentiment Recognition under Masked-Face & Masked-Speech Conditions

Code, experimental pipelines, measured results, figures, and IEEE LaTeX manuscript for **Calibrated Multimodal Sentiment Recognition under Masked-Face and Masked-Speech Conditions** (Class-Balanced Evidential Multimodal Fusion `TMC` + `EF-TMC`, visible upper-face micro-expressions, and real Whisper muffled-speech ASR-aware training).

## Key Results (5-Seed Mean ± Std, `N = 3,126` Held-Out MOSEI + MELD Test Clips)

| Condition | `M6_Softmax_XModal` Acc-2 / UAR (ECE) | `TMC_Evidential` Acc-2 / UAR (ECE) | **`ENS_EVIDENTIAL_HYBRID`** Acc-2 / UAR (ECE) |
|---|---:|---:|---:|
| Clean `AVT` | 0.8386 / 0.8342 (0.072) | 0.8349 / 0.8346 (0.038) | **0.8429 / 0.8437 (0.015)** |
| Masked `S1` Surgical (Oracle Text) | 0.8308 / 0.8277 (0.077) | 0.8331 / 0.8329 (0.038) | **0.8363 / 0.8353 (0.019)** |
| Masked `S3` N95 (Oracle Text) | 0.8289 / 0.8267 (0.079) | 0.8319 / 0.8311 (0.037) | **0.8350 / 0.8335 (0.021)** |
| **Real PhysicalMask `S1` (31% WER)** *(ASR-aware)* | 0.8081 / 0.8028 (0.081) | 0.8063 / 0.8051 (**0.020**) | **0.8109±.001 / 0.8096 (0.028)** |
| **Real NoisyMask 5 dB (47% WER)** *(ASR-aware)* | 0.7669 / 0.7574 (0.107) | 0.7631 / 0.7588 (**0.021**) | **0.7715±.002 / 0.7658 (0.056)** |
| `AV_NoText_S1` (Muffled + Masked) | 0.6472 / 0.6380 (0.079) | 0.6591 / 0.6608 (0.020) | **0.6646 / 0.6608 (0.019)** |
| `V_Only_S1` (Masked Face Only) | 0.6163 / 0.6026 (0.088) | 0.6272 / 0.6054 (0.032) | **0.6351±.007 / 0.6201 (0.024)** |

- **Zero-Shot Cross-Dataset CMU-MOSI (`N = 656`, 0 MOSI train):** `81.40%` (`S1`/`S3`) and `82.01%` (`Dark`), surpassing in-domain trained `MULT` (`79.01%`).
- **Unseen OOD Text Noise ($\sigma = 3.0$):** Statistically significant win over `M6_Softmax` ($\Delta\text{UAR} = +0.0087$, 95% CI `[+0.0009, +0.0163]`, `p = 0.032`) with selective monotonic epistemic uncertainty.

## Repository Structure

```text
.
├── research/
│   ├── PAPER_DRAFT.md           # Lean, defense-proof manuscript (Markdown)
│   ├── paper/                   # IEEE two-column LaTeX (main.tex + references.bib)
│   ├── figures/                 # 6 publication-ready 300-DPI figures (fig0..fig5)
│   ├── findings/                # Key findings, literature synthesis, risks & pitfalls
│   ├── results/                 # Consolidated tables, ablations, & analysis CSV/MD reports
│   ├── experiments/             # Protocol, experiment registry, & roadmap
│   └── datasets/                # Dataset overview & split audit
├── experiments/
│   ├── *.py, *.sh               # Feature extraction, Evidential fusion, Whisper ASR & evaluation scripts
│   └── results/                 # Full measured Markdown/JSON experiment reports
├── scripts/                     # Data preparation, masking, & Phase 1 baseline scripts
├── src/                         # Core model & utility modules
├── configs/                     # Experiment configuration files
├── results/                     # Phase 1 official-split baseline reports (REPORT.md + metrics)
└── requirements.txt             # Python dependencies
```

## Data Access Notice

Raw video/audio datasets (`CMU-MOSEI`, `MELD`, `CMU-MOSI`, `MER2024`, `RAVDESS`, `MSP-Face`) and pre-extracted binary feature caches (`.npz`/`.pt`) are **not redistributed** in this repository due to dataset licenses and repository size limits. Obtain the original corpora from their respective official sources and follow `research/experiments/registry.md` to regenerate features and reproduce all experiments.
