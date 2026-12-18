# Corrected masked-sentiment benchmark

Seeds [42, 43, 44]. Width 64. Epochs 12. Batch 256.

CMU-MOSEI supplies the fit, group-held-out calibration and validation splits. MELD is external transfer.
All face masks and filtering are simulated. S3 and dark-cloth face views are held out from fitting.
Vision uses the full-face cache for the specified view. The audio branch uses HuBERT from the named condition.
Whisper runs on filtered speech. The 5 dB condition changes the Whisper input only in this cached benchmark.
There is no Whisper-on-original-audio control in this cache. Reference versus Whisper comparisons include ordinary ASR errors.
The HuBERT and Whisper caches use the same filtering recipe with maximum lengths of 10 and 12 seconds, respectively.
Temperature is fit using only source groups held out from the official training split.

Split counts `{'fit': {np.str_('CMU-MOSEI'): 6478}, 'calibration': {np.str_('CMU-MOSEI'): 1182}, 'validation': {np.str_('CMU-MOSEI'): 813}, 'test': {np.str_('MELD'): 989, np.str_('CMU-MOSEI'): 2137}}`.
Cached Whisper WER `{'filtered': 0.3100070357322693, 'filtered_plus_5dB': 0.46922191977500916}`.

## Pooled (3126 test clips)

| Condition | Model | Acc-2 | UAR ± seed SD | Macro-F1 | ECE | NLL | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Reference clean | Softmax | 0.842 | 0.834 ± 0.006 | 0.834 | 0.065 | 0.405 | 0.119 |
| Vision only degraded | Softmax | 0.835 | 0.829 ± 0.006 | 0.827 | 0.066 | 0.418 | 0.124 |
| Audio only filtered | Softmax | 0.843 | 0.834 ± 0.006 | 0.834 | 0.064 | 0.399 | 0.118 |
| Filtered Whisper only | Softmax | 0.814 | 0.806 ± 0.004 | 0.805 | 0.082 | 0.466 | 0.139 |
| Filtered audio + Whisper | Softmax | 0.815 | 0.807 ± 0.004 | 0.805 | 0.082 | 0.461 | 0.138 |
| Filtered audio + Whisper + S1 | Softmax | 0.803 | 0.798 ± 0.002 | 0.795 | 0.086 | 0.482 | 0.144 |
| Filtered audio + Whisper + S3 | Softmax | 0.798 | 0.797 ± 0.005 | 0.791 | 0.089 | 0.494 | 0.148 |
| Filtered audio + Whisper + dark cloth | Softmax | 0.805 | 0.801 ± 0.003 | 0.797 | 0.084 | 0.482 | 0.145 |
| S1 + filtered audio + 5 dB Whisper only | Softmax | 0.768 | 0.758 ± 0.005 | 0.757 | 0.108 | 0.578 | 0.172 |
| S1 + filtered audio, text absent | Softmax | 0.670 | 0.664 ± 0.007 | 0.659 | 0.061 | 0.625 | 0.215 |
| S1 face only | Softmax | 0.641 | 0.635 ± 0.027 | 0.625 | 0.038 | 0.650 | 0.228 |
| Filtered audio + Whisper, face absent | Softmax | 0.796 | 0.787 ± 0.004 | 0.786 | 0.089 | 0.493 | 0.148 |
| Reference clean | TMC | 0.841 | 0.833 ± 0.005 | 0.833 | 0.009 | 0.371 | 0.116 |
| Vision only degraded | TMC | 0.836 | 0.829 ± 0.006 | 0.828 | 0.015 | 0.384 | 0.120 |
| Audio only filtered | TMC | 0.841 | 0.833 ± 0.004 | 0.832 | 0.013 | 0.369 | 0.116 |
| Filtered Whisper only | TMC | 0.816 | 0.808 ± 0.002 | 0.807 | 0.018 | 0.409 | 0.131 |
| Filtered audio + Whisper | TMC | 0.814 | 0.806 ± 0.001 | 0.804 | 0.025 | 0.408 | 0.131 |
| Filtered audio + Whisper + S1 | TMC | 0.805 | 0.800 ± 0.002 | 0.797 | 0.022 | 0.426 | 0.137 |
| Filtered audio + Whisper + S3 | TMC | 0.802 | 0.801 ± 0.003 | 0.795 | 0.019 | 0.440 | 0.141 |
| Filtered audio + Whisper + dark cloth | TMC | 0.804 | 0.800 ± 0.003 | 0.796 | 0.021 | 0.430 | 0.138 |
| S1 + filtered audio + 5 dB Whisper only | TMC | 0.767 | 0.759 ± 0.002 | 0.756 | 0.047 | 0.490 | 0.161 |
| S1 + filtered audio, text absent | TMC | 0.682 | 0.684 ± 0.003 | 0.675 | 0.011 | 0.597 | 0.205 |
| S1 face only | TMC | 0.655 | 0.654 ± 0.006 | 0.647 | 0.051 | 0.631 | 0.220 |
| Filtered audio + Whisper, face absent | TMC | 0.799 | 0.791 ± 0.002 | 0.790 | 0.038 | 0.437 | 0.141 |
| Reference clean | EF-TMC | 0.840 | 0.831 ± 0.004 | 0.831 | 0.055 | 0.384 | 0.120 |
| Vision only degraded | EF-TMC | 0.831 | 0.824 ± 0.002 | 0.822 | 0.061 | 0.401 | 0.126 |
| Audio only filtered | EF-TMC | 0.839 | 0.830 ± 0.004 | 0.831 | 0.054 | 0.382 | 0.119 |
| Filtered Whisper only | EF-TMC | 0.812 | 0.803 ± 0.005 | 0.802 | 0.074 | 0.436 | 0.139 |
| Filtered audio + Whisper | EF-TMC | 0.812 | 0.804 ± 0.005 | 0.803 | 0.073 | 0.433 | 0.138 |
| Filtered audio + Whisper + S1 | EF-TMC | 0.804 | 0.798 ± 0.003 | 0.795 | 0.080 | 0.454 | 0.145 |
| Filtered audio + Whisper + S3 | EF-TMC | 0.803 | 0.801 ± 0.002 | 0.796 | 0.082 | 0.464 | 0.148 |
| Filtered audio + Whisper + dark cloth | EF-TMC | 0.803 | 0.798 ± 0.001 | 0.795 | 0.080 | 0.456 | 0.146 |
| S1 + filtered audio + 5 dB Whisper only | EF-TMC | 0.766 | 0.756 ± 0.006 | 0.754 | 0.109 | 0.537 | 0.173 |
| S1 + filtered audio, text absent | EF-TMC | 0.666 | 0.665 ± 0.012 | 0.658 | 0.089 | 0.631 | 0.218 |
| S1 face only | EF-TMC | 0.618 | 0.646 ± 0.019 | 0.616 | 0.064 | 0.675 | 0.239 |
| Filtered audio + Whisper, face absent | EF-TMC | 0.797 | 0.788 ± 0.002 | 0.787 | 0.082 | 0.466 | 0.149 |
| Reference clean | Temperature-scaled softmax | 0.842 | 0.834 ± 0.006 | 0.834 | 0.016 | 0.361 | 0.113 |
| Vision only degraded | Temperature-scaled softmax | 0.835 | 0.829 ± 0.006 | 0.827 | 0.016 | 0.375 | 0.118 |
| Audio only filtered | Temperature-scaled softmax | 0.843 | 0.834 ± 0.006 | 0.834 | 0.014 | 0.358 | 0.112 |
| Filtered Whisper only | Temperature-scaled softmax | 0.814 | 0.806 ± 0.004 | 0.805 | 0.032 | 0.408 | 0.131 |
| Filtered audio + Whisper | Temperature-scaled softmax | 0.815 | 0.807 ± 0.004 | 0.805 | 0.032 | 0.405 | 0.130 |
| Filtered audio + Whisper + S1 | Temperature-scaled softmax | 0.803 | 0.798 ± 0.002 | 0.795 | 0.033 | 0.423 | 0.136 |
| Filtered audio + Whisper + S3 | Temperature-scaled softmax | 0.798 | 0.797 ± 0.005 | 0.791 | 0.035 | 0.433 | 0.139 |
| Filtered audio + Whisper + dark cloth | Temperature-scaled softmax | 0.805 | 0.801 ± 0.003 | 0.797 | 0.031 | 0.425 | 0.137 |
| S1 + filtered audio + 5 dB Whisper only | Temperature-scaled softmax | 0.768 | 0.758 ± 0.005 | 0.757 | 0.053 | 0.496 | 0.162 |
| S1 + filtered audio, text absent | Temperature-scaled softmax | 0.670 | 0.664 ± 0.007 | 0.659 | 0.009 | 0.607 | 0.210 |
| S1 face only | Temperature-scaled softmax | 0.641 | 0.635 ± 0.027 | 0.625 | 0.054 | 0.650 | 0.229 |
| Filtered audio + Whisper, face absent | Temperature-scaled softmax | 0.796 | 0.787 ± 0.004 | 0.786 | 0.037 | 0.432 | 0.139 |
| Reference clean | Evidential hybrid | 0.844 | 0.836 ± 0.005 | 0.836 | 0.025 | 0.364 | 0.114 |
| Vision only degraded | Evidential hybrid | 0.835 | 0.830 ± 0.002 | 0.827 | 0.033 | 0.380 | 0.119 |
| Audio only filtered | Evidential hybrid | 0.844 | 0.836 ± 0.008 | 0.835 | 0.026 | 0.362 | 0.113 |
| Filtered Whisper only | Evidential hybrid | 0.815 | 0.807 ± 0.003 | 0.806 | 0.045 | 0.410 | 0.131 |
| Filtered audio + Whisper | Evidential hybrid | 0.816 | 0.808 ± 0.003 | 0.807 | 0.044 | 0.408 | 0.131 |
| Filtered audio + Whisper + S1 | Evidential hybrid | 0.806 | 0.801 ± 0.003 | 0.797 | 0.052 | 0.429 | 0.138 |
| Filtered audio + Whisper + S3 | Evidential hybrid | 0.802 | 0.801 ± 0.004 | 0.795 | 0.052 | 0.441 | 0.141 |
| Filtered audio + Whisper + dark cloth | Evidential hybrid | 0.806 | 0.801 ± 0.002 | 0.797 | 0.051 | 0.432 | 0.138 |
| S1 + filtered audio + 5 dB Whisper only | Evidential hybrid | 0.767 | 0.758 ± 0.004 | 0.756 | 0.079 | 0.503 | 0.164 |
| S1 + filtered audio, text absent | Evidential hybrid | 0.675 | 0.674 ± 0.008 | 0.666 | 0.038 | 0.603 | 0.208 |
| S1 face only | Evidential hybrid | 0.645 | 0.659 ± 0.005 | 0.642 | 0.022 | 0.641 | 0.225 |
| Filtered audio + Whisper, face absent | Evidential hybrid | 0.798 | 0.790 ± 0.002 | 0.788 | 0.056 | 0.441 | 0.142 |

| Model | S1 filtered-ASR UAR minus reference in points (95% CI) |
|---|---:|
| Softmax | -3.62 [-4.94, -2.29] |
| TMC | -3.28 [-4.59, -1.96] |
| EF-TMC | -3.26 [-4.58, -2.01] |
| Temperature-scaled softmax | -3.62 [-4.94, -2.29] |
| Evidential hybrid | -3.55 [-4.88, -2.26] |

## CMU-MOSEI (2137 test clips)

| Condition | Model | Acc-2 | UAR ± seed SD | Macro-F1 | ECE | NLL | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Reference clean | Softmax | 0.883 | 0.874 ± 0.005 | 0.860 | 0.044 | 0.303 | 0.089 |
| Vision only degraded | Softmax | 0.877 | 0.870 ± 0.004 | 0.854 | 0.042 | 0.315 | 0.092 |
| Audio only filtered | Softmax | 0.884 | 0.872 ± 0.008 | 0.860 | 0.042 | 0.297 | 0.087 |
| Filtered Whisper only | Softmax | 0.861 | 0.846 ± 0.008 | 0.833 | 0.058 | 0.358 | 0.104 |
| Filtered audio + Whisper | Softmax | 0.863 | 0.846 ± 0.008 | 0.835 | 0.058 | 0.352 | 0.104 |
| Filtered audio + Whisper + S1 | Softmax | 0.855 | 0.841 ± 0.004 | 0.827 | 0.057 | 0.367 | 0.108 |
| Filtered audio + Whisper + S3 | Softmax | 0.846 | 0.841 ± 0.001 | 0.820 | 0.062 | 0.385 | 0.114 |
| Filtered audio + Whisper + dark cloth | Softmax | 0.856 | 0.841 ± 0.004 | 0.827 | 0.055 | 0.369 | 0.109 |
| S1 + filtered audio + 5 dB Whisper only | Softmax | 0.821 | 0.794 ± 0.001 | 0.784 | 0.078 | 0.471 | 0.137 |
| S1 + filtered audio, text absent | Softmax | 0.732 | 0.703 ± 0.006 | 0.688 | 0.036 | 0.560 | 0.186 |
| S1 face only | Softmax | 0.678 | 0.636 ± 0.028 | 0.620 | 0.058 | 0.627 | 0.217 |
| Filtered audio + Whisper, face absent | Softmax | 0.850 | 0.836 ± 0.002 | 0.821 | 0.060 | 0.375 | 0.110 |
| Reference clean | TMC | 0.881 | 0.871 ± 0.005 | 0.857 | 0.026 | 0.299 | 0.089 |
| Vision only degraded | TMC | 0.876 | 0.867 ± 0.005 | 0.851 | 0.026 | 0.311 | 0.093 |
| Audio only filtered | TMC | 0.881 | 0.873 ± 0.005 | 0.858 | 0.026 | 0.299 | 0.089 |
| Filtered Whisper only | TMC | 0.863 | 0.847 ± 0.004 | 0.835 | 0.015 | 0.332 | 0.102 |
| Filtered audio + Whisper | TMC | 0.862 | 0.847 ± 0.005 | 0.834 | 0.017 | 0.331 | 0.102 |
| Filtered audio + Whisper + S1 | TMC | 0.855 | 0.842 ± 0.004 | 0.827 | 0.014 | 0.347 | 0.106 |
| Filtered audio + Whisper + S3 | TMC | 0.849 | 0.845 ± 0.001 | 0.823 | 0.013 | 0.366 | 0.113 |
| Filtered audio + Whisper + dark cloth | TMC | 0.852 | 0.839 ± 0.003 | 0.824 | 0.010 | 0.353 | 0.108 |
| S1 + filtered audio + 5 dB Whisper only | TMC | 0.818 | 0.796 ± 0.000 | 0.783 | 0.025 | 0.411 | 0.130 |
| S1 + filtered audio, text absent | TMC | 0.742 | 0.718 ± 0.002 | 0.700 | 0.043 | 0.548 | 0.183 |
| S1 face only | TMC | 0.691 | 0.648 ± 0.008 | 0.637 | 0.074 | 0.608 | 0.209 |
| Filtered audio + Whisper, face absent | TMC | 0.845 | 0.831 ± 0.001 | 0.816 | 0.028 | 0.355 | 0.109 |
| Reference clean | EF-TMC | 0.879 | 0.870 ± 0.006 | 0.855 | 0.035 | 0.301 | 0.091 |
| Vision only degraded | EF-TMC | 0.872 | 0.865 ± 0.005 | 0.848 | 0.037 | 0.313 | 0.095 |
| Audio only filtered | EF-TMC | 0.880 | 0.870 ± 0.005 | 0.856 | 0.031 | 0.297 | 0.090 |
| Filtered Whisper only | EF-TMC | 0.859 | 0.844 ± 0.003 | 0.831 | 0.045 | 0.344 | 0.106 |
| Filtered audio + Whisper | EF-TMC | 0.861 | 0.845 ± 0.006 | 0.833 | 0.042 | 0.340 | 0.104 |
| Filtered audio + Whisper + S1 | EF-TMC | 0.855 | 0.840 ± 0.005 | 0.826 | 0.047 | 0.354 | 0.109 |
| Filtered audio + Whisper + S3 | EF-TMC | 0.852 | 0.846 ± 0.002 | 0.825 | 0.050 | 0.367 | 0.114 |
| Filtered audio + Whisper + dark cloth | EF-TMC | 0.853 | 0.838 ± 0.002 | 0.824 | 0.048 | 0.357 | 0.110 |
| S1 + filtered audio + 5 dB Whisper only | EF-TMC | 0.816 | 0.791 ± 0.003 | 0.779 | 0.078 | 0.442 | 0.139 |
| S1 + filtered audio, text absent | EF-TMC | 0.721 | 0.699 ± 0.004 | 0.680 | 0.056 | 0.563 | 0.189 |
| S1 face only | EF-TMC | 0.630 | 0.644 ± 0.018 | 0.604 | 0.066 | 0.665 | 0.235 |
| Filtered audio + Whisper, face absent | EF-TMC | 0.848 | 0.836 ± 0.002 | 0.820 | 0.052 | 0.365 | 0.113 |
| Reference clean | Temperature-scaled softmax | 0.883 | 0.874 ± 0.005 | 0.860 | 0.016 | 0.281 | 0.085 |
| Vision only degraded | Temperature-scaled softmax | 0.877 | 0.870 ± 0.004 | 0.854 | 0.015 | 0.295 | 0.089 |
| Audio only filtered | Temperature-scaled softmax | 0.884 | 0.872 ± 0.008 | 0.860 | 0.016 | 0.279 | 0.085 |
| Filtered Whisper only | Temperature-scaled softmax | 0.861 | 0.846 ± 0.008 | 0.833 | 0.014 | 0.321 | 0.100 |
| Filtered audio + Whisper | Temperature-scaled softmax | 0.863 | 0.846 ± 0.008 | 0.835 | 0.014 | 0.318 | 0.099 |
| Filtered audio + Whisper + S1 | Temperature-scaled softmax | 0.855 | 0.841 ± 0.004 | 0.827 | 0.014 | 0.333 | 0.103 |
| Filtered audio + Whisper + S3 | Temperature-scaled softmax | 0.846 | 0.841 ± 0.001 | 0.820 | 0.014 | 0.348 | 0.109 |
| Filtered audio + Whisper + dark cloth | Temperature-scaled softmax | 0.856 | 0.841 ± 0.004 | 0.827 | 0.012 | 0.336 | 0.104 |
| S1 + filtered audio + 5 dB Whisper only | Temperature-scaled softmax | 0.821 | 0.794 ± 0.001 | 0.784 | 0.028 | 0.411 | 0.130 |
| S1 + filtered audio, text absent | Temperature-scaled softmax | 0.732 | 0.703 ± 0.006 | 0.688 | 0.046 | 0.557 | 0.187 |
| S1 face only | Temperature-scaled softmax | 0.678 | 0.636 ± 0.028 | 0.620 | 0.084 | 0.632 | 0.220 |
| Filtered audio + Whisper, face absent | Temperature-scaled softmax | 0.850 | 0.836 ± 0.002 | 0.821 | 0.016 | 0.339 | 0.105 |
| Reference clean | Evidential hybrid | 0.884 | 0.874 ± 0.007 | 0.860 | 0.020 | 0.286 | 0.086 |
| Vision only degraded | Evidential hybrid | 0.876 | 0.869 ± 0.002 | 0.852 | 0.022 | 0.299 | 0.090 |
| Audio only filtered | Evidential hybrid | 0.884 | 0.873 ± 0.007 | 0.860 | 0.022 | 0.284 | 0.085 |
| Filtered Whisper only | Evidential hybrid | 0.862 | 0.846 ± 0.005 | 0.834 | 0.021 | 0.325 | 0.100 |
| Filtered audio + Whisper | Evidential hybrid | 0.864 | 0.848 ± 0.002 | 0.836 | 0.022 | 0.322 | 0.099 |
| Filtered audio + Whisper + S1 | Evidential hybrid | 0.856 | 0.842 ± 0.001 | 0.828 | 0.024 | 0.339 | 0.104 |
| Filtered audio + Whisper + S3 | Evidential hybrid | 0.850 | 0.845 ± 0.003 | 0.824 | 0.027 | 0.355 | 0.110 |
| Filtered audio + Whisper + dark cloth | Evidential hybrid | 0.856 | 0.841 ± 0.000 | 0.827 | 0.023 | 0.343 | 0.106 |
| S1 + filtered audio + 5 dB Whisper only | Evidential hybrid | 0.818 | 0.792 ± 0.004 | 0.781 | 0.050 | 0.415 | 0.132 |
| S1 + filtered audio, text absent | Evidential hybrid | 0.732 | 0.708 ± 0.004 | 0.690 | 0.015 | 0.545 | 0.182 |
| S1 face only | Evidential hybrid | 0.674 | 0.660 ± 0.002 | 0.635 | 0.036 | 0.623 | 0.216 |
| Filtered audio + Whisper, face absent | Evidential hybrid | 0.849 | 0.838 ± 0.001 | 0.821 | 0.035 | 0.348 | 0.108 |

| Model | S1 filtered-ASR UAR minus reference in points (95% CI) |
|---|---:|
| Softmax | -3.30 [-4.97, -1.69] |
| TMC | -2.87 [-4.51, -1.27] |
| EF-TMC | -3.01 [-4.58, -1.50] |
| Temperature-scaled softmax | -3.30 [-4.97, -1.69] |
| Evidential hybrid | -3.26 [-4.99, -1.68] |

## MELD (989 test clips)

| Condition | Model | Acc-2 | UAR ± seed SD | Macro-F1 | ECE | NLL | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Reference clean | Softmax | 0.754 | 0.757 ± 0.010 | 0.747 | 0.113 | 0.627 | 0.184 |
| Vision only degraded | Softmax | 0.742 | 0.739 ± 0.005 | 0.732 | 0.123 | 0.643 | 0.193 |
| Audio only filtered | Softmax | 0.754 | 0.756 ± 0.014 | 0.747 | 0.114 | 0.618 | 0.184 |
| Filtered Whisper only | Softmax | 0.711 | 0.703 ± 0.004 | 0.699 | 0.137 | 0.699 | 0.212 |
| Filtered audio + Whisper | Softmax | 0.710 | 0.703 ± 0.002 | 0.699 | 0.138 | 0.694 | 0.213 |
| Filtered audio + Whisper + S1 | Softmax | 0.692 | 0.677 ± 0.002 | 0.675 | 0.149 | 0.730 | 0.223 |
| Filtered audio + Whisper + S3 | Softmax | 0.694 | 0.674 ± 0.003 | 0.675 | 0.149 | 0.731 | 0.222 |
| Filtered audio + Whisper + dark cloth | Softmax | 0.696 | 0.675 ± 0.004 | 0.675 | 0.151 | 0.726 | 0.223 |
| S1 + filtered audio + 5 dB Whisper only | Softmax | 0.655 | 0.642 ± 0.007 | 0.639 | 0.174 | 0.810 | 0.249 |
| S1 + filtered audio, text absent | Softmax | 0.535 | 0.503 ± 0.010 | 0.502 | 0.147 | 0.765 | 0.277 |
| S1 face only | Softmax | 0.560 | 0.524 ± 0.002 | 0.513 | 0.055 | 0.699 | 0.251 |
| Filtered audio + Whisper, face absent | Softmax | 0.679 | 0.674 ± 0.008 | 0.668 | 0.154 | 0.748 | 0.229 |
| Reference clean | TMC | 0.756 | 0.759 ± 0.006 | 0.749 | 0.036 | 0.525 | 0.173 |
| Vision only degraded | TMC | 0.749 | 0.746 ± 0.005 | 0.740 | 0.040 | 0.542 | 0.179 |
| Audio only filtered | TMC | 0.753 | 0.754 ± 0.012 | 0.745 | 0.043 | 0.520 | 0.172 |
| Filtered Whisper only | TMC | 0.713 | 0.704 ± 0.003 | 0.700 | 0.069 | 0.575 | 0.195 |
| Filtered audio + Whisper | TMC | 0.709 | 0.702 ± 0.009 | 0.697 | 0.072 | 0.573 | 0.195 |
| Filtered audio + Whisper + S1 | TMC | 0.698 | 0.683 ± 0.003 | 0.681 | 0.079 | 0.598 | 0.202 |
| Filtered audio + Whisper + S3 | TMC | 0.700 | 0.681 ± 0.002 | 0.681 | 0.079 | 0.599 | 0.202 |
| Filtered audio + Whisper + dark cloth | TMC | 0.699 | 0.680 ± 0.003 | 0.680 | 0.081 | 0.596 | 0.201 |
| S1 + filtered audio + 5 dB Whisper only | TMC | 0.657 | 0.645 ± 0.004 | 0.642 | 0.112 | 0.663 | 0.228 |
| S1 + filtered audio, text absent | TMC | 0.554 | 0.501 ± 0.006 | 0.495 | 0.073 | 0.702 | 0.253 |
| S1 face only | TMC | 0.579 | 0.529 ± 0.005 | 0.524 | 0.025 | 0.682 | 0.244 |
| Filtered audio + Whisper, face absent | TMC | 0.700 | 0.696 ± 0.009 | 0.690 | 0.086 | 0.613 | 0.209 |
| Reference clean | EF-TMC | 0.755 | 0.760 ± 0.010 | 0.748 | 0.107 | 0.563 | 0.182 |
| Vision only degraded | EF-TMC | 0.741 | 0.740 ± 0.004 | 0.733 | 0.117 | 0.591 | 0.192 |
| Audio only filtered | EF-TMC | 0.751 | 0.756 ± 0.011 | 0.745 | 0.110 | 0.564 | 0.183 |
| Filtered Whisper only | EF-TMC | 0.709 | 0.704 ± 0.009 | 0.698 | 0.137 | 0.635 | 0.210 |
| Filtered audio + Whisper | EF-TMC | 0.706 | 0.701 ± 0.002 | 0.695 | 0.140 | 0.636 | 0.210 |
| Filtered audio + Whisper + S1 | EF-TMC | 0.695 | 0.681 ± 0.007 | 0.679 | 0.149 | 0.670 | 0.222 |
| Filtered audio + Whisper + S3 | EF-TMC | 0.699 | 0.681 ± 0.005 | 0.681 | 0.152 | 0.672 | 0.222 |
| Filtered audio + Whisper + dark cloth | EF-TMC | 0.695 | 0.678 ± 0.005 | 0.678 | 0.153 | 0.672 | 0.222 |
| S1 + filtered audio + 5 dB Whisper only | EF-TMC | 0.658 | 0.647 ± 0.006 | 0.643 | 0.179 | 0.741 | 0.247 |
| S1 + filtered audio, text absent | EF-TMC | 0.547 | 0.506 ± 0.003 | 0.502 | 0.161 | 0.777 | 0.281 |
| S1 face only | EF-TMC | 0.592 | 0.507 ± 0.006 | 0.469 | 0.086 | 0.696 | 0.248 |
| Filtered audio + Whisper, face absent | EF-TMC | 0.687 | 0.687 ± 0.007 | 0.678 | 0.150 | 0.685 | 0.227 |
| Reference clean | Temperature-scaled softmax | 0.754 | 0.757 ± 0.010 | 0.747 | 0.058 | 0.535 | 0.173 |
| Vision only degraded | Temperature-scaled softmax | 0.742 | 0.739 ± 0.005 | 0.732 | 0.061 | 0.549 | 0.180 |
| Audio only filtered | Temperature-scaled softmax | 0.754 | 0.756 ± 0.014 | 0.747 | 0.059 | 0.530 | 0.173 |
| Filtered Whisper only | Temperature-scaled softmax | 0.711 | 0.703 ± 0.004 | 0.699 | 0.077 | 0.594 | 0.198 |
| Filtered audio + Whisper | Temperature-scaled softmax | 0.710 | 0.703 ± 0.002 | 0.699 | 0.077 | 0.592 | 0.198 |
| Filtered audio + Whisper + S1 | Temperature-scaled softmax | 0.692 | 0.677 ± 0.002 | 0.675 | 0.089 | 0.619 | 0.207 |
| Filtered audio + Whisper + S3 | Temperature-scaled softmax | 0.694 | 0.674 ± 0.003 | 0.675 | 0.089 | 0.618 | 0.206 |
| Filtered audio + Whisper + dark cloth | Temperature-scaled softmax | 0.696 | 0.675 ± 0.004 | 0.675 | 0.090 | 0.617 | 0.207 |
| S1 + filtered audio + 5 dB Whisper only | Temperature-scaled softmax | 0.655 | 0.642 ± 0.007 | 0.639 | 0.112 | 0.678 | 0.230 |
| S1 + filtered audio, text absent | Temperature-scaled softmax | 0.535 | 0.503 ± 0.010 | 0.502 | 0.093 | 0.716 | 0.260 |
| S1 face only | Temperature-scaled softmax | 0.560 | 0.524 ± 0.002 | 0.513 | 0.027 | 0.687 | 0.247 |
| Filtered audio + Whisper, face absent | Temperature-scaled softmax | 0.679 | 0.674 ± 0.008 | 0.668 | 0.095 | 0.632 | 0.212 |
| Reference clean | Evidential hybrid | 0.760 | 0.763 ± 0.010 | 0.753 | 0.069 | 0.533 | 0.173 |
| Vision only degraded | Evidential hybrid | 0.747 | 0.745 ± 0.003 | 0.738 | 0.083 | 0.555 | 0.182 |
| Audio only filtered | Evidential hybrid | 0.757 | 0.759 ± 0.009 | 0.749 | 0.071 | 0.531 | 0.173 |
| Filtered Whisper only | Evidential hybrid | 0.714 | 0.706 ± 0.003 | 0.702 | 0.098 | 0.594 | 0.199 |
| Filtered audio + Whisper | Evidential hybrid | 0.714 | 0.707 ± 0.005 | 0.702 | 0.099 | 0.593 | 0.199 |
| Filtered audio + Whisper + S1 | Evidential hybrid | 0.697 | 0.681 ± 0.009 | 0.680 | 0.112 | 0.625 | 0.209 |
| Filtered audio + Whisper + S3 | Evidential hybrid | 0.698 | 0.679 ± 0.007 | 0.679 | 0.113 | 0.626 | 0.209 |
| Filtered audio + Whisper + dark cloth | Evidential hybrid | 0.697 | 0.678 ± 0.002 | 0.678 | 0.115 | 0.625 | 0.209 |
| S1 + filtered audio + 5 dB Whisper only | Evidential hybrid | 0.659 | 0.645 ± 0.005 | 0.643 | 0.141 | 0.694 | 0.235 |
| S1 + filtered audio, text absent | Evidential hybrid | 0.550 | 0.507 ± 0.010 | 0.504 | 0.111 | 0.728 | 0.264 |
| S1 face only | Evidential hybrid | 0.583 | 0.512 ± 0.009 | 0.494 | 0.033 | 0.679 | 0.242 |
| Filtered audio + Whisper, face absent | Evidential hybrid | 0.688 | 0.686 ± 0.006 | 0.678 | 0.118 | 0.641 | 0.215 |

| Model | S1 filtered-ASR UAR minus reference in points (95% CI) |
|---|---:|
| Softmax | -8.06 [-10.82, -5.27] |
| TMC | -7.60 [-10.33, -4.87] |
| EF-TMC | -7.88 [-10.53, -5.13] |
| Temperature-scaled softmax | -8.06 [-10.82, -5.27] |
| Evidential hybrid | -8.17 [-10.90, -5.36] |
