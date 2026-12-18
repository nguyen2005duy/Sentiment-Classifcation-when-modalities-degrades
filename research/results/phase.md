# Randomizing the phase of the background speech

The surrogate preserves the interference magnitude spectrum, with maximum relative error 3.8e-08 across 384 examples. Each example uses the same foreground signal, 5 dB SNR, face overlay and unperturbed transcript. White noise uses the first draw only. The comparison is exploratory. [Protocol](../experiments/phase_protocol.md).

The fraction measures mean movement along the fitted acoustic direction between white noise and the surrogate, divided by mean movement between white noise and competing speech. It is a ratio of signed projected distances. The direction sign cancels. A value near 100% indicates similar average projections for the surrogate and competing speech. Prediction shifts are class-balanced percentage points from the paired baseline. Intervals resample sources and seeds for predictions, and sources for the geometry.

| Corpus | Fraction [95% interval] | Surrogate minus white | Speech minus surrogate | Speech minus white |
|---|---:|---:|---:|---:|
| CMU-MOSEI | 33.0% [30.2, 35.8] | +3.75 [+1.64, +6.61] | +1.42 [-0.81, +3.96] | +5.17 [+2.20, +8.89] |
| MELD | 35.6% [30.0, 41.4] | +3.35 [+1.31, +5.70] | +3.88 [+0.50, +7.47] | +7.22 [+4.11, +10.70] |
| CMU-MOSI | 33.5% [28.9, 38.2] | +3.19 [+1.14, +5.82] | +1.35 [-0.91, +3.85] | +4.54 [+2.20, +7.41] |

Phase randomization alters temporal structure and higher-order statistics. This control alone cannot isolate the effect of words or intelligibility. [Per-run metrics](phase_metrics.csv) · [Effects](phase_effects.csv) · [Waveform audit](phase_audit.csv)
