# Does the type of background noise change predicted sentiment?

At the same 5 dB signal-to-noise ratio, switching the direct acoustic input from white noise to a mixture of four source videos increased the frequency of positive sentiment predictions on all three corpora. The reference transcript here comes from unperturbed speech. The masked video, transcript and classifier stay fixed. We give equal weight to both true classes. This is a change in predictions, not a change in accuracy.

![Acoustic direction and paired controls](../figures/drift.png)

## Isolating a single acoustic direction

Compute the mean difference in HuBERT features between two noise types on 256 MOSEI training clips. Normalize the vector. The median cosine similarity over 200 half-splits by target video was 0.995. Each projected difference pointed in the same direction on all 384 evaluation clips. The training and evaluation mixtures drew background material from the same fit pool. All results are exploratory.

For a frozen model, swap only the component on this direction between each pair of features. The removal column is the residual shift when the competing-speech feature receives the white-noise component. The addition column starts from white noise and replaces its component with the competing-speech value. Both comparisons require two versions of the same utterance.

| Corpus | Original shift | After removal | Addition alone | Retrained shift |
|---|---:|---:|---:|---:|
| CMU-MOSEI | +5.29 [+2.32, +8.95] | +0.61 [-1.88, +3.13] | +4.79 [+2.41, +7.85] | +0.75 |
| MELD | +7.60 [+4.28, +11.36] | +2.39 [+0.64, +4.69] | +5.56 [+3.28, +8.37] | +3.33 |
| CMU-MOSI | +4.54 [+2.20, +7.41] | +0.02 [-1.37, +1.34] | +4.38 [+2.26, +6.88] | +0.11 |

## Single-input training comparison

Project the direction out of all acoustic features and retrain the paired model. The transform is absorbed into the first layer. No noise label or extra recording is needed at inference. Below, a negative change in the drift column represents a shift toward fewer positive predictions under competing speech relative to the baseline difference. A positive UAR change is better. Joint UAR averages both noise types with the same corrupted waveform entering HuBERT and Whisper. Clean scores use reference text and all available clean test clips.

| Corpus | Drift change | Joint UAR change | Clean UAR change |
|---|---:|---:|---:|
| CMU-MOSEI | -4.54 [-7.59, -2.24] | -0.37 [-1.62, +0.70] | +0.07 |
| MELD | -4.26 [-6.86, -2.07] | -0.18 [-1.32, +0.94] | -0.08 |
| CMU-MOSI | -4.43 [-7.66, -1.94] | -0.23 [-1.31, +0.78] | -0.37 |

The intervals resample source videos or dialogues and six training seeds 8,000 times, with both architectures retained. Each corpus contributes 128 examples for matched noise comparisons. The same observations motivated this intervention. Confidence intervals condition on the chosen mixtures and are unadjusted for multiple testing.

[Full controls](../results/drift_probe.md) · [Archive checks](../results/drift.md) · [Acoustic geometry](../results/drift_geometry.csv) · [Frozen intervention](../results/drift_frozen.csv) · [Class breakdown](../results/drift_probe_effects.csv) · [Protocol](../experiments/drift_protocol.md)
