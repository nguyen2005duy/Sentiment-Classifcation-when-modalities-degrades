# Can training on pairs prepare a model for three degraded inputs?

## Decision

Keep the original paired training recipe for now. The strongest result is a warning about interpreting small degradation gaps. Replacing randomly dropped text with unrelated transcripts reduced sensitivity to additional ASR noise, yet clean performance declined and absolute performance with noisy transcripts usually declined too.

## Matched exposure experiment

We fixed training at 12 epochs to prevent the held-out combination from affecting checkpoint selection. The reference scores can therefore differ from earlier development-selected runs. Training used MOSEI fit clips, with three seeds per arm and two architectures. The 2,137 MOSEI and 989 MELD test clips had been examined in earlier experiments. These are exploratory paired comparisons with 4,000 source-group bootstrap draws.

Both training arms assigned visual, audio and transcript degradation to 66.67%, 66.67% and 66.66% of second views respectively. Counts matched per epoch. After shared modality dropout the fraction of second views with all three changes active was 0% for pairs and 27.02% for mixed training. No model saw the target triple during pair-only training or checkpoint selection. Individual modalities, their feature encoders and their degradation types were familiar.

| Model and test corpus | Pair-only minus mixed UAR on triple (points, 95% interval) | Above −0.5 lower-bound criterion |
|---|---:|---|
| TMC on MOSEI | −0.16 [−0.36, +0.01] | Yes |
| TMC on MELD | +0.14 [−0.19, +0.51] | Yes |
| Softmax on MOSEI | +0.19 [−0.05, +0.45] | Yes |
| Softmax on MELD | −0.45 [−0.92, −0.02] | No |

The 0.5-point tolerance was an exploratory choice made before inspecting this comparison. We cannot safely conclude that training on triples is dispensable across architectures. Matching marginal rates does not match every aspect of training. Pair-only and mixed also differ in the distribution of the number of degraded modalities in an example.

## What helps when transcripts get noisier?

The dropout ablation crossed modality dropout with training on clean repeats versus clean and triple views. With noisy transcripts, the mean dropout effect on MOSEI was +0.75 points for TMC and +0.56 for Softmax. The same comparison on MELD gave −0.05 and −0.15 points, with both intervals spanning zero. The effect did not clearly transfer.

The separate swap experiment used a random training clip's text instead of hiding text on the same 25% dropout draws. Audio and video dropout were unchanged. The table compares swap with full paired training. Noise sensitivity is the loss from substituting noisier ASR for standard ASR under the same three mask styles and filtered audio. Positive reductions mean a smaller loss. All entries are UAR points.

| Model and corpus | Clean change | Change with noisy ASR | Reduction in noise sensitivity (95% interval) |
|---|---:|---:|---:|
| TMC on MOSEI | −1.66 | +0.45 | +1.70 [+0.87, +2.55] |
| TMC on MELD | −1.09 | −0.61 | +1.56 [+0.31, +2.81] |
| Softmax on MOSEI | −2.20 | −0.59 | +1.30 [+0.59, +2.01] |
| Softmax on MELD | −2.23 | −1.22 | +1.01 [+0.01, +1.94] |

The smaller gap partly reflects worse standard-transcript performance. Gross mismatches may encourage the model to ignore useful text. This mechanism is a hypothesis. The experiment changes the waveform used for ASR only. Direct acoustic noise entering the classifier requires a separate test.

## Research context and next hypothesis

[NAACL 2022](https://aclanthology.org/2022.naacl-main.50/) investigated noise and dropout for multimodal sentiment. [Robust-MSA](https://arxiv.org/abs/2211.13484) examined modality noise. [LREC-COLING 2024](https://aclanthology.org/2024.lrec-main.804/) used shuffled features for multimodal mismatch detection in another task. The candidate contribution is an exposure-matched comparison of generalization to simultaneous changes, plus a controlled demonstration that gap metrics can reward a weaker classifier. No priority claim is warranted.

Next test whether realistic transcript errors preserve useful text evidence better than swapping an entire transcript. Generate matched clean and noisy Whisper transcripts from training speech at fixed severities, holding decoder and duration constant. Keep the reference text path intact, perturb only the degraded pass and compare against zeroing and swapping on that same pass. Select settings on MOSEI development groups. Require gains in absolute noisy UAR and macro-F1 with a prespecified clean-performance tolerance. Freeze the method for independent replication before claiming a robust training improvement.

[Protocol](../experiments/composition_protocol.md) · [Results](../results/composition.md) · [Figure](../figures/composition.png) · [Reproduction](../results/submission_reproducibility.md)
