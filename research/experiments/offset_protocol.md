# Can two decodes bound the effect of changing text?

Use the frozen paired models and existing 586 sources. An added 320 ms of silence at the start of each waveform replaces an equal length of trailing padding, preserving the entire signal, the noise realization and the 12 s input window. The acoustic classifier input is unchanged. Whisper has no stochastic sampling. This experiment tests whether a change in alignment reveals consequential uncertainty about sentiment. No model fitting, tuning or additional labels.

For each of the two transcripts, use the same classifier with observed audio and video, obtaining positive probabilities p and q. Get r from the same classifier with text set to zero, as in training dropout. Project r onto [min(p,q),max(p,q)]. This is the median of the three scores. It preserves agreement of the two transcript-based classifications and lets audio and video break ties. It can be implemented by evaluating r only when the classifications disagree if probabilities are unnecessary.

Compare with original decode, shifted decode, mean of both predictions, mean transcript embedding, muted text alone, equal three-score mean and the median with a fixed neutral score (ties use the mean decision). The neutral control selects the less confident prediction on agreement. Include the mean of original and muted text to isolate the benefit of re-decoding. Primary endpoint is paired joint UAR over 5 dB white and competing speech against original and two-score mean. Require improvements on both corpora and no loss over 0.5 points for the unperturbed ASR condition. Reference text bypasses ASR unchanged. Record both-correct recall, switches, macro-F1, Acc-2, ECE, per-noise gaps and tie frequency for both architectures and six seeds. Resample paired sources and seeds within each corpus. Directly test whether audio and video are better than the two-score mean on disagreements. The same sources were inspected in other experiments. All claims are exploratory. Extra decoding has a real inference cost.

Before inspecting classification scores, add a reproducibility control. The original decoder used two CPU threads and the shifted run uses one. Repeat eight evenly spaced original batches (starts 0 to 504 in steps of 72) with one thread and compare raw transcripts on all three waveforms. This spot check covers 192 decodes. The neutral arm uses the mean score for decisions straddling 0.5, so its classification coincides with the mean and only its confidence can differ.

## Error screening

Before observing the scores, add an equal-budget diagnostic for jointly noisy inputs. A disagreement between original and shifted predictions flags a potential original error. Within each corpus, seed, architecture and interference type flag exactly the same number of examples using lowest original confidence. This retrospective ranking uses no test labels to rank, but its cutoff is a batch statistic, so it is a diagnostic only. Compare the fraction of actual errors among flagged examples and the fraction of all original errors captured. Also compare a continuous score, absolute change in predicted probability, by error-detection AUROC. These quantities do not alter classifier decisions.

## Matched decoder follow-up

Only 147 of 192 unshifted decodes exactly reproduced the original. The initial offset experiment therefore mixes alignment with possible decoder variability. The embedding mean led the initial study on both corpora. Before seeing the full matched rerun, freeze this method for a sensitivity check. Generate the entire original condition again with the one-thread setup used for the shifted decode. Check a separate one-thread repeat on the 192 control items. Compare averaging embeddings from matched-thread shifted and unshifted inputs against each constituent, probability averaging, and averaging two unshifted decodes. The two unshifted decodes span thread settings. Also compare shifted and unshifted additions to the same archived baseline. Keep the original study as exploratory. Do not infer that changing thread count alone caused mismatches.

## Same-batch diagnostic

On the same 192 control waveforms, create batches of eight waveforms, each represented as unshifted, shifted, unshifted. Check equality of the unshifted mel inputs. Compare the two unshifted strings within the batch. Generate the identical feature batch again in the same process. Compare the first unshifted output to its repeat. Also compare raw and normalized shifted transcripts. These tests quantify text instability independently of sentiment. The changed grouping differs from full corpus scoring.

## Decode batch sensitivity

The matched original rerun differed from archived transcripts on 184 of 1,758 waveforms. Those changes affected only 32 of 74 batches. As a secondary sensitivity analysis, resample whole decode batches within corpus, retaining paired seeds. This accounts for potential within-batch dependence. Each foreground source contributes one clip. The batch crossing the corpus boundary contributes only its respective clips in each separate analysis. Also report the foreground and interference components separately without selecting a condition.

## Do the two averaging strategies make different decisions?

After the matched MOSEI and MELD results and before MOSI scores, partition the difference in correctness between embedding averaging and score averaging. On each jointly noisy clip and model, check whether both single-decode predictions agree. A probability average cannot change an agreed binary decision. A nonlinear classifier on the averaged embedding can. Within agreement and disagreement strata separately, count gains and losses relative to score averaging. Use the original class denominators so the components add to the full UAR contrast. Separate a benefit from combining different transcripts from a benefit specific to averaging embeddings. These are descriptive comparisons.

## Descriptive word error breakdown

For a given noisy waveform, the shifted transcript has fewer, the same number, or more word errors than the matched unshifted transcript. Partition embedding-average UAR gains relative to the unshifted transcript by these three categories. Preserve the original class weights and count repeated waveforms only within the corresponding background category. The human reference is used after prediction only. This is a descriptive decomposition with no claim that word errors are randomly assigned.
