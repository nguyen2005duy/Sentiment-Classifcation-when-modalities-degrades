# Predicting multimodal failures from isolated degradation tests

## Recommendation

Keep the existing classifiers. Develop the paper around which combined failures can be anticipated when a classifier passed each individual stress test. This fits deep learning with noisy or degraded modalities and stays distinct from learning reliability weights during fusion.

## Two hypotheses tested

1. Extra training on clips where joint confidence drops below the worst single view should improve joint UAR without degrading clean UAR. [The training pilot](../results/mining.md) did not support that claim. Three TMC seeds and two matched mining controls used identical additional gradient budgets. The isolated rule reduced missed failures on MOSEI by 0.27 percentage points of all predictions, but clean MELD UAR fell 1.15 points. Neither corpus showed a clear joint UAR gain. Keep the pilot as a negative result. [Online hard example mining](https://openaccess.thecvf.com/content_cvpr_2016/papers/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.pdf) already prioritizes high losses.
2. Signed changes in the classification margin from isolated corruptions should identify more joint failures than ranking by the lowest individual confidence. The [screening experiment](../results/screen_stress.md) supports this hypothesis. For each labeled clip correct under clean and all three isolated views, let L be log odds for the true class. Estimate the margin under all three changes by L(V) + L(A) + L(T) − 2L(C). Test the lowest 5% of these estimates first. This is a first-order approximation, with no fitted coefficients or use of the combined outcome to rank clips.

![Results](../figures/screen_joint.png)

Averaging equally across models, datasets, mask styles, transcript conditions and seeds, recall of otherwise missed failures was 85.53% versus 42.83% for the lowest confidence, 72.21% for probability addition and 76.38% for the two largest log-odds drops. The paired advantage over the two-drop rule was 9.15 points [7.63, 10.73]. Average precision at the fixed budget, measured as hits divided by selected tests, was 58.71%. [Paired intervals](../results/screen_intervals.md)

The full rule led the two-drop rule in all 36 seed-averaged settings. These reuse clips and trained models. The weakest result was 53.2% recall with EF-TMC on MELD under N95-style masking and noisy ASR. The near-perfect TMC result deserves a structural explanation. Its three separate evidence branches combine by Dempster's rule. Ignoring numerical clamps, the combined evidence for class k satisfies 1 + e(k)/2 = product over modalities of (1 + e_m(k)/2). Thus the sign of the decision can be expressed through additive log evidence ratios. The reported posterior log odds use 1 + e(k) and are only approximately additive. TMC alone would be weak evidence for generalization.

## Scope and prior work

[Robust-MSA](https://arxiv.org/abs/2211.13484) already studies modality noise. [EMAP](https://aclanthology.org/2020.emnlp-main.62/) studies additive approximations for multimodal interaction analysis. [Test selection research](https://mpapad.github.io/publications/pdfs/TOSEM2021B.pdf) evaluates confidence-based rankings. The defensible candidate contribution is the evaluation question, paired benchmark and controlled comparison of which combined failures escape isolated tests and how to prioritize them. Avoid claiming invention of additivity or a first-ever ranking method.

This is a retrospective labeled audit. The 5% budget applies only after the clean and three single tests have run, and only to clips passing all four. It cannot establish a 95% end-to-end saving. With cached features, evaluating every combination may be cheaper than maintaining a screening pipeline. No model accuracy increase is claimed. Whisper uses filtered speech. The noisy setting changes ASR input only. Training uses MOSEI with train-only transforms and MOSEI development selection. MELD is transfer. Prior exploration on these same datasets makes the results exploratory.

Freeze the rule and budget before a fresh evaluation with a different visual encoder, another corpus, and independently varied audio severity. Include a wall-time comparison with exhaustive testing and repeat the paired tests with rankings recomputed in each resample. A useful confirmation would beat the two-drop rule on a new architecture with a positive paired lower bound.

[Reproduction](../results/submission_reproducibility.md) · [Original factorial evidence](../results/factorial.md)
