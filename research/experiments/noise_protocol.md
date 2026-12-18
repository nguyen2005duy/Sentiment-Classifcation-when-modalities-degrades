# Preserve class separation while attenuating degradation

Train-only linear filters use the original clean and degraded pairs on 6,478 MOSEI fit clips. For each channel take midpoint covariance C with 1% of the mean diagonal added to each diagonal entry, and uncentered difference second moment D. In generalized directions D u = λ C u attenuate by 1/(1+λ). With row-vector inputs and Uᵀ C U = I this gives F = I − R where R = U diag(λ/(1+λ)) Uᵀ C. To preserve the vector between class means of the midpoints, replace R by (I − vvᵀ)R where v is the normalized class difference. This preserves the empirical midpoint mean difference exactly. It makes no guarantee about individual predictions or either class variance.

Compare the protected filter to unprotected, randomly mismatched pairs with protection, projection away from the mean degradation vector, and the original unfiltered paired baseline. The mismatched control also changes midpoint variance and therefore attenuation strength. Test full simultaneous degradation and the mean of three mask styles with additive noise in ASR. Require a gain against unprotected and baseline on both corpora without losing more than 0.5 clean UAR points. No hyperparameter search. Use three training seeds 42–44 for both TMC and Softmax with the same fixed epochs, batches and drop masks as the directional study. Fold each matrix into the first linear layer and verify on held-out data. This exploratory comparison uses previously examined datasets.

## Exact constrained extension

Added after starting the first filter runs and before looking at classification scores. The primary extension preserves the clean and degraded class differences separately. The simpler one-constraint version preserves their midpoint. Both minimize

    J(F) = tr((F−I)ᵀ C (F−I) + Fᵀ D F)

subject to Vᵀ F = Vᵀ. Write H = C + D. Without constraints F₀ = H⁻¹ C, algebraically the plain filter. The solution is

    F = F₀ + H⁻¹ V (Vᵀ H⁻¹ V)⁻¹ Vᵀ (I−F₀).

Stationarity gives H F − C in the span of V. Substituting the constraint yields the correction. H is positive definite for these data, so the solution is unique. Use an orthonormal basis for the columns of V. For the two-constraint control, permute fit labels before constructing the class differences while keeping C and D fixed. All methods use the same training setup as above. Check the constraint residuals, optimality, comparison to the earlier Euclidean correction and agreement of the two plain solutions. Require improvement against the paired baseline, plain filter and shuffled-label control on both noisy conditions and datasets. Shared waveform evaluation provides a separate stress test with no re-fitting.

The idea builds on [nuisance attribute projection](https://www.ll.mit.edu/r-d/publications/nuisance-attribute-projection), [marginalized denoising for domain adaptation](https://www.cs.cornell.edu/~kilian/papers/msdadomain.pdf) and [closed-form constrained feature transformations](https://papers.nips.cc/paper_files/paper/2023/file/d066d21c619d0a78c5b557fa3291a8f4-Paper-Conference.pdf). The testable claim concerns the utility of explicitly preserving sentiment separation in both views during multimodal training. The linear algebra alone does not establish novelty.
