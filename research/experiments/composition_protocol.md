# Generalization to unseen combinations

Exploratory follow-up on previously inspected test sets. Fix 12 epochs, no checkpoint selection, seeds 42–44. Use TMC and Softmax with two passes per batch. Primary contrast is pair-only minus mixed on all-three UAR. Before dropout, both assign each modality to about 2/3 of second views. Mixed uses half triples and half singles. Pair-only never trains on the triple. Compare both against full triple training and a clean-only second pass. Both reference arms retain the same dropout, consistency loss and update count. Use an exploratory 0.5 UAR point tolerance for a practically small loss. Require the paired 95% lower bound above −0.5 for both corpora and architectures before arguing that direct triple exposure can be removed. No equivalence claim on these reused tests.

Secondary hypothesis is that varied exposure helps when transcripts are noisier. Measure mean UAR on three mask styles with filtered audio and noisy ASR, then compare the extra loss from noisy ASR using matched mask styles. Check clean performance, simple and paired degradation, macro-F1, calibration, accuracy and per-seed effects. Direct additive waveform noise on the classifier audio input is outside this contrast.

## Exploratory extension after seeing the TMC point estimates

Test whether modality dropout contributes more than exposure to all three changes. Cross clean-only or triple second views with modality dropout enabled or disabled. Use the same fixed epochs, architectures, seeds, network dropout and data order. Investigate the main effects and their interaction on clean, triple and noisy-ASR views, with particular attention to clean performance trade-offs. These hypotheses were added after looking at preliminary scores and need independent validation.

## Follow-up on incorrect text

Exploratory after partial dropout results. Under the same full schedule, replace each selected text dropout with the previous randomly ordered training clip's text features, wrapping the batch. The same donor supplies its reference on the clean pass and ASR on the second pass. No labels guide the permutation. The visual and audio dropout masks stay fixed. Compare swap minus full on noisy ASR, the change in the ASR noise penalty, clean performance and calibration. The training substitution simulates gross transcript mismatch, not a physical ASR model.
