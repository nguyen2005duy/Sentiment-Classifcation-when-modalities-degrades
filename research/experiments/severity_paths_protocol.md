# Which input carries the loss under stronger competing speech?

This exploratory extension crosses 10 and 0 dB transcript embeddings with direct audio from 10 and 0 dB on the same foreground and donor mixture. The mask stays fixed. Compare binary switches and net UAR losses separately. Define the contribution of each input as its mean UAR drop over both settings of the other input. The contributions sum to the paired 10 to 0 dB loss. Report harmful and beneficial switches on each path. Report a two-factor interaction as a diagnostic. No clean input is needed for this comparison. Crossed inputs are experimental interventions only.

Primary decoder is the ordinary first greedy pass, averaged over first orders. Repeat with full embedding average and full beam separately. Use two-sided 97.5 percent paired bootstrap intervals across the two corpora for the difference in UAR contributions. Other intervals are exploratory. Reuse the same 12 trained models. No new test fitting.
