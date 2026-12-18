# Paired interference severity

Use every sibling clip and preserve its original foreground, four fit-only speech donors, alignment, visual input, model, and seed. Regenerate the archived 5 dB waveform and verify its hash before scaling its residual to 0 and 10 dB. Reuse archived original and 5 dB scores. New mixtures feed both ASR and direct audio. No new fitting. New SNRs on previously explored clips.

Primary interaction is selective beam minus shifted embedding average UAR at 0 dB minus the same difference at 10 dB. Compute separately on MOSEI and MELD with 97.5 percent paired intervals over sources and training seeds. Use round(N/4) least confident first passes separately at each level. Average both first orders and architectures. Also hold requests fixed at the original queue for diagnosis only. Test whether relative beam utility increases as speech interference grows. Inspect order effects, original safeguards (0.5 UAR points versus first and midpoint), first only, random requests, full beam, probability averaging and both classes. Count ASR requests separately from compute. Do not infer transfer from related foregrounds.

## Secondary policy

On the same requested clips, choose width-two beam if the raw competing-speech coordinate from the prior training-only isotropic detector exceeds 1 (the mean paired displacement scale at 5 dB), and the other greedy alignment otherwise. No SNR label or corpus ID enters the rule. Compare against both fixed choices, the inverse rule and random routing at matched expected beam share. Use the archived clipped coefficient only for verification. Check existing test, validation and lock pools separately, including MOSI. This additional hypothesis was specified while generating new decodes. Prior 5 dB outcomes are known.
