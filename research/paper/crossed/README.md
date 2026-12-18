# When Speech Noise Changes a Sentiment Decision

The four-page paper is main.pdf. Run `tectonic main.tex` in this directory to compile the paper with the included vector figure and bibliography. The verified build used Tectonic 0.15.0.

In the compact replication package run `python crossed_public.py` with NumPy and pandas installed. The script reconstructs Table II and the condition-level counts using anonymized binary decisions. Each cohort contains one clip per video or dialogue. The array axes are architecture (TMC, Softmax), training seed (42 through 47), and foreground. Each four-bit code lists decisions for WW, WS, SW, SS, with direct audio first. W means white noise and S means competing speech. There are no sample identifiers, media, transcripts, model inputs or weights in this package.

In the CSV files, beam is the test discovery cohort, holdout is the validation check, matched is greedy decoding, and blend is the two-alignment embedding average. Labels 0 and 1 mean negative and positive sentiment. Pure text codes are 0101 and 1010. Pure acoustic codes are 0011 and 1100. Rates and differences use equal class weights. The primary adjusted intervals apply only to the four masked greedy comparisons. Other comparisons are exploratory.

The compact package verifies decision-level results. Retraining and waveform construction require the full project, authorized datasets and earlier checkpoints. See research/results/submission_reproducibility.md in the full study package.
