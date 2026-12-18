# Paired clean-audio Whisper control

Whisper base.en via CTranslate2 INT8 with greedy decoding, independently of the archived ASR feature cache.
Each eligible clip uses the same waveform prefix up to 10 seconds in every condition.
Speech filtering is a 3.2 kHz Butterworth low-pass filter. White noise is added at 5 dB SNR after preprocessing.
All conditions use the same reference and decoding configuration. Confidence intervals resample source groups.

Sampled 256 official test clips. Evaluated 256. Missing or silent audio or empty references were excluded in all views ({}).

## Pooled (256 clips)

| Audio condition | WER | Change from clean in points (95% CI) |
|---|---:|---:|
| clean | 33.22% | +0.00 [+0.00, +0.00] |
| filtered | 35.19% | +1.97 [+1.23, +2.77] |
| clean+5dB | 43.80% | +10.58 [+8.09, +13.39] |
| filtered+5dB | 48.10% | +14.89 [+12.09, +17.51] |

## CMU-MOSEI (128 clips)

| Audio condition | WER | Change from clean in points (95% CI) |
|---|---:|---:|
| clean | 29.37% | +0.00 [+0.00, +0.00] |
| filtered | 31.41% | +2.04 [+1.17, +2.99] |
| clean+5dB | 38.85% | +9.48 [+7.01, +12.36] |
| filtered+5dB | 43.70% | +14.32 [+10.94, +17.96] |

## MELD (128 clips)

| Audio condition | WER | Change from clean in points (95% CI) |
|---|---:|---:|
| clean | 41.96% | +0.00 [+0.00, +0.00] |
| filtered | 43.78% | +1.82 [+0.42, +3.46] |
| clean+5dB | 55.06% | +13.10 [+7.88, +19.82] |
| filtered+5dB | 58.13% | +16.17 [+11.80, +20.88] |
