# Mask-aware reliability-gated late fusion

Clips: 11861 (train 7908 / test 2965)
Base probes: text, audio, RGB, flow, full-face (trained clean).
Gated fusion adds face confidence/entropy/margin + detector metadata (detection rate, near-frontal ratio, frontal ratio, yaw) to the stacker.

| fusion | clean | S1 | S2 | S3 | erase | gap clean→S1 | gap clean→S3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain | 0.3599 | 0.3595 | 0.3622 | 0.3605 | 0.3578 | +0.0003 | -0.0007 |
| reliability-gated | 0.3690 | 0.3707 | 0.3710 | 0.3713 | 0.3669 | -0.0017 | -0.0024 |

| fusion | clean UAR | S1 UAR | S3 UAR |
|---|---:|---:|---:|
| plain | 0.2774 | 0.2737 | 0.2760 |
| reliability-gated | 0.2750 | 0.2732 | 0.2753 |
