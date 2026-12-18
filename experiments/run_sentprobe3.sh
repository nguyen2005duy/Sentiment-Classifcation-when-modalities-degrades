#!/bin/bash
cd /mnt/data/duy-nguyen/additional_data/wav_transcript
source speech/bin/activate
while ! grep -q "extraction done" experiments/logs/sent_deep.log 2>/dev/null; do sleep 60; done
python experiments/train_sent_probe3.py > experiments/logs/sent_probe3.log 2>&1
touch experiments/logs/SENT_PROBE3_DONE
