#!/bin/bash
cd /mnt/data/duy-nguyen/additional_data/wav_transcript
source speech/bin/activate
while true; do
  c=$(ls experiments/features_sent_deep/*.npz 2>/dev/null | wc -l)
  [ "$c" -ge 30500 ] && break
  grep -q "extraction done" experiments/logs/sent_deep_full2.log 2>/dev/null && break
  sleep 120
done
python experiments/train_sent_full.py > experiments/logs/sent_full2.log 2>&1
touch experiments/logs/SENT_FULL2_DONE
