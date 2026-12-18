#!/bin/bash
cd /mnt/data/duy-nguyen/additional_data/wav_transcript
source speech/bin/activate
while ! grep -q "extraction done" experiments/logs/upperface_fast2.log 2>/dev/null; do
  c=$(ls experiments/features_upperface_fast/*.npz 2>/dev/null | wc -l)
  [ "$c" -ge 11990 ] && break
  sleep 60
done
python experiments/train_upperface_probe2.py > experiments/logs/upperface_probe2.log 2>&1
touch experiments/logs/UPPERPROBE2_DONE
