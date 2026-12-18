#!/bin/bash
cd /mnt/data/duy-nguyen/additional_data/wav_transcript
source speech/bin/activate
while true; do
  a=$(grep -c "extraction done" experiments/logs/upperface.log 2>/dev/null || true)
  b=$(grep -c "extraction done" experiments/logs/upperface224.log 2>/dev/null || true)
  [ "$a" -ge 1 ] && [ "$b" -ge 1 ] && break
  sleep 120
done
python experiments/train_upperface_probe.py > experiments/logs/upperface_probe.log 2>&1
touch experiments/logs/UPPERPROBE_DONE
