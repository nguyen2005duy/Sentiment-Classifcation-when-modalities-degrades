#!/bin/bash
cd /mnt/data/duy-nguyen/additional_data/wav_transcript
PY=/mnt/data/tools/face_venv/bin/python
export GLOG_minloglevel=2 TF_CPP_MIN_LOG_LEVEL=3
for spec in "mefd 4" "ravdess 6" "mspface 8"; do
  set -- $spec; ds=$1; wk=$2
  echo "=== $ds start $(date +%H:%M) ===" >> experiments/logs/new_scan_summary.log
  $PY experiments/scan_new_data.py --manifest experiments/new_manifests/${ds}_manifest.csv \
      --out experiments/new_scan/$ds --workers $wk > experiments/logs/scan_${ds}.log 2>&1
  echo "=== $ds exit=$? $(date +%H:%M) ===" >> experiments/logs/new_scan_summary.log
done
touch experiments/logs/NEW_SCAN_DONE
