#!/bin/bash
cd /mnt/data/duy-nguyen/additional_data/wav_transcript
source speech/bin/activate
while [ $(ls experiments/features_face_full/*.npz 2>/dev/null | wc -l) -lt 30937 ]; do sleep 120; done
python experiments/train_maskinvariant_full.py > experiments/logs/train_maskinv.log 2>&1
touch experiments/logs/MASKINV_DONE
