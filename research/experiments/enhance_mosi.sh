#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=1 TOKENIZERS_PARALLELISM=false
for i in {0..11};do
   tmux new-session -d -s matched_mosi_$i "export HF_HOME=$HF_HOME HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=1 TOKENIZERS_PARALLELISM=false; python -u research/experiments/enhance_mosi.py $i 12 2>&1|tee experiments/logs/enhance_mosi_$i.log"
done
for i in {0..11};do while tmux has-session -t "=matched_mosi_$i" 2>/dev/null;do sleep 3;done;done
bash research/experiments/enhance_run.sh mosi
