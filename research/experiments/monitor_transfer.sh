#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"/../..
for ((i=0;i<180;i++)); do
  echo "$(date +%T) audio $(find experiments/mosi_speech -name 'audio_????.npz' |wc -l) vision $(find experiments/mosi_speech -name 'vision_????.npz'|wc -l) ASR $(find experiments/mosi_speech -name 'decode_????.json'|wc -l) text $(find experiments/mosi_speech -name 'text_????.npz'|wc -l) models $(find research/results/anchor_runs -name '*.pt'|wc -l)"
  if grep -l 'Traceback (most recent call last)' experiments/logs/{mosi_*,anchor_*,probe_anchor_*}.log 2>/dev/null; then exit 1; fi
  if [[ -f research/results/anchor_probe_metrics.csv && -f research/results/mosi_transfer.md && -s experiments/logs/mosi_check.log ]]; then break; fi
  sleep 20
done
