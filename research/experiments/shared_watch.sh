#!/usr/bin/env bash
set -euo pipefail
for pair in "noise_train noise" "shared_project shared"; do
  read -r job which <<< "$pair"
  while tmux has-session -t "=$job" 2>/dev/null; do sleep 5; done
  if test -f research/results/${which}_metrics.csv; then
    bash research/experiments/${which}_run.sh check || echo "$which check failed"
  else
    echo "$which needs attention"
  fi
done
