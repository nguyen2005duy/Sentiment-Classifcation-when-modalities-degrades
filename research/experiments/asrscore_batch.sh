#!/usr/bin/env bash
set -euo pipefail
for src in sibling severity;do
  while tmux list-sessions -F '#S'|grep -E '^asrscore_(utility|holdout|sibling)_[0-9]+$' >/dev/null;do sleep 4;done
  bash research/experiments/asrscore_run.sh launch "$src" 15
done
