#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"/../..
tail -2 experiments/logs/transfer_progress.log
for f in anchor_train anchor_analyze probe_anchor_filters probe_anchor_analyze mosi_project mosi_evaluate mosi_check; do
  if test -s "experiments/logs/$f.log"; then echo "$f"; tail -c 130 "experiments/logs/$f.log"; fi
done
if grep -l 'Traceback (most recent call last)' experiments/logs/{mosi_*,anchor_*,probe_anchor_*}.log 2>/dev/null; then exit 1; fi
