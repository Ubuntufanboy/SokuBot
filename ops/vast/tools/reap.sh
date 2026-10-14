#!/bin/bash
# kill game processes of eval cells whose vscom_play has ended (orphans); args: eval log files
n=0
for L in "$@"; do
  for tag in $(grep " end " "$L" | sed 's/.* end \([^ ]*\) rc=.*/\1/'); do
    for p in $(pgrep -f "[e]val-work.$tag.work"); do kill -9 $p 2>/dev/null && n=$((n+1)); done
  done
done
echo "$(date +%T) reaped $n"
