#!/bin/bash
# kill eval cells that started >15 min ago and have written no round for 15 min (hung game); args: eval dirs
now=$(date +%s)
for d in "$@"; do
  L=$d/log.txt; [ -f $L ] || continue
  for t in $(grep "start " $L | awk '{print $NF}'); do
    grep -q " end $t " $L && continue
    st=$(date -d "$(grep "start $t\$" $L | awk '{print $2}')" +%s 2>/dev/null) || continue
    f=$d/$t.rounds.jsonl; m=$st; [ -f $f ] && m=$(stat -c %Y $f)
    if [ $((now - st)) -gt 900 ] && [ $((now - m)) -gt 900 ]; then
      for p in $(pgrep -f "[e]val-work.$t.work"); do kill -9 $p 2>/dev/null; done
      echo "$(date +%T) stall-killed $t (last round $(( (now-m)/60 )) min ago)"
    fi
  done
done
