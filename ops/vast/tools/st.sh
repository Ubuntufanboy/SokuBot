#!/bin/bash
# one compact status line per box: newest eval dir progress, games, disk, load
S=${SCRATCH:?set SCRATCH to the dir holding the bc/bd ssh wrappers}
for b in bc bd; do
  timeout 25 $S/$b 'for d in $(ls -td /root/evals/*/ 2>/dev/null | head -3); do printf "%s s=%s e=%s nores=%s done=%s | " $(basename $d) $(grep -c "start " $d/log.txt) $(grep -c " end " $d/log.txt) $(grep -c "NO RESULT" $d/log.txt) $(grep -c "EVAL DONE" $d/log.txt); done; printf "r=%s g=%s disk=%s load=%s\n" $(cat /root/evals/*/*.rounds.jsonl 2>/dev/null | wc -l) $(ps -eo args | grep -c "[t]h123.exe") $(df / | awk "NR==2{print \$5}") $(cut -d" " -f1 /proc/loadavg)' 2>/dev/null | grep -v -E "Have fun|AI agents|vast.ai" | sed "s/^/$b: /" || echo "$b: SSH FAIL"
done
timeout 25 $S/bc 'python3 /root/ppost.py' 2>/dev/null | grep -v -E "Have fun|AI agents|vast.ai" | sed "s/^/ppo: /"
