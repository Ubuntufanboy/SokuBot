#!/bin/bash
# Wine leaves every th123.exe on CPUs 0-63 (half of a 128-thread box); widen each game (all threads) to every CPU
# the container allows, every 15 s, so new games and new threads are covered. Log counts only.
ALL=$(cat /sys/fs/cgroup/cpuset/cpuset.cpus 2>/dev/null || echo 0-$(( $(nproc --all) - 1 )))
while true; do
  n=0
  for p in $(pgrep -f '[t]h123.exe'); do
    grep -q "Cpus_allowed_list:[[:space:]]*$ALL\$" /proc/$p/status 2>/dev/null && continue
    taskset -a -cp "$ALL" $p >/dev/null 2>&1 && n=$((n+1))
  done
  [ $n -gt 0 ] && echo "$(date +%T) repinned $n"
  sleep 15
done
