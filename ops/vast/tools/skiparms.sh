#!/bin/bash
# skiparms.sh OUTDIR PLAN arm1 arm2 ... : placeholder JSONs for not-yet-started cells of these arms
d=$1; plan=$2; shift 2; n=0
for arm in "$@"; do
  for t in $(awk -v a="$arm" '$1==a {print $1"_L"$3"_c"$4}' $plan); do
    grep -q "start $t\$" $d/log.txt && continue; [ -e $d/$t.json ] && continue
    echo '{"skipped": true}' > $d/$t.json; echo $t >> $d/skipped.txt; n=$((n+1))
  done
done
echo "skipped $n"
