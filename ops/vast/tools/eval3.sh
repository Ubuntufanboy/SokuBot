#!/bin/bash
# eval3: + DLL (default /root/SokuFrameExtractor.dll; env such as SFE_RENDER_EVERY passes through). eval2: + CELL_TIMEOUT (s, default 1800) and WORK_BASE (default /root/eval-work; /dev/shm/ew on C)
# Usage:  CONC=30 MATCHES=10 OUT=/root/evals/x  /root/eval.sh plan.txt
#   plan line: name policy_path level char [extra vscom_play args]    (like SokuBot ops/amarel/vscom_eval.slurm)
#   CONC     max concurrent games box-wide (default 30); each cell plays GAMES (default 2) games, so CONC/GAMES cells run at once
#   MATCHES  matches per cell (default 10);  CPG cpus-per-game (default 4);  OUT results dir (default /root/evals/eval-<time>)
# Detaches itself (setsid nohup), logs to $OUT/log.txt, writes $OUT/<name>_L<level>_c<char>.json per cell (finished cells are skipped on rerun),
# and runs `python -m scripts.vscom_eval_report $OUT` at the end. Follow with: tail -f $OUT/log.txt
set -uo pipefail
PLAN=$(readlink -f "${1:?usage: CONC= MATCHES= OUT= eval.sh plan.txt}")
export CONC=${CONC:-30} MATCHES=${MATCHES:-10} GAMES=${GAMES:-2} CPG=${CPG:-4}
export OUT=$(mkdir -p "${OUT:-/root/evals/eval-$(date +%m%d-%H%M%S)}" && readlink -f "${OUT:-/root/evals/eval-x}")
if [ -z "${EVAL_DETACHED:-}" ]; then
  EVAL_DETACHED=1 setsid nohup "$0" "$PLAN" >> "$OUT/log.txt" 2>&1 < /dev/null &
  echo "eval started (pid $!), OUT=$OUT, log $OUT/log.txt"; exit 0
fi
export PLAN; cd /root/SokuBot
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one torch thread per process: many processes share the box
export PY=/venv/main/bin/python
echo "== $(date -Is) eval start: plan=$PLAN lines=$(grep -vc '^\s*\(#\|$\)' "$PLAN") CONC=$CONC GAMES=$GAMES MATCHES=$MATCHES CPG=$CPG OUT=$OUT"
P=$(( CONC / GAMES )); [ $P -lt 1 ] && P=1; export P
cell() {
  idx=$1
  line=$(grep -v '^\s*\(#\|$\)' "$PLAN" | sed -n "${idx}p")
  read -r name path level char extra <<< "$line"
  tag="${name}_L${level}_c${char}"
  [ -s "$OUT/$tag.json" ] && { echo "== $(date -Is) skip $tag (done)"; return; }
  w=${WORK_BASE:-/root/eval-work}/$tag; rm -rf "$w"; mkdir -p "$w"
  # staggered starts: a stampede of simultaneous wineboot/Xvfb launches makes games die with LinkClosed
  [ "$idx" -le "$P" ] && sleep $(( (idx-1) * ${STAGGER:-3} ))
  echo "== $(date -Is) start $tag"
  timeout -k 30 ${CELL_TIMEOUT:-1800} $PY -m scripts.vscom_play --agent policy --policy "$path" --level "$level" --p2-char "$char" \
      --games $GAMES --matches "$MATCHES" --cpus-per-game $CPG --game-offset $(( ${SLOT:-0}*GAMES + ${GOFF:-0} )) \
      --sfe /root/sfe --game-base /root/sfe-game-base --dll ${DLL:-/root/SokuFrameExtractor.dll} --replay /root/sfe-replays/235.rep \
      --work "$w/work" --local "$w/local" --out "$OUT/$tag.json" ${extra:-} > "$w/log" 2>&1
  rc=$?
  tail -2 "$w/log" | sed "s/^/   [$tag] /"
  [ -s "$OUT/$tag.json" ] || echo "   [$tag] NO RESULT rc=$rc, see $w/log"
  mkdir -p "$OUT/logs/$tag"; cp "$w"/work/game*.log "$w/log" "$OUT/logs/$tag/" 2>/dev/null
  [ -s "$OUT/$tag.json" ] && rm -rf "$w"      # keep the work dir only for failures
  echo "== $(date -Is) end $tag rc=$rc"
}
n=$(grep -vc '^\s*\(#\|$\)' "$PLAN")
export -f cell
seq 1 $n | xargs --process-slot-var=SLOT -P $P -I{} bash -c 'cell {}'
echo "== $(date -Is) all cells done; report:"
$PY -m scripts.vscom_eval_report "$OUT" 2>&1 | tee "$OUT/report.txt"
echo "== EVAL DONE"
