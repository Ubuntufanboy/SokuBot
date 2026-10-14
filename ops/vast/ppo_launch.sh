#!/bin/bash
# Real-game PPO on ONE vast.ai box: learner + N actor processes as plain local processes.
#   RUN_DIR=/root/ppo/run1 ACTORS=12 GAMES_PER_ACTOR=4 CPG=2 DECK="0,12,..(20 ids).." /root/ppo/launch.sh
# Env (defaults): RUN_DIR /root/ppo/run-<time>; INIT /root/models/bc/bc-cirno-s0.pt; ACTORS 4;
# GAMES_PER_ACTOR 4; CPG 2; DECK (20 comma ids; empty = learner default Cirno deck); RULES (extra
# actor args); COM_WEIGHTS ("" = uniform over 20 chars); LEARNER_THREADS 8; SEED 0; BUDGET 40e6;
# SNAP_MIN 10 (policy_v*.pt every N minutes; scripts.vscom_play --policy loads them);
# LEARNER_ARGS (extra learner args); STAGGER 20 s between actor starts; ROOT /root/SokuBot-ppo.
# LOCAL_BASE /dev/shm/ppo; GOFF 16 (game-index offset, avoids eval CPU blocks). RULES is refused by the actor (see vscom_actor.main).
# Detaches itself. Stop: kill $(cat $RUN_DIR/pids.txt)   (only the pids this run wrote).
set -uo pipefail
export ROOT=${ROOT:-/root/SokuBot-ppo}
export RUN_DIR=${RUN_DIR:-/root/ppo/run-$(date +%m%d-%H%M%S)}
mkdir -p "$RUN_DIR"; RUN_DIR=$(readlink -f "$RUN_DIR"); export RUN_DIR
if [ -z "${PPO_DETACHED:-}" ]; then
  PPO_DETACHED=1 setsid nohup "$0" "$@" >> "$RUN_DIR/launch.log" 2>&1 < /dev/null &
  echo "ppo launched (pid $!), RUN_DIR=$RUN_DIR, log $RUN_DIR/launch.log"; exit 0
fi
INIT=${INIT:-/root/models/bc/bc-cirno-s0.pt}; ACTORS=${ACTORS:-4}; G=${GAMES_PER_ACTOR:-4}; C=${CPG:-2}
SEED=${SEED:-0}; PY=${PY:-/venv/main/bin/python}; BUDGET=${BUDGET:-40e6}
LOCAL_BASE=${LOCAL_BASE:-/dev/shm/ppo}      # Wine prefixes in RAM (~0.6 GB/game); C disk is small
WORK=${WORK:-/root/ppo-work/$(basename "$RUN_DIR")}   # on disk: runner refuses --out on tmpfs
GOFF=${GOFF:-16}      # first game index; CPU block = index x CPG, so actors skip eval slots 0..15
cd "$ROOT"
GB=/root/sfe-game-base   # work dirs stay on this fs (hard-linked clones; the game refuses captures on tmpfs)
export PYTHONUNBUFFERED=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "== $(date -Is) run $RUN_DIR actors=$ACTORS x $G games x $CPG cpg  init=$INIT"
RATES="$RUN_DIR/button_rates.json"
$PY -c "
import torch,json,sys
c=torch.load('$INIT',map_location='cpu',weights_only=False); json.dump(c['button_rates'],open('$RATES','w'))" || exit 2
LA=(--run-dir "$RUN_DIR" --init "$INIT" --button-rates "$RATES" --kl-ref-coef 0.05 --critic-warmup 20
    --budget "$BUDGET" --device ${DEVICE:-cuda} --seed "$SEED" --snapshot-minutes "${SNAP_MIN:-10}" --level 3)
[ -n "${DECK:-}" ] && LA+=(--p1-deck-cards "$DECK")
[ -n "${COM_WEIGHTS:-}" ] && LA+=(--p2-char-weights "$COM_WEIGHTS")
OMP_NUM_THREADS=${LEARNER_THREADS:-8} setsid nohup $PY -m scripts.train_vscom_ppo "${LA[@]}" ${LEARNER_ARGS:-} \
    > "$RUN_DIR/learner.log" 2>&1 < /dev/null &
echo $! > "$RUN_DIR/pids.txt"; echo "learner pid $!"
for i in $(seq 0 $((ACTORS - 1))); do
  OMP_NUM_THREADS=1 setsid nohup $PY -m scripts.vscom_actor --run-dir "$RUN_DIR" --games "$G" --cpus-per-game "$C" \
      --game-offset $((i * G + $GOFF)) --seed $((SEED * 100000 + i)) --work "$WORK/$i" --local "$LOCAL_BASE/$(basename "$RUN_DIR")/local$i" \
      --game-base "$GB" --sfe /root/sfe --dll ${DLL:-/root/SokuFrameExtractor.dll} ${RULES:-} \
      > "$RUN_DIR/actor_$i.log" 2>&1 < /dev/null &
  echo $! >> "$RUN_DIR/pids.txt"; sleep "${STAGGER:-20}"
done
echo "== $(date -Is) all started"
