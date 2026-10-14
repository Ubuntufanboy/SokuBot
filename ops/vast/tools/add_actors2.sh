#!/bin/bash
# add_actors.sh RUN_DIR FROM TO [GAMES] : start actors FROM..TO (inclusive) for a running learner (same args as ppo/launch.sh)
RUN_DIR=$1; F=$2; T=$3; G=${4:-4}; C=${CPG:-2}; GOFF=${GOFF:-16}; SEED=${SEED:-1}
PY=/venv/main/bin/python; ROOT=/root/SokuBot-ppo; LOCAL_BASE=/dev/shm/ppo; WORK=/root/ppo-work/$(basename "$RUN_DIR")
cd "$ROOT"; export PYTHONUNBUFFERED=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in $(seq $F $T); do
  OMP_NUM_THREADS=1 setsid nohup $PY -m scripts.vscom_actor --run-dir "$RUN_DIR" --games "$G" --cpus-per-game "$C" \
      --game-offset $((i * G + GOFF)) --seed $((SEED * 100000 + i)) --work "$WORK/$i" --local "$LOCAL_BASE/$(basename "$RUN_DIR")/local$i" \
      --game-base /root/sfe-game-base --sfe /root/sfe --dll ${DLL:-/root/SokuFrameExtractor.dll} \
      > "$RUN_DIR/actor_$i.log" 2>&1 < /dev/null &
  echo $! >> "$RUN_DIR/pids.txt"; echo "actor $i pid $!"; sleep ${STAGGER:-15}
done
