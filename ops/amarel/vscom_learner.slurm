#!/bin/bash
#SBATCH --job-name=sokubot-vscom-learner
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48000
#SBATCH --time=3-00:00:00
#SBATCH --signal=USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
# gpuk nodes mount a DIFFERENT /cache/home (a lagging one-way copy, 2026-10-01): a learner there
# reads stale code and writes a learner.addr no actor can see.
#SBATCH --exclude=gpuk[001-018]
#SBATCH --output=%x.%j.out
#
# The real-game PPO learner (scripts/train_vscom_ppo.py). Actors (vscom_actors.slurm) find it
# through <run-dir>/learner.addr. Every argument goes to the learner:
#
#   cd ~/sokubot-runs && sbatch --job-name=vscom-learner-s0 ~/SokuBot/ops/amarel/vscom_learner.slurm \
#       --run-dir ~/sokubot-runs/vscom-ppo-s0 --init ~/sokubot-runs/vscom-arms/init-s0.pt \
#       --button-rates ~/sokubot-runs/button_rates.json --seed 0
#
# GPU jobs are preempted: SIGUSR1 (or SIGTERM) -> latest.pt, exit 99 -> requeued here; the new
# process resumes from latest.pt with a new nonce, and the actors reconnect to it.
set -uo pipefail
cd ~/SokuBot
# The same check for any node not excluded above: home must be the login node's, so the code
# deployed at submit time must be the code here. Submit with DEPLOYED_EXPECT="$(cat ~/SokuBot/DEPLOYED)".
# First start only: a requeue after a later sync legitimately runs newer code.
if [ "${SLURM_RESTART_COUNT:-0}" -eq 0 ] && [ -n "${DEPLOYED_EXPECT:-}" ] \
        && [ "$(cat DEPLOYED 2>/dev/null)" != "$DEPLOYED_EXPECT" ]; then
    echo "== $(hostname): home is not the submit host's (DEPLOYED '$(cat DEPLOYED 2>/dev/null)'," \
         "expected '$DEPLOYED_EXPECT'); refusing to start" | tee -a ~/sokubot-runs/learner-fs-refusals.txt
    exit 3
fi
echo "== $(date -Is) job ${SLURM_JOB_ID} restart ${SLURM_RESTART_COUNT:-0} on $(hostname)"
echo "== deployed: $(cat DEPLOYED 2>/dev/null || echo UNKNOWN)"
nvidia-smi ${CUDA_VISIBLE_DEVICES:+--id=$CUDA_VISIBLE_DEVICES} --query-gpu=name,memory.total --format=csv,noheader || true
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
# Actors dial the InfiniBand address when the node has one: the hostname resolves to Ethernet,
# which is 1 Gb/s on some GPU nodes -- too slow to broadcast the weights to 160 actors.
IB=$(ip -4 -o addr show ib0 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)
echo "== advertise ${IB:-$(hostname)}"
srun ~/venvs/sokubot/bin/python -m scripts.train_vscom_ppo ${IB:+--advertise-host "$IB"} "$@"
rc=$?
echo "== $(date -Is) learner exited ${rc}"
if [ "$rc" -eq 99 ] && [ "${SLURM_RESTART_COUNT:-0}" -lt "${MAX_REQUEUES:-30}" ]; then
    scontrol requeue "${SLURM_JOB_ID}" && echo "== requeued"
fi
exit "$rc"
