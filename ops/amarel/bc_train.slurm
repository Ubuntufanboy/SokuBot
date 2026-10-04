#!/bin/bash
#SBATCH --job-name=sokubot-bc-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120000
#SBATCH --time=12:00:00
#SBATCH --output=%x.%j.out
# gpuk nodes see a different /cache/home (amarel-gpuk-nodes-have-separate-home).
#SBATCH --exclude=gpuk[001-018]
#
# Behaviour-clone Cirno's state policy (scripts/train_bc_state.py). Arguments go to the trainer:
#   cd ~/sokubot-runs && DEPLOYED_EXPECT="$(cat ~/SokuBot/DEPLOYED)" sbatch --export=ALL \
#       ~/SokuBot/ops/amarel/bc_train.slurm --bank /scratch/$USER/bc-bank \
#       --out ~/sokubot-runs/bc/bc-cirno-s0.pt --seed 0
set -uo pipefail
cd ~/SokuBot
if [ -n "${DEPLOYED_EXPECT:-}" ] && [ "$(cat DEPLOYED 2>/dev/null)" != "$DEPLOYED_EXPECT" ]; then
    echo "== $(hostname): home is not the submit host's; refusing"; exit 3
fi
echo "== $(date -Is) job ${SLURM_JOB_ID} on $(hostname) | $(cat DEPLOYED)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
~/venvs/sokubot/bin/python -m scripts.train_bc_state "$@"
