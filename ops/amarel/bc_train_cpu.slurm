#!/bin/bash
#SBATCH --job-name=sokubot-bc-cpu
#SBATCH --partition=main
#SBATCH --cpus-per-task=64
#SBATCH --mem=160000
#SBATCH --time=12:00:00
#SBATCH --output=%x.%j.out
#SBATCH --exclude=halk[0001-0159]
#
# bc_train.slurm on a CPU node. The policy is a 3x512 MLP, so a 64-core node trains it in hours;
# the gpu partition's queue estimated a start 33 h away on 2026-10-04. Arguments go to the trainer:
#   cd ~/sokubot-runs && sbatch ~/SokuBot/ops/amarel/bc_train_cpu.slurm --bank /scratch/$USER/bc-bank \
#       --out ~/sokubot-runs/bc/bc-cirno-s0.pt --seed 0 --device cpu
set -uo pipefail
cd ~/SokuBot
echo "== $(date -Is) job ${SLURM_JOB_ID} on $(hostname) | $(cat DEPLOYED) | $(nproc) cpus"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-64} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-64}
~/venvs/sokubot/bin/python -m scripts.train_bc_state "$@"
