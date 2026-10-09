#!/bin/bash
#SBATCH --job-name=sokubot-upstream
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=8000
#SBATCH --time=02:00:00
#SBATCH --output=%x.%A_%a.out
#
# Upstream of the threat (docs/experiments/2026-10-09-upstream-prereg.md). 0 H (BC s0's held-out
# human replays vs Yuyuko), 1 B1 (BC s0 vs the COM), 2 B2 (BC s0 vs BC-Yuyuko); descriptive: 3-4 PPO
# (scored by its own policy), 5 the coupled BC (bc-all). Then, on the login node:
#   python -m scripts.upstream report --human $OUT/H.npz --bots $OUT/B1.npz $OUT/B2.npz
#
#   cd ~/sokubot-runs/upstream && OUT=$PWD sbatch --array=0-5 ~/SokuBot/ops/amarel/upstream.slurm
set -euo pipefail
cd ~/SokuBot
: "${OUT:?}"
export PYTHONPATH=$PWD OMP_NUM_THREADS=2
EV=/scratch/$USER/vscom-eval
BC=~/sokubot-runs/bc/bc-cirno-s0.pt
PPO=~/sokubot-runs/vscom-bcppo-s0-sq/policy_at_50M.pt
echo "== $(date -Is) task $SLURM_ARRAY_TASK_ID on $(hostname) | $(cat DEPLOYED)"
case $SLURM_ARRAY_TASK_ID in
    0) args=(--name H --heldout "$BC" --bank /scratch/$USER/bc-bank --captures /scratch/$USER/statecap-soku --opponent 7 --ckpt "$BC") ;;
    1) args=(--name B1 --dirs "$EV/bc-ind*_c7" --ckpt "$BC") ;;
    2) args=(--name B2 --dirs "$EV/bcc-v-byu*_c7" --ckpt "$BC") ;;
    3) args=(--name P1 --dirs "$EV/ppo-ind*_c7" --ckpt "$PPO") ;;
    4) args=(--name P2 --dirs "$EV/ppo-v-byu*_c7" --ckpt "$PPO") ;;
    5) args=(--name BCall --dirs "$EV/bc-all-t*_c7" --ckpt "$BC") ;;
esac
~/venvs/sokubot/bin/python -m scripts.upstream profile "${args[@]}" --out "$OUT/${args[1]}.npz"
echo "== $(date -Is) done"
