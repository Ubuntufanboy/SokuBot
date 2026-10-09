#!/bin/bash
#SBATCH --job-name=sokubot-gshift
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=8000
#SBATCH --time=02:00:00
#SBATCH --output=%x.%A_%a.out
#
# Guard shift (docs/experiments/2026-10-09-guard-shift-prereg.md): the BC's P(away) on human vs its
# own threatened free states. 0 H (BC s0's held-out human replays vs Yuyuko), 1 B1 (BC s0 vs the
# COM), 2 B2 (BC s0 vs BC-Yuyuko), 3-4 PPO's states scored by BC s0 and by PPO (descriptive),
# 5 H over every opponent (descriptive). Then, on the login node:
#   python -m scripts.guard_shift report --human $OUT/H.npz --bots $OUT/B1.npz $OUT/B2.npz
#
#   cd ~/sokubot-runs/guard-shift && OUT=$PWD sbatch --array=0-5 ~/SokuBot/ops/amarel/guard_shift.slurm
set -euo pipefail
cd ~/SokuBot
: "${OUT:?}"
export PYTHONPATH=$PWD OMP_NUM_THREADS=2
EV=/scratch/$USER/vscom-eval
BC=~/sokubot-runs/bc/bc-cirno-s0.pt
PPO=~/sokubot-runs/vscom-bcppo-s0-sq/policy_at_50M.pt
HUM=(--heldout "$BC" --bank /scratch/$USER/bc-bank --captures /scratch/$USER/statecap-soku)
echo "== $(date -Is) task $SLURM_ARRAY_TASK_ID on $(hostname) | $(cat DEPLOYED)"
case $SLURM_ARRAY_TASK_ID in
    0) args=(--name H "${HUM[@]}" --opponent 7 --ckpt "$BC") ;;
    1) args=(--name B1 --dirs "$EV/bc-ind*_c7" --ckpt "$BC") ;;
    2) args=(--name B2 --dirs "$EV/bcc-v-byu*_c7" --ckpt "$BC") ;;
    3) args=(--name P1 --dirs "$EV/ppo-ind*_c7" --ckpt "$BC" "$PPO") ;;
    4) args=(--name P2 --dirs "$EV/ppo-v-byu*_c7" --ckpt "$BC" "$PPO") ;;
    5) args=(--name Hall "${HUM[@]}" --opponent -1 --ckpt "$BC") ;;
esac
name=${args[1]}
~/venvs/sokubot/bin/python -m scripts.guard_shift profile "${args[@]}" --out "$OUT/$name.npz"
echo "== $(date -Is) done"
