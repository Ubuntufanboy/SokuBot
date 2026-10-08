#!/bin/bash
#SBATCH --job-name=sokubot-bc-bank
#SBATCH --partition=main
#SBATCH --cpus-per-task=64
#SBATCH --mem=180000
#SBATCH --time=06:00:00
#SBATCH --output=%x.%j.out
#SBATCH --exclude=halk[0001-0159]
#
# The BC bank from captured sokureplays replays (scripts/build_bc_bank.py), on one 64-core node:
#   cd ~/sokubot-runs && OUT=/scratch/$USER/bc-bank sbatch ~/SokuBot/ops/amarel/bc_bank.slurm
#   OUT=/scratch/$USER/bc-bank-pilot LIMIT=500 sbatch ...        # the pilot
#   OUT=/scratch/$USER/bc-bank-yuyuko CHAR=7 sbatch -c 16 --mem 24000 -t 1:00:00 ...   # Yuyuko's side
set -uo pipefail
cd ~/SokuBot
: "${OUT:?}"
echo "== $(date -Is) on $(hostname) | $(cat DEPLOYED)"
export OMP_NUM_THREADS=1
~/venvs/sokubot/bin/python -m scripts.build_bc_bank --captures "${CAPTURES:-/scratch/$USER/statecap-soku}" \
    --selection ~/sokureplays/selection.jsonl --meta ~/sokureplays/meta_sel.json \
    --out "$OUT" --workers $(( ${SLURM_CPUS_PER_TASK:-64} - 2 )) ${LIMIT:+--limit "$LIMIT"} \
    ${CHAR:+--char "$CHAR"}
