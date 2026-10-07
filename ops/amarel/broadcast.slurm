#!/bin/bash
#SBATCH --job-name=sokubot-broadcast
#SBATCH --partition=main
#SBATCH --cpus-per-task=6
#SBATCH --mem=12000
#SBATCH --time=2-00:00:00
#SBATCH --exclude=halk[0001-0159]
#SBATCH --output=/home/ajt270/sokubot-runs/%x.%j.out
#
# The SokuBot Livestream recorder (scripts/broadcast.py): one Lunatic COM match at a time with the
# newest policy, recorded and transcoded into ~/sokubot-runs/dashboard/games for the SokuBot Live
# page. Small on purpose -- one game -- so it takes few slots from training.
#
#   cd ~/sokubot-runs && sbatch ~/SokuBot/ops/amarel/broadcast.slurm                 # the loop
#   cd ~/sokubot-runs && ARGS="--once --char 17" sbatch --time=00:40:00 \
#       ~/SokuBot/ops/amarel/broadcast.slurm                                          # one test match
set -uo pipefail
[ -f "/scratch/$USER/sfe-game-base/th123.exe" ] || { echo "no /scratch/$USER/sfe-game-base"; exit 2; }
cd ~/SokuBot
echo "== $(date -Is) broadcast on $(hostname) | $(cat DEPLOYED)"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
~/venvs/sokubot/bin/python -m scripts.broadcast ${ARGS:-}
