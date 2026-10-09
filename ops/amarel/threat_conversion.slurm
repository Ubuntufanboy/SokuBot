#!/bin/bash
#SBATCH --job-name=sokubot-threat
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=8000
#SBATCH --time=02:00:00
#SBATCH --output=%x.%A_%a.out
#
# Matched-threat conversion (docs/experiments/2026-10-09-matched-threat-prereg.md): one task per
# Cirno-vs-Yuyuko group, the contact decomposition's captures. Then, on the login node:
#   python -m scripts.threat_conversion report --human $OUT/human.json --bots $OUT/{bc-com,ppo-com,bc-bcyu,ppo-bcyu}.json
#
#   cd ~/sokubot-runs/threat-conversion && OUT=$PWD sbatch --array=0-7 ~/SokuBot/ops/amarel/threat_conversion.slurm
set -euo pipefail
cd ~/SokuBot
: "${OUT:?}"
export PYTHONPATH=$PWD OMP_NUM_THREADS=2
EV=/scratch/$USER/vscom-eval
echo "== $(date -Is) task $SLURM_ARRAY_TASK_ID on $(hostname) | $(cat DEPLOYED)"
# 0-4: the pre-registered groups; 5-7 (added 2026-10-09 after review, descriptive): the flicker
# test's coupled BC arm, the turtle (holds away every tick) and the timed-block oracle.
groups=(human bc-com ppo-com bc-bcyu ppo-bcyu bc-all turtle ppo-g-all30)
dirs=("" "$EV/bc-ind*_c7" "$EV/ppo-ind*_c7" "$EV/bcc-v-byu*_c7" "$EV/ppo-v-byu*_c7" "$EV/bc-all-t*_c7"
      "$EV/turtle-t1_L3_c7" "$EV/ppo-g-all30-t*_c7")
g=$SLURM_ARRAY_TASK_ID
if [ "$g" -eq 0 ]; then
    src=(--bank /scratch/$USER/bc-bank --captures /scratch/$USER/statecap-soku --opponent 7 --n 300 --seed 0)
else
    src=(--dirs "${dirs[$g]}")
fi
~/venvs/sokubot/bin/python -m scripts.threat_conversion profile --name "${groups[$g]}" "${src[@]}" \
    --json "$OUT/${groups[$g]}.json"
echo "== $(date -Is) done"
