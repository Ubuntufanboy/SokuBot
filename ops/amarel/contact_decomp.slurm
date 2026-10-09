#!/bin/bash
#SBATCH --job-name=sokubot-contact
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=8000
#SBATCH --time=02:00:00
#SBATCH --output=%x.%A_%a.out
#
# The contact decomposition (docs/experiments/2026-10-08-contact-decomposition-prereg.md, as
# amended): tasks 0-9 profile stage A's five Cirno-vs-Yuyuko groups at LEAD 5 (the reading) and
# LEAD 10 (descriptive), tasks 10-13 run stage C for one checkpoint each. Then, on the login node:
#   python -m scripts.contact_decomp verdict --human $OUT/A5-human.json --bots $OUT/A5-{bc-com,ppo-com,bc-bcyu,ppo-bcyu}.json
#
#   cd ~/sokubot-runs/contact-decomp && OUT=$PWD sbatch --array=0-13 ~/SokuBot/ops/amarel/contact_decomp.slurm
set -euo pipefail
cd ~/SokuBot
: "${OUT:?}"
export PYTHONPATH=$PWD OMP_NUM_THREADS=2
PY=~/venvs/sokubot/bin/python
EV=/scratch/$USER/vscom-eval
BANK=/scratch/$USER/bc-bank
CAP=/scratch/$USER/statecap-soku
echo "== $(date -Is) task $SLURM_ARRAY_TASK_ID on $(hostname) | $(cat DEPLOYED)"
groups=(human bc-com ppo-com bc-bcyu ppo-bcyu)
dirs=("" "$EV/bc-ind*_c7" "$EV/ppo-ind*_c7" "$EV/bcc-v-byu*_c7" "$EV/ppo-v-byu*_c7")
ckpts=(bc-cirno-s0 bc-cirno-s1 ft-threat-s0 ft-control-s0)
t=$SLURM_ARRAY_TASK_ID
if [ "$t" -lt 10 ]; then
    g=$((t % 5)); lead=$([ "$t" -lt 5 ] && echo 5 || echo 10)
    if [ "$g" -eq 0 ]; then
        src=(--bank "$BANK" --captures "$CAP" --opponent 7 --n 300 --seed 0)
    else
        src=(--dirs "${dirs[$g]}")
    fi
    $PY -m scripts.contact_decomp profile --name "${groups[$g]}" "${src[@]}" --lead "$lead" \
        --json "$OUT/A${lead}-${groups[$g]}.json"
else
    c=${ckpts[$((t - 10))]}
    $PY -m scripts.bc_guard_check --bank "$BANK" --captures "$CAP" \
        --ckpt ~/sokubot-runs/bc/$c.pt --json "$OUT/C-$c.json"
fi
echo "== $(date -Is) done"
