#!/bin/bash
#SBATCH --job-name=sokubot-gym-watchdog
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=8000
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/ajt270/sokubot-runs/%x.%j.out
#SBATCH --exclude=halk[0001-0159]
#
# Runs a set of real-game PPO runs unattended (the user's laptop, and with it the session, may be
# offline). The runs are lines "<run> <learner job> <first actor job> <seed>" in $JOBS:
#
#   cd ~/sokubot-runs && JOBS=~/sokubot-runs/cur-jobs.txt WLOG=~/sokubot-runs/cur-watchdog.txt \
#       sbatch --export=ALL --job-name=sokubot-cur-watchdog ~/SokuBot/ops/amarel/vscom_watchdog.slurm
#
#   1. staged launch: once a run's checks pass (scripts/vscom_run_check.py), scale its actors to 40
#      tasks (or adopt a scale-out recorded in <run dir>/scaled.jobid);
#      a FAIL cancels that run (learner + actors) so nothing sits idle on thousands of CPUs.
#   2. stall guard: a running learner whose decisions stop for 45 min is cancelled.
#   3. when a run is DONE: the 20-character eval grid (Lunatic + Normal, 10 matches) on its final
#      snapshot, with Cirno's slot-0 deck, into ~/sokubot-runs/vscom-eval-deck.
#   4. when everything is evaluated: the report, then /scratch cleanup.
# Every action is appended to ~/sokubot-runs/gym-watchdog.txt.
set -uo pipefail
cd ~/SokuBot
PY=~/venvs/sokubot/bin/python
R=~/sokubot-runs
EVAL=${EVAL:-$R/vscom-eval-deck}
JOBS=${JOBS:-$R/gym-jobs.txt}
WLOG=${WLOG:-$R/gym-watchdog.txt}
EVAL_YUY=${EVAL_YUY:-$R/vscom-eval-yuylevels}
mkdir -p "$EVAL_YUY"
mkdir -p "$EVAL"
# One line per run in ~/sokubot-runs/gym-jobs.txt: "<run> <learner job> <first actor job> <seed>".
declare -A LEARNER ACTOR0 SEED
RUNS=""
while read -r r l a s; do
    [ -z "$r" ] && continue
    RUNS="$RUNS $r"; LEARNER[$r]=$l; ACTOR0[$r]=$a; SEED[$r]=$s
done < "$JOBS"
declare -A STATUS SCALED EVALJOB LASTDEC LASTCHANGE
EVAL_BASE=$(cat "$EVAL/baseline.jobid" 2>/dev/null || echo "")
log() { echo "[$(date -Is)] $*" | tee -a "$WLOG"; }
log "watchdog $SLURM_JOB_ID up | $(cat DEPLOYED) | jobs $JOBS -> eval $EVAL | runs$RUNS"
for r in $RUNS; do
    STATUS[$r]=staged; LASTCHANGE[$r]=$(date +%s); LASTDEC[$r]=0
    # A scale-out made by hand (or by an earlier watchdog) is recorded in the run dir.
    [ -f "$R/vscom-$r/scaled.jobid" ] && SCALED[$r]=$(cat "$R/vscom-$r/scaled.jobid")
done

cancel_run() {   # $1 run, $2 reason
    scancel "${LEARNER[$1]}" "${ACTOR0[$1]}" ${SCALED[$1]:+"${SCALED[$1]}"} 2>/dev/null
    STATUS[$1]=cancelled
    log "CANCELLED $1: $2"
}

while true; do
    for r in $RUNS; do
        dir=$R/vscom-$r
        st=${STATUS[$r]}
        [ "$st" = cancelled ] || [ "$st" = evaluating ] || [ "$st" = failed ] && continue
        lstate=$(squeue -h -j "${LEARNER[$r]}" -o %T 2>/dev/null | head -1)
        if [ -f "$dir/DONE" ] && [ -z "$lstate" ]; then
            snap=$(ls "$dir"/policy_v*.pt 2>/dev/null | sort | tail -1)
            plan=$EVAL/plan-$r.txt
            : > "$plan"
            for level in 3 1; do for c in $(seq 0 19); do echo "$r $snap $level $c" >> "$plan"; done; done
            j=$(cd "$R" && PLAN=$plan OUT=$EVAL MATCHES=10 sbatch --parsable --job-name=vscom-eval-$r \
                --array=1-40 ~/SokuBot/ops/amarel/vscom_eval.slurm)
            EVALJOB[$r]=$j; STATUS[$r]=evaluating
            log "DONE $r ($(cat "$dir/DONE")) -> eval grid $j on $(basename "$snap")"
            # Yuyuko at Easy/Normal/Hard, 20 matches (Lunatic is in the grid), for the final policy
            # and every equal-budget snapshot the run saved (--snapshot-at: policy_at_<N>M.pt).
            pairs=("$r:$snap")
            for p in "$dir"/policy_at_*M.pt; do
                [ -f "$p" ] || continue
                b=$(basename "$p" .pt); pairs+=("$r-at${b#policy_at_}:$p")
            done
            for pair in "${pairs[@]}"; do
                name=${pair%%:*}; pol=${pair#*:}
                [ -f "$pol" ] || continue
                yp=$EVAL_YUY/plan-$name.txt; : > "$yp"
                # Easy and Hard only. Normal and Lunatic Yuyuko are grid cells with the SAME tag, and
                # two jobs on one tag share a scratch dir and break each other's games (2026-10-01).
                for level in 0 2; do echo "$name $pol $level 7" >> "$yp"; done
                yj=$(cd "$R" && PLAN=$yp OUT=$EVAL_YUY MATCHES=20 sbatch --parsable \
                    --job-name=vscom-eval-yuy-$name --array=1-2 ~/SokuBot/ops/amarel/vscom_eval.slurm)
                log "  Yuyuko by level for $name: $yj"
                if [ "$name" != "$r" ]; then
                    gp=$EVAL/plan-$name.txt; : > "$gp"
                    for level in 3 1; do for c in $(seq 0 19); do echo "$name $pol $level $c" >> "$gp"; done; done
                    gj=$(cd "$R" && PLAN=$gp OUT=$EVAL MATCHES=10 sbatch --parsable                         --job-name=vscom-eval-$name --array=1-40 ~/SokuBot/ops/amarel/vscom_eval.slurm)
                    log "  grid for $name: $gj"
                fi
            done
            continue
        fi
        if [ -z "$lstate" ]; then
            scancel "${ACTOR0[$r]}" ${SCALED[$r]:+"${SCALED[$r]}"} 2>/dev/null
            STATUS[$r]=failed
            log "FAILED $r: learner ${LEARNER[$r]} left the queue without DONE (see its .out)"
            continue
        fi
        if [ "$lstate" != RUNNING ]; then
            LASTCHANGE[$r]=$(date +%s)          # pending or requeued: no stall clock
            continue
        fi
        chk=$($PY ~/SokuBot/scripts/vscom_run_check.py "$dir" 2>&1 | tail -1)
        case "$chk" in
            FAIL*) cancel_run "$r" "$chk"; continue ;;
            OK*)
                if [ -z "${SCALED[$r]:-}" ]; then
                    SCALED[$r]=$(cd "$R" && RUN_DIR=$dir PROCS=4 GAMES=2 CPG=4 SEED=${SEED[$r]} \
                        sbatch --parsable --job-name=vscom-actors-$r --array=1-39 \
                        --cpus-per-task=34 --mem=16000 ~/SokuBot/ops/amarel/vscom_actors.slurm)
                    log "checks passed for $r, scaled out: actors ${SCALED[$r]} | $chk"
                    echo "${SCALED[$r]}" > "$dir/scaled.jobid"
                fi ;;
        esac
        # A stall only counts while the run's actors are RUNNING: queued actors (low fair-share)
        # leave a healthy learner at 0 decisions, and bcppo-s1 was cancelled for exactly that.
        jobs="${ACTOR0[$r]}${SCALED[$r]:+,${SCALED[$r]}}"
        if [ "$(squeue -h -t R -j "$jobs" 2>/dev/null | wc -l)" = "0" ]; then
            LASTCHANGE[$r]=$(date +%s)
            continue
        fi
        dec=$(tail -1 "$dir/log.jsonl" 2>/dev/null | $PY -c "import json,sys; print(json.loads(sys.stdin.read())['decisions'])" 2>/dev/null || echo 0)
        now=$(date +%s)
        if [ "$dec" != "${LASTDEC[$r]}" ]; then
            LASTDEC[$r]=$dec; LASTCHANGE[$r]=$now
        elif [ $((now - LASTCHANGE[$r])) -gt 2700 ]; then
            cancel_run "$r" "no new decisions for 45 min while the learner ran (at $dec)"
        fi
    done
    # Hourly progress line.
    if [ $(( $(date +%s) / 60 % 60 )) -lt 5 ]; then
        for r in $RUNS; do log "progress $r: ${STATUS[$r]} | $($PY ~/SokuBot/scripts/vscom_run_check.py "$R/vscom-$r" 2>&1 | tail -1)"; done
    fi
    # Finished when every run is evaluated, cancelled or failed and no eval job is left.
    pending=0
    for r in $RUNS; do
        case "${STATUS[$r]}" in staged) pending=1 ;; esac
    done
    if [ "$pending" = 0 ]; then
        left=$(squeue -h -u "$USER" -o %j | grep -c "vscom-eval\|vscom-actors\|vscom-learner")
        if [ "$left" = 0 ]; then
            $PY -m scripts.vscom_eval_report "$EVAL" > "$EVAL/report.txt" 2>&1
            log "ALL FINISHED. Report: $EVAL/report.txt"
            rm -rf /scratch/$USER/vscom-eval; for r in $RUNS; do rm -rf "/scratch/$USER/vscom-work/vscom-$r"; done
            log "scratch cleaned: $(ls /scratch/$USER | tr '\n' ' ')"
            exit 0
        fi
    fi
    sleep 300
done
