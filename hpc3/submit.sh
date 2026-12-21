#!/bin/bash
# bash hpc3/submit.sh NAME TASK STEPS [INIT]     3 seeds on one free GPU + one backup job
# RCIC rules: no jobs in $HOME, no compute on login nodes, free partitions only.
# The code is copied per run name, so later edits never change a run that resumes after preemption.
set -e
B=/pub/$USER/booster; export NAME=$1 TASK=$2 STEPS=$3 INIT=$4
mkdir -p "$B/logs" "$B/runs" "$B/code/$NAME"
rsync -a --exclude .git --exclude runs --exclude renders --exclude __pycache__ "$(dirname "$0")/../" "$B/code/$NAME/"
cd "$B/code/$NAME"
# base controller = search-tuned cascade for this task, when booster/tuned_gains.json has one
export GAINS=$(python3 -I -c "import json,sys,os; f='booster/tuned_gains.json'; d=json.load(open(f)) if os.path.exists(f) else {}; print(json.dumps(d[sys.argv[1]]['params']) if sys.argv[1] in d else '')" "$TASK")
j=$(sbatch --parsable -J "$NAME" hpc3/rl.slurm)
b=$(sbatch --parsable -J "$NAME-b" --dependency=afternotok:$j hpc3/rl.slurm)
echo "$NAME: job $j, backup $b (runs only if $j is preempted)"
