#!/bin/bash
# Learned flight planner, one seed per free GPU. Resumes from state.pt after preemption.
#   CODE=planner TASK=landing_burn_sensed SEED=0 sbatch -J plan_s0 hpc3/planner.slurm
#SBATCH -p free-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/pub/%u/booster/logs/%x.%j.out
B=/pub/$USER/booster; cd $B/code/$CODE || exit 1
export XDG_CACHE_HOME=$TMPDIR PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
O=$B/runs/${CODE}_${TASK}_s$SEED; mkdir -p $O; nvidia-smi --query-gpu=name --format=csv,noheader
$B/env/bin/python scripts/train_planner.py --task $TASK --device cuda --seed $SEED --minutes ${MINUTES:-75} --batches ${BATCHES:-4} --out $O >> $O/train.log 2>&1; rc=$?
tail -n 2 $O/train.log; exit $rc
