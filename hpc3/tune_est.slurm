#!/bin/bash
# Re-tune the cascade while it flies on the Kalman filter (training-side seeds only): the fair baseline under noise.
#SBATCH -J tune_est
#SBATCH -p free-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --output=/pub/%u/booster/logs/%x.%j.out
B=/pub/$USER/booster; cd $B/code/tune_est || exit 1; mkdir -p $B/tuned_est
export XDG_CACHE_HOME=$TMPDIR PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
for t in landing_burn landing_burn_sensed catch burn_catch; do
  $B/env/bin/python scripts/tune_cascade_gpu.py --task $t --estimator --start booster/tuned_gains.json --minutes 25 --out $B/tuned_est/$t.json > $B/tuned_est/$t.log 2>&1 &
done; wait; tail -n 1 $B/tuned_est/*.log
