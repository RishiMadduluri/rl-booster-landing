#!/bin/bash
# Tune the classical cascade (training-side seeds only) so the RL comparison is fair.
#SBATCH -J tune
#SBATCH -p free-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:50:00
#SBATCH --output=/pub/%u/booster/logs/%x.%j.out
B=/pub/$USER/booster; cd $B/code/burn_v1; mkdir -p $B/tuned
export XDG_CACHE_HOME=$TMPDIR PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
for t in landing_burn landing_burn_sensed catch burn_catch; do
  $B/env/bin/python scripts/tune_cascade_gpu.py --task $t --minutes 30 --out $B/tuned/$t.json > $B/tuned/$t.log 2>&1 &
done; wait; tail -n 25 $B/tuned/*.log
