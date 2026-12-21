#!/bin/bash
# Gain search for the airflow-aware cascade (training-side seeds only). RUNS is a list of task:seed, all on one free GPU.
#   RUNS="landing_burn_sensed:0 landing_burn_sensed:1" sbatch hpc3/tune_aero.slurm
#SBATCH -J tune_aero
#SBATCH -p free-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=/pub/%u/booster/logs/%x.%j.out
B=/pub/$USER/booster; cd $B/code/${CODE:-tune_aero} || exit 1; O=$B/tuned_${CODE:-aero}; mkdir -p $O
export XDG_CACHE_HOME=$TMPDIR PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
for r in $RUNS; do t=${r%%:*}; s=${r##*:}
  $B/env/bin/python scripts/tune_cascade_gpu.py --task $t --aero --seed $s --minutes ${MINUTES:-25} --out $O/${t}_$s.json > $O/${t}_$s.log 2>&1 &
done; wait; tail -qn 1 $O/*.log | cut -c1-200
