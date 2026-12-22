#!/bin/bash
# Gain-scheduling RL (one decision per second) on the search-tuned cascade + Kalman filter. Three seeds on one free GPU.
#   TASK=landing_burn_sensed NAME=sensed_s1 sbatch -J sensed_s1 hpc3/sched.slurm      (from the copied code folder)
#SBATCH -p free-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=05:00:00
#SBATCH --output=/pub/%u/booster/logs/%x.%j.out
B=/pub/$USER/booster; PY=$B/env/bin/python
export XDG_CACHE_HOME=$TMPDIR MPLCONFIGDIR=$TMPDIR PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
cd "$B/code/$NAME" || exit 1
GAINS=$($PY -c "import json,sys; print(json.dumps(json.load(open('booster/tuned_gains_est.json'))[sys.argv[1]]['params']))" "$TASK")
nvidia-smi --query-gpu=name --format=csv,noheader
pids=()
for s in ${SEEDS:-0 1 2}; do
  out=$B/runs/${NAME}_s$s; mkdir -p "$out"
  $PY scripts/train.py --task "$TASK" --mode sched --estimator true --seed $s --device cuda --n-envs ${NENVS:-16384} --n-steps 16 \
    --minibatches 8 --epochs 6 --gamma 0.997 --lam 0.97 --target-kl 0.01 --max-lr 1e-3 --std-floor 0.3 --critic-warmup 6 \
    --gains "$GAINS" --total-steps ${STEPS:-1e8} --eval-every 10 --eval-envs 4096 --log-every 5 --out "$out" $EXTRA >> "$out/train.log" 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
tail -n 1 $B/runs/${NAME}_s*/train.log | cut -c1-300
exit $rc
