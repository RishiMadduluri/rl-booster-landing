#!/bin/bash
# Three PPO seeds sharing one GPU of the free, preemptible partition (one run leaves the GPU mostly idle).
# Submit through hpc3/submit.sh. free-gpu costs 0 units, but HPC3 cancels (does not requeue) preempted jobs,
# so submit.sh adds one backup job that starts only if this one fails; the trainer resumes from state.pt.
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
nvidia-smi --query-gpu=name --format=csv,noheader
pids=()
for s in ${SEEDS:-0 1 2}; do
  out=$B/runs/${NAME}_s$s; mkdir -p "$out"
  $PY scripts/train.py --task "$TASK" --mode guided --seed $s --device cuda \
    --n-envs ${NENVS:-16384} --n-steps 32 --minibatches 8 --epochs 4 --gamma 0.999 --lam 0.98 --target-kl 0.005 \
    --max-lr 3e-4 --critic-warmup 60 --guide-std 0.5 --std-floor 0.3 $EXTRA ${GAINS:+--gains "$GAINS"} \
    --total-steps "$STEPS" --eval-every 50 --log-every 20 ${INIT:+--init-from "$INIT"} --out "$out" >> "$out/train.log" 2>&1 &
  pids+=($!)
done
# tuned base gains, if a tuner result for this task is in booster/tuned_gains.json, arrive through GAINS
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
tail -n 1 $B/runs/${NAME}_s*/train.log | cut -c1-300
exit $rc
