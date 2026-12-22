#!/bin/bash
# Same-start comparison of the classical controllers and three RL seeds, PyTorch and MuJoCo. Run the held-out seed once.
#   CODE=sensed_wide RUN=sensed_wide TASK=landing_burn_sensed SD=12345 sbatch -J final hpc3/final.slurm
#SBATCH -p free-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/pub/%u/booster/logs/%x.%j.out
B=/pub/$USER/booster; PY=$B/env/bin/python; cd $B/code/$CODE || exit 1
export XDG_CACHE_HOME=$TMPDIR PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
O=$B/compare/${RUN}_${TASK}_$SD; mkdir -p $O $TMPDIR/m; for s in 0 1 2; do cp $B/runs/${RUN}_s$s/best.pt $TMPDIR/m/s$s.pt; done
P=${BASES:-cascade,tuned,tuned_est},$TMPDIR/m/s0.pt,$TMPDIR/m/s1.pt,$TMPDIR/m/s2.pt
$PY scripts/final_compare.py --task $TASK --policies $P --episodes ${N:-16384} --device cuda --seed $SD --out $O/torch.json &
for p in ${P//,/ }; do $PY scripts/final_compare.py --task $TASK --policies $p --episodes ${NMJ:-500} --backend mujoco --seed $SD --out $O/mj_$(basename $p .pt).json & done; wait
$PY - $O <<'E'
import glob, json, sys
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    d = json.load(open(f))
    for r in d["rows"]:
        print("ROW", json.dumps({"backend": d["backend"], "seed": d["seed"], "n": d["episodes"], **{k: v for k, v in r.items() if k != "spec"}}))
E
