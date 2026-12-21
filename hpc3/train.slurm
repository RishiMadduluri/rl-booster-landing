#!/bin/bash
# PPO on a free, preemptible HPC3 GPU. Untested on HPC3: run `sinfo` first and check partition / gres names.
# Preemption-safe: --requeue + the trainer resumes from runs/<name>/state.pt automatically.
#SBATCH --job-name=booster-ppo
#SBATCH -p free-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --array=0                         # seed(s); sweep.sh overrides with --array=<seed>
#SBATCH --output=/pub/%u/logs/%x-%A_%a.out
set -e
module load miniconda3/23.5.2
source activate booster || conda activate booster
cd "$SLURM_SUBMIT_DIR"
TASK=${TASK:-terminal}; MODE=${MODE:-residual}; STEPS=${STEPS:-1e8}; INIT=${INIT:-}
SEED=$SLURM_ARRAY_TASK_ID
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/bench.py --device cuda --task "$TASK"
python scripts/train.py --task "$TASK" --mode "$MODE" --seed "$SEED" --device cuda \
    --n-envs 4096 --n-steps 32 --minibatches 8 --total-steps "$STEPS" \
    ${INIT:+--init-from "$INIT"} --out "runs/${TASK}_${MODE}_s${SEED}"
python scripts/evaluate.py --tasks "$TASK" --controllers cascade \
    --checkpoints "runs/${TASK}_${MODE}_s${SEED}/last.pt" --episodes 1000 --device cuda \
    --out "results/hpc3_${TASK}_${MODE}.md"
