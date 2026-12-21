#!/bin/bash
# Same job through Apptainer instead of conda (HPC3 has Apptainer, no Docker; `apptainer pull docker://` works).
# First time:  apptainer pull /pub/$USER/pytorch.sif docker://pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
#SBATCH --job-name=booster-ppo-sif
#SBATCH -p free-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/pub/%u/logs/%x-%j.out
SIF=/pub/$USER/pytorch.sif
cd "$SLURM_SUBMIT_DIR"
apptainer exec --nv --bind "$PWD" "$SIF" bash -c "
  pip install --user -q cvxpy clarabel matplotlib mujoco &&
  python scripts/train.py --task ${TASK:-terminal} --mode ${MODE:-residual} --device cuda --n-envs 4096 --n-steps 32 --total-steps ${STEPS:-1e8}"
