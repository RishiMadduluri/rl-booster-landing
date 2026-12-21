#!/bin/bash
# One-time setup on UCI HPC3 (run on a login node). Follows RCIC's conda guide:
# module load miniconda3, never install into base. Adjust the version to what `module avail miniconda3` shows.
set -e
module load miniconda3/23.5.2
conda create -y -n booster python=3.11
source activate booster || conda activate booster
# CUDA build of PyTorch from PyPI (bundles its own CUDA runtime); pick the wheel matching the node driver if needed
pip install torch numpy cvxpy clarabel matplotlib pytest mujoco
cd "$(dirname "$0")/.." && python -m pytest -q tests
echo "ok: env 'booster' ready. Next: sbatch hpc3/train.slurm"
