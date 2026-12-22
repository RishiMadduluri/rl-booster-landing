# Renting a GPU instead of HPC3

Use this only when HPC3's free partitions are busy. Prices are from your knowledge base copy of the
providers' pages (Dec 20, 2026): RunPod RTX 4090 **$0.89/h** on demand, L40S $1.09/h, billed per second.
Check the live price before you start; nothing here has been bought or set up.

| Job | Steps | Estimated time on a 4090 | Estimated cost |
|---|---|---|---|
| One stage, one seed | 1e8 | 10-20 min (estimate: 100-200k steps/s; measure with `scripts/bench.py` first) | $0.15-0.30 |
| Full curriculum (5 stages) x 3 seeds x 2 modes | 3e9 | 5-10 h | $4.50-9 |
| Same plus the domain-randomisation and catch ablations | ~6e9 | 10-20 h | $9-18 |

Everything in the table stays under the $25 line. Flag anything bigger before running it.

## Steps (on a pod with the PyTorch template)
```bash
git clone <your repo> rl-booster-landing && cd rl-booster-landing     # or upload the folder
pip install -r requirements.txt mujoco
python -m pytest -q tests
python scripts/bench.py --device cuda
python scripts/train.py --task terminal --mode residual --device cuda --n-envs 8192 --n-steps 32 --total-steps 1e8
python scripts/evaluate.py --tasks terminal --controllers cascade --checkpoints runs/terminal_residual_s0/last.pt --episodes 1000 --device cuda
```
Stop the pod as soon as the run finishes; per-second billing keeps idle time cheap but not free.

Isaac Lab (photoreal, DreamLander-style) is the one thing that needs a cloud card: Isaac Sim's minimum is an
RTX 4080-class 16 GB GPU, above the 2070 Super. It is an optional extension, not part of the core plan.
