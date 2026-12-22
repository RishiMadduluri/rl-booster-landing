# First prompt for the Claude Code session on HPC3

Paste this into the Claude Code session running on the HPC3 login node, in `~/booster` (the cloned repo).

```text
Read .claude/CLAUDE.md (especially "Running on HPC3") and docs/PLAN.md. You are on a UCI HPC3 LOGIN node: never run
training or long evaluation here; everything heavier than tests goes through Slurm.

1. Setup: run `bash hpc3/setup.sh` (conda env "booster" via module miniconda3; adjust the module version to
   what `module avail miniconda3` lists). Then `sinfo -o "%P %G %l %a"` and pick the GPU partition I can use
   for free (free-gpu, or free-gpu32 if it lists GPUs); tell me what you chose and why.
2. Smoke test on a GPU node: `srun -p <partition> --gres=gpu:1 -c 4 --mem=16G -t 00:20:00 --pty bash`, then
   `conda activate booster && python scripts/bench.py --device cuda` and a 2e6-step training run
   (`python scripts/train.py --task terminal --mode residual --device cuda --n-envs 4096 --n-steps 32 --total-steps 2e6`).
   Report steps/s and GPU memory. If anything fails on CUDA, fix it in the code and commit.
3. Pick n-envs from the benchmark (largest that keeps steps/s rising), put it in hpc3/train.slurm, and submit the
   sweep: `bash hpc3/sweep.sh` (residual PPO on landing_burn, landing_burn_dr, catch + a flat-PPO curriculum,
   3 seeds, 1e8 steps each). Jobs are preemptible; the trainer resumes from runs/<name>/state.pt on requeue.
4. While it runs, check `squeue -u $USER` and the logs in /pub/$USER/logs every so often; if success_recent stays
   at 0 for flat PPO after 2e7 steps on drop, follow the docs/PLAN.md M3 fallbacks (smaller init std, action repeat,
   BC warm start from the cascade) and resubmit. Keep a log of every change in results/hpc3_log.md.
5. When jobs finish: evaluate every checkpoint against the cascade on 1000 held-out episodes
   (`python scripts/evaluate.py --tasks <task> --controllers cascade --checkpoints <ckpt> --episodes 1000 --device cuda`,
   inside an sbatch or srun job), then rebuild the showcase with the best checkpoint per stage:
   `python scripts/build_showcase.py --rl landing_burn=<ckpt> --rl catch=<ckpt> --rl landing_burn_dr=<ckpt> --recompute-robustness --robust-task landing_burn`
   (as a CPU job: `srun -p free -c 8 --mem=16G -t 02:00:00 ...`).
6. Commit results/, showcase/, small last.pt checkpoints (not state.pt) and hpc3_log.md to a branch
   `hpc3-results` and push it. Summarise: success per stage with 95% CIs vs the cascade, seeds, steps, GPU hours.
Ask me before using any paid resource or anything outside the free partitions.
```
