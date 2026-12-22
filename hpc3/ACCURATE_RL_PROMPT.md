# Paste into a Claude Code session on HPC3 (after the current training round)

Pull the `accurate-vehicle` branch of this repo and read CLAUDE.md and README.md ("Accurate vehicle and sim vs real").
Then run GPU RL on the accurate presets, starting from the search-tuned controllers. Submit Slurm jobs (never train on
the login node), reuse hpc3/train.slurm's environment, keep `--requeue` and `--resume true`, and write each run to
runs/<name>. Use `--gamma 0.999` (a 0.99 discount can't see the landing reward over a 30 s burn; see
scripts/diagnose_rl.py) and `--beta 1.0` for residual runs (0.5 can't represent the fixes the search found).

Runs, 3 seeds each, 4096 envs, 1e8 steps unless a run plateaus earlier:
1. Falcon 9 full burn, residual on the robust tuned cascade:
   `python scripts/train.py --task landing_burn_f9 --vehicle falcon9_b5 --mode residual --base-gains landing_burn_f9 --beta 1.0 --gamma 0.999 --init-log-std -2.0 --lr 1e-4 --device cuda --n-envs 4096 --n-steps 32 --total-steps 1e8 --out runs/f9_residual_s<seed> --seed <seed>`
2. Same, gains mode with action chunks: `--mode gains --chunk 20` (no beta).
3. Super Heavy tower catch, residual on the tuned catch cascade (98.7% already; aim for robustness):
   add `--task catch_sh --vehicle superheavy_b2 --base-gains catch_sh`, and also a run with wind and gusts doubled
   if you add a `catch_sh_dr` task to booster/vehicles.py (obs_noise and randomize_vehicle on).
Evaluate every checkpoint on held-out seed 12345 with 500 episodes:
`python scripts/evaluate.py --tasks landing_burn_f9 --vehicle falcon9_b5 --controllers tuned --checkpoints runs/f9_residual_s0/last.pt --episodes 500`
and append to results/. Commit results and checkpoints (not state.pt) as RishiMadduluri <madduluri.rishi@gmail.com>,
no co-author trailers, no signing, and push to `accurate-vehicle`.

Optional, GPU renders: download Blender 4.2 LTS for Linux into $HOME on a GPU node and run
`python scripts/make_video.py --traj video/traj_f9/landing_burn_f9_Cascade_falcon9_b5_real_06.json --cut broadcast --res 1920x1080 --samples 64 --out video/out/landing_broadcast_1080.mp4`
after pointing `blender` on PATH at it (the scene is written for Blender 4.0-4.2 EEVEE; it has not been tested on 4.2 yet).
