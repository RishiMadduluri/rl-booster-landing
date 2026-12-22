# CLAUDE.md — rl-booster-landing

Context for Claude Code sessions working in this repo. Read this first, then docs/PLAN.md for milestones.

## Goal
A 3-D, 6-DoF simulation of a Falcon 9-class first stage doing its landing burn (and a Super Heavy-style tower catch), where an RL policy learns to land on its own, scored honestly against the classical stack SpaceX-style vehicles actually use: convex-optimisation guidance (lossless convexification, CVXGEN lineage) plus thrust-vector, grid-fin and RCS attitude control. Background and sources: docs/RESEARCH.md.

## Layout
```
booster/params.py        Vehicle / World / Task dataclasses, curriculum TASKS (drop, terminal, landing_burn, landing_burn_dr, catch)
booster/env.py           BoosterEnv: batched PyTorch 6-DoF env (CPU or CUDA), 23-D obs, 7-D action, reward
booster/mujoco_env.py    MujocoBoosterEnv: same forces via xfrc_applied, MuJoCo integration + legs/deck/tower contact
booster/controllers.py   CascadeController (batched), LCvxPlanner + LCvxController (cvxpy, CLARABEL)
booster/ppo.py           PPO (flat, residual, guided, sched), resumable
booster/ppo_chunked.py   earlier PPO variants: action chunks, gains mode, cloning warm start, reverse curriculum
booster/policies.py      load_agent (any RL checkpoint) and make_policy
booster/evaluate.py      run_episodes, Wilson CIs, failure breakdown
booster/viewer_template.html   three.js replay template
scripts/train.py | evaluate.py | render.py | mujoco_view.py | bench.py
tests/                   physics + MuJoCo tests (python -m pytest -q tests)
hpc3/                    Slurm + Apptainer for UCI HPC3 (free, preemptible GPUs)
cloud/runpod.md          rented-GPU option with costs
```

## Conventions (keep these)
- World frame ENU (x east, y north, z up), pad at the origin. Body z along the vehicle toward the nose; engine at −l_engine. Quaternions (w, x, y, z), body→world. MuJoCo free-joint angular velocity is in the body frame, same as `omega` here.
- Actions in [−1, 1]: throttle, gimbal x/y, attitude x/y/z (fins + RCS), ignite. One ignition only; throttle floor 40%.
- Units SI. Every vehicle number is tagged [pub] or [est] in params.py; keep tagging new ones.
- Both backends must compute forces with the same code path (`BoosterEnv._physics_step`); only `_integrate` and contact grading differ. If you change the force model, run `tests/test_mujoco.py::test_flight_matches_pytorch_twin`.
- Evaluation: held-out seed 12345 (training uses 0, 1, 2, ...). Report success with Wilson 95% CI, the failure breakdown, fuel on success, and always the cascade row next to any learned policy. ≥ 3 seeds for any RL claim.
- Never tune on the evaluation seed. Never change a success threshold to make a number look better; add a new column instead.
- Keep `runs/` checkpoints small; logs as JSON.

## Hard-won lessons (don't relearn them)
- A light Falcon-class stage **cannot hover**: 40% of one Merlin exceeds its weight. Any braking law that stops above the deck is fatal (the stage then climbs). The cascade's two-segment profile brakes 1.5 m/s² harder than minimum throttle in the last 40 m so the throttle always has room both ways.
- A 41 m stage with a 5° gimbal turns slowly (~0.2 rad/s² max). Cap tilt by altitude and stop chasing position in the last ~120 m; kill horizontal speed instead.
- Size thrust so the vertical component is right at the *current* tilt, and clamp the vertical request to what the engine can actually give before computing the tilt; otherwise a tiny lateral demand at minimum throttle becomes a 12° tilt.
- Legs sit 9 m off the axis: a 2° tilt touches one foot 0.3 m early. Guidance uses the lowest foot height, and both backends grade the lowest foot.
- PPO from scratch on the full task gets 0% in a few million steps (also Kumar & Dubey 2026). Use the curriculum, GPU-scale step counts, or residual RL.
- The shaping potential's descent profile must match the hoverslam physics, or shaping fights the controller.

## Commands
```
python -m pytest -q tests
python scripts/evaluate.py --tasks drop,terminal --controllers cascade --episodes 500
python scripts/evaluate.py --tasks terminal --controllers cascade --backend mujoco --episodes 100
python scripts/train.py --task terminal --mode residual --device cuda --n-envs 4096 --n-steps 32 --total-steps 1e8
python scripts/render.py --task terminal --checkpoint runs/terminal_residual_s0/last.pt --backend mujoco
python scripts/mujoco_view.py --task catch
```

## Machines
- Windows 11 + RTX 2070 Super 8 GB (PyTorch CUDA native; MuJoCo native; MJX/JAX GPU needs WSL2 or the Linux dual boot).
- UCI HPC3: `hpc3/setup.sh` once, then `sbatch hpc3/train.slurm` or `bash hpc3/curriculum.sh residual`. Free partitions are preemptible with a 3-day cap; the trainer resumes from `runs/<name>/state.pt`.
- Rented GPU: cloud/runpod.md. Ask before anything estimated over $25.

## Running on HPC3 (for the Claude Code session on the cluster)
- You are on a **login node**: install, edit, run tests and submit jobs only. Training, evaluation over 100+ episodes and `build_showcase.py` run inside `sbatch`/`srun`.
- Env: `bash hpc3/setup.sh` once (conda env `booster`). GPU partitions: check `sinfo`; free ones are preemptible with a 3-day cap and charge your one-time 1,000 core-hour allocation.
- Jobs: `hpc3/train.slurm` (one run; TASK, MODE, STEPS, INIT via `--export`), `hpc3/sweep.sh` (the main sweep), `hpc3/curriculum.sh` (chained stages), `hpc3/apptainer.slurm` (container route).
- GPU settings: `--device cuda --n-envs 4096 --n-steps 32` to start; raise n-envs while `scripts/bench.py` steps/s keeps rising and memory fits.
- Preemption: `--requeue` plus automatic resume from `runs/<name>/state.pt`. Don't delete state.pt while a job is queued.
- Results go back through git: branch `hpc3-results`, with results/, showcase/ and small `last.pt` files. Never commit `state.pt` (optimizer state, large).
- First prompt for the session: `hpc3/FIRST_PROMPT.md`.

## Videos
- Pipeline: `scripts/export_traj.py` flies a controller in MuJoCo and writes per-episode JSON (20 Hz frames + events) to `video/traj/`; `scripts/make_video.py` renders camera ranges with Blender (`video/blender_scene.py`, EEVEE, run under `xvfb-run` on headless Linux), draws the webcast overlay with PIL and encodes with ffmpeg.
- Sim frame is ENU with z up and Blender is z up too: copy positions and (w,x,y,z) quaternions straight across.
- Cameras: `tracker`, `onboard_top`, `onboard_engine`, `chase`, `deck`, `tower`, `arm`. Edit the broadcast cut in `broadcast_edl()`; pass `--edl "cam:t0:t1,..."` for a custom one.
- No logos, names or markings of any real company in the scene or overlay.
- On HPC3, Blender is not a module: download the Linux tarball from blender.org into $HOME and render on a GPU node with `--engine CYCLES` or EEVEE; split long cuts across array tasks with `--edl`.

## RL lessons so far
- Cross-entropy search over the cascade's ~14 gains beat every PPO variant on landing_burn (74.4% vs ~42%). Start RL from the tuned cascade. That search's gains are in `results/tuned_gains_cem.json`; `booster/tuned_gains.json` now holds the later GPU search behind the final results.
- BC + DAgger gets a flat policy to ~29% on terminal, and plain PPO fine-tuning then destroys it: add a BC or KL term to the teacher before trying again.
- Action chunking (`--chunked --chunk K`, `booster/ppo_chunked.py`) makes each decision span K steps with gamma**K; use it with `--mode gains`.
- Reward horizon check (`scripts/diagnose_rl.py`, results/diagnose_rl.json): at 20 Hz control with gamma 0.99 the last step of a ~30 s landing burn keeps 0.2-0.5% of its weight, and the discounted return from t=0 ranks the search-tuned cascade (74.4% success) slightly BELOW the hand-tuned one (41.8%): 3.87 vs 3.95. At gamma 0.999 it ranks them correctly (49.5 vs 36.4). Use `--gamma 0.999` on landing_burn and catch.
- Residual expressibility: carrying the tuned-minus-hand-tuned action difference through the residual interface gives 52% with beta 0.5 (clipped on 75% of steps) and 72% with beta 1.0. The earlier residual runs used beta 0.5, so they could not even represent the fix. Use beta 1.0 or build the residual on the tuned cascade.
- Final result (results/final/README.md): `--mode sched` in `booster/ppo.py`, a policy that adjusts the tuned cascade's settings once a second, beats the best classical controller on landing and catch.
- Pull before starting a run and log each run in results/ so the work isn't duplicated.
