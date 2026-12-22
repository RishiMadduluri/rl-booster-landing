# Plan: from first hover to a chopstick catch

Each milestone ends with a table from `scripts/evaluate.py` on held-out episodes (eval seed 12345, never a training seed), with Wilson 95% intervals, the zero-disturbance row, and the failure breakdown. Each has a paste-ready prompt for Claude Code; the prompts assume Claude Code has read `CLAUDE.md`.

## Where things stand (Dec 21, 2026, built and tested in this folder)

| Piece | State |
|---|---|
| 6-DoF PyTorch env (thrust, 2-axis gimbal, throttle lag, ignition delay, aero, grid fins, RCS, wind + gusts, DR, noise) | Done, 12 physics tests |
| MuJoCo backend (legs, deck, tower, stand-up check after touchdown) | Done, 3 tests, matches the PyTorch twin within 0.5 m over 2 s |
| Cascade controller (hoverslam ignition, two-segment braking profile, lateral PD, attitude allocator) | Done, tuned by hand |
| LCvx guidance (cvxpy + CLARABEL, DPP, free final time, 2 Hz replans, slack-node counter) | Done |
| PPO (flat + residual, resumable, GPU-ready) | Done; short CPU runs only |
| 3-D HTML replay, plots, MuJoCo viewer/video | Done (viewer not run here: no OpenGL in the container) |
| Results | `results/results.md` |

## The ladder

| # | Milestone | Done when | Compute |
|---|---|---|---|
| M0 | Run it on your PC | tests pass, `bench.py` numbers recorded, cascade table reproduced | 2070 Super, 15 min |
| M1 | Fair classical baseline | cascade gains tuned by search on *training* states, then frozen | CPU, 1 h |
| M2 | LCvx with an estimator | LCvx + mass/thrust estimator on all stages, slack nodes logged | CPU, a day |
| M3 | RL from scratch on GPU | flat PPO with curriculum reaches ≥ cascade on `drop` and `terminal`, 3 seeds | 2070 Super or HPC3, ~1e8 steps/stage |
| M4 | Residual RL and hybrids | residual on cascade and on LCvx; "RL tunes only the margins"; one table | HPC3 |
| M5 | Ignition and the full landing burn | policy chooses ignition (hoverslam) on `landing_burn`, beats cascade, fuel vs LCvx optimum | HPC3 |
| M6 | Sim2real-style stage | `landing_burn_dr` with noise + DR; recurrent or history policy vs estimator + LCvx | HPC3 |
| M7 | Chopstick catch | `catch` (1 m window at 50 m next to a tower), kinematic vs contact grader cross-table | HPC3 |
| M8 | GPU MuJoCo | port `booster_xml` to MJX or MuJoCo Warp, train in MuJoCo directly, compare to the PyTorch twin | Linux + GPU |
| M9 | 6-DoF SCvx baseline | Szmuk-style successive convexification as the strongest classical guidance | CPU |
| M10 | Write-up | one honest table and a 30 s replay video; Day X/365 post | — |

## RL vs convex guidance, honestly

| | Convex guidance (LCvx / SCvx) | RL (PPO) |
|---|---|---|
| What it optimises | The exact fuel-optimal trajectory **for its model** (point mass for LCvx; full 6-DoF for SCvx) | Expected return over the training distribution, including everything the sim models |
| Guarantees | Global optimum in polynomial time for LCvx (when the relaxation is tight), feasibility certificate or a clear "infeasible" | None; success is statistical |
| Speed onboard | Milliseconds to sub-second per solve (CVXGEN, 374 µs SCP); needs a solver | One small MLP forward pass (microseconds) |
| What hurts it | Model mismatch (aero, lag, mass error), replanning chatter, discrete-time non-tightness, infeasibility near the end | Reward hacking, sim exploitation, sample cost (1e8+ steps), brittle outside training ranges |
| Evidence | Flies on Falcon 9 (CVXGEN, all F9 landings) and Masten Xombie (G-FOLD) | Gaudet 2018: +18% fuel vs optimum; Kumar & Dubey 2026: PPO from scratch 0%, residual 65% vs cascade 58% on a catch |
| This repo so far | LCvx: tight (≈0.5 slack nodes per solve), 0 failed replans, 83% on terminal vs 90% for the cascade (lateral speed at contact needs work) | Flat PPO from scratch: 0% after 6M CPU steps. Residual PPO: see results.md |

**The bet worth making:** not "RL instead of convex" but convex guidance as the backbone with learning where the model is wrong. Concretely, in order of how much structure is kept:
1. **Learned estimator + LCvx** (minimal learning): predict mass, thrust and wind bias from history; feed LCvx. Your B06 work showed estimation, not guidance, was the failure mode.
2. **RL tunes LCvx's knobs** (thrust margin, replan rate, final-time window, handover altitude) per state: tiny action space, keeps feasibility.
3. **Residual RL on LCvx or cascade** (implemented): a = base + β·π(s).
4. **Learned guidance with a safety filter:** policy proposes; a QP projects onto thrust, tilt and glide-slope constraints (a control-barrier filter, see `control-barrier-function-safety-filters` in your KB), so the learned controller can never ask for an infeasible command.
5. **Convex value as the critic:** initialise or shape the critic with the LCvx optimal cost-to-go (potential-based, so the optimal policy is unchanged); KKT multipliers give ∇V for free.
6. **Amortised optimisation:** train a network to imitate LCvx solutions (T-PDG style), use it as a warm start, fall back to the solver when the network's plan is infeasible.

## Ambitious extensions (the 100x list)

- **Fuel-optimality gap as the headline metric**: for every held-out start, solve LCvx offline with perfect knowledge and report each controller's fuel as a percentage over that optimum (Gaudet reported +18%). Nobody publishes this for boosters.
- **Grader-gap experiment** (from your KB): train under the kinematic touchdown grader, evaluate under the MuJoCo stand-up grader and vice versa; the difference measures how much "landing rate" is grader artefact. The MuJoCo backend already logs both.
- **Coast-phase steering with grid fins**: let the policy and an aero-SCvx steer during the unpowered fall (where Falcon 9 removes most dispersion) instead of only during the burn.
- **Engine-out and actuator faults**: a stuck gimbal or 10% thrust loss mid-burn; compare replanned LCvx vs a recurrent policy trained with faults.
- **Super Heavy variant**: 13→3-engine landing burn, deeper throttle (it *can* hover briefly), tower divert decided at a go/no-go point; the same code with a new `Vehicle`.
- **Conformal runtime monitor** (KB connection `exact-likelihood-flow-policies--conformal-runtime-alarms`): an abort/divert alarm with a promised false-alarm rate.
- **Physical rig**: the tethered thrust-vectoring stand from `skill-rocket-landing-rl-sim` (≈$60-120 for 1-DoF, unverified), flying the sim-trained attitude loop.

## Paste-ready Claude Code prompts

**M0 — run it**
```text
Read .claude/CLAUDE.md. Set up this repo on my machine (Windows 11, RTX 2070 Super 8 GB): create a venv,
install the CUDA build of PyTorch, then requirements.txt and mujoco. Run the tests, then
scripts/bench.py --device cuda and record the numbers in results/bench.md. Reproduce the cascade
table with scripts/evaluate.py (500 episodes, all stages) and compare it with results/results.md.
Open one HTML replay and one MuJoCo viewer session. Report anything that differs.
```

**M1 — fair classical baseline**
```text
Read .claude/CLAUDE.md. Write scripts/tune_cascade.py: CMA-ES or a Latin-hypercube search over the
CascadeController gains (brake_frac, ign_frac, tilt_max, tilt_per_m, kv, tau_v, h_null, tau_hold,
a_lat_brake, h_tail, tail_margin and the attitude wn/zeta), scored on 500 TRAINING initial states
(seeds 0-4) per stage. Freeze the best gains in booster/tuned_gains.json, then evaluate on the
held-out seed 12345 with 1000 episodes. Never tune on the eval seed. Add a test that the tuned
controller still passes the physics sanity tests.
```

**M2 — LCvx with an estimator**
```text
Read .claude/CLAUDE.md. Improve LCvxController: (1) a recursive-least-squares estimator of mass and thrust
scale from measured acceleration (a - g = (T/m) d + w), feeding the planner; (2) log per solve:
status, solve time, slack-node count, final-time choice; (3) handover altitude and replan rate as
parameters; (4) evaluate on all stages incl. landing_burn_dr. Report fuel vs the cascade and the
fraction of infeasible replans. Keep the DPP structure so each solve stays in milliseconds.
```

**M3 — RL from scratch on GPU**
```text
Read .claude/CLAUDE.md. Train flat PPO with the curriculum drop -> terminal -> landing_burn using
--init-from to warm-start each stage, 3 seeds, on CUDA (n-envs 4096, n-steps 32). First profile
one update and make sure the env and PPO never leave the GPU. If success stays at 0 after 2e7
steps on drop, try: action repeat, a smaller initial std, a curriculum on start altitude inside
the stage, and the cascade as a behaviour-cloning warm start (report which change mattered).
Use hpc3/train.slurm for the long runs. Deliver learning curves and the held-out table.
```

**M4 — residual RL and hybrids**
```text
Read .claude/CLAUDE.md. Run the hybrid grid on terminal and landing_burn, 3 seeds each:
{residual on cascade, residual on LCvx (precompute LCvx commands on CPU workers or cache plans),
RL-tunes-margins (policy outputs only LCvx thrust_margin and handover altitude), flat PPO} x
beta in {0.2, 0.3, 0.5} where relevant. One table: success with CI, fuel vs LCvx optimum,
touchdown errors, residual effort share. Pre-register the primary metric (held-out success) in
results/prereg.md before running.
```

**M5-M7** follow the same pattern: name the stage, the baselines, the seeds and the table.
**M8 — MJX / MuJoCo Warp**
```text
Read .claude/CLAUDE.md. Port booster/mujoco_env.py to MJX (or MuJoCo Warp) so thousands of booster
models step on the GPU: keep mass as a per-env field (batched model fields or a scaled-inertia
trick), compute thrust/aero/fin/RCS forces in JAX (or Warp) from the same equations as
booster/env.py, and apply them through xfrc_applied. Validate against MujocoBoosterEnv to 1e-3 m
over 2 s of flight on fixed actions, then train PPO directly in MuJoCo. Linux or WSL2 only.
```
