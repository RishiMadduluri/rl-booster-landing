# Booster landing: a 3-D sim where RL learns to land a rocket stage

A Falcon 9-class first stage on its landing burn, in 6 degrees of freedom: one Merlin (845 kN, 40% throttle floor, so it **cannot hover** and every landing is a hoverslam), a rate-limited 2-axis gimbal, throttle lag and ignition delay, burning propellant, drag with a centre of pressure, four grid fins, cold-gas RCS, wind with gusts, sensor noise and domain randomisation. Two physics backends share one force model:

- **MuJoCo** (`booster/mujoco_env.py`): real legs on a drone-ship deck, a tower and chopstick arms, and a stand-up check after touchdown (does the stage stay upright once the engine cuts?).
- **PyTorch twin** (`booster/env.py`): the same forces integrated directly, thousands of envs per GPU, for fast RL. Agrees with MuJoCo within 0.5 m over 2 s of powered flight (tested).

Baselines are the classical stack: a cascaded controller (hoverslam ignition, braking profile, lateral divert, attitude allocation to gimbal, fins and RCS) and **lossless-convexification guidance** (cvxpy + CLARABEL, the CVXGEN-style convex method SpaceX says it flies), against **PPO** and **residual PPO**. How SpaceX does it, with sources: [docs/RESEARCH.md](docs/RESEARCH.md). Milestones and paste-ready Claude Code prompts: [docs/PLAN.md](docs/PLAN.md). Repo rules for Claude Code: [.claude/CLAUDE.md](.claude/CLAUDE.md).

## Videos
Click a picture to open the MP4 (1080p). All are simulation renders.

| Classical controller against RL, same start | One full RL flight |
|---|---|
| [![Landing side by side](page/side_by_side_landing.jpg)](page/side_by_side_landing.mp4)<br>**[Landing](page/side_by_side_landing.mp4)**: classical misses the ship, RL lands | [![Full RL landing](page/full_rl_landing.jpg)](page/full_rl_landing.mp4)<br>**[Full landing](page/full_rl_landing.mp4)**: 11.4 m/s wind, 0.6 m from the centre |
| [![Tower catch side by side](page/side_by_side_catch.jpg)](page/side_by_side_catch.mp4)<br>**[Tower catch](page/side_by_side_catch.mp4)**: classical hits the tower, RL is caught | [![Full RL catch](page/full_rl_catch.jpg)](page/full_rl_catch.mp4)<br>**[Full catch](page/full_rl_catch.mp4)**: 7.1 m/s wind, 0.1 m from the target |

The side-by-side flights were picked to show the difference; over the 96 random starts each came from, landings were 80 with RL against 68,
and catches 83 against 81. The catch videos fly the first version of the RL catch models (about 90% on the final test, 91% for the current
ones), and the settling onto the arms is animated. To see everything on one page, clone the repo and open `page/index.html`.

## Run it today (Windows, RTX 2070 Super)
```powershell
python -m venv .venv; .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124    # CUDA build; match your driver at pytorch.org
pip install -r requirements.txt mujoco
python -m pytest -q tests                                                 # 15 tests, ~10 s
python scripts/bench.py --device cuda                                     # how many envs your GPU handles
python scripts/mujoco_view.py --task terminal                             # watch the cascade land, live MuJoCo window
python scripts/evaluate.py --tasks drop,terminal,landing_burn --controllers cascade --episodes 500
python scripts/train.py --task terminal --mode residual --device cuda --n-envs 4096 --n-steps 32 --total-steps 5e7
python scripts/render.py --task terminal --checkpoint runs/terminal_residual_s0/last.pt   # 3-D HTML replay + plots
python scripts/build_showcase.py        # the demo page: webcast-style feeds, cascade vs convex vs RL on the same starts
```

## The showcase (`showcase/index.html`)
`scripts/build_showcase.py` flies every controller from the **same** starting states in MuJoCo and builds one page:
- **Webcast layout**: two feeds side by side like a landing broadcast: an onboard camera on the interstage looking down the side at the legs, plume and deck, and a director feed that cuts from a long-lens tracking shot on the shore to a deck camera on the drone ship (or a tower-base and catch-arm camera for the chopstick catch). A telemetry strip shows speed in km/h, altitude, a T+ clock and the event timeline (engine start, legs deploy, touchdown).
- **Compare layout**: one feed per controller, same start, same clock, with outcome badges.
- Particle plume that splashes across the deck, legs that swing out in the last ~160 m, chopstick arms that close on the pins.
- A wind-robustness chart, success by stage, and the held-out results table.
Rebuild it after any training run; on HPC3 the first prompt does this for you. No logos or branding of any real company are used.
Linux/Mac: same commands with `source .venv/bin/activate`. HPC3: paste `hpc3/FIRST_PROMPT.md` into a Claude Code session on the cluster; it sets up the env, benchmarks a GPU node, submits `hpc3/sweep.sh` and rebuilds the showcase from the trained checkpoints. Rented GPU: [cloud/runpod.md](cloud/runpod.md) (the whole planned sweep is estimated at $5-18).

## Curriculum stages (`booster/params.py`)
| Stage | Start | What makes it hard |
|---|---|---|
| `drop` | 250-400 m, 55-70 m/s down, engine lit | braking without stopping above the deck |
| `terminal` | 0.9-1.5 km, 80-120 m/s down, ±60 m off the pad | divert while braking; a 41 m stage turns slowly |
| `landing_burn` | 2.5-3.5 km, 200-280 m/s, engine **off**, wind + gusts | choose the ignition moment (one ignition only) |
| `landing_burn_dr` | same + sensor noise and ±mass/thrust/Isp/aero/lag/misalignment | robustness |
| `catch` | like `terminal`, target a 1 m window 50 m up beside a tower | Kumar & Dubey 2026 grader: |vz| ≤ 2, |vh| ≤ 1 m/s, ≤ 1 m, ≤ 5°, ≤ 5°/s |

Landing counts when the lowest foot touches within 10 m of the pad centre (Blackmore's drone-ship figure) at ≤ 2 m/s down, ≤ 1 m/s sideways, ≤ 5° tilt, ≤ 5°/s; in MuJoCo the stage must also still stand 2.5 s later.

## Final result: RL on top of the classical controller
Landing burn with noisy sensors, wind up to 12 m/s plus gusts and a randomised rocket, on 16,384 never-seen starts:

| Controller | Landed [95% CI] | Propellant per landing |
|---|---|---|
| Original cascade | 20.8% [20.2, 21.4] | 4,538 kg |
| Search-tuned cascade | 39.2% [38.5, 40.0] | 5,006 kg |
| Tuned + Kalman filter (best classical) | 64.9% [64.1, 65.6] | 5,043 kg |
| **RL adjusting its settings once per second**, 3 training seeds | **74.6%, 75.3%, 75.4%** | 4,725 to 4,761 kg |

MuJoCo agrees on 300 starts: 67.0% for the best classical controller, 73.0 to 73.7% for RL. Failure reasons, wind breakdown and
figure: [results/final/README.md](results/final/README.md).

Tower catch from the full burn, wind up to 8 m/s plus gusts, 16,384 never-seen starts: original 4.0%, tuned 79.9%, tuned + Kalman
filter 81.5%, **RL 91.3%, 91.4%, 91.4%** (3 seeds). MuJoCo on 300 starts: 77.0% against 89.7 to 90.3% for RL.

What did not help: a learned flight planner (57 to 59%, below the 65% it started from), a wider set of adjustable settings (74.2% against
74.8% on validation starts) and two decisions per second (74.1%).

## First results (held-out seed 12345, Dec 21, 2026; MuJoCo rows rerun Dec 22 after its mass fix)
| Stage | Controller | Backend | Success [95% CI] | Episodes |
|---|---|---|---|---|
| drop | Cascade | PyTorch | 98.6% [97.1, 99.3] | 500 |
| drop | Cascade | MuJoCo | 99.0% [94.6, 99.8] | 100 |
| drop | PPO from scratch (6M steps) | PyTorch | 0% [0, 0.8] | 500 |
| terminal | Cascade | PyTorch | 90.0% [87.1, 92.3] | 500 |
| terminal | Cascade | MuJoCo | 94.0% [87.5, 97.2] | 100 |
| terminal | LCvx guidance + cascade attitude | PyTorch | 83.0% [74.5, 89.1] | 100 |
| terminal | Residual PPO on cascade (6M steps) | PyTorch | 91.6% [88.8, 93.7] | 500 |
| terminal | same policy, unseen backend | MuJoCo | 96.0% [90.2, 98.4] | 100 |
| landing_burn | Cascade | PyTorch | 41.8% [37.6, 46.2] | 500 |
| landing_burn | Cascade | MuJoCo | 46.0% [36.6, 55.7]; 17% tip over after contact | 100 |
| landing_burn | Residual PPO on cascade (6M steps) | PyTorch | 39.6% [35.4, 44.0] | 500 |
| landing_burn_dr | Cascade | PyTorch | 30.4% [26.5, 34.6] | 500 |
| catch | Cascade | PyTorch | 9.2% [7.0, 12.1] | 500 |

What it says: the classical stack is strong on the short stages and falls apart where the problem gets real (ignition timing, a big divert, randomisation, a 1 m catch window), which is exactly where learning has room. A few million CPU steps of residual PPO gives no significant gain yet, and flat PPO from scratch gets nothing, matching Kumar & Dubey's 0%. The real RL runs are 1e8+ steps per stage on a GPU (docs/PLAN.md M3-M7). The MuJoCo backend already shows the grader gap: on the full burn, 17 of 100 episodes ended with the stage tipping over after its legs touched, which a single-instant touchdown check cannot see. Full tables with failure breakdowns: [results/results.md](results/results.md).

## Layout
```
booster/  params.py  env.py  mujoco_env.py  controllers.py  ppo.py  evaluate.py  viewer_template.html  showcase_template.html
scripts/  train.py  evaluate.py  render.py  mujoco_view.py  bench.py  build_showcase.py  tune_cascade.py  fuel_gap.py
tests/    test_physics.py  test_mujoco.py
hpc3/     setup.sh  train.slurm  sweep.sh  curriculum.sh  apptainer.slurm  FIRST_PROMPT.md
cloud/    runpod.md
docs/     PLAN.md  RESEARCH.md  STATUS.md      .claude/  CLAUDE.md (rules for Claude Code)
page/     project page (index.html) with the four rendered videos
renders/  HTML replays and plots      runs/  checkpoints and logs      results/  tables
```

Numbers SpaceX doesn't publish (gimbal range, aero coefficients, RCS size, dry mass, propellant at landing) are estimates and tagged `[est]` in `params.py`.

## Acknowledgement
This work utilized the infrastructure for high-performance and high-throughput computing, research data storage and analysis, and scientific software tool integration built, operated, and updated by the Research Cyberinfrastructure Center (RCIC) at the University of California, Irvine (UCI). The RCIC provides cluster-based systems, application software, and scalable storage to directly support the UCI research community. https://rcic.uci.edu
