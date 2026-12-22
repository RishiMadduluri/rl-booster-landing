# Booster landing: a 3-D sim where RL learns to land a rocket stage

![Side by side: the tuned classical controller misses the ship, the version with reinforcement learning lands](media/landing.gif)

**[Watch the full landing video](media/side_by_side_landing.mp4)** (1080p, 19 s). Both rockets have the same start, 9.1 m/s wind and noisy sensors.

![Side by side: the classical controller hits the tower, the version with reinforcement learning is caught](media/catch.gif)

**[Watch the full catch video](media/side_by_side_catch.mp4)** (1080p, 21 s). Same start, 7.1 m/s wind.

## Main takeaways
- **RL on top of a classical controller lands 75% of the time; the best classical version lands 65%.** That is on 16,384 starts it never trained on, in up to 12 m/s wind plus gusts.
- **Tower catches go from 81% to 91%**, on another 16,384 unseen starts.
- **RL adjusts the controller; it doesn't fly the rocket.** Once a second it changes 12 settings (16 for the catch), such as when to light the engine and how hard to brake.
- **RL from scratch landed 0 of 500** on the easiest stage in a short early test. Starting from a controller that already works is what paid off.
- **Successful flights burn about 6% less propellant** with RL.
- **The sim is checked against five real Falcon 9 landings.** With gains fitted to webcast data, its speed stays within 12.7 m/s (RMS) of the real burns, down from 50 m/s.
- **It still struggles in strong wind.** At 10 to 12 m/s, more than half the landings fail, mostly too far from the centre or drifting sideways too fast. This is simulation only.

All visuals and parts of the code were made with the help of Claude.

## More videos
| One full RL landing | One full RL catch |
|---|---|
| [![Full RL landing](media/full_rl_landing.jpg)](media/full_rl_landing.mp4)<br>**[Watch](media/full_rl_landing.mp4)**: 11.4 m/s wind, 0.6 m from the centre | [![Full RL catch](media/full_rl_catch.jpg)](media/full_rl_catch.mp4)<br>**[Watch](media/full_rl_catch.mp4)**: 7.1 m/s wind, catch pins 0.4 m from the centre (limit 1 m) |

- The side-by-side flights were picked to show the difference. Over the 96 random starts each came from, landings were 80 with RL against 68, and catches 83 against 81.
- The catch videos fly the first version of the RL catch models: about 90% on the final test, against 91% for the current ones. The settling onto the arms is animated.
- The distance shown on screen in the catch videos is measured at the rocket's centre of mass (0.1 m). The catch is judged at the pins, which were 0.4 m off.

## Results

### Ship landing
Landing burn with noisy sensors, wind up to 12 m/s plus gusts and a randomised rocket, on 16,384 never-seen starts:

| Controller | Landed [95% CI] | Propellant per landing |
|---|---|---|
| Original cascade | 20.8% [20.2, 21.4] | 4,538 kg |
| Search-tuned cascade | 39.2% [38.5, 40.0] | 5,006 kg |
| Tuned + Kalman filter (best classical) | 64.9% [64.1, 65.6] | 5,043 kg |
| **RL adjusting its settings once per second**, 3 training seeds | **74.6%, 75.3%, 75.4%** | 4,725 to 4,761 kg |

![Ship landing results by wind speed](figures/final_landing.png)

In MuJoCo, on 300 starts: 67.0% for the best classical controller, 73.0 to 73.7% for RL. With only 300 starts, that lead is not certain on its own.

### Tower catch
From the full burn, wind up to 8 m/s plus gusts, 16,384 never-seen starts: original 4.0%, tuned 79.9%, tuned + Kalman
filter 81.5%, **RL 91.3%, 91.4%, 91.4%** (3 seeds). MuJoCo on 300 starts: 77.0% against 89.7 to 90.3% for RL.

![Tower catch results by wind speed](figures/final_catch.png)

Failure reasons and the full tables: [results/final/README.md](results/final/README.md).

### What did not help
Tried and dropped: a learned flight planner (57 to 59%, below the 65% it started from), a wider set of adjustable settings (74.2% against
74.8% on validation starts) and two decisions per second (74.1%).

## Accurate vehicles, checked against real landings
| Falcon 9 on the ship | Super Heavy in the tower arms |
|---|---|
| ![Falcon 9 model standing on the drone ship](media/falcon9_b5_landing.jpg) | ![Super Heavy model held by the tower arms](media/superheavy_catch.jpg) |
| ![Chase view of the landing burn](media/falcon9_b5_chase.jpg) | ![Onboard view past two grid fins](media/falcon9_b5_onboard.jpg) |

Stills from simulated flights flown by the search-tuned classical controller, not RL. The final RL results above use the original vehicle.

![Five real landing burns from webcasts against the simulation](renders/telemetry_fit.png)

- **Presets with sources** (`booster/vehicles.py`): `falcon9_b5` (47.1 m with interstage, 3.66 m, ~25 t dry, one Merlin 1D at 845 kN, 40% throttle floor, Isp 282 s, ~18 m legs, titanium grid fins) and `superheavy_b2` (71 m, 9 m, 275 t dry, landing on the centre 3 Raptor 2). Every number is tagged published, fitted or estimated. `Vehicle()` stays the default the earlier runs used.
- **Real landing burns** (`scripts/fit_telemetry.py`): five return-to-launch-site landings from webcast telemetry (shahar603/Telemetry-Data). Real burns light near 4 km at ~300 m/s and brake for 26-28 s. Pre-ignition deceleration fixes the drag; the 40-100% throttle band brackets the mass. Table: [results/telemetry_fit.md](results/telemetry_fit.md); figure: `renders/telemetry_fit.png`.
- **Fitted braking profile** (`scripts/fit_profile.py`): flying from each real ignition state, the sim's speed-vs-altitude error (RMS) drops from 50 m/s (gains tuned for the old vehicle) to 12.7 m/s, with simulated burns of 28-29 s. Gains: `tuned_gains.json["falcon9_b5_real"]`.
- **Detailed 3D models** (`video/vehicles_blender.py`, scene `video/blender_scene_v2.py`): nine-engine octaweb with the centre engine lower, diagonal-lattice grid fins, tapered legs with pneumatic struts and level foot pads, soot pattern, interstage, raceway and nitrogen thruster pods; Super Heavy with 33 Raptors (3 + 10 + 20), welded 1.83 m rings, chines, vented interstage, four grid fins and catch hardpoints; a lattice tower with arms sized to the vehicle; a simulated ocean around the drone ship, plume shock diamonds and smoke.
- **Super Heavy tower catch** (`catch_sh`, `superheavy_b2`): the search-tuned cascade (shaped score: success plus credit for slow, centred arrivals) catches **98.7% [96.6, 99.5]** of 300 held-out starts, against 13.0% for the hand-tuned gains; flown in MuJoCo with the solid tower and arms, 48 of 48 practice starts were caught. A 25 t propellant reserve ran dry above the arms; the preset now carries an estimated 60 t.
- **Robust accurate Falcon 9** (`landing_burn_f9`: 3.6-4.3 km, 280-310 m/s, up to 120 m off the pad, 8 m/s wind and gusts): searching the gains with a penalty on the webcast-profile error lifts held-out landings from 41.0% to **53.2% [48.8, 57.5]** while keeping the profile within 14.6 m/s. Residual PPO on top (discount 0.999, 2e7 CPU steps) reached 50.8%: no gain yet; that run is in the HPC3 prompt at GPU scale.

| Quantity | Falcon 9 first stage | Super Heavy (catch) | Basis |
|---|---|---|---|
| Length | 47.1 m (42.6 m stage + ~4.5 m interstage) | 71 m (with 1.8 m vented interstage) | published; interstage estimated |
| Diameter | 3.66 m | 9 m | published |
| Dry mass | ~25 t (22.2 t empty + legs, fins) | 275 t | estimated / published |
| Landing engines | 1 × Merlin 1D, 845 kN | 3 × Raptor 2, ~2.23 MN each | published |
| Throttle floor | 40% | 40% | published / estimated |
| Specific impulse (sea level) | 282 s | 327 s | published |
| Legs | 4, ~18 m span | none: caught by the tower | published |
| Axial drag coefficient | 1.05 | 1.0 | fitted to webcasts / estimated |
| Landing propellant | 8 t | 60 t | fitted / estimated |
| Gimbal limit | 5° | 15° | estimated, not published |

## How it works
A Falcon 9-class first stage on its landing burn, in 6 degrees of freedom: one Merlin (845 kN, 40% throttle floor, so it **cannot hover** and every landing is a hoverslam), a rate-limited 2-axis gimbal, throttle lag and ignition delay, burning propellant, drag with a centre of pressure, four grid fins, cold-gas RCS, wind with gusts, sensor noise and domain randomisation. Two physics backends share one force model:

- **MuJoCo** (`booster/mujoco_env.py`): real legs on a drone-ship deck, a tower and chopstick arms, and a stand-up check after touchdown (does the stage stay upright once the engine cuts?).
- **PyTorch twin** (`booster/env.py`): the same forces integrated directly, thousands of envs per GPU, for fast RL. Agrees with MuJoCo within 0.5 m over 2 s of powered flight (tested).

Baselines are the classical stack: a cascaded controller (hoverslam ignition, braking profile, lateral divert, attitude allocation to gimbal, fins and RCS) and **lossless-convexification guidance** (cvxpy + CLARABEL, the CVXGEN-style convex method SpaceX says it flies), against **PPO** and **residual PPO**. How SpaceX does it, with sources: [docs/RESEARCH.md](docs/RESEARCH.md). Milestones and paste-ready Claude Code prompts: [docs/PLAN.md](docs/PLAN.md). Repo rules for Claude Code: [.claude/CLAUDE.md](.claude/CLAUDE.md).

## Curriculum stages (`booster/params.py`)
| Stage | Start | What makes it hard |
|---|---|---|
| `drop` | 250-400 m, 55-70 m/s down, engine lit | braking without stopping above the deck |
| `terminal` | 0.9-1.5 km, 80-120 m/s down, ±60 m off the pad | divert while braking; a 41 m stage turns slowly |
| `landing_burn` | 2.5-3.5 km, 200-280 m/s, engine **off**, wind + gusts | choose the ignition moment (one ignition only) |
| `landing_burn_dr` | same + sensor noise and ±mass/thrust/Isp/aero/lag/misalignment | robustness |
| `catch` | like `terminal`, target a 1 m window 50 m up beside a tower | Kumar & Dubey 2026 grader: |vz| ≤ 2, |vh| ≤ 1 m/s, ≤ 1 m, ≤ 5°, ≤ 5°/s |

Landing counts when the lowest foot touches within 10 m of the pad centre (Blackmore's drone-ship figure) at ≤ 2 m/s down, ≤ 1 m/s sideways, ≤ 5° tilt, ≤ 5°/s; in MuJoCo the stage must also still stand 2.5 s later.

## Run it today (Windows, RTX 2070 Super)
```powershell
python -m venv .venv; .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124    # CUDA build; match your driver at pytorch.org
pip install -r requirements.txt mujoco
python -m pytest -q tests                                                 # 27 tests, ~15 s
python scripts/bench.py --device cuda                                     # how many envs your GPU handles
python scripts/mujoco_view.py --task terminal                             # watch the cascade land, live MuJoCo window
python scripts/evaluate.py --tasks drop,terminal,landing_burn --controllers cascade --episodes 500
python scripts/train.py --task terminal --mode residual --device cuda --n-envs 4096 --n-steps 32 --total-steps 5e7
python scripts/render.py --task terminal --checkpoint runs/terminal_residual_s0/last.pt   # 3-D HTML replay + plots
python scripts/build_showcase.py        # the demo page: webcast-style feeds, cascade vs convex vs RL on the same starts
```

## Render your own (`video/`)
Flights from the MuJoCo backend, shot like a landing webcast (no logos or branding of any real company):
- **Broadcast cut**: long-lens tracking camera for the engine start, the onboard camera on the interstage looking down past a grid fin at the plume and the drone ship, a chase camera, the engine-bay camera as the legs swing out, and the deck camera for touchdown.
- **Full onboard** and **full chase** views of the same landing, and a **tower catch** cut (tracking, onboard, chase, tower-base and arm cameras).
- Overlay like a webcast: booster speed in km/h and altitude at left, a curved timeline that scrolls with the T+ clock and marks LANDING BURN, LEGS DEPLOY and TOUCHDOWN, and throttle at right.

```bash
python scripts/export_traj.py --task landing_burn --controller tuned --n 8 --out video/traj   # fly it in MuJoCo, save trajectories
python scripts/make_video.py --traj video/traj/landing_burn_Cascade_tuned_03.json --cut broadcast --out video/out/landing_broadcast.mp4
python scripts/make_video.py --traj ... --cut onboard_top --out video/out/landing_onboard.mp4    # any one camera, whole flight
bash video/render_all.sh                                                                         # all three landing videos
```
Needs Blender 4.x (`blender` on PATH; on a headless Linux box run under `xvfb-run`, which the script does) and ffmpeg. The scene (`video/blender_scene.py`) builds the stage with lattice grid fins, folding legs, a gimballed engine and an emissive plume that lights and splashes across the deck, a drone ship or a lattice tower with arms, a physical sky and sea. EEVEE renders 720p at about 10 s a frame per CPU worker; a GPU renders it in real time-ish. New renders go to `video/out/`, which git ignores; the four finished videos are in `media/`. The finished videos used `video/blender5_mac.patch` (Blender 5 on macOS; it applies to the renderer at commit `d02385b`, not to the current files) and `video/side_by_side.py`.

## Interactive tools
`scripts/render.py` makes 3-D replays you can scrub and orbit in a browser, saved to `renders/` (HTML there is not kept in git).

`scripts/build_showcase.py` flies every controller from the **same** starting states in MuJoCo and builds an interactive comparison page, `showcase/index.html` (generated on your machine, not in git):
- **Webcast layout**: two feeds side by side like a landing broadcast: an onboard camera on the interstage looking down the side at the legs, plume and deck, and a director feed that cuts from a long-lens tracking shot on the shore to a deck camera on the drone ship (or a tower-base and catch-arm camera for the chopstick catch). A telemetry strip shows speed in km/h, altitude, a T+ clock and the event timeline (engine start, legs deploy, touchdown).
- **Compare layout**: one feed per controller, same start, same clock, with outcome badges.
- Particle plume that splashes across the deck, legs that swing out in the last ~160 m, chopstick arms that close on the pins.
- A wind-robustness chart, success by stage, and the held-out results table.
Rebuild it after any training run; on HPC3 the first prompt does this for you. No logos or branding of any real company are used.
Linux/Mac: same commands with `source .venv/bin/activate`. HPC3: paste `hpc3/FIRST_PROMPT.md` into a Claude Code session on the cluster; it sets up the env, benchmarks a GPU node, submits `hpc3/sweep.sh` and rebuilds the showcase from the trained checkpoints. Rented GPU: [cloud/runpod.md](cloud/runpod.md) (the whole planned sweep is estimated at $5-18).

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
| landing_burn | Residual PPO, β 0.5, second seed (6M steps) | PyTorch | 40.6% [36.4, 45.0] | 500 |
| landing_burn | PPO picks cascade gains, action chunks of 20 steps (4M steps) | PyTorch | 43.6% [39.3, 48.0] | 500 |
| landing_burn | **Cascade with gains found by cross-entropy search** | PyTorch | **74.4% [70.4, 78.0]** | 500 |
| landing_burn_dr | Cascade | PyTorch | 30.4% [26.5, 34.6] | 500 |
| catch | Cascade | PyTorch | 9.2% [7.0, 12.1] | 500 |
| catch | Cascade | MuJoCo | 4 of 48 caught (8%) | 48 |
| catch | Residual PPO on cascade (6M steps) | PyTorch | 10.2% [7.8, 13.2] | 500 |

What it says: the classical stack is strong on the short stages and falls apart where the problem gets real (ignition timing, a big divert, randomisation, a 1 m catch window), which is exactly where learning has room. A few million CPU steps of residual PPO gives no significant gain yet, and flat PPO from scratch gets nothing, matching Kumar & Dubey's 0%. The real RL runs are 1e8+ steps per stage on a GPU (docs/PLAN.md M3-M7). The MuJoCo backend already shows the grader gap: on the full burn, 17 of 100 episodes ended with the stage tipping over after its legs touched, which a single-instant touchdown check cannot see. Full tables with failure breakdowns: [results/results.md](results/results.md).

### RL ideas tried on the hard stages (all CPU, a few million steps)
| Idea | Where | Held-out result | Verdict |
|---|---|---|---|
| Flat PPO from scratch | drop | 0% | the stage is too unstable to find a landing by chance |
| Behaviour cloning from the cascade + 2 rounds of DAgger, then PPO | terminal | 29% right after cloning, then PPO drove it to 0% within 2M steps | cloning works; plain PPO fine-tuning forgets it (needs a KL or BC loss to the teacher) |
| Residual PPO (base cascade + β·policy) | terminal, landing_burn, catch | 91.6% vs 90.0%; 39.6-40.6% vs 41.8%; 10.2% vs 9.2% | no significant change at this budget; transfers to MuJoCo unchanged |
| PPO that sets the cascade's gains, one decision per 20-step chunk (0.2 s) | landing_burn | 43.6% vs 41.8% | small gain in miss distance (10.4 vs 16.0 m median), inside the CI |
| Residual PPO with beta 1.0 and gamma 0.999 (after the diagnostics below) | landing_burn | 24.8% vs 41.8% (peaked near 38% in training) | the wider residual lets early noise wreck attitude (235 of 376 failures are spin rate); needs the tuned cascade as base and a GPU budget |
| Black-box search over the same gains (cross-entropy method, training seeds only) | landing_burn | **74.4%** vs 41.8% | the clear win: the hard part is a dozen well-chosen numbers |

Two no-training checks (`scripts/diagnose_rl.py`) explain part of the gap: at 20 Hz with gamma 0.99 the discounted return ranks the 74%-success tuned cascade slightly below the 42% hand-tuned one (the landing reward keeps under 0.5% of its weight by the end of a 30 s burn), and a beta 0.5 residual can only carry part of the tuned fix (52% when it is fed the exact difference, versus 72% at beta 1.0). The search result says where RL should start: from the tuned cascade, with action chunks, and with the policy adapting those gains per episode to wind and mass (`--chunked --mode gains` already does this, and the final `sched` policy above grew from the same idea). docs/PLAN.md has the GPU-scale versions.

## Layout
```
booster/  params.py  env.py  mujoco_env.py  controllers.py  ppo.py  ppo_chunked.py  estimator.py  policies.py  evaluate.py  viewer_template.html  showcase_template.html
scripts/  train.py  evaluate.py  render.py  mujoco_view.py  bench.py  build_showcase.py  tune_cascade.py  fuel_gap.py  export_traj.py  make_video.py
video/    blender_scene.py  render_all.sh  render_catch.sh  traj/ (flown trajectories)
tests/    test_physics.py  test_mujoco.py
hpc3/     setup.sh  train.slurm  sweep.sh  curriculum.sh  apptainer.slurm  FIRST_PROMPT.md
cloud/    runpod.md
docs/     PLAN.md  RESEARCH.md  STATUS.md      .claude/  CLAUDE.md (rules for Claude Code)
media/    the four rendered videos, their pictures and the two README clips
renders/  telemetry chart; new replays go here      runs/  checkpoints and logs      results/  tables
```

Numbers SpaceX doesn't publish (gimbal range, aero coefficients, RCS size, dry mass, propellant at landing) are estimates and tagged `[est]` in `params.py`.

## Acknowledgement
This work utilized the infrastructure for high-performance and high-throughput computing, research data storage and analysis, and scientific software tool integration built, operated, and updated by the Research Cyberinfrastructure Center (RCIC) at the University of California, Irvine (UCI). The RCIC provides cluster-based systems, application software, and scalable storage to directly support the UCI research community. https://rcic.uci.edu
