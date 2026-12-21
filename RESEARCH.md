# How SpaceX lands boosters, and what that means for this sim

Researched Dec 21, 2026. Every claim is tagged: **[pub]** = a primary or credible public source I read today (links at the bottom), **[KB]** = from your knowledge base notes (which cite their own sources), **[unverified]** = widely repeated or from memory, not checked today. SpaceX publishes very little about its flight software, so anything about *how* the onboard guidance is formulated is inference.

## 1. Falcon 9 first-stage return, phase by phase

| Phase | What happens | Actuators | Status |
|---|---|---|---|
| Ascent | Winds push the stage around; dispersions grow | 9 Merlins, gimbal | [pub] Blackmore |
| Flip + boostback (RTLS; often skipped for drone ship) | "The first chance to shrink dispersions"; sends the stage back toward the landing site | Cold-gas nitrogen thrusters flip it; 1-3 engines burn | [pub] Blackmore; nitrogen thrusters [pub] Wikipedia landing tests; engine counts [unverified] |
| Coast + grid fins out | Four hypersonic grid fins in an X; titanium since June 2017 (aluminium before) | Grid fins, N2 RCS | [pub] Wikipedia (F9 landing tests; Falcon 9 v1.2) |
| Entry burn | Three of nine Merlins slow the stage to limit heating and loads | 3 Merlins | [pub] Wikipedia (early tests used 3 engines) |
| Aerodynamic descent | Fins steer; wind and atmosphere uncertainty grow dispersions again | Grid fins | [pub] Blackmore |
| Landing burn | "The last opportunity to reduce the dispersions", including a divert; single engine on most flights, a three-engine landing burn since May 2016 for high-energy returns | Centre Merlin (or 3), gimbal, throttle | [pub] Blackmore; Wikipedia |
| Touchdown | "The rocket has to hit zero velocity at exactly zero altitude": too low crashes, too high means cutting thrust and falling. Four legs, ~18 m span, crush cores | Legs | [pub] Blackmore; Wikipedia |

**Why it is a hoverslam.** One Merlin 1D makes 845 kN at sea level and throttles only to 40% [pub, Wikipedia Merlin]. 338 kN is more than the weight of a nearly empty first stage (~25 t dry is a public estimate [unverified] → ~250 kN), so the stage cannot hover: the burn has to bring velocity to zero exactly at the deck. The sim reproduces this (`tests/test_physics.py::test_cannot_hover_at_min_throttle_when_light`), and it is the single hardest thing about the problem: a lit engine at minimum throttle still accelerates a light stage upward, so there is no "wait and see" near the ground.

**Accuracy target.** Blackmore gives "10 meters or better for a drone ship touchdown" and 30 m for the Cape, with at least 99% of dispersions inside the zone [pub]. The sim's pad radius is 10 m.

## 2. The guidance: convex optimisation, solved onboard in a fraction of a second

- Lars Blackmore (SpaceX's principal rocket-landing engineer) wrote in the NAE *Frontiers of Engineering* chapter that "SpaceX uses CVXGEN (Mattingley and Boyd 2012) to generate customized flight code, which enables very high-speed onboard convex optimization", that the computation must happen "autonomously, in a fraction of a second", and that "failure to find a feasible solution in time will crash the spacecraft" [pub].
- Stanford EE (Jan 2021): CVXGEN "has been used in all SpaceX Falcon 9 first stage landings" [pub].
- **What is not public:** the problem SpaceX actually solves, its size, its update rate, how it treats aerodynamics and attitude, and how guidance hands off to control. Claims that "Falcon 9 runs G-FOLD" are unsupported; G-FOLD is JPL's algorithm [KB].
- **The public lineage it almost certainly draws on:**
  - Açıkmeşe & Ploen 2007, *lossless convexification*: relax the non-convex thrust annulus `rho1 <= |T| <= rho2` with a slack and prove (via Pontryagin) the relaxation is tight. Point-mass, constant gravity, no aero [KB].
  - Blackmore, Açıkmeşe & Scharf 2010, minimum-landing-error powered descent (two-stage convex solve) [KB].
  - G-FOLD flew on Masten's Xombie in 2013 (a ~0.8 km 3-D divert) and with JPL's Lander Vision System in Dec 2014 [KB].
  - Szmuk, Reynolds & Açıkmeşe 2018 (arXiv 1811.10803), *successive convexification* for full 6-DoF powered descent: quaternion attitude, gimbal limit, tilt limit, angular-rate limit, free final time, state-triggered angle-of-attack constraints; K = 20 nodes, 0.16-0.68 s per solve with ECOS on a 2014 laptop. The authors say flight-hardware timing is still needed and that feedback/recomputation is not addressed [pub].
  - Discrete-time caveat: LCvx can be non-tight at up to n_x - 1 nodes, and fails on long fixed horizons (Luo, Echigo & Açıkmeşe 2025) [KB]. This bit your B06 experiment; the planner here logs a slack-node count for exactly this reason.
  - Speed-ups: T-PDG transformers predict tight constraints and final time (−78% solve time, 84% feasibility of the reduced problem) [KB]; a condensed SCP solved in a median 374 µs on a laptop CPU (arXiv 2608.10395) [KB].

**The "standard control stuff" around the optimiser** (textbook, and consistent with what is public; the specific SpaceX loop structure is [unverified]): an outer guidance loop that replans the thrust-vector trajectory, an attitude loop that points the vehicle so the engine can deliver that thrust vector (thrust vector control through the gimbal, grid fins while the dynamic pressure is high, cold-gas RCS for roll and when aero authority fades), a throttle loop for the vertical channel, and a navigation filter fusing IMU and GPS. This repo implements every piece except navigation (it uses noisy truth on the domain-randomised stage).

## 3. Super Heavy and the chopstick catch

- Oct 13, 2024 (Starship Flight 5): Super Heavy returned to Starbase about seven minutes after liftoff, hovered near the launch tower, and the tower's "chopstick" arms caught it [pub, Space.com].
- Widely reported but not verified today [unverified]: the landing burn starts on 13 engines and finishes on the 3 centre engines; the booster targets offshore until a manual go/no-go, then diverts to the tower; it is caught on small pins below the grid fins, not on the fins themselves; Raptor can throttle deep enough that Super Heavy *can* hover briefly, unlike Falcon 9.
- The closest open research: Kumar & Dubey (arXiv 2612.06528, Dec 2026) caught a 3-D MuJoCo booster with a cascaded controller (57.9%), PPO from scratch (0%) and residual PPO on the cascade (65.2 ± 3.2%), with a *kinematic* catch grader (|vz| ≤ 2, |vh| ≤ 1 m/s, radial error ≤ 1 m, tilt ≤ 5°, rate ≤ 5°/s at the arm plane) and no noise, wind or contact [KB]. The sim's `catch` stage uses the same grader so results are comparable.

## 4. RL for landing: what exists

| Work | Sim | Method | Result | Gap |
|---|---|---|---|---|
| Gaudet, Linares & Furfaro 2018 (arXiv 1810.08719) | Custom 6-DoF Mars lander, 4 throttleable thrusters, RK4 | PPO, feed-forward, velocity-field shaping, 300k episodes | Touchdown σ ≈ 0.7 m, −0.93 m/s; fuel 291 kg vs 250 kg GPOPS optimum (+18%, blamed on shaping); ±5% mass robust | No replanned convex baseline [pub] |
| Kumar & Dubey 2026 (2612.06528) | MuJoCo 3-D booster, 500 Hz | Cascade, PPO, residual PPO (SB3) | 57.9 / 0 / 65.2% catch | No noise, wind, contact [KB] |
| Chowdhury & Joshi 2026 (2610.35954) | Custom deterministic sim, on/off thrust | Curriculum PPO, 14.5M steps | 99.98% of 100k episodes | Deterministic; no classical comparison [pub] |
| DreamLander 2026 (2611.12824) | Isaac Lab 6-DoF | DreamerV3 | 92/100 | No convex baseline; needs 24 GB GPU [KB] |
| rocket-recycling (Zou) | 2-D, discrete thrust | Actor-critic | Hover + belly-flop | Toy [KB] |
| Gymnasium LunarLander-v3 | Box2D 2-D | Anything | "Solved" = 200 | Not a rocket [KB] |

The honest summary: **pure RL papers rarely compare against a properly replanned convex guidance stack with the same disturbances**, and the one paper that does a fair classical comparison on a booster (Kumar & Dubey) found PPO from scratch fails and residual RL helps a little. That is the opening for this project: a 3-D sim where the same tasks are scored for cascade, LCvx, PPO, residual PPO and hybrids, on held-out states with confidence intervals.

## 5. Why this sim stack

| Option | Fit for a 6-DoF booster on an RTX 2070 Super (8 GB), Windows now / Linux later | Verdict |
|---|---|---|
| **Own vectorised PyTorch env** (this repo) | One rigid body + forces needs no contact solver until touchdown. PyTorch CUDA works natively on Windows. Thousands of envs per GPU, same code on CPU, Mac, HPC3, cloud | **Chosen** as the ground truth |
| MuJoCo / MJX | Great for leg contact, tower contact and a MuJoCo viewer. MJX needs JAX on a GPU, which on Windows means WSL2 [KB] | Milestone M8: port and cross-validate trajectories |
| Isaac Lab | Photoreal, used by DreamLander. Isaac Sim's minimum is an RTX 4080-class 16 GB card [KB], so the 2070 Super is below spec | Cloud-only extension (RTX 4090 at ~$0.89/h on RunPod [KB]) |
| Brax | Fine, JAX again; no advantage over the PyTorch env for one body | Skip |
| JSBSim | Aircraft flight-dynamics model; rocket support exists but is not its focus [unverified] | Skip |
| Gymnasium LunarLander | 2-D toy | Warm-up only |

Measured in this container (4 CPU cores, no GPU): 42k control steps/s with 512 envs on random actions; PPO trains at ~10k steps/s on CPU. A 2070 Super should run 4k-8k envs (estimate; benchmark it with `scripts/bench.py`).

## 6. Numbers used in the sim and where they come from

| Quantity | Value | Source |
|---|---|---|
| Merlin 1D sea-level thrust | 845 kN | [pub] Wikipedia Merlin |
| Minimum throttle | 40% | [pub] Wikipedia Merlin |
| Sea-level Isp | 282 s | [pub] Wikipedia Merlin |
| Stage length / diameter | 41.2 m / 3.66 m | [KB] (Kumar & Dubey use the same) |
| Leg span | 18 m | [pub] Wikipedia landing tests |
| Grid fins | 4, X layout | [pub] Wikipedia |
| Dry mass | 25.6 t | [unverified] public estimates 22-26 t |
| Gimbal range / rate | 5° / 20°/s | estimate; not published |
| Landing propellant at start | 6 t | estimate |
| Throttle lag, ignition delay | 0.15 s, 0.6 s | estimate |
| Aero coefficients, fin area, CoP | see `booster/params.py` | estimate |
| RCS torque | 15 / 15 / 8 kN·m | estimate |
| Touchdown limits | ≤ 2 m/s vertical, ≤ 1 m/s horizontal, ≤ 5° tilt, ≤ 5°/s, within 10 m | 10 m [pub] Blackmore; the rest estimates (the 1 m/s and 5° match Kumar & Dubey's catch grader) |

## Sources (read Dec 21, 2026)
- Blackmore, *Autonomous Precision Landing of Space Rockets*, NAE Frontiers of Engineering 2016: https://www.nap.edu/read/23659/chapter/10
- Stanford EE news on CVXGEN and Falcon 9 (Jan 2021): https://ee-www.stanford.edu/news/2021/jan/stephen-boyd-cvxgen-guides-spacex-falcon
- Falcon 9 first-stage landing tests: https://en.wikipedia.org/wiki/Falcon_9_first-stage_landing_tests
- Falcon 9 v1.2 (titanium grid fins, legs): https://en.wikipedia.org/wiki/Falcon_9_v1.2
- SpaceX Merlin (845 kN, 40% throttle, 282 s): https://en.wikipedia.org/wiki/SpaceX_Merlin
- Szmuk, Reynolds, Açıkmeşe, 6-DoF successive convexification: https://arxiv.org/pdf/1811.10803.pdf
- Gaudet, Linares, Furfaro, 6-DoF RL landing: https://arxiv.org/pdf/1810.08719
- Chowdhury & Joshi, curriculum PPO far-range landing: https://arxiv.org/pdf/2610.35954
- Space.com on the Flight 5 catch: https://www.space.com/spacex-starship-flight-5-launch-super-heavy-booster-catch-success-video
- Knowledge-base notes: `lossless-convexification-powered-descent`, `successive-convexification-scvx`, `skill-rocket-landing-rl-sim`, `kit-booster-catch-2d`, `kit-rocket-landing-rl-vs-convex`, `convex-guidance--reinforcement-learning`, `sim-compute-tiers-mac-2070-hpc3-cloud`, `skill-hpc3-slurm-apptainer`, `cloud-compute-pricing-2026-12-21`.
