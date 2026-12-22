"""Evaluate controllers / checkpoints on held-out episodes and append a markdown table.

  python scripts/evaluate.py --tasks drop,terminal --controllers cascade --episodes 1000
  python scripts/evaluate.py --tasks terminal --controllers lcvx --episodes 100
  python scripts/evaluate.py --tasks drop --checkpoints runs/drop_residual_s0/last.pt
Evaluation seeds (default 12345) differ from training seeds (0, 1, 2, ...): held-out initial states.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from booster.env import BoosterEnv
from booster.mujoco_env import MujocoBoosterEnv
from booster.controllers import CascadeController, LCvxController, cascade_from_gains
from booster.evaluate import run_episodes, summarize, fmt
from booster.policies import load_agent
from booster.vehicles import get_vehicle

p = argparse.ArgumentParser()
p.add_argument("--tasks", default="drop,terminal,landing_burn,landing_burn_dr,catch")
p.add_argument("--controllers", default="cascade")
p.add_argument("--checkpoints", default="")
p.add_argument("--episodes", type=int, default=500)
p.add_argument("--seed", type=int, default=12345)
p.add_argument("--device", default="cpu")
p.add_argument("--backend", default="torch", choices=["torch", "mujoco"])
p.add_argument("--out", default="results/results.md")
p.add_argument("--vehicle", default="default", help="booster/vehicles.py preset")
p.add_argument("--gains", default="", help="tuned_gains.json key for a 'tuned' controller entry")
a = p.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
rows = []
for task in a.tasks.split(","):
    entries = [("ctl", c) for c in a.controllers.split(",") if c] + [("ck", c) for c in a.checkpoints.split(",") if c]
    for kind, name in entries:
        veh = get_vehicle(a.vehicle)
        env = (MujocoBoosterEnv(a.episodes, task, seed=a.seed, vehicle=veh) if a.backend == "mujoco"
               else BoosterEnv(a.episodes, task, device=a.device, seed=a.seed, vehicle=veh))
        hook = None
        if kind == "ck":
            agent, cfg = load_agent(name, env, a.device)
            fn, label = (lambda e: agent(e)), f"PPO-{cfg['mode']} s{cfg['seed']} ({cfg['task']})"
        elif name == "lcvx":
            c = LCvxController(env.veh, env.world); fn, hook, label = (lambda e: c(e.state())), c.reset, "LCvx + cascade"
        elif name == "tuned_est":
            from booster.estimator import StateEstimator
            c = cascade_from_gains(json.load(open("booster/tuned_gains_est.json"))[task]["params"], env.veh, env.world)
            est = StateEstimator(env); fn, label = (lambda e: c(est(e.state()))), "Cascade (search-tuned) + Kalman filter"
        elif name == "tuned":
            c = cascade_from_gains(json.load(open("booster/tuned_gains.json"))[a.gains or task]["params"], env.veh, env.world)
            fn, label = (lambda e: c(e.state())), f"Cascade ({a.gains})" if a.gains else "Cascade (search-tuned)"
        else:
            c = CascadeController(env.veh, env.world); fn, label = (lambda e: c(e.state())), "Cascade"
        t0 = time.time()
        res, _ = run_episodes(env, fn, reset_hook=hook)
        s = summarize(res, f"{label} [{a.backend}]")
        s["task"], s["secs"] = task, time.time() - t0
        print(task, fmt(s), flush=True)
        rows.append(s)
with open(a.out, "a") as f:
    f.write(f"\n### Evaluation {time.strftime('%Y-%m-%d %H:%M')} ({a.episodes} held-out episodes each, seed {a.seed})\n\n")
    f.write("| Stage | Controller | Success [95% CI] | median vz at contact (m/s) | median vh (m/s) | median miss (m) | fuel on success (kg) | failure causes |\n|---|---|---|---|---|---|---|---|\n")
    for s in rows:
        lo, hi = s["ci95"]
        f.write(f"| {s['task']} | {s['name']} | {100*s['success']:.1f}% [{100*lo:.1f}, {100*hi:.1f}] | {s['median_vz_td']:.2f} | {s['median_vh_td']:.2f} | {s['median_miss_m']:.2f} | {s['mean_fuel_kg_success']:.0f} | {s.get('why_failed', s['outcomes'])} |\n")
with open(a.out.replace(".md", ".jsonl"), "a") as f:
    for s in rows:
        f.write(json.dumps(s) + "\n")
