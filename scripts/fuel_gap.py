"""Fuel-optimality gap: how much more propellant each controller burns than the LCvx optimum
for the same start (docs/PLAN.md headline metric; Gaudet et al. 2018 reported +18% for PPO).

The optimum is the free-final-time LCvx solution from the initial state with the true mass and no
disturbances. LCvx ignores drag, which helps braking, so a controller can come in slightly under it;
treat the number as a yardstick, not a bound.
  python scripts/fuel_gap.py --task terminal --n 60 [--checkpoint runs/terminal_residual_s0/last.pt]
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from booster.env import BoosterEnv, LANDED
from booster.controllers import CascadeController, LCvxController, LCvxPlanner
from booster.evaluate import run_episodes
from booster.ppo import Agent, PPOConfig

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="terminal"); ap.add_argument("--n", type=int, default=60)
ap.add_argument("--seed", type=int, default=12345); ap.add_argument("--checkpoint", default="")
a = ap.parse_args()
env = BoosterEnv(a.n, a.task, seed=a.seed)
st = env.state()
planner = LCvxPlanner(env.veh, env.world.g, N=40, thrust_margin=1.0, glide_deg=5.0)
opt = []
for i in range(a.n):
    r, v, m, tgt = st["pos"][i].numpy(), st["vel"][i].numpy(), float(st["mass"][i]), st["target"][i].numpy()
    vmax = abs(v[2]); amax = planner.rho2 / m - 9.81
    sol = planner.plan(r, v, m, tgt, max(2.0, 0.7 * vmax / amax), 3 * vmax / amax + 30, iters=14)
    opt.append(sol["fuel"] if sol else np.nan)
opt = np.array(opt)
rows = {}
ctrls = [("Cascade", None), ("LCvx + cascade", None)] + ([("RL", a.checkpoint)] if a.checkpoint else [])
for name, ck in ctrls:
    env = BoosterEnv(a.n, a.task, seed=a.seed); hook = None
    if name == "Cascade":
        c = CascadeController(env.veh, env.world); fn = lambda e: c(e.state())
    elif name.startswith("LCvx"):
        c = LCvxController(env.veh, env.world); fn, hook = (lambda e: c(e.state())), c.reset
    else:
        d = torch.load(ck, map_location="cpu", weights_only=False)
        ag = Agent(PPOConfig(**{**d["cfg"], "device": "cpu"}), env); ag.load(ck); fn = lambda e: ag(e)
    res, _ = run_episodes(env, fn, reset_hook=hook)
    ok = (res["code"].astype(int) == LANDED) & np.isfinite(opt)
    gap = 100 * (res["fuel"][ok] / opt[ok] - 1)
    rows[name] = dict(landed=int(ok.sum()), n=a.n, median_gap_pct=float(np.median(gap)) if ok.any() else None,
                      mean_fuel=float(res["fuel"][ok].mean()) if ok.any() else None)
    print(f"{name:16s} landed {ok.sum()}/{a.n}  fuel over LCvx optimum: median {rows[name]['median_gap_pct']:.1f}%" if ok.any() else name, flush=True)
out = dict(task=a.task, n=a.n, optimum_mean_fuel=float(np.nanmean(opt)), controllers=rows)
os.makedirs("results", exist_ok=True)
json.dump(out, open(f"results/fuel_gap_{a.task}.json", "w"), indent=1)
print(json.dumps(out, indent=1))
