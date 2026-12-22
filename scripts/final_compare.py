"""Fly several controllers from the SAME starts and report success with 95% intervals, paired differences and wind bins.

  python scripts/final_compare.py --task landing_burn_sensed --policies cascade,tuned,tuned_est,aero,runs/a_s0/best.pt \
      --episodes 4096 --device mps --seed 12345 --out results/final_sensed.json
Seed 12345 is the held-out set: run it once, at the end. Use any other seed while developing.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from booster.env import BoosterEnv, LANDED, CAUGHT
from booster.evaluate import run_episodes, summarize
from booster.policies import make_policy

p = argparse.ArgumentParser()
p.add_argument("--task", default="landing_burn_sensed"); p.add_argument("--policies", required=True); p.add_argument("--episodes", type=int, default=4096)
p.add_argument("--seed", type=int, required=True); p.add_argument("--device", default="cpu"); p.add_argument("--backend", default="torch", choices=["torch", "mujoco"])
p.add_argument("--out", default=""); a = p.parse_args()
BINS = [0, 2, 4, 6, 8, 10, 12.01]
rows, OK = [], []
for spec in a.policies.split(","):
    if a.backend == "mujoco":
        from booster.mujoco_env import MujocoBoosterEnv
        env = MujocoBoosterEnv(a.episodes, a.task, seed=a.seed)
    else:
        env = BoosterEnv(a.episodes, a.task, device=a.device, seed=a.seed)
    fn, label = make_policy(spec, env); w = {}
    res, _ = run_episodes(env, fn, reset_hook=lambda: w.update(v=env.wind_mean.norm(dim=-1).cpu().numpy(), p=env.pos[:, :2].cpu().numpy().copy()))
    s = summarize(res, label); code = res["code"].astype(int); ok = (code == LANDED) | (code == CAUGHT)
    s.update(spec=spec, wind_bins=[[BINS[i], BINS[i + 1], int(((w["v"] >= BINS[i]) & (w["v"] < BINS[i + 1])).sum()),
                                    int(ok[(w["v"] >= BINS[i]) & (w["v"] < BINS[i + 1])].sum())] for i in range(6)], start_check=float(w["p"].sum()))
    OK.append(ok); rows.append(s); d = ""
    if len(OK) > 1:      # same starts, so compare flight by flight
        x = OK[-1].astype(float) - OK[0]; s["gain_vs_first"] = [float(x.mean()), float(1.96 * x.std() / np.sqrt(len(x)))]
        d = f"  vs first {100 * x.mean():+.1f} +/- {196 * x.std() / np.sqrt(len(x)):.1f}"
    lo, hi = s["ci95"]
    print(f"{a.backend} {a.task} {label:32s} {100 * s['success']:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] fuel {s['mean_fuel_kg_success']:.0f}{d}  by wind: "
          + " ".join(f"{k / max(n, 1):.2f}" for _, _, n, k in s["wind_bins"]), flush=True)
if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(task=a.task, backend=a.backend, seed=a.seed, episodes=a.episodes, rows=rows), open(a.out, "w"), indent=1)
