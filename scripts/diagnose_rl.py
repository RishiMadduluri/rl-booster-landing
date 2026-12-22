"""No-training checks of why PPO cannot find what the gain search found (landing_burn by default).

1. Score the hand-tuned and the search-tuned cascade with the training reward: undiscounted return, the return
   discounted with gamma from t=0, and how much of the terminal reward survives the discount.
2. Push the tuned-minus-original action difference through the residual interface
   (a = base + beta * clip((tuned - base) / beta)) and see whether the residual can express the fix.

  python3 scripts/diagnose_rl.py --task landing_burn --episodes 500
"""
import argparse, json, math, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from booster.env import BoosterEnv, LANDED, CAUGHT
from booster.controllers import CascadeController
from tune_cascade import make

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="landing_burn"); ap.add_argument("--episodes", type=int, default=500)
ap.add_argument("--seed", type=int, default=12345); ap.add_argument("--gammas", default="0.99,0.995,0.999")
ap.add_argument("--betas", default="0.5,1.0")
a = ap.parse_args()
gammas = [float(g) for g in a.gammas.split(",")]
G = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "tuned_gains_cem.json")))[a.task]["params"]


def rollout(policy):
    env = BoosterEnv(a.episodes, a.task, seed=a.seed); env.reset()
    pol = policy(env)
    n = env.n; done_all = torch.zeros(n, dtype=torch.bool)
    ret = torch.zeros(n, dtype=torch.float64); disc = {g: torch.zeros(n, dtype=torch.float64) for g in gammas}
    steps = torch.zeros(n); code = torch.zeros(n, dtype=torch.long); clip_frac = []; term = torch.zeros(n, dtype=torch.float64)
    k = 0
    while not done_all.all():
        act, cf = pol(env)
        if cf is not None:
            clip_frac.append(cf[~done_all].float().mean().item())
        _, r, d, info = env.step(act, auto_reset=False)
        live = ~done_all
        r = r.double() * live
        ret += r
        for g in gammas:
            disc[g] += (g ** k) * r
        new = d & live
        term[new] = r[new]
        code[new] = info["code"][new]; steps[new] = k + 1
        done_all |= d; k += 1
    ok = (code == LANDED) | (code == CAUGHT)
    out = dict(success=ok.float().mean().item(), ret=ret.mean().item(), steps_median=steps.median().item(),
               last_reward_mean=term.mean().item())
    for g in gammas:
        out[f"disc_{g}"] = disc[g].mean().item()
        out[f"weight_of_last_step_{g}"] = float((g ** steps).median())
    if clip_frac:
        out["residual_clip_frac"] = float(np.mean(clip_frac))
    return out


def base_pol(env):
    c = CascadeController(env.veh, env.world); return lambda e: (c(e.state()), None)


def tuned_pol(env):
    c = make(G, env); return lambda e: (c(e.state()), None)


def residual_pol(beta):
    def f(env):
        cb, ct = CascadeController(env.veh, env.world), make(G, env)
        def act(e):
            s = e.state(); ab, at = cb(s), ct(s)
            u = (at - ab) / beta
            clipped = (u.abs() > 1).any(-1)
            return (ab + beta * u.clamp(-1, 1)).clamp(-1, 1), clipped
        return act
    return f


rows = {"cascade (hand-tuned)": rollout(base_pol), "cascade (search-tuned)": rollout(tuned_pol)}
for b in [float(x) for x in a.betas.split(",")]:
    rows[f"residual beta={b} carrying the tuned fix"] = rollout(residual_pol(b))
for k, v in rows.items():
    print(f"{k:42s} " + "  ".join(f"{kk}={vv:.4g}" for kk, vv in v.items()), flush=True)
os.makedirs("results", exist_ok=True)
with open("results/diagnose_rl.json", "w") as f:
    json.dump(dict(task=a.task, episodes=a.episodes, seed=a.seed, rows=rows), f, indent=1)
