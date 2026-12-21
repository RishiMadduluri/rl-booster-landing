"""Random search over the cascade's gains on TRAINING-side seeds, so RL is compared with a tuned baseline.
  python scripts/tune_cascade_gpu.py --task landing_burn --device cuda --minutes 20
Search uses seed 700000, the top 8 are re-scored on seed 700001. The held-out seed 12345 is never touched."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from booster.env import BoosterEnv, LANDED, CAUGHT
from booster.controllers import CascadeController
from booster.evaluate import run_episodes
p = argparse.ArgumentParser(); p.add_argument("--task", default="landing_burn"); p.add_argument("--device", default="cuda")
p.add_argument("--minutes", type=float, default=20); p.add_argument("--n", type=int, default=1024); p.add_argument("--out", required=True)
a = p.parse_args()
R = dict(brake_frac=(0.55, 0.9), ign_frac=(0.6, 1.0), kv=(1, 4), lat_lead=(0, 5), h_tail=(20, 80), tail_margin=(0.5, 3),
         lat_div=(2, 6), vh_max=(8, 30), tau_v=(0.8, 3), tilt_per_m=(0.04, 0.25), a_lat_brake=(0.4, 2.5),
         h_null=(20, 150), tau_hold=(5, 40), glide=(0, 1), tilt_max=(0.15, 0.4), glide_aoa_max=(0.05, 0.25))
def score(kw, seed, n):
    env = BoosterEnv(n, a.task, device=a.device, seed=seed); c = CascadeController(env.veh, env.world, **kw)
    code = run_episodes(env, lambda e: c(e.state()))[0]["code"]
    return float(((code == LANDED) | (code == CAUGHT)).mean())
rng, t0, rows = np.random.default_rng(0), time.time(), [(score({}, 700000, a.n), {})]
print("default", rows[0][0], flush=True)
while time.time() - t0 < 60 * a.minutes:
    best = sorted(rows, key=lambda r: -r[0])[:8]
    if len(rows) < 40 or rng.random() < 0.2:
        kw = {k: rng.uniform(*v) for k, v in R.items()}
    else:      # perturb one of the best so far
        d = CascadeController(); src = best[rng.integers(len(best))][1]
        kw = {k: float(np.clip(src.get(k, float(getattr(d, k))) + rng.normal() * 0.15 * (v[1] - v[0]) * (rng.random() < 0.5), *v)) for k, v in R.items()}
    kw["glide"] = bool(kw["glide"] > 0.5)
    rows.append((score(kw, 700000, a.n), kw))
    if rows[-1][0] >= best[0][0]: print(len(rows), rows[-1][0], flush=True)
final = sorted(((score(kw, 700001, 4096), kw) for _, kw in sorted(rows, key=lambda r: -r[0])[:8]), key=lambda r: -r[0])
json.dump(dict(task=a.task, tried=len(rows), score=final[0][0], default=score({}, 700001, 4096), gains=final[0][1]), open(a.out, "w"), indent=1)
print(open(a.out).read())
