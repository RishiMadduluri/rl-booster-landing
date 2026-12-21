"""Batched cross-entropy search over the cascade's gains on the GPU: every environment carries its own gains, so
64 settings x 256 landings run in one batch. Same output format as tune_cascade.py (booster/tuned_gains.json).
  python scripts/tune_cascade_gpu.py --task landing_burn --minutes 25 --out tuned/landing_burn.json
Search seeds 700000+, finalists re-scored on 690000. The held-out seed 12345 is never touched."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from booster.env import BoosterEnv, LANDED, CAUGHT
from booster.controllers import cascade_from_gains
from booster.estimator import StateEstimator
p = argparse.ArgumentParser(); p.add_argument("--task", default="landing_burn"); p.add_argument("--device", default="cuda")
p.add_argument("--minutes", type=float, default=25); p.add_argument("--pop", type=int, default=64); p.add_argument("--n", type=int, default=256)
p.add_argument("--estimator", action="store_true", help="fly on the Kalman filter (booster/estimator.py) and also tune its wind correction")
p.add_argument("--aero", action="store_true", help="airflow-aware steering + wind estimate (implies --estimator)")
p.add_argument("--seed", type=int, default=0); p.add_argument("--start", default="", help="gains JSON to start the search from"); p.add_argument("--out", required=True); a = p.parse_args()
SPACE = dict(brake_frac=(0.5, 0.92, 0.72), ign_frac=(0.55, 1.0, 0.78), kv=(0.8, 4, 2), lat_lead=(0, 6, 2.5), h_tail=(10, 80, 40),
             tail_margin=(0.3, 3.5, 1.5), lat_div=(1.5, 6, 4), vh_max=(8, 35, 15), tau_v=(0.6, 3.5, 2), tilt_per_m=(0.04, 0.3, 0.08),
             a_lat_brake=(0.3, 3, 0.8), h_null=(5, 150, 120), tau_hold=(3, 40, 30), tilt_max_deg=(8, 25, 15),
             glide_aoa_deg=(0, 15, 0), att_wn=(0.8, 2.6, 1.4), att_zeta=(0.6, 1.4, 0.9))
a.estimator |= a.aero
if a.estimator: SPACE["dist_ff"] = (0.0, 1.2, 0.0)
if a.aero:       # steer by net sideways force: dive steeply, light late, brake hard through the low-authority speeds
    del SPACE["glide_aoa_deg"]
    SPACE.update(aero_smooth=(0.005, 0.5, 0.05), tilt_td=(1.0, 5.0, 1.5), tilt_max_deg=(5, 25, 12), brake_frac=(0.5, 0.92, 0.8),
                 ign_frac=(0.55, 1.0, 0.85), vh_max=(8, 60, 30), a_lat_brake=(0.3, 6, 2.0), dist_ff=(0.0, 1.2, 0.6),
                 wind_lead=(0.0, 8.0, 1.0), h_lead=(200, 2500, 1000))
if a.start:
    for k, v in json.load(open(a.start))[a.task]["params"].items():
        if k in SPACE: SPACE[k] = (*SPACE[k][:2], v)
K = list(SPACE); lo, hi, d0 = (np.array([SPACE[k][i] for k in K], float) for i in range(3))
@torch.no_grad()
def score(X, n, seed):
    env = BoosterEnv(len(X) * n, a.task, device=a.device, seed=seed); env.abort_climb = True   # a lit climb never lands: stop early
    g = torch.tensor(X, device=a.device, dtype=torch.float32).repeat_interleave(n, 0)
    c = cascade_from_gains({**{k: g[:, i] for i, k in enumerate(K)}, **({"aero": 1.0} if a.aero else {})}, env.veh, env.world)
    est = StateEstimator(env, wind=a.aero) if a.estimator else (lambda s: s)
    for t in range(1400):
        env.step(c(est(env.state())), auto_reset=False)
        if t % 20 == 0 and env.done.all(): break
    ok = (env.code == LANDED) | (env.code == CAUGHT)
    return ok.float().view(len(X), n).mean(1).cpu().numpy()
rng, t0, it = np.random.default_rng(a.seed), time.time(), 0
mu, sd, pool = d0.copy(), (hi - lo) / 3, []
while time.time() - t0 < 60 * a.minutes:
    X = np.clip(mu + sd * rng.standard_normal((a.pop, len(K))), lo, hi) if it else lo + (hi - lo) * rng.random((a.pop, len(K)))
    X[0] = d0 if it == 0 else mu
    S = score(X, a.n, 700000 + it); order = np.argsort(-S); el = X[order[:12]]
    pool += [(S[i], X[i]) for i in order[:3]]
    w = 0.3 if it else 0.0
    mu, sd = w * mu + (1 - w) * el.mean(0), np.maximum(w * sd + (1 - w) * el.std(0), 0.02 * (hi - lo))
    print(f"iter {it} best {S.max():.3f} mean of elite {S[order[:12]].mean():.3f} centre/default {S[0]:.3f} ({time.time()-t0:.0f}s)", flush=True); it += 1
C = np.stack([d0, mu] + [x for _, x in sorted(pool, key=lambda r: -r[0])[:14]]); S = score(C, 2048, 690000); b = int(S.argmax())
r = {a.task: dict(params={**dict(zip(K, map(float, C[b]))), **({"aero": 1.0} if a.aero else {})}, train_score=float(S[b]), default_score=float(S[0]), settings_tried=it * a.pop)}
json.dump(r, open(a.out, "w"), indent=1); print(json.dumps(r), flush=True)
