"""Fit the cascade's braking profile so the sim flies the landing burn the way real Falcon 9 burns look on the
webcast (speed versus altitude), using the falcon9_b5 preset. The real burns are a single sustained braking burn:
light near 4 km at ~300 m/s and slow at a near-constant ~11 m/s^2 net to the ground in ~27 s.

Cross-entropy search over the profile knobs; score = RMS speed error against the five webcast landings over
100-3800 m of altitude, plus a large penalty for any landing that fails. Writes booster/tuned_gains.json["falcon9_b5_real"].
  python3 scripts/fit_profile.py --iters 10 --pop 20
"""
import argparse, json, math, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import torch
from booster.vehicles import get_vehicle
from booster.params import Task
from booster.env import BoosterEnv, LANDED
from booster.evaluate import run_episodes
from tune_cascade import make
import fit_telemetry as FT

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=10); ap.add_argument("--pop", type=int, default=20)
ap.add_argument("--preset", default="falcon9_b5"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
veh = get_vehicle(a.preset)
base = json.load(open(os.path.join(ROOT, "booster/tuned_gains.json")))["landing_burn"]["params"]
SPACE = {"brake_frac": (0.5, 0.95), "ign_frac": (0.55, 0.98), "h_tail": (15.0, 80.0), "tail_margin": (0.6, 3.0),
         "kv": (0.8, 3.5), "tau_v": (1.0, 3.5)}
NAMES = list(SPACE)
REAL = [FT.analyse(m) for m in FT.MISSIONS]
H_GRID = np.linspace(100, 3800, 38)


def real_curve(r):
    s = r["series"]; h = np.array(s["h"]); v = np.array(s["v"]); o = np.argsort(h)
    return np.interp(H_GRID, h[o], v[o])


REAL_V = [real_curve(r) for r in REAL]


H0 = np.array([r["h_ig"] + 400.0 for r in REAL]); V0 = np.array([r["v_ig"] + 4.0 for r in REAL])


def fly_all(params, record=False):
    """Fly all five landings at once (one env per landing), each from its own ignition state."""
    task = Task(name="telemetry", alt=(3000.0, 3000.0), vz=(-250.0, -250.0), horiz_offset=0.0, horiz_vel=0.0,
                tilt_max=0.0, omega_max=0.0, engine_lit=False, wind_mean=0.0, gust_sigma=0.0)
    env = BoosterEnv(len(REAL), task, vehicle=veh, seed=1); env.reset()
    env.pos[:, 2] = torch.tensor(H0 + veh.l_bottom, dtype=env.dtype); env.vel[:, 2] = -torch.tensor(V0, dtype=env.dtype)
    c = make({**base, **params}, env)
    done = torch.zeros(len(REAL), dtype=torch.bool); code = torch.zeros(len(REAL), dtype=torch.long)
    hs, vs, ths = [], [], []
    while not done.all():
        _, _, d, info = env.step(c(env.state()), auto_reset=False)
        new = d & ~done; code[new] = info["code"][new]; done |= d
        hs.append((env.pos[:, 2] - veh.l_bottom).numpy().copy()); vs.append(env.vel.norm(dim=-1).numpy().copy())
        ths.append((env.thrust / veh.thrust_max * env.lit).numpy().copy())
    hs, vs, ths = np.array(hs), np.array(vs), np.array(ths)
    curves = []
    for i in range(len(REAL)):
        h, v = hs[:, i], vs[:, i]; o = np.argsort(h); curves.append(np.interp(H_GRID, h[o], v[o]))
    ok = (code == LANDED).numpy()
    return (curves, ok, (hs, vs, ths)) if record else (curves, ok)


def score(params):
    curves, ok = fly_all(params)
    err = [np.mean((c - rv) ** 2) for c, rv in zip(curves, REAL_V)]
    return math.sqrt(np.mean(err)) + 100.0 * int((~ok).sum()), int((~ok).sum())


mu = np.array([base.get(n, np.mean(SPACE[n])) for n in NAMES], float)
lo = np.array([SPACE[n][0] for n in NAMES]); hi = np.array([SPACE[n][1] for n in NAMES])
sd = (hi - lo) * 0.25
best = (1e9, None, None)
for it in range(a.iters):
    X = np.clip(mu + sd * rng.standard_normal((a.pop, len(NAMES))), lo, hi)
    S = []
    for x in X:
        p = dict(zip(NAMES, x)); s, f = score(p); S.append(s)
        if s < best[0]: best = (s, p, f)
    S = np.array(S); el = X[np.argsort(S)[: max(3, a.pop // 4)]]
    mu, sd = el.mean(0), np.maximum(el.std(0), (hi - lo) * 0.02)
    print(f"iter {it}: best {S.min():.2f} m/s RMS (fails {best[2]}), mean {np.mean(np.sort(S)[:5]):.2f}", flush=True)
s0, f0 = score({})
print(f"search-tuned landing_burn gains on the accurate preset: {s0:.2f} m/s RMS, {f0} failed")
print(f"fitted: {best[0]:.2f} m/s RMS, {best[2]} failed, params {json.dumps({k: round(v, 3) for k, v in best[1].items()})}")
path = os.path.join(ROOT, "booster/tuned_gains.json"); G = json.load(open(path))
G["falcon9_b5_real"] = dict(params={**base, **best[1]}, rms_speed_error=best[0], baseline_rms=s0,
                            note="profile fitted to 5 webcast RTLS landing burns (scripts/fit_profile.py)")
json.dump(G, open(path, "w"), indent=1)
