"""PLAN.md M1: tune the cascade's gains fairly, on TRAINING starts only, then report on held-out starts.

Cross-entropy search (a simple CMA-ES cousin) over the gains, scored by landing rate on training seeds.
  python scripts/tune_cascade.py --task landing_burn --iters 8 --pop 16 --n 256
Writes booster/tuned_gains.json[task] and appends the held-out result to results/results.md.
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from booster.env import BoosterEnv, LANDED, CAUGHT
from booster.controllers import CascadeController, AttitudeAllocator
from booster.evaluate import run_episodes, summarize, fmt

# name: (low, high, default)
SPACE = {
    "brake_frac": (0.55, 0.85, 0.72), "ign_frac": (0.65, 0.90, 0.78), "kv": (0.8, 3.5, 2.0),
    "tilt_max_deg": (8.0, 20.0, 15.0), "tilt_per_m": (0.04, 0.2, 0.08), "tau_v": (1.0, 3.5, 2.0),
    "h_null": (50.0, 200.0, 120.0), "tau_hold": (8.0, 60.0, 30.0), "a_lat_brake": (0.3, 1.5, 0.8),
    "lat_div": (2.0, 6.0, 4.0), "h_tail": (15.0, 60.0, 40.0), "tail_margin": (0.8, 3.0, 1.5),
    "att_wn": (0.8, 2.2, 1.4), "att_zeta": (0.7, 1.4, 0.9),
}
NAMES = list(SPACE)


def make(params, env):
    kw = {k: v for k, v in params.items() if not k.startswith("att_") and k != "tilt_max_deg"}
    c = CascadeController(env.veh, env.world, tilt_max=math.radians(params["tilt_max_deg"]), **kw)
    c.att = AttitudeAllocator(env.veh, wn=params["att_wn"], zeta=params["att_zeta"])
    return c


VEHICLE = None      # set from --vehicle (booster/vehicles.py preset)
SHAPED = False      # add partial credit for slow, close arrivals so the search has a slope when nothing succeeds yet


def score(params, task, n, seeds):
    tot = 0.0
    for sd in seeds:
        env = BoosterEnv(n, task, seed=sd, vehicle=VEHICLE)
        c = make(params, env)
        res, _ = run_episodes(env, lambda e: c(e.state()))
        codes = res["code"].astype(int)
        tot += float(np.mean((codes == LANDED) | (codes == CAUGHT)))
        if SHAPED:
            tot += 0.3 * float(np.mean(np.clip(1 - res["vz"] / 20, 0, 1))) + 0.2 * float(np.mean(np.clip(1 - res["miss"] / 10, 0, 1)))
    return tot / len(seeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="terminal"); ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--pop", type=int, default=16); ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seeds", default="0,1"); ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--vehicle", default="default"); ap.add_argument("--shaped", action="store_true")
    a = ap.parse_args()
    global VEHICLE, SHAPED
    from booster.vehicles import get_vehicle
    VEHICLE, SHAPED = get_vehicle(a.vehicle), a.shaped
    seeds = [int(s) for s in a.seeds.split(",")]
    lo = np.array([SPACE[k][0] for k in NAMES]); hi = np.array([SPACE[k][1] for k in NAMES])
    mu = np.array([SPACE[k][2] for k in NAMES]); sd = (hi - lo) / 4
    rng = np.random.default_rng(0)
    best = (score(dict(zip(NAMES, mu)), a.task, a.n, seeds), mu.copy())
    print(f"default gains: {best[0]:.3f} on training seeds", flush=True)
    for it in range(a.iters):
        X = np.clip(mu + sd * rng.standard_normal((a.pop, len(NAMES))), lo, hi)
        S = np.array([score(dict(zip(NAMES, x)), a.task, a.n, seeds) for x in X])
        elite = X[np.argsort(-S)[: max(2, a.pop // 4)]]
        mu, sd = elite.mean(0), np.maximum(elite.std(0), (hi - lo) * 0.02)
        if S.max() > best[0]:
            best = (float(S.max()), X[S.argmax()].copy())
        print(f"iter {it}: best this round {S.max():.3f}, best so far {best[0]:.3f}", flush=True)
    params = dict(zip(NAMES, [float(v) for v in best[1]]))
    path = os.path.join(os.path.dirname(__file__), "..", "booster", "tuned_gains.json")
    allg = json.load(open(path)) if os.path.exists(path) else {}
    allg[a.task] = {"params": params, "train_score": best[0], "train_seeds": seeds, "built": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(allg, open(path, "w"), indent=1)
    # held-out report (seed 12345, never used above)
    for label, p in [("Cascade (hand-tuned)", dict(zip(NAMES, [SPACE[k][2] for k in NAMES]))), ("Cascade (search-tuned)", params)]:
        env = BoosterEnv(a.eval_n, a.task, seed=12345, vehicle=VEHICLE)
        c = make(p, env)
        res, _ = run_episodes(env, lambda e: c(e.state()))
        s = summarize(res, label); print(a.task, fmt(s), flush=True)
        with open(os.path.join(os.path.dirname(__file__), "..", "results", "results.jsonl"), "a") as f:
            s["task"] = a.task; f.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
