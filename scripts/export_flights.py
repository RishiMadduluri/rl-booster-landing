"""Fly several controllers from the same MuJoCo starts and save the flights for the video renderer (video/, same JSON as export_traj.py).

  python scripts/export_flights.py --task landing_burn_sensed --policies cascade,tuned_est,runs/x/best.pt --n 48 --seed 777 --keep 4 --out video/traj_rl
Prints how many starts each controller landed, so a chosen flight is never mistaken for the average. Keeps starts the first
controller loses and the last one lands (for a side-by-side), and writes the counts to summary.json.
"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dataclasses import asdict
import torch
from booster.env import CODE_NAMES
from booster.evaluate import run_episodes
from booster.mujoco_env import MujocoBoosterEnv
from booster.params import TASKS
from booster.policies import make_policy

p = argparse.ArgumentParser()
p.add_argument("--task", default="landing_burn_sensed"); p.add_argument("--policies", required=True); p.add_argument("--n", type=int, default=48)
p.add_argument("--seed", type=int, default=777); p.add_argument("--keep", type=int, default=4); p.add_argument("--out", default="video/traj_rl")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); T = TASKS[a.task]; runs = []
for spec in a.policies.split(","):
    env = MujocoBoosterEnv(a.n, a.task, seed=a.seed); fn, label = make_policy(spec, env); w = {}
    res, traj = run_episodes(env, fn, record=a.n, reset_hook=lambda: w.update(v=env.wind_mean.norm(dim=-1).tolist()))
    codes = [CODE_NAMES[int(c)] for c in res["code"]]; ok = [c in ("landed", "caught") for c in codes]
    runs.append((label, res, traj, codes, ok, env.veh)); print(f"{label}: {sum(ok)}/{a.n} landed", flush=True)
assert all(r[2][i][0]["pos"] == runs[0][2][i][0]["pos"] for r in runs for i in range(a.n)), "starts differ"
pick = [i for i in range(a.n) if runs[-1][4][i] and not runs[0][4][i]]
pick = sorted(pick, key=lambda i: -w["v"][i])[:a.keep]                 # the windiest of them
for label, res, traj, codes, ok, V in runs:
    for i in pick:
        fr = traj[i]; first = lambda c: next((f["t"] for f in fr if c(f)), None)
        low = lambda f: f["pos"][2] - V.l_bottom - (T.catch_height - V.l_bottom if T.catch else 0)
        d = dict(task=a.task, controller=label, episode=i, seed=a.seed, outcome=codes[i], success=ok[i], fuel=float(res["fuel"][i]), wind_mean=round(w["v"][i], 1),
                 landed_of=[sum(ok), a.n], catch=T.catch, tower_xy=list(T.tower_xy), catch_height=T.catch_height, pin_height=T.pin_height, pad_radius=T.pad_radius,
                 vehicle=asdict(V), vehicle_preset="default", vehicle_kind="falcon9", vis_com_height=V.l_bottom - 2.0,
                 events=dict(ignition=first(lambda f: f["lit"] and f["thrust"] > 0.05), legs=None if T.catch else first(lambda f: low(f) < 160),
                             touchdown=first(lambda f: low(f) < 0.3) or fr[-1]["t"], end=fr[-1]["t"], lit_at_start=bool(fr[0]["lit"])), frames=fr)
        json.dump(d, open(os.path.join(a.out, f"{a.task}_{re.sub('[^A-Za-z0-9]+', '_', label).strip('_')}_{i:02d}.json"), "w"), separators=(",", ":"))
s = dict(task=a.task, seed=a.seed, n=a.n, policies=a.policies.split(","), landed={r[0]: sum(r[4]) for r in runs},
         flights=[dict(start=i, wind=round(w["v"][i], 1), outcome={r[0]: r[3][i] for r in runs}) for i in pick])
json.dump(s, open(os.path.join(a.out, "summary.json"), "w"), indent=1); print(json.dumps(s["flights"]))
