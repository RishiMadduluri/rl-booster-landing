"""Run a controller or policy on a batch of episodes and summarise honestly."""
from __future__ import annotations
import math
import numpy as np
import torch

from .env import BoosterEnv, CODE_NAMES, LANDED, CAUGHT, quat_to_mat


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


@torch.no_grad()
def run_episodes(env: BoosterEnv, act_fn, record=0, reset_hook=None):
    """Run one episode in every env (no auto reset). act_fn(env) -> (n, 7) action.
    Returns per-episode results and, for the first `record` envs, trajectories."""
    env.reset()
    if reset_hook:
        reset_hook()
    n = env.n
    res = {k: np.zeros(n) for k in ["code", "t", "fuel", "miss", "vz", "vh", "tilt", "omega"]}
    finished = torch.zeros(n, dtype=torch.bool, device=env.device)
    traj = [[] for _ in range(record)]

    def snap(a=None):
        if record == 0:
            return
        R = quat_to_mat(env.quat)
        wind = env.wind()
        r2 = lambda v: [round(float(x), 3) for x in v]
        for i in range(record):
            if not finished[i]:
                traj[i].append(dict(t=round(env.t[i].item(), 3), pos=r2(env.pos[i]), quat=r2(env.quat[i]),
                                    vel=r2(env.vel[i]), thrust=round((env.thrust[i] / env.veh.thrust_max).item(), 3),
                                    gimbal=r2(env.gimbal[i]), fins=r2(env.fins[i]), lit=bool(env.lit[i]),
                                    wind=r2(wind[i, :2]), att=r2(a[i, 3:6]) if a is not None else [0, 0, 0],
                                    mass=round(env.mass[i].item(), 1), tilt=round(math.degrees(env.tilt(R)[i].item()), 2)))
    snap()
    while not finished.all():
        a = act_fn(env)
        _, _, done, info = env.step(a, auto_reset=False)
        snap(a)
        new = done & ~finished
        if new.any():
            idx = new.nonzero().squeeze(-1)
            tgt = env.target()
            for k, v in [("code", info["code"]), ("t", info["t"]), ("fuel", info["fuel_used"]),
                         ("miss", (info["pos"][:, :2] - tgt[:, :2]).norm(dim=-1)),
                         ("vz", info["vel"][:, 2].abs()), ("vh", info["vel"][:, :2].norm(dim=-1)),
                         ("tilt", info["tilt"] * 180 / math.pi),
                         ("omega", info["omega"].norm(dim=-1) * 180 / math.pi)]:
                res[k][idx.cpu().numpy()] = v[idx].cpu().numpy()
        finished |= done
    return res, traj


def summarize(res, name=""):
    codes = res["code"].astype(int)
    n = len(codes)
    k = int(np.sum((codes == LANDED) | (codes == CAUGHT)))
    lo, hi = wilson(k, n)
    touched = np.isin(codes, [1, 2, 3, 4, 9])
    out = {
        "name": name, "n": n, "success": k / n, "ci95": (lo, hi),
        "median_vz_td": float(np.median(res["vz"][touched])) if touched.any() else float("nan"),
        "median_vh_td": float(np.median(res["vh"][touched])) if touched.any() else float("nan"),
        "median_miss_m": float(np.median(res["miss"][touched])) if touched.any() else float("nan"),
        "median_tilt_deg": float(np.median(res["tilt"][touched])) if touched.any() else float("nan"),
        "mean_fuel_kg_success": float(np.mean(res["fuel"][(codes == LANDED) | (codes == CAUGHT)])) if k else float("nan"),
        "outcomes": {CODE_NAMES[c]: int(np.sum(codes == c)) for c in np.unique(codes)},
    }
    fail = (codes == 2) | (codes == 4) | (codes == 9)
    if fail.any():   # which success condition broke (an episode can break several)
        out["why_failed"] = {"miss": int(np.sum(fail & (res["miss"] > 10))), "vz": int(np.sum(fail & (res["vz"] > 2))),
                             "vh": int(np.sum(fail & (res["vh"] > 1))), "tilt": int(np.sum(fail & (res["tilt"] > 5))),
                             "omega": int(np.sum(fail & (res["omega"] > 5))), "tipped": int(np.sum(codes == 9))}
    return out


def fmt(s):
    lo, hi = s["ci95"]
    return (f"{s['name']:<28} success {100*s['success']:5.1f}% [{100*lo:4.1f}, {100*hi:4.1f}]  "
            f"|vz| {s['median_vz_td']:5.2f}  |vh| {s['median_vh_td']:5.2f}  miss {s['median_miss_m']:6.2f} m  "
            f"tilt {s['median_tilt_deg']:4.1f}  fuel {s['mean_fuel_kg_success']:6.0f} kg  {s['outcomes']} {s.get('why_failed', '')}")
