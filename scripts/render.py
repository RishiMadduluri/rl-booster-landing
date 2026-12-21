"""Record episodes and write (1) a standalone 3D HTML replay and (2) matplotlib plots.

  python scripts/render.py --task terminal --controller cascade --episodes 6
  python scripts/render.py --task drop --checkpoint runs/drop_residual_s0/last.pt --episodes 6
  python scripts/render.py --task terminal --controller lcvx --episodes 3
Open the .html in any browser (it loads three.js from unpkg.com).
"""
import argparse, json, math, os, sys
from dataclasses import asdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import numpy as np
from booster.env import BoosterEnv, CODE_NAMES, LANDED, CAUGHT
from booster.mujoco_env import MujocoBoosterEnv
from booster.controllers import CascadeController, LCvxController
from booster.evaluate import run_episodes
from booster.ppo import Agent, PPOConfig


def make_policy(args, env):
    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        agent = Agent(PPOConfig(**ck["cfg"]), env); agent.load(args.checkpoint)
        return (lambda e: agent(e)), None, f"PPO-{ck['cfg']['mode']}"
    if args.controller == "lcvx":
        c = LCvxController(env.veh, env.world)
        return (lambda e: c(e.state())), c.reset, "LCvx"
    c = CascadeController(env.veh, env.world)
    return (lambda e: c(e.state())), None, "Cascade"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="terminal")
    p.add_argument("--controller", default="cascade", choices=["cascade", "lcvx"])
    p.add_argument("--checkpoint", default="")
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="renders")
    p.add_argument("--backend", default="mujoco", choices=["torch", "mujoco"])
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env = MujocoBoosterEnv(a.episodes, a.task, seed=a.seed) if a.backend == "mujoco" else BoosterEnv(a.episodes, a.task, seed=a.seed)
    fn, hook, label = make_policy(a, env)
    res, traj = run_episodes(env, fn, record=a.episodes, reset_hook=hook)
    eps = []
    for i, fr in enumerate(traj):
        code = int(res["code"][i])
        fr = fr[::2] + [fr[-1]]        # 10 Hz is plenty for the replay
        eps.append(dict(label=f"{label} #{i}", outcome=CODE_NAMES[code], success=code in (LANDED, CAUGHT), frames=fr))
    T = env.task
    data = dict(title=f"{label} on '{a.task}'", subtitle=f"{sum(e['success'] for e in eps)}/{len(eps)} successful. Drag to orbit, scroll to zoom.",
                vehicle=asdict(env.veh), pad_radius=T.pad_radius, catch=T.catch, tower_xy=list(T.tower_xy),
                catch_height=T.catch_height, episodes=eps)
    tpl = open(os.path.join(os.path.dirname(__file__), "..", "booster", "viewer_template.html")).read()
    name = f"{a.task}_{label}_{a.backend}".replace(" ", "_")
    html = tpl.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    with open(os.path.join(a.out, name + ".html"), "w") as f:
        f.write(html)
    # plots
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(14, 8))
    ax3 = fig.add_subplot(2, 3, (1, 4), projection="3d")
    axes = [fig.add_subplot(2, 3, k) for k in (2, 3, 5, 6)]
    for e in eps:
        P = np.array([f["pos"] for f in e["frames"]]); t = np.array([f["t"] for f in e["frames"]])
        V = np.array([f["vel"] for f in e["frames"]])
        col = "tab:green" if e["success"] else "tab:red"
        ax3.plot(P[:, 0], P[:, 1], P[:, 2], color=col, lw=1)
        axes[0].plot(t, P[:, 2] - env.veh.l_bottom, color=col); axes[1].plot(t, V[:, 2], color=col)
        axes[2].plot(t, [f["thrust"] for f in e["frames"]], color=col); axes[3].plot(t, [f["tilt"] for f in e["frames"]], color=col)
    ax3.set_title(f"{label}: trajectories (green = landed)"); ax3.set_xlabel("x east (m)"); ax3.set_ylabel("y north (m)"); ax3.set_zlabel("z (m)")
    for ax, tt in zip(axes, ["altitude above pad (m)", "vertical speed (m/s)", "throttle (fraction of max)", "tilt (deg)"]):
        ax.set_title(tt); ax.set_xlabel("t (s)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, name + ".png"), dpi=110)
    print("wrote", os.path.join(a.out, name + ".html"), "and .png")


if __name__ == "__main__":
    main()
