"""Fly a controller in MuJoCo and save trajectories for the video renderer.
  python scripts/export_traj.py --task landing_burn --controller tuned --n 12 --seed 777 --out video/traj
Saves one JSON per episode: frames at 20 Hz (pos, quat, vel, thrust, gimbal, fins, lit, mass), outcome, events.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from dataclasses import asdict
from booster.mujoco_env import MujocoBoosterEnv
from booster.env import CODE_NAMES
from booster.controllers import CascadeController, LCvxController
from booster.evaluate import run_episodes
from booster.ppo import Agent, PPOConfig
from booster.params import get_task

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="landing_burn"); ap.add_argument("--controller", default="tuned")
ap.add_argument("--checkpoint", default=""); ap.add_argument("--n", type=int, default=12)
ap.add_argument("--seed", type=int, default=777); ap.add_argument("--out", default="video/traj")
ap.add_argument("--vehicle", default="default", help="booster/vehicles.py preset: default, falcon9_b5, superheavy_b2")
ap.add_argument("--gains", default="", help="key in booster/tuned_gains.json to fly with (default: the task's own)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
from booster.vehicles import get_vehicle
env = MujocoBoosterEnv(a.n, a.task, vehicle=get_vehicle(a.vehicle), seed=a.seed)
hook = None
if a.checkpoint:
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    ag = Agent(PPOConfig(**{**ck["cfg"], "device": "cpu"}), env); ag.load(a.checkpoint)
    fn, label = (lambda e: ag(e)), "RL"
    hook = ag.reset_chunk
elif a.controller == "lcvx":
    c = LCvxController(env.veh, env.world); fn, hook, label = (lambda e: c(e.state())), c.reset, "Convex guidance"
elif a.controller == "tuned":
    sys.path.insert(0, os.path.dirname(__file__)); from build_showcase import cascade_for
    if a.gains:
        from tune_cascade import make
        G = json.load(open(os.path.join(os.path.dirname(__file__), "..", "booster", "tuned_gains.json")))[a.gains]["params"]
        c, label = make(G, env), "Cascade (" + a.gains + ")"
    else:
        c, label = cascade_for(a.task, env)
    fn = lambda e: c(e.state())
else:
    c = CascadeController(env.veh, env.world); fn, label = (lambda e: c(e.state())), "Cascade"
res, traj = run_episodes(env, fn, record=a.n, reset_hook=hook)
T = get_task(a.task)
for i in range(a.n):
    fr = traj[i]; code = CODE_NAMES[int(res["code"][i])]
    ign = next((f["t"] for f in fr if f["lit"] and f["thrust"] > 0.05), None)
    legs = next((f["t"] for f in fr if f["pos"][2] - env.veh.l_bottom < 160), None) if not T.catch else None
    td = next((f["t"] for f in fr if f["pos"][2] - env.veh.l_bottom * 1.0 < 0.3), fr[-1]["t"])
    out = dict(task=a.task, controller=label, episode=i, outcome=code, success=code in ("landed", "caught"),
               fuel=float(res["fuel"][i]), catch=T.catch, tower_xy=list(T.tower_xy), catch_height=T.catch_height,
               pin_height=T.pin_height, pad_radius=T.pad_radius, vehicle=asdict(env.veh), vehicle_preset=a.vehicle,
               vehicle_kind="superheavy" if a.vehicle.startswith("superheavy") else "falcon9",
               vis_com_height=env.veh.l_bottom if a.vehicle.startswith("superheavy") else env.veh.l_bottom - 2.0,
               events=dict(ignition=ign, legs=legs, touchdown=td, end=fr[-1]["t"], lit_at_start=bool(fr[0]["lit"])), frames=fr)
    path = os.path.join(a.out, f"{a.task}_{label.replace(' ', '_')}_{i:02d}.json")
    json.dump(out, open(path, "w"))
    print(path, code, f"{fr[-1]['t']:.1f}s", flush=True)
