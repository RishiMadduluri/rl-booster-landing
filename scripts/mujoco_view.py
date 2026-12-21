"""Watch a controller or trained policy fly the MuJoCo booster, live or to an MP4.

  python scripts/mujoco_view.py --task terminal                         # cascade, live window
  python scripts/mujoco_view.py --task drop --checkpoint runs/drop_residual_s0/last.pt
  python scripts/mujoco_view.py --task catch --video catch.mp4          # needs: pip install imageio[ffmpeg]
Live viewing needs a display (Windows/Mac/Linux desktop). Headless Linux: MUJOCO_GL=egl.
(Not run in the build container, which has no OpenGL; the physics it shows is tested.)
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import mujoco
from booster.mujoco_env import MujocoBoosterEnv
from booster.controllers import CascadeController
from booster.ppo import Agent, PPOConfig

p = argparse.ArgumentParser()
p.add_argument("--task", default="terminal"); p.add_argument("--checkpoint", default="")
p.add_argument("--seed", type=int, default=0); p.add_argument("--episodes", type=int, default=3)
p.add_argument("--video", default=""); p.add_argument("--speed", type=float, default=1.0)
a = p.parse_args()
env = MujocoBoosterEnv(1, a.task, seed=a.seed)
if a.checkpoint:
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    agent = Agent(PPOConfig(**{**ck["cfg"], "device": "cpu"}), env); agent.load(a.checkpoint)
    act = lambda: agent(env)
else:
    c = CascadeController(env.veh, env.world); act = lambda: c(env.state())

cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; cam.trackbodyid = env.bid
cam.distance, cam.elevation, cam.azimuth = 140.0, -12.0, 135.0
if a.video:
    import imageio
    r = mujoco.Renderer(env.models[0], 720, 1280); frames = []
    for ep in range(a.episodes):
        env.reset()
        while True:
            _, _, done, info = env.step(act(), auto_reset=False)
            r.update_scene(env.datas[0], camera=cam); frames.append(r.render())
            if done[0]: print("episode", ep, "outcome code", info["code"][0].item()); break
    imageio.mimsave(a.video, frames, fps=int(20 * a.speed)); print("wrote", a.video)
else:
    import mujoco.viewer
    with mujoco.viewer.launch_passive(env.models[0], env.datas[0]) as v:
        v.cam.type, v.cam.trackbodyid = cam.type, cam.trackbodyid
        v.cam.distance, v.cam.elevation, v.cam.azimuth = cam.distance, cam.elevation, cam.azimuth
        for ep in range(a.episodes):
            env.reset()
            while v.is_running():
                t0 = time.time()
                _, _, done, info = env.step(act(), auto_reset=False)
                v.sync()
                time.sleep(max(0.0, env.ctrl_dt / a.speed - (time.time() - t0)))
                if done[0]: print("episode", ep, "outcome code", info["code"][0].item()); time.sleep(1.5); break
