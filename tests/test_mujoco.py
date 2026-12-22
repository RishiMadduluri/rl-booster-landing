"""MuJoCo backend tests. Run: python -m pytest -q tests"""
import math
import pytest
import torch

mujoco = pytest.importorskip("mujoco")
from booster.env import BoosterEnv, LANDED, TD_FAIL, TIPPED
from booster.env import quat_to_mat
from booster.mujoco_env import MujocoBoosterEnv
from booster.params import World, get_task


def upright(env, alt, vz=0.0, vx=0.0):
    env.pos[:] = torch.tensor([0., 0., alt], dtype=env.dtype)
    env.vel[:] = torch.tensor([vx, 0., vz], dtype=env.dtype)
    env.quat[:] = torch.tensor([1., 0., 0., 0.], dtype=env.dtype)
    env.omega[:] = 0
    for i, d in enumerate(env.datas):
        d.qpos[0:3] = env.pos[i].numpy(); d.qpos[3:7] = env.quat[i].numpy()
        d.qvel[:] = 0; d.qvel[0:3] = env.vel[i].numpy()
        mujoco.mj_forward(env.models[i], d)


def test_flight_matches_pytorch_twin():
    w = World(dt=0.005, substeps=10)
    a = BoosterEnv(3, "terminal", world=w, seed=3, dtype=torch.float64)
    b = MujocoBoosterEnv(3, "terminal", world=w, seed=3)
    act = torch.zeros(3, 7, dtype=torch.float64)
    act[:, 0] = 0.3; act[:, 1] = 0.4; act[:, 4] = -0.5; act[:, 6] = 1
    for _ in range(40):   # 2 s of flight with gimbal, fins and RCS active
        a.step(act, auto_reset=False); b.step(act, auto_reset=False)
    assert (a.pos - b.pos).abs().max() < 0.5          # different integrators, same forces
    assert (a.quat - b.quat).abs().max() < 2e-3


def test_soft_upright_touchdown_lands_and_stands():
    env = MujocoBoosterEnv(1, get_task("terminal", aero=False), seed=0, settle_time=1.5)
    upright(env, env.veh.l_bottom + 0.05, vz=-1.0)
    env.lit[:] = False; env.thrust[:] = 0
    a = torch.zeros(1, 7, dtype=torch.float64); a[:, 0] = -1; a[:, 6] = -1
    for _ in range(60):
        _, _, done, info = env.step(a, auto_reset=False)
        if done[0]:
            break
    assert done[0] and info["code"][0].item() == LANDED


def test_fast_sideways_touchdown_is_not_a_landing():
    env = MujocoBoosterEnv(1, get_task("terminal", aero=False), seed=0, settle_time=2.0)
    upright(env, env.veh.l_bottom + 0.05, vz=-1.5, vx=6.0)
    env.lit[:] = False; env.thrust[:] = 0
    a = torch.zeros(1, 7, dtype=torch.float64); a[:, 0] = -1; a[:, 6] = -1
    for _ in range(80):
        _, _, done, info = env.step(a, auto_reset=False)
        if done[0]:
            break
    assert done[0] and info["code"][0].item() in (TD_FAIL, TIPPED)


def test_tuned_catch_agrees_with_pytorch():
    """The catch model has no legs and its arms open for the stage, so contact must not decide a clean catch."""
    import json, os
    from booster.controllers import cascade_from_gains
    from booster.env import CAUGHT
    from booster.evaluate import run_episodes
    g = json.load(open(os.path.join(os.path.dirname(__file__), "..", "booster", "tuned_gains.json")))["catch"]["params"]
    env = MujocoBoosterEnv(12, "catch", seed=820001)
    assert "leg0" not in env.xml
    c = cascade_from_gains(g, env.veh, env.world)
    res, _ = run_episodes(env, lambda e: c(e.state()))
    assert (res["code"] == CAUGHT).sum() >= 9        # 99% in the PyTorch twin


@pytest.mark.parametrize("task,vehicle", [("catch", "default"), ("catch_sh", "superheavy_b2")])
def test_tower_and_arm_hits_agree_with_mujoco(task, vehicle):
    """The fast simulator must see the same tower and arms: it once ignored everything above 90 m, and PPO exploited that."""
    import mujoco
    from booster.vehicles import get_vehicle
    n = 400
    env = MujocoBoosterEnv(n, task, seed=1, vehicle=get_vehicle(vehicle))
    lift = env.task.catch_height - 50.0
    g = torch.Generator().manual_seed(0)
    u = lambda a, b: a + (b - a) * torch.rand(n, generator=g, dtype=env.dtype)
    pos = torch.stack([u(-8, 24), u(-12, 12), u(25, 185) + lift], -1)
    ax, th = u(0, 6.283), u(0, 0.12)
    quat = torch.stack([torch.cos(th / 2), torch.cos(ax) * torch.sin(th / 2), torch.sin(ax) * torch.sin(th / 2), torch.zeros_like(th)], -1)
    env.pos, env.quat = pos, quat
    ours = env._hits_tower(quat_to_mat(quat))
    theirs = []
    for i, d in enumerate(env.datas):
        d.qpos[:3], d.qpos[3:7] = pos[i].numpy(), quat[i].numpy()
        env._move_arms(i); mujoco.mj_forward(env.models[i], d); theirs.append(env._contacts(i)[2])
    theirs = torch.tensor(theirs)
    assert 0.1 < theirs.double().mean() < 0.9
    assert (ours == theirs).double().mean() > 0.97


@pytest.mark.parametrize("task", ["landing_burn", "catch"])
def test_acceleration_follows_the_burned_mass(task):
    """Thrust on a lighter stage must accelerate it more; MuJoCo caches the mass matrix, so this once stayed at full mass."""
    env = MujocoBoosterEnv(2, task, seed=3)
    env.mass = env.mass * torch.tensor([1.0, 0.7], dtype=env.dtype)
    F = torch.tensor([[2e4, -1e4, 9e5]] * 2, dtype=env.dtype)
    tau = torch.tensor([[1e5, 5e4, 2e3]] * 2, dtype=env.dtype)
    env.omega[:] = 0
    for i, d in enumerate(env.datas):
        d.qvel[3:6] = 0
    v0, R = env.vel.clone(), quat_to_mat(env.quat)
    env._integrate(R, F, tau, torch.zeros(2, dtype=env.dtype), torch.ones(2, dtype=env.dtype))
    acc = F / env.mass.unsqueeze(-1); acc[:, 2] -= env.world.g
    assert torch.allclose((env.vel - v0) / env.world.dt, acc, atol=1e-3)
    I = env.mass.unsqueeze(-1) * torch.tensor([env.kt, env.kt, env.ka], dtype=env.dtype)
    assert torch.allclose(env.omega / env.world.dt, tau / I, rtol=1e-3)
