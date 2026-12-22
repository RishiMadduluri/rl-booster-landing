"""Physics sanity tests. Run: python -m pytest -q tests"""
import math
from dataclasses import replace
import torch
import pytest

from booster.env import BoosterEnv, LANDED, TD_FAIL, quat_to_mat
from booster.params import Vehicle, World, get_task


def make(task="terminal", n=8, veh=None, world=None, **kw):
    t = get_task(task, **kw)
    return BoosterEnv(n, t, vehicle=veh, world=world, seed=0, dtype=torch.float64)


def upright(env, alt=1000.0, vz=0.0):
    env.pos[:] = torch.tensor([0., 0., alt], dtype=env.dtype)
    env.vel[:] = torch.tensor([0., 0., vz], dtype=env.dtype)
    env.quat[:] = torch.tensor([1., 0., 0., 0.], dtype=env.dtype)
    env.omega[:] = 0


def act(env, throttle=-1.0, **kw):
    a = torch.zeros(env.n, 7, dtype=env.dtype)
    a[:, 0] = throttle
    for i, k in enumerate(["gx", "gy", "ax", "ay", "az", "ign"]):
        if k in kw:
            a[:, i + 1] = kw[k]
    return a


def test_free_fall_matches_analytic():
    env = make(aero=False, engine_lit=False)
    upright(env, alt=2000.0, vz=-10.0)
    env.thrust[:] = 0
    T = 3.0
    for _ in range(int(T / env.ctrl_dt)):
        env.step(act(env, ign=-1), auto_reset=False)
    z_exact = 2000.0 - 10.0 * T - 0.5 * 9.81 * T ** 2
    # semi-implicit Euler error is O(dt): 0.5*g*T*dt ~ 0.15 m
    assert abs(env.pos[0, 2].item() - z_exact) < 0.2
    assert abs(env.vel[0, 2].item() - (-10.0 - 9.81 * T)) < 1e-6


def test_mass_flow_matches_isp():
    env = make(aero=False)
    upright(env, alt=3000.0, vz=-100.0)
    m0 = env.mass.clone()
    imp = torch.zeros_like(m0)
    for _ in range(40):
        env.step(act(env, throttle=1.0), auto_reset=False)
    # recompute: dm = integral T/(Isp g0); thrust is not stored per step, so check the ratio bound
    used = (m0 - env.mass)
    tmax = env.veh.thrust_max
    upper = tmax / (env.veh.isp * env.world.g0) * 40 * env.ctrl_dt
    assert (used <= upper + 1e-6).all() and (used > 0.8 * upper).all()
    assert torch.allclose(used, env.fuel_used)


def test_cannot_hover_at_min_throttle_when_light():
    """Single Merlin at 40% exceeds the weight of a nearly empty stage: that is why
    Falcon 9 lands with a hoverslam instead of hovering."""
    v = Vehicle()
    tw_min_dry = v.throttle_min * v.thrust_max / (v.dry_mass * 9.81)
    assert tw_min_dry > 1.0


def test_hover_holds_altitude_with_deep_throttle():
    veh = replace(Vehicle(), throttle_min=0.1, throttle_tau=0.02)
    env = make(aero=False, veh=veh)
    upright(env, alt=500.0)
    for _ in range(40):  # 2 s
        frac = (env.mass * 9.81 / veh.thrust_max).clamp(veh.throttle_min, 1)
        thr = 2 * (frac - veh.throttle_min) / (1 - veh.throttle_min) - 1
        env.step(act(env, throttle=thr), auto_reset=False)
    assert abs(env.pos[0, 2].item() - 500.0) < 1.0


def test_gimbal_sign():
    env = make(aero=False)
    upright(env, alt=2000.0, vz=-50.0)
    for _ in range(10):
        env.step(act(env, throttle=0.0, gy=1.0), auto_reset=False)
    # +gimbal_y pushes the tail toward +x_b, so the body pitches with negative omega_y
    assert env.omega[0, 1].item() < 0
    assert abs(env.omega[0, 0].item()) < 1e-9


def test_attitude_channel_signs():
    env = make(aero=True, engine_lit=False)
    upright(env, alt=2000.0, vz=-200.0)
    env.thrust[:] = 0
    for _ in range(5):
        env.step(act(env, ax=1.0, ay=1.0, az=1.0, ign=-1), auto_reset=False)
    assert (env.omega[0] > 0).all()


def test_aero_is_restoring_engine_first():
    env = make(aero=True, engine_lit=False)
    upright(env, alt=3000.0, vz=-200.0)
    env.thrust[:] = 0
    # tilt 5 deg about body x
    a = math.radians(5)
    env.quat[:] = torch.tensor([math.cos(a / 2), math.sin(a / 2), 0., 0.], dtype=env.dtype)
    tilt0 = env.tilt()[0].item()
    for _ in range(20):
        env.step(act(env, ign=-1), auto_reset=False)
    assert env.tilt()[0].item() < tilt0


def test_constant_rate_rotation():
    env = make(aero=False, engine_lit=False)
    upright(env, alt=5000.0)
    env.thrust[:] = 0
    env.omega[:] = torch.tensor([0., 0., 0.5], dtype=env.dtype)   # roll only: no gyroscopic coupling
    for _ in range(20):  # 1 s
        env.step(act(env, ign=-1), auto_reset=False)
    R = quat_to_mat(env.quat)
    ang = math.atan2(R[0, 1, 0].item(), R[0, 0, 0].item())
    assert abs(ang - 0.5) < 1e-3
    assert abs(env.quat.norm(dim=-1)[0].item() - 1) < 1e-9


def test_ignition_delay_and_single_ignition():
    env = make(aero=False, engine_lit=False)
    upright(env, alt=3000.0, vz=-100.0)
    env.thrust[:] = 0
    env.step(act(env, throttle=1.0, ign=1.0), auto_reset=False)   # 0.05 s
    assert env.thrust[0].item() == 0
    for _ in range(int(env.veh.ignition_delay / env.ctrl_dt) + 4):
        env.step(act(env, throttle=1.0, ign=-1.0), auto_reset=False)
    assert env.lit[0] and env.thrust[0].item() > 0


def test_soft_touchdown_counts_as_landed():
    env = make(aero=False)
    upright(env, alt=env.veh.l_bottom + 0.02, vz=-0.5)
    env.lit[:] = False
    env.thrust[:] = 0      # engine cut at contact (min throttle would lift a light stage)
    _, _, done, info = env.step(act(env, throttle=-1.0, ign=-1.0), auto_reset=False)
    assert done[0] and info["code"][0].item() == LANDED


def test_hard_touchdown_fails():
    env = make(aero=False)
    upright(env, alt=env.veh.l_bottom + 0.2, vz=-8.0)
    _, _, done, info = env.step(act(env, throttle=-1.0), auto_reset=False)
    assert done[0] and info["code"][0].item() == TD_FAIL


def test_timestep_halving_converges():
    finals = []
    for dt, sub in [(0.01, 5), (0.005, 10)]:
        env = make(aero=True, world=replace(World(), dt=dt, substeps=sub))
        upright(env, alt=1500.0, vz=-100.0)
        env.vel[:, 0] = 10.0
        for _ in range(100):
            env.step(act(env, throttle=0.3, gx=0.3, ay=0.2), auto_reset=False)
        finals.append(env.pos[0].clone())
    assert (finals[0] - finals[1]).norm().item() < 1.0


def test_estimator_beats_raw_sensors():
    """The Kalman filter must track the true state better than the raw noisy measurements do."""
    import json, os
    from booster.controllers import cascade_from_gains
    from booster.estimator import StateEstimator
    g = json.load(open(os.path.join(os.path.dirname(__file__), "..", "booster", "tuned_gains.json")))["landing_burn_sensed"]["params"]
    env = BoosterEnv(64, "landing_burn_sensed", seed=3)
    c, est = cascade_from_gains(g, env.veh, env.world), StateEstimator(env)
    raw, fil = [], []
    for t in range(240):
        s = env.state(); q = est(s)
        if t > 60:
            raw.append((s["pos"] - env.pos).std()); fil.append((q["pos"] - env.pos).std())
            raw.append(5 * (s["vel"] - env.vel).std()); fil.append(5 * (q["vel"] - env.vel).std())
        env.step(c(q), auto_reset=False)
    assert torch.stack(fil).mean() < 0.6 * torch.stack(raw).mean()


@pytest.mark.parametrize("aero,wide", [(False, False), (True, False), (False, True)])
def test_sched_zero_action_is_the_tuned_cascade(aero, wide):
    import json, os
    from booster.controllers import cascade_from_gains
    from booster.estimator import StateEstimator
    from booster.ppo import Agent, PPOConfig
    g = json.load(open(os.path.join(os.path.dirname(__file__), "..", "booster", "tuned_gains.json")))["landing_burn_sensed"]["params"]
    g = {**g, "aero": 1.0} if aero else g
    env = BoosterEnv(16, "landing_burn_sensed", seed=5)
    ag = Agent(PPOConfig(mode="sched", estimator=True, wind=aero, wide=wide, gains=json.dumps(g)), env)
    c, est = cascade_from_gains(g, env.veh, env.world), StateEstimator(env, wind=aero)
    for t in range(200):
        a = c(est(env.state()))
        _, ctx = ag.features(env, env.observe(noisy=False))
        b = ag.to_env_action(torch.zeros(16, ag.act_dim), ctx)
        assert torch.allclose(a, b, atol=1e-4)
        env.step(a, auto_reset=False)


def test_steering_reverses_at_speed_and_wind_is_estimated():
    """At 200 m/s the airflow beats the engine, so to move toward the pad the stage must lean away from it."""
    import math
    from booster.controllers import CascadeController
    env = BoosterEnv(1, "landing_burn", seed=1)
    c = CascadeController(env.veh, env.world, aero=1.0, aero_smooth=0.0, tilt_max=math.radians(12))
    s = {k: v.clone() for k, v in env.true_state().items()}
    s["R"], s["wind"], s["lit"] = torch.eye(3).unsqueeze(0), torch.zeros(1, 3), torch.tensor([True])
    lean = {}
    for v in (200.0, 30.0):
        s["vel"] = torch.tensor([[0.0, 0.0, -v]])
        lean[v] = c.aero_alloc(s, torch.tensor([[1.5, 0.0]]), torch.tensor([14.0]), torch.tensor([1000.0]), s["mass"])[0, 0].item()
    assert lean[200.0] < 0 < lean[30.0]


def test_planner_starts_as_the_tuned_cascade_and_sees_symmetric_views():
    """Untrained planner = tuned cascade + filter, and mirrored or rotated situations look identical to its network."""
    import json, math, os
    from booster.controllers import cascade_from_gains
    from booster.estimator import StateEstimator
    from booster.planner import K, Planner
    g = json.load(open(os.path.join(os.path.dirname(__file__), "..", "booster", "tuned_gains_est.json")))["landing_burn_sensed"]["params"]
    env = BoosterEnv(16, "landing_burn_sensed", seed=5)
    P, c, est = Planner(env, g), cascade_from_gains(g, env.veh, env.world), StateEstimator(env)
    for _ in range(150):
        a = c(est(env.state()))
        assert torch.allclose(a, P(env), atol=1e-4)
        env.step(a, auto_reset=False)
    s = est(env.state()); w = torch.randn(16, 3); w[:, 2] = 0; w[:, :2] += 1
    f0, fr = P.features(s, w)
    for M in (torch.tensor([[math.cos(1.1), -math.sin(1.1), 0], [math.sin(1.1), math.cos(1.1), 0], [0, 0, 1.0]]), torch.diag(torch.tensor([1.0, -1.0, 1.0]))):
        om_w = (s["R"] @ s["omega"].unsqueeze(-1)).squeeze(-1) @ M.T * (1 if torch.det(M) > 0 else -1)
        R2 = s["R"].clone(); R2[:, :, 2] = s["R"][:, :, 2] @ M.T
        x = torch.linalg.cross(torch.tensor([[0.0, 1.0, 0.0]]).expand(16, 3), R2[:, :, 2]); x = x / x.norm(dim=-1, keepdim=True)
        R2 = torch.stack([x, torch.linalg.cross(R2[:, :, 2], x), R2[:, :, 2]], -1)
        s2 = {**s, "pos": s["pos"] @ M.T, "vel": s["vel"] @ M.T, "target": s["target"] @ M.T, "dist": s["dist"] @ M.T, "R": R2,
              "omega": (R2.transpose(-1, -2) @ om_w.unsqueeze(-1)).squeeze(-1)}
        f2 = P.features(s2, w @ M.T)[0]
        assert torch.allclose(f0, f2, atol=1e-3)
    u = torch.rand(16, K) * 2 - 1
    assert torch.allclose(P.world(P.canon(u, fr), fr), u, atol=1e-5)


def test_checkpoints_of_both_trainers_load_and_fly():
    """load_agent must pick the trainer that wrote the checkpoint."""
    import os
    from booster.policies import load_agent
    root = os.path.join(os.path.dirname(__file__), "..", "runs")
    for run, module in (("landing_burn_gains_s0", "booster.ppo_chunked"), ("terminal_flatbc_s0", "booster.ppo_chunked"),
                        ("landing_burn_residual_b1_g999", "booster.ppo_chunked"), ("terminal_residual_s0", "booster.ppo")):
        env = make("terminal", n=4)
        agent, _ = load_agent(os.path.join(root, run, "last.pt"), env)
        assert type(agent).__module__ == module
        env.reset()
        for _ in range(25):
            a = agent(env)
            assert a.shape == (4, env.act_dim) and torch.isfinite(a).all()
            env.step(a)
