"""MuJoCo backend: the same booster, now with real legs, a deck and (for the catch) a tower.

Why both backends exist
  * `BoosterEnv` (pure PyTorch) integrates one rigid body itself. It runs thousands of envs on a
    GPU and is the fast inner loop for RL.
  * `MujocoBoosterEnv` (this file) gives the integration and every contact to MuJoCo: four legs
    with foot pads touch a drone-ship deck, the stage can bounce or tip over after touchdown, the
    body can strike the deck, and the catch stage has a solid tower and arms. Thrust, gimbal,
    grid-fin, RCS and aerodynamic forces are computed by exactly the same code as the PyTorch env
    and applied through `xfrc_applied`, so the two backends agree in flight
    (tests/test_mujoco.py checks this) and differ only where contact matters.

Touchdown is graded twice: the kinematic check at first leg contact (as in the PyTorch env), and
a physical check after the engine cuts at contact: the stage must still stand (tilt < 10 deg,
no body or engine contact with the deck) `settle_time` seconds later. The gap between the two is
the "grader gap" from your knowledge base (simulator-exploitation--evaluator-hacking).

GPU scaling: this backend steps N MuJoCo models on the CPU (one model per env, because each env
burns propellant and has its own randomised mass). For thousands of envs, port `xml()` to MJX or
MuJoCo Warp (milestone M8 in docs/PLAN.md); the force code is already vectorised.
"""
from __future__ import annotations
import copy
import math
from dataclasses import replace
import numpy as np
import torch
import mujoco

from .env import ARM_OPEN, arm_gap, hull_extra, BoosterEnv, quat_to_mat, rotate, LANDED, TD_FAIL, TIPPED, TOWER, RUNNING
from .params import Vehicle, World, Task, get_task


# catch arms: distance of each arm's centre line from the catch axis. Closed leaves the grader's 1 m window on
# each side of the hull (1.83 + 1.0 + half the 1.5 m arm width); they start open and close as the pins come down.
def booster_xml(veh: Vehicle, task: Task, dt: float) -> str:
    L, r = veh.length, veh.radius
    below = veh.l_bottom - 2.0              # body bottom (engine section) above the feet
    zc = (L - below - below) / 2            # cylinder centre relative to CoM
    half = L / 2
    leg_top_z = -below + 9.0
    foot_r = veh.leg_span / 2
    legs = ""
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        x0, y0 = (r + 0.2) * math.cos(a), (r + 0.2) * math.sin(a)
        x1, y1 = foot_r * math.cos(a), foot_r * math.sin(a)
        legs += (f'<geom name="leg{k}" type="capsule" size="0.35" fromto="{x0:.3f} {y0:.3f} {leg_top_z:.3f} '
                 f'{x1:.3f} {y1:.3f} {-veh.l_bottom + 0.6:.3f}" rgba=".15 .15 .15 1" class="leg"/>\n'
                 f'<geom name="foot{k}" type="sphere" size="0.6" pos="{x1:.3f} {y1:.3f} {-veh.l_bottom + 0.6:.3f}" '
                 f'rgba=".3 .3 .3 1" class="leg"/>\n')
    if task.catch:      # a stage that is caught carries no legs
        legs = ""
    fins = ""
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        fins += (f'<geom type="box" size="0.8 0.12 0.7" pos="{(r + 0.9) * math.cos(a):.3f} {(r + 0.9) * math.sin(a):.3f} {veh.l_fins:.3f}" '
                 f'euler="0 0 {math.degrees(a):.1f}" rgba=".6 .62 .66 1" contype="0" conaffinity="0"/>\n')
    tower = ""
    if task.catch:
        (tx, ty), wide = task.tower_xy, hull_extra(veh)
        tower = (f'<geom name="tower" type="box" size="{task.tower_half} {task.tower_half} {task.tower_height / 2}" pos="{tx + 12 + wide} {ty} {task.tower_height / 2}" rgba=".35 .37 .4 1"/>\n'
                 f'<body name="armL" mocap="true" pos="{tx + 3 + wide} {ty + ARM_OPEN + wide} {task.catch_height}"><geom name="armL" type="box" size="9 0.75 1.5" rgba=".72 .74 .77 1"/></body>\n'
                 f'<body name="armR" mocap="true" pos="{tx + 3 + wide} {ty - ARM_OPEN - wide} {task.catch_height}"><geom name="armR" type="box" size="9 0.75 1.5" rgba=".72 .74 .77 1"/></body>\n')
    m = veh.wet_mass
    kt, _, ka = veh.inertia_per_kg()
    return f"""
<mujoco model="booster">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{dt}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual><global offwidth="1280" offheight="720"/><map znear="0.1" zfar="20000"/></visual>
  <default>
    <geom solref="0.03 1.2" solimp="0.95 0.99 0.002" friction="0.7 0.01 0.001"/>
    <default class="leg"><geom contype="1" conaffinity="1"/></default>
  </default>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".2 .3 .45" rgb2="0 0 0" width="512" height="512"/>
    <texture name="sea" type="2d" builtin="checker" rgb1=".05 .15 .25" rgb2=".06 .17 .28" width="512" height="512"/>
    <material name="sea" texture="sea" texrepeat="200 200"/>
  </asset>
  <worldbody>
    <light pos="300 200 800" dir="-0.3 -0.2 -1" directional="true"/>
    <geom name="sea" type="plane" size="8000 8000 1" pos="0 0 -3" material="sea" contype="0" conaffinity="0"/>
    <geom name="deck" type="box" size="45.5 26 1.5" pos="0 0 -1.5" rgba=".2 .22 .25 1"/>
    <geom name="pad" type="cylinder" size="{task.pad_radius} 0.01" pos="0 0 0.01" rgba=".9 .9 .9 0.25" contype="0" conaffinity="0"/>
    {tower}
    <body name="booster" pos="0 0 1000">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="{m:.1f}" diaginertia="{m * kt:.1f} {m * kt:.1f} {m * ka:.1f}"/>
      <geom name="body" type="cylinder" size="{r} {half:.3f}" pos="0 0 {zc:.3f}" rgba=".92 .93 .95 1" mass="0"/>
      <geom name="interstage" type="cylinder" size="{r * 1.01:.3f} 3" pos="0 0 {L - below - 3:.3f}" rgba=".1 .1 .1 1" mass="0" contype="0" conaffinity="0"/>
      <geom name="engine" type="cylinder" size="1.0 0.7" pos="0 0 {-veh.l_engine - 0.7:.3f}" rgba=".2 .2 .2 1" mass="0"/>
      {legs}
      {fins}
      <site name="engine" pos="0 0 {-veh.l_engine}"/>
    </body>
  </worldbody>
</mujoco>
"""


class MujocoBoosterEnv(BoosterEnv):
    def __init__(self, n_envs=32, task: Task | str = "terminal", vehicle: Vehicle | None = None,
                 world: World | None = None, seed=0, settle_time=2.5, dtype=torch.float64):
        task = get_task(task) if isinstance(task, str) else task
        vehicle = vehicle or Vehicle()
        world = world or World(dt=0.005, substeps=10)     # contact wants a smaller step
        self.settle_time = settle_time
        self.xml = booster_xml(vehicle, task, world.dt)
        base = mujoco.MjModel.from_xml_string(self.xml)
        self.models = [copy.deepcopy(base) for _ in range(n_envs)]
        self.datas = [mujoco.MjData(m) for m in self.models]
        self.bid = mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_BODY, "booster")
        g = lambda nm: mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_GEOM, nm)
        self.g_deck = g("deck")
        self.g_feet = set() if task.catch else {g(f"foot{k}") for k in range(4)} | {g(f"leg{k}") for k in range(4)}
        self.g_hard = {g("body"), g("engine")}
        self.g_tower = {g(n) for n in ("tower", "armL", "armR")} if task.catch else set()
        self.kt, _, self.ka = vehicle.inertia_per_kg()
        super().__init__(n_envs, task, vehicle, world, device="cpu", seed=seed, dtype=dtype)

    # -------------------------------------------------------------- state sync
    def _alloc(self):
        super()._alloc()
        self.settling = torch.zeros(self.n, dtype=torch.bool)
        self.settle_t = self._z()
        self.td_ok = torch.zeros(self.n, dtype=torch.bool)
        self.td_pos, self.td_vel, self.td_omega = self._z(3), self._z(3), self._z(3)
        self.td_tilt = self._z()
        self.hard_hit = torch.zeros(self.n, dtype=torch.bool)

    def reset(self, mask=None):
        obs = super().reset(mask)
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool)
        for i in mask.nonzero().flatten().tolist():
            m, d = self.models[i], self.datas[i]
            mujoco.mj_resetData(m, d)
            d.qpos[0:3] = self.pos[i].numpy(); d.qpos[3:7] = self.quat[i].numpy()
            d.qvel[0:3] = self.vel[i].numpy(); d.qvel[3:6] = self.omega[i].numpy()   # free joint: angular vel in body frame
            self._set_mass(i)
            mujoco.mj_forward(m, d)
        self.settling[mask] = False
        self.settle_t[mask] = 0
        self.td_ok[mask] = False
        self.hard_hit[mask] = False
        return obs

    def _set_mass(self, i):
        m = self.models[i]; mass = float(self.mass[i])
        m.body_mass[self.bid] = mass
        m.body_inertia[self.bid] = [mass * self.kt, mass * self.kt, mass * self.ka]
        # MuJoCo reads the mass matrix of a lone free body from this precomputed copy, not from body_mass. Until 2026-12-22 it
        # was left at the starting mass, so the stage accelerated as if no propellant had burned (up to a third too heavy).
        m.dof_M0[:6] = [mass] * 3 + [mass * self.kt, mass * self.kt, mass * self.ka]
        m.body_subtreemass[self.bid] = mass

    # -------------------------------------------------------------- physics
    def _physics_step(self, act):
        s = self.settling
        if s.any():   # engine cut at leg contact (as on Falcon 9): no thrust, no relight
            act = act.clone(); act[s, 6] = -1.0; act[s, 0] = -1.0
            self.lit[s] = False; self.thrust[s] = 0.0; self.ignite_timer[s] = -1.0
        return super()._physics_step(act)

    def _integrate(self, R, F_w, tau_b, mdot, live):
        dt = self.world.dt
        tau_w = rotate(R, tau_b)
        F, Tq = F_w.numpy(), tau_w.numpy()
        alive = live.bool().numpy()
        for i in range(self.n):
            if not alive[i]:
                continue
            m, d = self.models[i], self.datas[i]
            d.xfrc_applied[self.bid, 0:3] = F[i]
            d.xfrc_applied[self.bid, 3:6] = Tq[i]
            self._set_mass(i)
            if self.task.catch:
                self._move_arms(i)
            mujoco.mj_step(m, d)
            self.pos[i] = torch.from_numpy(d.qpos[0:3].copy())
            self.quat[i] = torch.from_numpy(d.qpos[3:7].copy())
            self.vel[i] = torch.from_numpy(d.qvel[0:3].copy())
            self.omega[i] = torch.from_numpy(d.qvel[3:6].copy())
        dm = live * mdot * dt
        self.mass = self.mass - dm
        self.fuel_used = self.fuel_used + dm
        a = dt / self.task.gust_tau
        noise = torch.cat([self._randn(2), self._z(1)], -1) * self.task.gust_sigma * math.sqrt(2 * a)
        self.gust = self.gust + live.unsqueeze(-1) * (-a * self.gust + noise)
        self.t = self.t + live * dt
        self.settle_t = self.settle_t + (live * self.settling.to(self.dtype)) * dt
        return None

    def _move_arms(self, i):
        T, d = self.task, self.datas[i]
        gap = float(arm_gap(torch.tensor(d.qpos[2] + T.pin_height * float(1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)) - T.catch_height))) + hull_extra(self.veh)
        d.mocap_pos[0, 1], d.mocap_pos[1, 1] = T.tower_xy[1] + gap, T.tower_xy[1] - gap

    # -------------------------------------------------------------- contacts and grading
    def _contacts(self, i):
        d = self.datas[i]
        feet = hard = tower = False
        for c in d.contact[:d.ncon]:
            pair = {c.geom1, c.geom2}
            if self.g_deck in pair:
                other = (pair - {self.g_deck}).pop() if len(pair) == 2 else -1
                feet |= other in self.g_feet
                hard |= other in self.g_hard
            if pair & self.g_tower:
                tower = True
        return feet, hard, tower

    def _check_events(self, prev_pin_z=None):
        T, V = self.task, self.veh
        if T.catch:   # kinematic catch grader at the arm plane, plus solid tower contact
            newly = super()._check_events(prev_pin_z)
            for i in range(self.n):
                if not self.done[i] and not newly[i] and self._contacts(i)[2]:
                    self.code[i] = TOWER; newly[i] = True
            return newly
        R = quat_to_mat(self.quat)
        tilt = self.tilt(R)
        newly = torch.zeros(self.n, dtype=torch.bool)
        for i in range(self.n):
            if self.done[i]:
                continue
            feet, hard, _ = self._contacts(i)
            if (feet or hard) and not self.settling[i]:
                # first touch: grade kinematically and start the stand test
                self.settling[i] = True
                self.td_pos[i], self.td_vel[i], self.td_omega[i] = self.pos[i], self.vel[i], self.omega[i]
                self.td_tilt[i] = tilt[i]
                vh = self.vel[i, :2].norm()
                self.td_ok[i] = bool((self.pos[i, :2].norm() <= T.pad_radius) & (self.vel[i, 2].abs() <= T.max_vz_td)
                                     & (vh <= T.max_vh_td) & (tilt[i] <= T.max_tilt_td)
                                     & (self.omega[i].norm() <= T.max_omega_td)) and not hard
            if self.settling[i]:
                self.hard_hit[i] |= hard
                if self.settle_t[i] >= self.settle_time or tilt[i] > math.radians(30):
                    standing = (tilt[i] <= math.radians(10)) and not self.hard_hit[i]
                    if not standing:
                        self.code[i] = TIPPED
                    else:
                        self.code[i] = LANDED if self.td_ok[i] else TD_FAIL
                    newly[i] = True
        # the rest of the base checks (tilt-over in flight, out of bounds, timeout)
        live = ~self.done & ~newly & ~self.settling
        bad_tilt = live & (tilt > math.radians(60))
        oob = live & ((self.pos[:, :2].norm(dim=-1) > 3000) | (self.pos[:, 2] > 8000))
        tout = ~self.done & ~newly & (self.t >= self.world.max_time)
        from .env import TILT, OOB, TIMEOUT
        self.code[bad_tilt] = TILT; self.code[oob & ~bad_tilt] = OOB; self.code[tout & ~bad_tilt & ~oob] = TIMEOUT
        return newly | bad_tilt | oob | tout

    def terminal_state(self):
        ts = super().terminal_state()
        s = self.settling.unsqueeze(-1)
        return {"pos": torch.where(s, self.td_pos, ts["pos"]), "vel": torch.where(s, self.td_vel, ts["vel"]),
                "R": ts["R"], "tilt": torch.where(self.settling, self.td_tilt, ts["tilt"]),
                "omega": torch.where(s, self.td_omega, ts["omega"])}

    def state(self):
        return super().state()

    def render_frame(self, i=0, renderer=None, camera=None):
        """RGB frame of env i (needs an OpenGL context: MUJOCO_GL=egl or osmesa on Linux)."""
        renderer = renderer or mujoco.Renderer(self.models[i], 720, 1280)
        renderer.update_scene(self.datas[i], camera=camera if camera is not None else -1)
        return renderer.render()
