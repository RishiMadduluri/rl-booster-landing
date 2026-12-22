"""Batched 6-DoF booster landing environment in PyTorch.

One class, N environments stepped together as tensors, so the same code runs on a
CPU (a few hundred envs) or on a CUDA GPU (thousands of envs), on Windows or Linux.

Frames: world is ENU (x east, y north, z up), pad at the origin. The body z axis
runs along the vehicle toward the nose; the engine is at -l_engine on that axis.
Quaternions are (w, x, y, z) and rotate body vectors into the world frame.

Actions (7, each in [-1, 1]):
  0 throttle      -> throttle_min .. 1 once the engine is lit
  1 gimbal_x      -> engine gimbal about body x (fraction of gimbal_max)
  2 gimbal_y      -> engine gimbal about body y
  3 att_x         -> grid fin + RCS torque about body x
  4 att_y         -> grid fin + RCS torque about body y
  5 att_z         -> grid fin (differential) + RCS roll torque
  6 ignite        -> lights the engine the first time it is > 0 (one ignition only)

Physics per 0.01 s step: gravity, thrust through a rate-limited 2-axis gimbal with a
first-order throttle lag and ignition delay, mass flow from Isp, exponential
atmosphere, axial + cross-flow drag with the normal force at a centre of pressure,
grid-fin forces that scale with dynamic pressure, cold-gas RCS torques, rigid-body
rotation (Euler's equations), horizontal wind with Ornstein-Uhlenbeck gusts, and a
touchdown (or tower-catch) check. Semi-implicit Euler; quaternion renormalised.
"""
from __future__ import annotations
import math
from dataclasses import asdict
import torch

from .params import Vehicle, World, Task, get_task

OBS_DIM = 23
ACT_DIM = 7

# termination codes
RUNNING, LANDED, TD_FAIL, CAUGHT, CATCH_MISS, TILT, OOB, TIMEOUT, TOWER, TIPPED = range(10)
CODE_NAMES = ["running", "landed", "touchdown_fail", "caught", "catch_miss", "tilt_over",
              "out_of_bounds", "timeout", "hit_tower", "tipped_after_contact"]


# ---------------------------------------------------------------- quaternion helpers
def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_to_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def axis_angle_quat(axis, angle):
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    h = 0.5 * angle.unsqueeze(-1)
    return torch.cat([torch.cos(h), axis * torch.sin(h)], -1)


def rotate(R, v):            # R @ v, batched
    return (R @ v.unsqueeze(-1)).squeeze(-1)


def rotate_T(R, v):          # R^T @ v, batched
    return (R.transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)


# catch arms: half gap between them, closing as the pins come down to the arm plane (used by both backends)
ARM_CLOSED, ARM_OPEN = 3.6, 9.0
ARM_H_CLOSED, ARM_H_OPEN = 2.0, 20.0     # m of pin height above the arm plane


def hull_extra(veh):
    """Metres of radius beyond Falcon 9's 1.83 m. The tower column and arms move out by this much for a wider stage."""
    return veh.radius - 1.83


def arm_gap(pin_above):
    return ARM_CLOSED + (ARM_OPEN - ARM_CLOSED) * ((pin_above - ARM_H_CLOSED) / (ARM_H_OPEN - ARM_H_CLOSED)).clamp(0.0, 1.0)


class BoosterEnv:
    def __init__(self, n_envs=256, task: Task | str = "terminal", vehicle: Vehicle | None = None,
                 world: World | None = None, device="cpu", seed=0, dtype=torch.float32):
        self.n = n_envs
        self.task = get_task(task) if isinstance(task, str) else task
        self.veh = vehicle or Vehicle()
        self.world = world or World()
        self.device = torch.device(device)
        self.dtype = dtype
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        self.ctrl_dt = self.world.dt * self.world.substeps
        self.obs_dim, self.act_dim = OBS_DIM, ACT_DIM
        self.shaping_gamma = 0.99    # the trainer sets this to its own discount
        self.shaping_scale = 1.0     # training only: weight of the shaping term
        self.abort_climb = False     # training only: end episodes that climb with the engine lit (it cannot hover)
        self._sens = None            # last sensor-noise draw, shared by observe() and state()
        self._alloc()
        self.reset()

    # ------------------------------------------------------------------ setup
    def _z(self, *shape):
        return torch.zeros(self.n, *shape, device=self.device, dtype=self.dtype)

    def _alloc(self):
        self.pos, self.vel, self.omega = self._z(3), self._z(3), self._z(3)
        self.quat = self._z(4)
        self.mass, self.thrust, self.t = self._z(), self._z(), self._z()
        self.gimbal, self.fins = self._z(2), self._z(3)
        self.lit = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.ignite_timer = self._z()
        self.wind_mean, self.gust = self._z(3), self._z(3)
        self.done = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.code = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.fuel_used = self._z()
        # per-env vehicle parameters (randomised under domain randomisation)
        names = ["dry_mass", "thrust_max", "isp", "throttle_tau", "cd_axial", "cd_normal",
                 "fin_cl_max", "rho_scale", "gimbal_bias_x", "gimbal_bias_y", "l_cp"]
        self.p = {k: self._z() for k in names}

    def _u(self, lo, hi, *shape):
        r = torch.rand(self.n, *shape, generator=self.gen, device=self.device, dtype=self.dtype)
        return lo + (hi - lo) * r

    def _randn(self, *shape):
        return torch.randn(self.n, *shape, generator=self.gen, device=self.device, dtype=self.dtype)

    # ------------------------------------------------------------------ reset
    def reset(self, mask=None):
        """Reset all envs (mask=None) or the envs where mask is True. Returns observations."""
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
        T, V = self.task, self.veh
        m = mask
        alt = self._u(*T.alt)
        if T.catch:   # aim at the arm plane, so start above it
            alt = alt + T.catch_height
        xy = self._u(-T.horiz_offset, T.horiz_offset, 2)
        if T.catch:
            xy = xy + torch.tensor(T.tower_xy, device=self.device, dtype=self.dtype)
        pos = torch.cat([xy, alt.unsqueeze(-1)], -1)
        vel = torch.cat([self._u(-T.horiz_vel, T.horiz_vel, 2), self._u(*T.vz).unsqueeze(-1)], -1)
        # random tilt about a random horizontal axis, random yaw
        yaw = self._u(-math.pi, math.pi)
        q_yaw = axis_angle_quat(torch.tensor([0., 0., 1.], device=self.device, dtype=self.dtype).expand(self.n, 3), yaw)
        ang = self._u(0, 2 * math.pi)
        axis = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1)
        q_tilt = axis_angle_quat(axis, self._u(0, T.tilt_max))
        quat = quat_mul(q_tilt, q_yaw)
        omega = self._u(-T.omega_max, T.omega_max, 3)

        def put(dst, src):
            dst[m] = src[m]
        put(self.pos, pos); put(self.vel, vel); put(self.quat, quat); put(self.omega, omega)

        # vehicle parameters
        dr = T.randomize_vehicle
        one = torch.ones(self.n, device=self.device, dtype=self.dtype)

        def rnd(nom, frac):
            return nom * (one + (self._u(-frac, frac) if dr else 0 * one))
        put(self.p["dry_mass"], rnd(V.dry_mass, 0.05))
        put(self.p["thrust_max"], rnd(V.thrust_max, 0.03))
        put(self.p["isp"], rnd(V.isp, 0.02))
        put(self.p["throttle_tau"], rnd(V.throttle_tau, 0.5))
        put(self.p["cd_axial"], rnd(V.cd_axial, 0.25))
        put(self.p["cd_normal"], rnd(V.cd_normal, 0.25))
        put(self.p["fin_cl_max"], rnd(V.fin_cl_max, 0.25))
        put(self.p["rho_scale"], rnd(1.0, 0.08))
        put(self.p["l_cp"], rnd(V.l_cp, 0.3))
        gb = math.radians(0.5) if dr else 0.0      # engine misalignment
        put(self.p["gimbal_bias_x"], self._u(-gb, gb) if dr else 0 * one)
        put(self.p["gimbal_bias_y"], self._u(-gb, gb) if dr else 0 * one)

        prop = V.prop_mass * one
        put(self.mass, self.p["dry_mass"] + prop)
        lit = torch.full((self.n,), T.engine_lit, device=self.device)
        self.lit[m] = lit[m]
        hover_frac = ((self.mass * self.world.g) / self.p["thrust_max"]).clamp(V.throttle_min, 1.0)
        put(self.thrust, torch.where(lit, hover_frac * self.p["thrust_max"], 0 * one))
        self.ignite_timer[m] = -1.0
        self.gimbal[m] = 0.0
        self.fins[m] = 0.0
        self.t[m] = 0.0
        self.fuel_used[m] = 0.0
        wdir = self._u(0, 2 * math.pi)
        wspd = self._u(0, T.wind_mean)
        wm = torch.stack([wspd * torch.cos(wdir), wspd * torch.sin(wdir), 0 * wspd], -1)
        put(self.wind_mean, wm)
        gust = torch.cat([self._randn(2) * T.gust_sigma, self._z(1)], -1)
        put(self.gust, gust)
        self.done[m] = False
        self.code[m] = RUNNING
        self._prev_phi = self.potential()
        return self.observe()

    # ------------------------------------------------------------------ helpers
    def target(self):
        """Target position for the CoM: on the pad (legs touching) or the catch point."""
        T = self.task
        tgt = torch.zeros(self.n, 3, device=self.device, dtype=self.dtype)
        if T.catch:
            tgt[:, 0], tgt[:, 1] = T.tower_xy
            tgt[:, 2] = T.catch_height - T.pin_height
        else:
            tgt[:, 2] = self.veh.l_bottom
        return tgt

    def prop_left(self):
        return (self.mass - self.p["dry_mass"]).clamp_min(0.0)

    def wind(self):
        # boundary-layer power law on the mean wind, plus gusts
        h = self.pos[:, 2].clamp_min(1.0)
        shear = (h / 10.0).clamp(0.1, 100.0) ** 0.14
        return self.wind_mean * shear.unsqueeze(-1) * 0.6 + self.gust

    def rho(self):
        return self.world.rho0 * self.p["rho_scale"] * torch.exp(-self.pos[:, 2].clamp_min(0) / self.world.scale_height)

    def tilt(self, R=None):
        R = quat_to_mat(self.quat) if R is None else R
        return torch.acos(R[:, 2, 2].clamp(-1, 1))

    # ------------------------------------------------------------------ physics
    def _physics_step(self, act):
        V, W, T = self.veh, self.world, self.task
        dt = W.dt
        live = (~self.done).to(self.dtype)
        R = quat_to_mat(self.quat)

        # ---- engine: ignition, throttle lag, propellant
        want_ign = (act[:, 6] > 0) & (~self.lit) & (self.ignite_timer < 0)
        self.ignite_timer = torch.where(want_ign, torch.zeros_like(self.ignite_timer), self.ignite_timer)
        counting = self.ignite_timer >= 0
        self.ignite_timer = torch.where(counting, self.ignite_timer + dt, self.ignite_timer)
        newly_lit = counting & (self.ignite_timer >= V.ignition_delay) & (~self.lit)
        self.lit = self.lit | newly_lit
        self.ignite_timer = torch.where(newly_lit, torch.full_like(self.ignite_timer, 1e9), self.ignite_timer)
        has_prop = self.prop_left() > 0
        thr = V.throttle_min + (1 - V.throttle_min) * (act[:, 0].clamp(-1, 1) + 1) / 2
        T_cmd = torch.where(self.lit & has_prop, thr * self.p["thrust_max"], torch.zeros_like(thr))
        # spool-up from zero is the same first-order lag (starts at 0 after ignition)
        alpha = (dt / self.p["throttle_tau"]).clamp(max=1.0)
        self.thrust = self.thrust + live * alpha * (T_cmd - self.thrust)
        self.thrust = torch.where(has_prop, self.thrust, torch.zeros_like(self.thrust))
        mdot = self.thrust / (self.p["isp"] * W.g0)

        # ---- gimbal (rate limited)
        g_cmd = act[:, 1:3].clamp(-1, 1) * V.gimbal_max
        step = (g_cmd - self.gimbal).clamp(-V.gimbal_rate * dt, V.gimbal_rate * dt)
        self.gimbal = self.gimbal + live.unsqueeze(-1) * step
        gx = self.gimbal[:, 0] + self.p["gimbal_bias_x"]
        gy = self.gimbal[:, 1] + self.p["gimbal_bias_y"]
        d_b = torch.stack([torch.cos(gx) * torch.sin(gy), -torch.sin(gx), torch.cos(gx) * torch.cos(gy)], -1)
        F_b = self.thrust.unsqueeze(-1) * d_b
        r_e = torch.tensor([0., 0., -V.l_engine], device=self.device, dtype=self.dtype).expand(self.n, 3)
        tau_b = torch.linalg.cross(r_e, F_b)

        # ---- aerodynamics
        F_aero_b = torch.zeros_like(F_b)
        if T.aero:
            v_air_b = rotate_T(R, self.vel - self.wind())
            rho = self.rho()
            A_end = math.pi * V.radius ** 2
            A_side = V.length * 2 * V.radius
            va = v_air_b[:, 2]
            vn = v_air_b[:, :2]
            F_axial = -0.5 * rho * self.p["cd_axial"] * A_end * va.abs() * va
            vn_mag = vn.norm(dim=-1, keepdim=True)
            F_norm = -0.5 * rho.unsqueeze(-1) * self.p["cd_normal"].unsqueeze(-1) * A_side * vn_mag * vn
            F_aero_b = torch.cat([F_norm, F_axial.unsqueeze(-1)], -1)
            r_cp = torch.zeros_like(F_b); r_cp[:, 2] = self.p["l_cp"]
            tau_b = tau_b + torch.linalg.cross(r_cp, torch.cat([F_norm, torch.zeros_like(va).unsqueeze(-1)], -1))
            # grid fins: effective only with flow from below (engine-first descent)
            f_cmd = act[:, 3:6].clamp(-1, 1)
            self.fins = self.fins + live.unsqueeze(-1) * (f_cmd - self.fins).clamp(-V.fin_rate * dt, V.fin_rate * dt)
            q_fin = 0.5 * rho * (-va).clamp_min(0) ** 2
            k = q_fin * V.fin_area * self.p["fin_cl_max"]
            Fy = -k * self.fins[:, 0]           # gives +tau_x = l_f * k * fin_x
            Fx = k * self.fins[:, 1]            # gives +tau_y = l_f * k * fin_y
            F_fin = torch.stack([Fx, Fy, torch.zeros_like(Fx)], -1)
            r_f = torch.zeros_like(F_b); r_f[:, 2] = V.l_fins
            tau_b = tau_b + torch.linalg.cross(r_f, F_fin)
            tau_b[:, 2] = tau_b[:, 2] + k * V.radius * self.fins[:, 2]
            F_aero_b = F_aero_b + F_fin
        # ---- RCS
        rcs = torch.tensor(V.rcs_torque, device=self.device, dtype=self.dtype)
        tau_b = tau_b + act[:, 3:6].clamp(-1, 1) * rcs

        # ---- hand the wrench to the integrator (built-in Euler here, MuJoCo in mujoco_env.py)
        return self._integrate(R, rotate(R, F_b + F_aero_b), tau_b, mdot, live)

    def _integrate(self, R, F_w, tau_b, mdot, live):
        """Semi-implicit Euler for a variable-mass rigid body. F_w: non-gravity force (world),
        tau_b: torque about the CoM (body frame)."""
        V, W, T = self.veh, self.world, self.task
        dt = W.dt
        acc = F_w / self.mass.unsqueeze(-1)
        acc[:, 2] -= W.g
        self.vel = self.vel + live.unsqueeze(-1) * acc * dt
        self.pos = self.pos + live.unsqueeze(-1) * self.vel * dt

        # ---- rotational dynamics (body frame)
        kt, _, ka = V.inertia_per_kg()
        Ivec = torch.stack([self.mass * kt, self.mass * kt, self.mass * ka], -1)
        Iw = Ivec * self.omega
        omega_dot = (tau_b - torch.linalg.cross(self.omega, Iw)) / Ivec
        self.omega = self.omega + live.unsqueeze(-1) * omega_dot * dt
        dq = quat_mul(self.quat, torch.cat([torch.zeros_like(self.omega[:, :1]), self.omega], -1))
        self.quat = self.quat + live.unsqueeze(-1) * 0.5 * dq * dt
        self.quat = self.quat / self.quat.norm(dim=-1, keepdim=True)

        # ---- mass, wind gusts, time
        dm = live * mdot * dt
        self.mass = self.mass - dm
        self.fuel_used = self.fuel_used + dm
        a = dt / T.gust_tau
        noise = torch.cat([self._randn(2), self._z(1)], -1) * T.gust_sigma * math.sqrt(2 * a)
        self.gust = self.gust + live.unsqueeze(-1) * (-a * self.gust + noise)
        self.t = self.t + live * dt
        return acc

    # ------------------------------------------------------------------ events
    def _hits_tower(self, R):
        """Does the body touch the tower column or the catch arms? Same boxes as the MuJoCo model (mujoco_env.booster_xml).
        Until 2026-12-22 only a stage whose CoM was below 90 m could hit the 144 m tower, and PPO learned to fly through its top."""
        T, V = self.task, self.veh
        kw = dict(device=self.device, dtype=self.dtype)
        z, lo = R[:, :, 2], -(V.l_bottom - 2.0)
        def near(p, c, half):                    # distance from points on the body axis to a box, against the body radius
            return ((p - c).abs() - torch.tensor(half, **kw)).clamp_min(0).norm(dim=-1) < V.radius
        s = torch.linspace(lo, lo + V.length, 12, **kw)
        tx, ty, H, wide = T.tower_xy[0], T.tower_xy[1], T.tower_height, hull_extra(V)
        hit = near(self.pos.unsqueeze(1) + z.unsqueeze(1) * s.view(1, -1, 1), torch.tensor([tx + 12.0 + wide, ty, H / 2], **kw),
                   [T.tower_half, T.tower_half, H / 2]).any(1)
        sa = ((T.catch_height - self.pos[:, 2]) / z[:, 2].clamp_min(0.2)).clamp(lo, lo + V.length)      # axis point level with the arms
        p = self.pos + z * sa.unsqueeze(-1)
        gap = arm_gap(self.pos[:, 2] + T.pin_height * z[:, 2] - T.catch_height) + wide
        for sg in (-1.0, 1.0):
            c = torch.stack([torch.full_like(gap, tx + 3.0 + wide), ty + sg * gap, torch.full_like(gap, T.catch_height)], -1)
            hit = hit | near(p, c, [9.0, 0.75, 1.5])
        return hit

    def _check_events(self, prev_pin_z=None):
        T, V = self.task, self.veh
        R = quat_to_mat(self.quat)
        tilt = self.tilt(R)
        newly = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        code = self.code.clone()
        live = ~self.done

        def mark(cond, c):
            nonlocal newly
            cond = cond & live & ~newly
            code[cond] = c
            newly = newly | cond

        # lowest foot: legs sit leg_span/2 from the axis, so a tilted stage touches one foot early
        sin_tilt = torch.sqrt((R[:, 2, 0] ** 2 + R[:, 2, 1] ** 2).clamp_min(0))
        foot_z = self.pos[:, 2] - V.l_bottom * R[:, 2, 2] - 0.5 * V.leg_span * sin_tilt
        vh = self.vel[:, :2].norm(dim=-1)
        if T.catch:
            pin = self.pos + rotate(R, torch.tensor([0., 0., T.pin_height], device=self.device, dtype=self.dtype).expand(self.n, 3))
            pin_v = self.vel + torch.linalg.cross(rotate(R, self.omega), pin - self.pos)
            crossed = (pin[:, 2] <= T.catch_height) & (prev_pin_z > T.catch_height)
            txy = torch.tensor(T.tower_xy, device=self.device, dtype=self.dtype)
            rad = (pin[:, :2] - txy).norm(dim=-1)
            ok = (rad <= T.catch_radius) & (pin_v[:, 2].abs() <= T.catch_vz) & \
                 (pin_v[:, :2].norm(dim=-1) <= T.catch_vh) & (tilt <= T.catch_tilt) & \
                 (self.omega.norm(dim=-1) <= T.catch_omega)
            mark(crossed & ok, CAUGHT)
            mark(crossed & ~ok, CATCH_MISS)
            mark(self._hits_tower(R), TOWER)
        td = foot_z <= 0.0
        dist = self.pos[:, :2].norm(dim=-1)
        ok_td = (dist <= T.pad_radius) & (self.vel[:, 2].abs() <= T.max_vz_td) & (vh <= T.max_vh_td) & \
                (tilt <= T.max_tilt_td) & (self.omega.norm(dim=-1) <= T.max_omega_td)
        if T.catch:
            mark(td, CATCH_MISS)
        else:
            mark(td & ok_td, LANDED)
            mark(td & ~ok_td, TD_FAIL)
        mark(tilt > math.radians(60), TILT)
        mark((self.pos[:, :2].norm(dim=-1) > 3000) | (self.pos[:, 2] > 8000), OOB)
        mark(self.t >= self.world.max_time, TIMEOUT)
        if self.abort_climb:
            mark(self.lit & (self.vel[:, 2] > 5.0), TIMEOUT)
        self.code = code
        return newly

    def pin_z(self):
        R = quat_to_mat(self.quat)
        return self.pos[:, 2] + self.task.pin_height * R[:, 2, 2]

    # ------------------------------------------------------------------ reward
    def potential(self):
        """Shaping potential. Higher is better. Potential-based shaping (Ng et al. 1999)
        keeps the optimal policy of the terminal reward unchanged."""
        T = self.task
        r = self.pos - self.target()
        h = r[:, 2].clamp_min(0)
        # reference descent speed: the hoverslam braking profile at ~72% throttle for the
        # current mass (the same physics the classical controller uses), ending at 1.5 m/s
        a_ref = (0.72 * self.p["thrust_max"] / self.mass - self.world.g).clamp_min(1.0)
        vz_ref = -torch.sqrt(2.25 + 2 * a_ref * h)
        # before the profile is reached (still too slow) there is nothing to penalise
        vz_err = (self.vel[:, 2] - vz_ref).clamp(max=0.0) + 0.3 * (self.vel[:, 2] - vz_ref).clamp(min=0.0)
        # reference horizontal velocity: close the gap over the estimated time to go
        tgo = (h / (0.5 * (self.vel[:, 2].abs() + 1.0))).clamp(2.0, 60.0)
        vh_ref = -r[:, :2] / tgo.unsqueeze(-1)
        R = quat_to_mat(self.quat)
        tilt = self.tilt(R)
        phi = -(1.0 * r[:, :2].norm(dim=-1) / 50.0
                + 1.0 * vz_err.abs() / 20.0
                + 1.0 * (self.vel[:, :2] - vh_ref).norm(dim=-1) / 10.0
                + 0.5 * tilt / 0.2
                + 0.5 * self.omega.norm(dim=-1) / 0.2)
        return phi

    def terminal_state(self):
        """State used to grade an episode end. The MuJoCo backend substitutes the snapshot
        taken at first leg contact (the vehicle is at rest by the time it is graded)."""
        R = quat_to_mat(self.quat)
        return {"pos": self.pos, "vel": self.vel, "R": R, "tilt": self.tilt(R), "omega": self.omega}

    def _terminal_reward(self, newly):
        T = self.task
        ts = self.terminal_state()
        R, tilt, vel = ts["R"], ts["tilt"], ts["vel"]
        pos = ts["pos"]
        r = pos - self.target()
        if T.catch:
            pin = pos + rotate(R, torch.tensor([0., 0., T.pin_height], device=self.device, dtype=self.dtype).expand(self.n, 3))
            err = (pin[:, :2] - torch.tensor(T.tower_xy, device=self.device, dtype=self.dtype)).norm(dim=-1)
            vz_ex = (vel[:, 2].abs() - T.catch_vz).clamp_min(0)
            vh_ex = (vel[:, :2].norm(dim=-1) - T.catch_vh).clamp_min(0)
            score = torch.exp(-err / 3.0) * torch.exp(-vz_ex / 3.0) * torch.exp(-vh_ex / 2.0) * torch.exp(-tilt / 0.15)
            success = self.code == CAUGHT
        else:
            dist_ex = (r[:, :2].norm(dim=-1) - T.pad_radius).clamp_min(0)
            vz_ex = (vel[:, 2].abs() - 1.0).clamp_min(0)
            vh = vel[:, :2].norm(dim=-1)
            score = torch.exp(-dist_ex / 10.0) * torch.exp(-vz_ex / 3.0) * torch.exp(-vh / 2.0) * torch.exp(-tilt / 0.15)
            success = self.code == LANDED
        touched = (self.code == TD_FAIL) | (self.code == LANDED) | (self.code == CAUGHT) | (self.code == CATCH_MISS) | (self.code == TIPPED)
        rew = torch.where(touched, 40.0 * score, torch.full_like(score, -20.0))
        rew = rew + 60.0 * success.to(self.dtype)
        rew = rew + 20.0 * success.to(self.dtype) * (self.prop_left() / self.veh.prop_mass)  # fuel left bonus
        return torch.where(newly, rew, torch.zeros_like(rew))

    # ------------------------------------------------------------------ observation
    def observe(self, noisy=None):
        T = self.task
        noisy = T.obs_noise if noisy is None else noisy
        R = quat_to_mat(self.quat)
        r = self.pos - self.target()
        v = self.vel.clone()
        om = self.omega.clone()
        zb, xb = R[:, :, 2].clone(), R[:, :, 0].clone()
        if noisy:
            self._sens = (self._randn(3) * 0.5, self._randn(3) * 0.1,
                          self._randn(3) * math.radians(0.2), self._randn(3) * math.radians(0.3))
            r, v, om, zb = r + self._sens[0], v + self._sens[1], om + self._sens[2], zb + self._sens[3]
        sl = lambda x, s: torch.sign(x) * torch.log1p(x.abs() / s)   # compress large ranges
        q = 0.5 * self.rho() * (self.vel - self.wind()).norm(dim=-1) ** 2
        obs = torch.cat([
            sl(r, 10.0),                                    # 3
            r.clamp(-50, 50) / 50.0,                        # 3 (fine position near the target)
            v / 100.0,                                      # 3
            zb, xb,                                         # 6
            om / 0.2,                                       # 3
            (self.prop_left() / self.veh.prop_mass).unsqueeze(-1),
            (self.gimbal / self.veh.gimbal_max),            # 2
            (self.thrust / self.veh.thrust_max).unsqueeze(-1),
            self.lit.to(self.dtype).unsqueeze(-1),
        ], -1)
        return obs

    # ------------------------------------------------------------------ step
    def step(self, action, auto_reset=True):
        """action: (n, 7) tensor in [-1, 1]. Returns obs, reward, done, info.
        done marks envs that ended this step; with auto_reset those envs are reset and
        obs is the first observation of the new episode (info['final_obs'] keeps the last)."""
        action = action.to(self.device, self.dtype)
        prev_pin = self.pin_z() if self.task.catch else None
        newly = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        fuel0 = self.fuel_used.clone()
        for _ in range(self.world.substeps):
            self._physics_step(action)
            ev = self._check_events(prev_pin if self.task.catch else None)
            if self.task.catch:
                prev_pin = torch.where(self.done | ev, prev_pin, self.pin_z())
            newly = newly | ev
            self.done = self.done | ev
        phi = self.potential()
        shaping = self.shaping_gamma * phi - self._prev_phi   # final state keeps its potential (no bonus for ending early)
        fuel_pen = -2.0 * (self.fuel_used - fuel0) / self.veh.prop_mass
        rew = self.shaping_scale * shaping + fuel_pen + self._terminal_reward(newly)
        self._prev_phi = phi
        ts = self.terminal_state()
        info = {"code": self.code.clone(), "t": self.t.clone(), "fuel_used": self.fuel_used.clone(),
                "pos": ts["pos"].clone(), "vel": ts["vel"].clone(), "tilt": ts["tilt"].clone(),
                "omega": ts["omega"].clone()}
        obs = self.observe()
        info["final_obs"] = obs.clone()
        done = newly.clone()
        if auto_reset and done.any():
            obs_new = self.reset(done)
            obs = torch.where(done.unsqueeze(-1), obs_new, obs)
            self._prev_phi = torch.where(done, self.potential(), self._prev_phi)
        return obs, rew, done, info

    # convenience for controllers: full state as a dict of tensors
    def state(self):
        s = self.true_state()
        if self.task.noisy_state and self._sens is not None:   # what the flight computer would really have
            np_, nv, nw, nz = self._sens
            R = s["R"]
            z = R[:, :, 2] + nz; z = z / z.norm(dim=-1, keepdim=True)
            x = R[:, :, 0]; x = x - (x * z).sum(-1, keepdim=True) * z; x = x / x.norm(dim=-1, keepdim=True)
            s.update(pos=s["pos"] + np_, vel=s["vel"] + nv, omega=s["omega"] + nw,
                     R=torch.stack([x, torch.linalg.cross(z, x), z], -1), wind=torch.zeros_like(s["wind"]),
                     mass=self.veh.dry_mass + self.prop_left(), dry_mass=torch.full_like(s["mass"], self.veh.dry_mass))
            s.pop("quat")
        return s

    def true_state(self):
        return {"pos": self.pos, "vel": self.vel, "quat": self.quat, "R": quat_to_mat(self.quat),
                "omega": self.omega, "mass": self.mass, "thrust": self.thrust, "lit": self.lit,
                "gimbal": self.gimbal, "fins": self.fins, "t": self.t, "target": self.target(), "rho": self.rho(),
                "wind": self.wind(), "dry_mass": self.p["dry_mass"], "ignite_timer": self.ignite_timer}
