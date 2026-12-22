"""State estimator for the flight computer: the fair classical answer to noisy sensors and unknown wind.

Per axis a steady-state Kalman filter tracks position, velocity and a slowly varying disturbance acceleration (wind
force, mass and thrust errors), driven by the acceleration the nominal model predicts from thrust and attitude.
Attitude blends the gyro-propagated direction with the noisy measured one. It reads only env.state(), i.e. what the
controllers get, never the true wind or vehicle parameters. Call it exactly once per control step.
With wind=True it also turns the sideways part of that disturbance into a horizontal wind estimate, by inverting the
nominal cross-flow drag model (F = -k |v_n| v_n), and returns it as "wind". The cascade then points the falling stage
into the real airflow and glides on purpose instead of being blown off course. Air density is the nominal one.
The result carries "dist": CascadeController subtracts it from its acceleration request (disturbance rejection).
"""
from __future__ import annotations
import math
import numpy as np
import torch


def kalman_gain(dt, sp, sv, qv, qd, iters=4000):
    """Steady-state gain (3 states x 2 measurements) for [p, v, d] with p and v measured."""
    A = np.array([[1, dt, dt * dt / 2], [0, 1, dt], [0, 0, 1.0]])
    H = np.array([[1.0, 0, 0], [0, 1, 0]])
    Q, Rn, P = np.diag([1e-8, qv ** 2, qd ** 2]), np.diag([sp ** 2, sv ** 2]), np.eye(3)
    for _ in range(iters):
        P = A @ P @ A.T + Q
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + Rn)
        P = (np.eye(3) - K @ H) @ P
    return K


class StateEstimator:
    def __init__(self, env, sp=0.5, sv=0.1, qv=0.01, qd=0.03, k_att=0.06, k_om=0.7, wind=False, tau_w=0.5):
        self.dt, self.veh, self.g = env.ctrl_dt, env.veh, env.world.g
        if not env.task.noisy_state:          # clean measurements: only the disturbance needs estimating
            sp, sv, k_att, k_om = 0.02, 0.02, 1.0, 1.0
        if wind and env.task.noisy_state:     # the wind push changes fast at speed: let the disturbance follow it
            qd = max(qd, 0.2)
        self.K = torch.tensor(kalman_gain(self.dt, sp, sv, qv, qd), device=env.device, dtype=env.dtype)
        self.k_att, self.k_om, self.x = k_att, k_om, None
        self.wind, self.g_w, self.world = wind and env.task.noisy_state, self.dt / tau_w, env.world

    def _update_wind(self, w, v, d, z, rho, m):
        """One damped Gauss-Newton step on w so that the modelled cross-flow drag explains the disturbance d."""
        V = self.veh
        k = (0.5 * rho * V.cd_normal * V.length * 2 * V.radius / m).unsqueeze(-1)
        va = v - w
        vn = va - (va * z).sum(-1, keepdim=True) * z
        mag = vn.norm(dim=-1, keepdim=True)
        e = d - (d * z).sum(-1, keepdim=True) * z + k * mag * vn
        J = 1.5 * k * mag.clamp_min(6.0)
        w = w + self.g_w * J / (J * J + 0.015 ** 2) * e
        w = torch.cat([w[:, :2], torch.zeros_like(w[:, 2:])], -1)
        return w * (30.0 / w.norm(dim=-1, keepdim=True).clamp_min(30.0))

    def _model_acc(self, s, z):
        V = self.veh
        a = (s["thrust"] / s["mass"]).unsqueeze(-1) * z
        va = (s["vel"] * z).sum(-1)                               # still air: the wind ends up in the disturbance
        a = a - (0.5 * s["rho"] * V.cd_axial * math.pi * V.radius ** 2 * va.abs() * va / s["mass"]).unsqueeze(-1) * z
        if self.wind:      # side forces of the swivelled engine and the grid fins: both positions are measured on board
            T, gx, gy = s["thrust"] / s["mass"], s["gimbal"][:, 0], s["gimbal"][:, 1]
            k = 0.5 * s["rho"] * va.clamp(max=0) ** 2 * V.fin_area * V.fin_cl_max / s["mass"]
            side = torch.stack([T * torch.sin(gy) + k * s["fins"][:, 1], -T * torch.sin(gx) - k * s["fins"][:, 0],
                                torch.zeros_like(T)], -1)
            a = a + (s["R_est"] @ side.unsqueeze(-1)).squeeze(-1)
        g = torch.zeros_like(a); g[:, 2] = -self.g
        return a + g

    def __call__(self, s):
        dt, new = self.dt, (s["t"] < 0.5 * self.dt).unsqueeze(-1)
        zm, xm = s["R"][:, :, 2], s["R"][:, :, 0]
        if self.x is None:
            z0 = torch.zeros_like(s["pos"])
            self.x = {"p": s["pos"], "v": s["vel"], "d": z0, "z": zm, "om": s["omega"], "a": z0, "w": z0, "R": s["R"]}
        x = self.x
        # attitude: rotate the last estimate by the gyro rate, then pull it gently toward the measurement
        om = torch.where(new, s["omega"], x["om"] + self.k_om * (s["omega"] - x["om"]))
        w = (x["R"] @ (0.5 * (om + x["om"])).unsqueeze(-1)).squeeze(-1)
        zp = x["z"] + dt * torch.linalg.cross(w, x["z"])
        z = torch.where(new, zm, zp + self.k_att * (zm - zp)); z = z / z.norm(dim=-1, keepdim=True)
        xb = xm - (xm * z).sum(-1, keepdim=True) * z; xb = xb / xb.norm(dim=-1, keepdim=True)
        R = torch.stack([xb, torch.linalg.cross(z, xb), z], -1)
        # translation: predict with the average modelled acceleration over the step, then correct
        a = self._model_acc({**s, "vel": x["v"], "R_est": R}, z)
        am = 0.5 * (a + x["a"]) + x["d"]
        pp, vp = x["p"] + dt * x["v"] + 0.5 * dt * dt * am, x["v"] + dt * am
        ep, ev, K = s["pos"] - pp, s["vel"] - vp, self.K
        p = torch.where(new, s["pos"], pp + K[0, 0] * ep + K[0, 1] * ev)
        v = torch.where(new, s["vel"], vp + K[1, 0] * ep + K[1, 1] * ev)
        d = torch.where(new, torch.zeros_like(p), (x["d"] + K[2, 0] * ep + K[2, 1] * ev).clamp(-4, 4))
        w = x["w"]
        if self.wind:
            s = {**s, "rho": self.world.rho0 * torch.exp(-p[:, 2].clamp_min(0) / self.world.scale_height)}
            w = torch.where(new, torch.zeros_like(p), self._update_wind(w, v, d, z, s["rho"], s["mass"]))
        a0 = self._model_acc({**s, "vel": v, "R_est": R}, z)
        self.x = {"p": p, "v": v, "d": d, "z": z, "om": om, "a": a0, "R": R, "w": w}
        if self.wind:
            s = {**s, "wind": w}
        return {**s, "pos": p, "vel": v, "omega": om, "R": R, "dist": d}
