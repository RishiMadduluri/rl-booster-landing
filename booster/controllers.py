"""Classical controllers: the baselines an RL policy has to beat.

CascadeController (batched, torch): the "textbook" stack
  guidance  : hoverslam ignition + braking-profile vertical loop + ZEM/ZEV lateral divert
  attitude  : PD on the thrust-direction error, allocated to grid fins / RCS first, gimbal second
LCvxController (per env, cvxpy): replaces the guidance with a lossless-convexification
  fuel-optimal SOCP (Acikmese & Ploen 2007; Blackmore et al. 2010) replanned at 2 Hz with a
  free-final-time golden-section search, then the same attitude loop.

Both use the vehicle's nominal parameters plus the true current mass (assume a perfect mass
estimate; replace with an estimator for the domain-randomised stage).
"""
from __future__ import annotations
import math
import numpy as np
import torch

from .params import Vehicle, World


def _wrap_throttle(frac, veh):
    """Map a thrust fraction in [throttle_min, 1] to the action range [-1, 1]."""
    frac = frac.clamp(veh.throttle_min, 1.0)
    return 2 * (frac - veh.throttle_min) / (1 - veh.throttle_min) - 1


class AttitudeAllocator:
    """Turn a desired thrust direction into gimbal / fin / RCS commands."""

    def __init__(self, veh: Vehicle, wn=1.4, zeta=0.9, roll_kd=1.5):
        self.veh, self.kp, self.kd, self.roll_kd = veh, wn * wn, 2 * zeta * wn, roll_kd
        self.trim = 0.0      # 1: cancel the predicted weathervane moment, which otherwise halves the lean at speed

    def __call__(self, s, z_des):
        veh = self.veh
        R, om, m = s["R"], s["omega"], s["mass"]
        zb = R[:, :, 2]
        e_w = torch.linalg.cross(zb, z_des)
        e_b = (R.transpose(-1, -2) @ e_w.unsqueeze(-1)).squeeze(-1)
        ang = torch.asin(e_b[:, :2].norm(dim=-1).clamp(max=1.0))
        scale = torch.where(ang > 1e-6, ang / e_b[:, :2].norm(dim=-1).clamp_min(1e-9), torch.ones_like(ang))
        e_xy = e_b[:, :2] * scale.unsqueeze(-1)
        kt, _, ka = veh.inertia_per_kg()
        alpha_xy = self.kp * e_xy - self.kd * om[:, :2]
        tau_xy = alpha_xy * (m * kt).unsqueeze(-1)
        tau_z = -self.roll_kd * om[:, 2] * m * ka
        if self.trim:
            vn = (R.transpose(-1, -2) @ (s["vel"] - s["wind"]).unsqueeze(-1)).squeeze(-1)[:, :2]
            f = 0.5 * s["rho"].unsqueeze(-1) * veh.cd_normal * veh.length * 2 * veh.radius * vn.norm(dim=-1, keepdim=True) * vn
            tau_xy = tau_xy + self.trim * veh.l_cp * torch.stack([-f[:, 1], f[:, 0]], -1)
        # fins + RCS torque per unit command
        v_air = s["vel"] - s["wind"]
        va = (R.transpose(-1, -2) @ v_air.unsqueeze(-1)).squeeze(-1)[:, 2]
        q = 0.5 * s["rho"] * (-va).clamp_min(0) ** 2
        kfin = q * veh.fin_area * veh.fin_cl_max
        per_xy = kfin * veh.l_fins + veh.rcs_torque[0]
        per_z = kfin * veh.radius + veh.rcs_torque[2]
        att_xy = (tau_xy / per_xy.unsqueeze(-1)).clamp(-1, 1)
        att_z = (tau_z / per_z).clamp(-1, 1)
        tau_rem = tau_xy - att_xy * per_xy.unsqueeze(-1)
        T = s["thrust"].clamp_min(1.0)
        lT = veh.l_engine * T
        sgx = (-tau_rem[:, 0] / lT).clamp(-1, 1)
        gx = torch.asin(sgx)
        sgy = (-tau_rem[:, 1] / (lT * torch.cos(gx))).clamp(-1, 1)
        gy = torch.asin(sgy)
        gim = torch.stack([gx, gy], -1) / veh.gimbal_max
        gim = torch.where((s["thrust"] > 1.0).unsqueeze(-1), gim, torch.zeros_like(gim)).clamp(-1, 1)
        return gim, torch.cat([att_xy, att_z.unsqueeze(-1)], -1)


# gains that multiply (n, 2) vectors: need a trailing axis when they are given per environment
_VEC_GAINS = ("wind_lead", "aero_smooth", "dist_ff", "a_lat_brake", "vh_max", "tau_hold", "tau_v")


def cascade_from_gains(gains, veh=None, world=None):
    """CascadeController from a dict of search gains (floats, or (n,) tensors for a batched search)."""
    g = {k: float(v) if not torch.is_tensor(v) else v for k, v in gains.items()}
    wn, zeta = g.pop("att_wn", 1.4), g.pop("att_zeta", 0.9)
    if "tilt_max_deg" in g:
        g["tilt_max"] = g.pop("tilt_max_deg") * math.pi / 180
    if "glide_aoa_deg" in g:
        g["glide"], g["glide_aoa_max"] = True, g.pop("glide_aoa_deg") * math.pi / 180
    c = CascadeController(veh, world, **{k: v.unsqueeze(-1) if torch.is_tensor(v) and k in _VEC_GAINS else v for k, v in g.items()})
    kp, kd = wn * wn, 2 * zeta * wn
    c.att.trim = 1.0 if not torch.is_tensor(c.aero) and c.aero > 0 else 0.0
    c.att.kp, c.att.kd = (kp.unsqueeze(-1), kd.unsqueeze(-1)) if torch.is_tensor(kp) else (kp, kd)
    return c


class CascadeController:
    def __init__(self, veh: Vehicle | None = None, world: World | None = None, brake_frac=0.72,
                 ign_frac=0.78, tilt_max=math.radians(15), kv=2.0, v_td=1.5, aim_below=0.0, lat_lead=2.5, h_tail=40.0, tail_margin=1.5,
                 lateral="pd", lat_div=4.0, tau_min=1.5, vh_max=15.0, tau_v=2.0, tilt_per_m=0.08,
                 a_lat_brake=0.8, h_null=120.0, tau_hold=30.0, glide=False,
                 glide_aoa_max=math.radians(8), dist_ff=1.0, tilt_td=1.5, glide_lead=0.6, aero=0.0, aero_smooth=2.0, wind_lead=0.0, h_lead=1000.0):
        self.wind_lead, self.h_lead = wind_lead, h_lead      # aim upwind by wind_lead seconds of wind, fading below h_lead
        self.aero, self.aero_smooth, self._coast = aero, aero_smooth, None
        self.dist_ff, self.tilt_td, self.glide_lead = dist_ff, tilt_td, glide_lead
        self.veh = veh or Vehicle()
        self.world = world or World()
        self.brake_frac, self.ign_frac = brake_frac, ign_frac
        self.tilt_max, self.kv, self.v_td = tilt_max, kv, v_td
        # aim the profile slightly below the pad: with a lit engine a light stage cannot hover
        # (40% thrust > weight), so it must still be descending when the legs touch
        self.aim_below, self.lat_lead, self.h_tail, self.tail_margin = aim_below, lat_lead, h_tail, tail_margin
        self.tilt_per_m, self.a_lat_brake, self.h_null = tilt_per_m, a_lat_brake, h_null
        self.tau_hold, self.glide, self.glide_aoa_max = tau_hold, glide, glide_aoa_max
        self.lateral, self.lat_div, self.tau_min, self.vh_max, self.tau_v = lateral, lat_div, tau_min, vh_max, tau_v
        self.att = AttitudeAllocator(self.veh)

    def guidance(self, s):
        """Desired thrust acceleration vector (world) and whether to ignite."""
        veh, g = self.veh, self.world.g
        r = s["pos"] - s["target"]
        v = s["vel"]
        m = s["mass"]
        # height of the lowest foot above the deck (a tilted stage touches one foot first)
        R = s["R"]
        sin_tilt = torch.sqrt(R[:, 2, 0] ** 2 + R[:, 2, 1] ** 2)
        foot_drop = veh.l_bottom * (1 - R[:, 2, 2]) + 0.5 * veh.leg_span * sin_tilt
        h = (r[:, 2] - foot_drop + self.aim_below).clamp_min(0.0)
        a_b = (self.brake_frac * veh.thrust_max / m - g).clamp_min(1.0)
        # two-segment braking profile. Near the deck, brake a little harder than minimum throttle
        # does on its own (by tail_margin): the throttle then always has room in both directions,
        # and a stage that runs slow can ease off to minimum and still reach the deck moving
        # (a light Falcon-class stage cannot hover, so stopping above the deck is fatal).
        a_min = (veh.throttle_min * veh.thrust_max / m - g).clamp_min(0.0)
        a_tail = torch.minimum(a_min + self.tail_margin, a_b)
        h_t = self.h_tail + torch.zeros_like(h)
        in_tail = h < h_t
        v2 = torch.where(in_tail, self.v_td ** 2 + 2 * a_tail * h,
                         self.v_td ** 2 + 2 * a_tail * h_t + 2 * a_b * (h - h_t))
        vz_ref = -torch.sqrt(v2)
        a_loc = torch.where(in_tail, a_tail, a_b)
        # ignition: will we be on (or past) the braking profile when thrust is up?
        ignite = self.ignition(h, v[:, 2], m, self.ign_frac)
        # vertical: follow the profile with feed-forward
        ff = a_loc * (v[:, 2] / vz_ref.clamp(max=-0.5)).clamp(0, 2)
        az = g + ff + self.kv * (vz_ref - v[:, 2])
        # lateral: ZEM/ZEV to zero position and velocity at touchdown
        # time to go along the hoverslam: coast/min-thrust segment, then constant braking
        vdown = (-v[:, 2]).clamp_min(self.v_td)
        h_brake = (vdown ** 2 - self.v_td ** 2) / (2 * a_b)
        t_brake = (vdown - self.v_td) / a_b
        tgo = torch.where(h > h_brake, (h - h_brake) / vdown + t_brake, t_brake)
        tgo = (tgo - self.lat_lead).clamp(1.5, 60.0)   # finish the divert a little early
        rh, vh = r[:, :2], v[:, :2]
        if not torch.is_tensor(self.aero) and self.aero > 0:
            # with the engine lit at mid speed no lean can hold against a strong wind, so arrive upwind and drift in
            rh = rh + self.wind_lead * s["wind"][:, :2] * (h / self.h_lead).clamp(max=1.0).unsqueeze(-1)
        if self.lateral == "zem":
            ah = -6 * rh / tgo.unsqueeze(-1) ** 2 - 4 * vh / tgo.unsqueeze(-1)
        else:   # cascaded P-on-position, P-on-velocity with a time-to-go scaled time constant
            tau_l = (tgo / self.lat_div).clamp(self.tau_min, 8.0).unsqueeze(-1)
            vh_ref = -rh / tau_l
            n = vh_ref.norm(dim=-1, keepdim=True)
            # never approach faster than the lateral braking we can afford late in the burn
            vcap = torch.sqrt(2 * self.a_lat_brake * rh.norm(dim=-1, keepdim=True)).clamp(max=self.vh_max)
            vh_ref = vh_ref * (vcap / n.clamp_min(1e-6)).clamp(max=1.0)
            # last stretch: stop chasing the pad centre, kill horizontal speed (pad is 10 m wide)
            hold = (-rh / self.tau_hold).clamp(-1.0, 1.0)     # gentle pull toward the centre
            vh_ref = torch.where((h < self.h_null).unsqueeze(-1), hold, vh_ref)
            ah = (vh_ref - vh) / self.tau_v
        # the last few metres: stop chasing position, just null horizontal speed
        near = (h < 8.0).unsqueeze(-1)
        ah = torch.where(near, -1.5 * vh, ah)
        if not torch.is_tensor(self.aero) and self.aero > 0:
            return self.aero_alloc(s, ah, az, h, m), ignite
        if "dist" in s:      # cancel the estimated disturbance (wind force, mass and thrust errors) while the engine burns
            ah, az = ah - self.dist_ff * s["dist"][:, :2], az - s["dist"][:, 2]
        aT = self.shape(torch.cat([ah, az.unsqueeze(-1)], -1), h, m)
        return aT, ignite

    def ignition(self, h, vz, m, ign_frac):
        """True once we are on (or past) the braking profile at ign_frac thrust, allowing for spool-up."""
        veh = self.veh
        a_i = (ign_frac * veh.thrust_max / m - self.world.g).clamp_min(1.0)
        lag = veh.ignition_delay + 2 * veh.throttle_tau
        return (-vz) >= torch.sqrt(self.v_td ** 2 + 2 * a_i * (h + vz * lag).clamp_min(0.0))

    def foot_height(self, s):
        """Height of the lowest foot above the target plane."""
        R = s["R"]
        sin_tilt = torch.sqrt(R[:, 2, 0] ** 2 + R[:, 2, 1] ** 2)
        drop = self.veh.l_bottom * (1 - R[:, 2, 2]) + 0.5 * self.veh.leg_span * sin_tilt
        return (s["pos"][:, 2] - s["target"][:, 2] - drop + self.aim_below).clamp_min(0.0)

    def aero_alloc(self, s, ah, az, h, m):
        """Pick the lean whose NET sideways acceleration (engine + cross-flow drag) matches the request ah.

        Leaning toward the pad points the thrust there but also turns the side of the stage into the airflow, which
        pushes the other way with k (V sin a)^2. At 200 m/s the air wins beyond about 6 degrees: steering reverses, and
        the stage has to lean away and glide. A small grid search over leans, repeated once around the best one, covers
        both regimes and the engine-off fall. Uses the estimated wind, and dist (if any) for what the model misses.
        """
        veh = self.veh
        lit = s["lit"] | (s["ignite_timer"] >= 0)
        cap = torch.deg2rad(self.tilt_td + self.tilt_per_m * h).clamp(max=self.tilt_max)
        a_lo, a_hi = veh.throttle_min * veh.thrust_max / m, 0.97 * veh.thrust_max / m
        azd = az - (s["dist"][:, 2] if "dist" in s else 0.0)
        azd = torch.maximum(torch.minimum(azd, a_hi), a_lo) * lit
        k = 0.5 * s["rho"] * veh.cd_normal * veh.length * 2 * veh.radius / m
        va, z0 = s["vel"] - s["wind"], s["R"][:, :, 2]

        def push(n, v, k):                       # cross-flow drag acceleration for body axis n
            vn = v - (v * n).sum(-1, keepdim=True) * n
            return -k.unsqueeze(-1) * vn.norm(dim=-1, keepdim=True) * vn
        # holding a lean needs fins (force opposite to the drag) and, past their limit, the engine (same direction)
        fin = 0.5 * s["rho"] * va[:, 2] ** 2 * veh.fin_area * veh.fin_cl_max / m

        def trimmed(f):
            mag = f.norm(dim=-1, keepdim=True)
            by_fin = torch.minimum(mag * veh.l_cp / veh.l_fins, fin.view(-1, 1, 1))
            by_eng = (mag * veh.l_cp - by_fin * veh.l_fins) / veh.l_engine * lit.view(-1, 1, 1)
            return f * (1 + (by_eng - by_fin) / mag.clamp_min(1e-9))
        want = ah
        if "dist" in s:                          # sideways push the model does not explain
            d = s["dist"] - (s["dist"] * z0).sum(-1, keepdim=True) * z0
            want = ah - self.dist_ff * (d - push(z0, va, k))[:, :2]
        if "ah_bias" in s:                       # extra sideways push asked for by a learned policy
            want = want + s["ah_bias"]
        lim = torch.tan(cap)

        def search(c, r, g):
            u = torch.linspace(-1, 1, g, device=m.device, dtype=m.dtype)
            t = c.unsqueeze(1) + r.view(-1, 1, 1) * torch.cartesian_prod(u, u).unsqueeze(0)
            t = t * (lim.unsqueeze(-1) / t.norm(dim=-1).clamp_min(1e-9)).clamp(max=1.0).unsqueeze(-1)
            n = torch.cat([t, torch.ones_like(t[..., :1])], -1); n = n / n.norm(dim=-1, keepdim=True)
            net = azd.view(-1, 1, 1) * t + trimmed(push(n, va.unsqueeze(1), k.unsqueeze(1)))[..., :2]
            move = (t - (z0[:, :2] / z0[:, 2:].clamp_min(0.3)).unsqueeze(1)) * 10.0      # units of 0.1 rad
            cost = ((net - want.unsqueeze(1)) ** 2).sum(-1) + self.aero_smooth * (move ** 2).sum(-1)
            i = cost.argmin(1)
            return t[torch.arange(t.shape[0], device=m.device), i]
        t = search(torch.zeros_like(ah), lim, 11)
        t = search(t, 0.2 * lim, 5)
        aT = torch.cat([t * torch.maximum(azd, a_lo).unsqueeze(-1), torch.maximum(azd, a_lo).unsqueeze(-1)], -1)
        self._coast = aT / aT.norm(dim=-1, keepdim=True)
        return aT

    def shape(self, aT, h, m):
        """Make a thrust-acceleration request flyable."""
        veh = self.veh
        ah, az = aT[:, :2], aT[:, 2]
        # a 40 m booster turns slowly (5 deg gimbal): allow less tilt the closer it is to the pad
        tilt_cap = torch.deg2rad(self.tilt_td + self.tilt_per_m * h).clamp(max=self.tilt_max)
        # the engine can only deliver [throttle_min, 1] x thrust_max: use what it will really
        # deliver for the vertical axis, so a tiny lateral demand never becomes a big tilt
        a_lo = veh.throttle_min * veh.thrust_max / m
        a_hi = 0.97 * veh.thrust_max / m
        az = torch.maximum(torch.minimum(az, a_hi), a_lo)
        cap = az * torch.tan(tilt_cap)
        ah_n = ah.norm(dim=-1, keepdim=True)
        ah = ah * torch.where(ah_n > cap.unsqueeze(-1), cap.unsqueeze(-1) / ah_n.clamp_min(1e-9), torch.ones_like(ah_n))
        return torch.cat([ah, az.unsqueeze(-1)], -1)

    def act_from_thrust(self, s, aT, ignite, coast_tilt=None):
        veh = self.veh
        m = s["mass"]
        # thrust along the body axis: size it so the vertical part is right at the current tilt
        zb_z = s["R"][:, 2, 2].clamp_min(0.5)
        frac = torch.maximum(aT.norm(dim=-1), aT[:, 2] / zb_z) * m / veh.thrust_max
        z_des = aT / aT.norm(dim=-1, keepdim=True)
        # before ignition: fly engine-first into the airflow, and glide toward the pad.
        # A stage falling at 200+ m/s is a lifting body: tilting the nose away from the pad by a
        # few degrees of angle of attack makes the cross-flow force push it toward the pad
        # (grid fins hold that attitude). Falcon 9 removes most of its dispersion in this phase.
        v_air = s["vel"] - s["wind"]
        coast_dir = -v_air / v_air.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        if self.glide:
            r = s["pos"] - s["target"]
            vdown = (-s["vel"][:, 2]).clamp_min(5.0)
            tgo = (r[:, 2].clamp_min(0) / vdown).clamp(2.0, 60.0)
            vh_ref = -r[:, :2] / (self.glide_lead * tgo).clamp_min(3.0).unsqueeze(-1)
            a_des = torch.cat([(vh_ref - s["vel"][:, :2]) / 3.0, torch.zeros_like(tgo).unsqueeze(-1)], -1)
            veh_ = self.veh
            k = 0.5 * s["rho"] * veh_.cd_normal * veh_.length * 2 * veh_.radius * v_air.norm(dim=-1) ** 2 / m
            an = a_des.norm(dim=-1)
            sin_a = torch.sqrt((an / k.clamp_min(1e-6)).clamp(0, 1)).clamp(max=self.glide_aoa_max)   # small angle: sin(a) ~ a
            ahat = a_des / an.clamp_min(1e-6).unsqueeze(-1)
            tilt_dir = coast_dir - (sin_a / torch.sqrt(1 - sin_a ** 2)).unsqueeze(-1) * ahat
            coast_dir = tilt_dir / tilt_dir.norm(dim=-1, keepdim=True)
        if coast_tilt is not None:      # learned glide: lean the nose away from where we want to go
            d = coast_dir - torch.cat([coast_tilt, torch.zeros_like(coast_tilt[:, :1])], -1)
            coast_dir = d / d.norm(dim=-1, keepdim=True)
        if not torch.is_tensor(self.aero) and self.aero > 0:
            coast_dir = self._coast
        lit = s["lit"] | (s["ignite_timer"] >= 0)
        # during the ignition delay, start turning toward the burn direction
        z_des = torch.where(lit.unsqueeze(-1), z_des, coast_dir)
        gim, att = self.att(s, z_des)
        a = torch.zeros(m.shape[0], 7, device=m.device, dtype=m.dtype)
        a[:, 0] = _wrap_throttle(frac, veh)
        a[:, 1:3] = gim
        a[:, 3:6] = att
        a[:, 6] = torch.where(ignite | s["lit"], 1.0, -1.0)
        return a

    def __call__(self, s):
        aT, ignite = self.guidance(s)
        return self.act_from_thrust(s, aT, ignite)


# ------------------------------------------------------------------------- LCvx
class LCvxPlanner:
    """3-DoF fuel-optimal powered descent as an SOCP (lossless convexification).

    Variables per node k: position r, velocity v, thrust acceleration u = T/m, slack sigma >= |u|,
    and y = ln(m) - z0(t_k) where z0 is the max-burn log-mass profile (the usual linearisation).
    Parameters are DPP-compliant so the problem compiles once and re-solves in milliseconds.
    """

    def __init__(self, veh: Vehicle | None = None, g=9.81, N=30, tilt_max=math.radians(15),
                 glide_deg=30.0, v_td=1.0, thrust_margin=0.92, solver="CLARABEL"):
        import cvxpy as cp
        self.cp, self.veh, self.g, self.N = cp, veh or Vehicle(), g, N
        self.v_td, self.solver = v_td, solver
        self.rho1 = self.veh.throttle_min * self.veh.thrust_max
        self.rho2 = thrust_margin * self.veh.thrust_max   # keep authority for disturbances
        self.alpha = 1.0 / (self.veh.isp * 9.80665)
        N = self.N
        self.p_r0, self.p_v0 = cp.Parameter(3), cp.Parameter(3)
        self.p_rf = cp.Parameter(3)
        self.p_dt, self.p_dt2 = cp.Parameter(nonneg=True), cp.Parameter(nonneg=True)
        self.p_adt = cp.Parameter(nonneg=True)
        self.p_c1 = cp.Parameter(N, nonneg=True)    # rho1 * exp(-z0_k)
        self.p_c2 = cp.Parameter(N, nonneg=True)    # rho2 * exp(-z0_k)
        self.p_dz0 = cp.Parameter(N)                # z0_k - z0_{k+1}
        self.p_ymin = cp.Parameter(N + 1)           # ln(m_dry) - z0_k
        r, v = cp.Variable((N + 1, 3)), cp.Variable((N + 1, 3))
        u, sig, y = cp.Variable((N, 3)), cp.Variable(N), cp.Variable(N + 1)
        gv = np.array([0., 0., -g])
        cons = [r[0] == self.p_r0, v[0] == self.p_v0, y[0] == 0,
                r[N] == self.p_rf, v[N] == np.array([0., 0., -v_td])]
        for k in range(N):
            cons += [v[k + 1] == v[k] + self.p_dt * u[k] + self.p_dt * gv,
                     r[k + 1] == r[k] + self.p_dt * v[k] + 0.5 * self.p_dt2 * u[k] + 0.5 * self.p_dt2 * gv,
                     y[k + 1] == y[k] - self.p_adt * sig[k] + self.p_dz0[k]]
        cons += [cp.norm(u, axis=1) <= sig,
                 cp.multiply(self.p_c1, 1 - y[:N] + 0.5 * cp.square(y[:N])) <= sig,
                 sig <= cp.multiply(self.p_c2, 1 - y[:N]),
                 u[:, 2] >= math.cos(tilt_max) * sig,                  # thrust pointing (tilt) limit
                 y >= self.p_ymin]
        tan_g = math.tan(math.radians(glide_deg))
        for k in range(N + 1):   # glide-slope cone around the target, elevation >= glide_deg
            cons += [cp.norm(r[k, :2] - self.p_rf[:2]) * tan_g <= r[k, 2] - self.p_rf[2] + 5.0]
        self.vars = dict(r=r, v=v, u=u, sig=sig, y=y)
        self.prob = cp.Problem(cp.Maximize(y[N]), cons)

    def _set(self, r0, v0, m0, rf, tf):
        N, a, rho2 = self.N, self.alpha, self.rho2
        dt = tf / N
        t = np.arange(N + 1) * dt
        m_prof = np.maximum(m0 - a * rho2 * t, self.veh.dry_mass * 0.5)
        z0 = np.log(m_prof)
        self.p_r0.value, self.p_v0.value, self.p_rf.value = r0, v0, rf
        self.p_dt.value, self.p_dt2.value, self.p_adt.value = dt, dt * dt, a * dt
        self.p_c1.value = self.rho1 * np.exp(-z0[:N])
        self.p_c2.value = rho2 * np.exp(-z0[:N])
        self.p_dz0.value = z0[:N] - z0[1:]
        self.p_ymin.value = math.log(self.veh.dry_mass) - z0
        return z0

    def solve(self, r0, v0, m0, rf, tf):
        z0 = self._set(r0, v0, m0, rf, tf)
        try:
            self.prob.solve(solver=self.solver, warm_start=True)
        except Exception:
            return None
        if self.prob.status not in ("optimal", "optimal_inaccurate"):
            return None
        V = self.vars
        mass = np.exp(V["y"].value + z0)
        return dict(tf=tf, dt=tf / self.N, r=V["r"].value.copy(), v=V["v"].value.copy(),
                    u=V["u"].value.copy(), sig=V["sig"].value.copy(), m=mass,
                    fuel=m0 - mass[-1],
                    slack_nodes=int(np.sum(V["sig"].value - np.linalg.norm(V["u"].value, axis=1) > 1e-3 * V["sig"].value.max())))

    def plan(self, r0, v0, m0, rf, t_lo, t_hi, iters=10):
        """Golden-section search over the final time for the fuel-optimal plan."""
        phi = (math.sqrt(5) - 1) / 2
        cache = {}

        def f(tf):
            if tf not in cache:
                cache[tf] = self.solve(r0, v0, m0, rf, tf)
            sol = cache[tf]
            return (sol["fuel"] if sol is not None else 1e9), sol
        a, b = t_lo, t_hi
        c, d = b - phi * (b - a), a + phi * (b - a)
        for _ in range(iters):
            if f(c)[0] < f(d)[0]:
                b, d = d, c
                c = b - phi * (b - a)
            else:
                a, c = c, d
                d = a + phi * (b - a)
        best = min((v for v in cache.values() if v is not None), key=lambda s: s["fuel"], default=None)
        return best


class LCvxController:
    """LCvx guidance replanned at `replan_hz`, cascade ignition, PD tracking, attitude allocator."""

    def __init__(self, veh: Vehicle | None = None, world: World | None = None, replan_hz=2.0,
                 kp=0.4, kd=1.2, handover=60.0, **planner_kw):
        self.veh, self.world = veh or Vehicle(), world or World()
        self.planner = LCvxPlanner(self.veh, self.world.g, **planner_kw)
        self.cascade = CascadeController(self.veh, self.world)
        self.replan_dt = 1.0 / replan_hz
        self.kp, self.kd, self.handover = kp, kd, handover
        self.plans, self.plan_t, self.n_fail, self.n_solves = {}, {}, 0, 0
        self._retry = {}
        self.slack_nodes = []

    def reset(self, idx=None):
        if idx is None:
            self.plans, self.plan_t, self._retry = {}, {}, {}
        else:
            for i in idx:
                self.plans.pop(int(i), None); self.plan_t.pop(int(i), None)

    def _replan(self, i, r, v, m, rf, t):
        veh, g = self.veh, self.world.g
        old = self.plans.get(i)
        if old is None:
            a_max = self.planner.rho2 / m - g
            t_lo = max(2.0, 0.8 * abs(v[2]) / max(a_max, 1.0))
            t_hi = t_lo * 3.0 + 10.0
            sol = self.planner.plan(r, v, m, rf, t_lo, t_hi, iters=10)
        else:
            rem = max(old["tf"] - (t - self.plan_t[i]), 1.0)
            sol = self.planner.plan(r, v, m, rf, max(0.6 * rem, 0.8), 1.5 * rem + 2.0, iters=6)
        self.n_solves += 1
        if sol is None:
            self.n_fail += 1
            self.plans.pop(i, None); self.plan_t.pop(i, None)   # fall back to the cascade
            self._retry[i] = t
            return
        self.slack_nodes.append(sol["slack_nodes"])
        self.plans[i], self.plan_t[i] = sol, t

    def __call__(self, s):
        aT_c, ignite = self.cascade.guidance(s)
        aT = aT_c.clone()
        pos, vel, m = s["pos"].cpu().numpy(), s["vel"].cpu().numpy(), s["mass"].cpu().numpy()
        tgt, t = s["target"].cpu().numpy(), s["t"].cpu().numpy()
        lit = (s["lit"] | (s["ignite_timer"] >= 0)).cpu().numpy()
        out = aT.cpu().numpy()
        for i in range(pos.shape[0]):
            if not lit[i]:
                continue
            h = pos[i, 2] - tgt[i, 2]
            if h < self.handover:                    # final metres: hand over to the cascade
                continue
            if i in self.plans:
                due = (t[i] - self.plan_t[i]) >= self.replan_dt - 1e-6
            else:
                due = (t[i] - self._retry.get(i, -1e9)) >= self.replan_dt - 1e-6
            if due:
                self._replan(i, pos[i], vel[i], m[i], tgt[i], t[i])
            p = self.plans.get(i)
            if p is None:
                continue
            tau = t[i] - self.plan_t[i]
            k = min(int(tau / p["dt"]), self.planner.N - 1)
            frac = (tau - k * p["dt"]) / p["dt"]
            r_ref = p["r"][k] + frac * (p["r"][k + 1] - p["r"][k])
            v_ref = p["v"][k] + frac * (p["v"][k + 1] - p["v"][k])
            out[i] = p["u"][k] + self.kp * (r_ref - pos[i]) + self.kd * (v_ref - vel[i])
            out[i, 2] = max(out[i, 2], 0.1)
        aT = torch.as_tensor(out, device=aT_c.device, dtype=aT_c.dtype)
        h = (s["pos"][:, 2] - s["target"][:, 2]).clamp_min(0)
        aT = self.cascade.shape(aT, h, s["mass"])
        return self.cascade.act_from_thrust(s, aT, ignite)
