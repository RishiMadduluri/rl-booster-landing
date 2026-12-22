"""Learned flight planner: reinforcement learning over the settings of the classical controller.

A network ensemble learns Q(situation, settings) = P(this flight succeeds if these settings are held to the end) from
simulated flights. In flight the planner scores a few hundred candidate settings every half second and flies the best
one, so it re-plans as it learns more about the wind. This is rollout policy iteration: each round flies the current
planner up to a random moment, switches to perturbed settings, records whether it lands, and refits Q.
Everything it sees comes from the Kalman filter; nothing privileged. Zero settings = the tuned cascade.

Status (2026-12-21): a negative result, kept for the record. From a 65% start on landing_burn_sensed it settled at 57-59%
(3 seeds with search, 1 with the Actor), and on burn_catch it only returned to its 86% start. PPO (mode "sched") did better.
"""
from __future__ import annotations
import json, math, os, time
import torch
import torch.nn as nn
from .controllers import cascade_from_gains, _VEC_GAINS
from .env import BoosterEnv, LANDED, CAUGHT
from .estimator import StateEstimator

# (gain, kind, range): "x" multiplies by exp(range u), "+" adds range u; u in [-1, 1]
KNOBS = (("ign_frac", "+", 0.22), ("brake_frac", "+", 0.25), ("kv", "x", 0.5), ("tail_margin", "x", 0.7), ("h_tail", "x", 0.5),
         ("lat_lead", "+", 2.5), ("lat_div", "x", 0.6), ("vh_max", "x", 0.6), ("tau_v", "x", 0.6), ("tilt_per_m", "x", 0.7),
         ("a_lat_brake", "x", 0.8), ("h_null", "x", 0.8), ("tau_hold", "x", 0.8), ("tilt_max", "x", 0.6), ("glide_aoa_max", "+", 0.12),
         ("dist_ff", "+", 0.6))
AIM = 40.0                               # m, range of the aim-point shift (2 more settings), fading to 0 below 1 km
K = len(KNOBS) + 2
LIMITS = dict(ign_frac=(0.45, 1.05), brake_frac=(0.45, 0.95), lat_lead=(0.0, 8.0), glide_aoa_max=(0.0, 0.2), dist_ff=(0.0, 1.5))
N_FEAT = 25


class Q(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEAT + K, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class Actor(nn.Module):
    """Proposes settings directly (trained to maximise Q), so a decision costs one forward pass instead of a search."""

    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEAT, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, K))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, f):
        return torch.tanh(self.net(f))


class Planner:
    """Callable as act_fn(env). u holds the settings each environment is flying (aim shift in world axes)."""

    def __init__(self, env, gains, nets=None, every=10, cands=192, margin=0.01, kappa=0.5, seed=0, actor=None):
        self.actor = actor
        self.env, self.nets, self.every, self.cands, self.margin, self.kappa = env, nets, every, cands, margin, kappa
        self.base, self.fly = (cascade_from_gains(gains, env.veh, env.world) for _ in range(2))
        self.est, self.gen = StateEstimator(env), torch.Generator(device=env.device)
        self.wind = StateEstimator(env, wind=True)       # second filter, only for the wind estimate the network sees
        self.gen.manual_seed(seed)
        self.u, self.k = torch.zeros(env.n, K, device=env.device), 0

    def rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.env.device)

    def randn(self, *shape):
        return torch.randn(*shape, generator=self.gen, device=self.env.device)

    # ---- symmetric view: pad offset along +x, wind on the +y side
    def frame(self, s, w):
        r = (s["pos"] - s["target"])[:, :2]
        e = r / r.norm(dim=-1, keepdim=True).clamp_min(1e-3)
        side = torch.sign(e[:, 0] * w[:, 1] - e[:, 1] * w[:, 0]); side = torch.where(side == 0, torch.ones_like(side), side)
        return e, side

    @staticmethod
    def rot(v, fr):
        e, side = fr
        return torch.stack([v[..., 0] * e[..., 0] + v[..., 1] * e[..., 1], side * (e[..., 0] * v[..., 1] - e[..., 1] * v[..., 0])], -1)

    @staticmethod
    def unrot(v, fr):
        e, side = fr
        a, b = v[..., 0], side * v[..., 1]
        return torch.stack([a * e[..., 0] - b * e[..., 1], a * e[..., 1] + b * e[..., 0]], -1)

    def features(self, s, w):
        fr = self.frame(s, w); r, v = s["pos"] - s["target"], s["vel"]
        h, off = r[:, 2], r[:, :2].norm(dim=-1); zdot = torch.linalg.cross((s["R"] @ s["omega"].unsqueeze(-1)).squeeze(-1), s["R"][:, :, 2])   # mirrors properly, unlike omega
        vh, z = self.rot(v[:, :2], fr), self.rot(s["R"][:, :2, 2], fr)
        f = [h / 1500, torch.log(h.clamp_min(1.0)) / 4, off / 80, (off / 10).clamp(max=2), v[:, 2] / 120, (v[:, 2] / 15).clamp(-2, 2),
             s["lit"].float(), (s["ignite_timer"] >= 0).float(), s["thrust"] / s["mass"] / 15, s["mass"] / 27000, s["t"] / 15, s["dist"][:, 2],
             (h / (-v[:, 2]).clamp_min(2.0) / 10).clamp(max=3)]
        f = torch.cat([torch.stack(f, -1), vh / 10, vh.clamp(-2, 2), z * 8, self.rot(zdot[:, :2], fr) * 10,
                       self.rot(s["dist"][:, :2], fr), self.rot(w[:, :2], fr) / 8], -1)
        return f.float(), fr

    def canon(self, u, fr):
        return torch.cat([u[..., :-2], self.rot(u[..., -2:], fr)], -1)

    def world(self, u, fr):
        return torch.cat([u[..., :-2], self.unrot(u[..., -2:], fr)], -1)

    def q(self, f, uc):
        p = torch.stack([torch.sigmoid(n(torch.cat([f, uc], -1))) for n in self.nets])
        return p.mean(0) - self.kappa * p.std(0)

    @torch.no_grad()
    def plan(self, f, fr):
        """Two-stage random search over settings, starting from the current ones, the tuned ones and random ones."""
        n, m = f.shape[0], self.cands
        cur = self.canon(self.u, fr); best, val = cur, self.q(f, cur)
        val = val + self.margin                                        # change only for a real improvement
        if self.actor is not None:
            c = self.actor(f); q = self.q(f, c)
            return self.world(torch.where((q > val).unsqueeze(-1), c, best), fr)
        for stage, sd in ((0, 0.5), (1, 0.2), (2, 0.08)):
            c = best.unsqueeze(1) + sd * self.randn(n, m // 3, K)
            if stage == 0:
                c = torch.cat([c, 2 * self.rand(n, m // 6, K) - 1, 0.35 * self.randn(n, m // 6, K)], 1)
            c = c.clamp(-1, 1)
            q = self.q(f.unsqueeze(1).expand(-1, c.shape[1], -1), c)
            q, i = q.max(1); up = q > val
            best = torch.where(up.unsqueeze(-1), c[torch.arange(n, device=f.device), i], best); val = torch.where(up, q, val)
        return self.world(best, fr)

    def command(self, s, u):
        b, c = self.base, self.fly
        for i, (name, kind, rng) in enumerate(KNOBS):
            v = getattr(b, name) * torch.exp(rng * u[:, i]) if kind == "x" else getattr(b, name) + rng * u[:, i]
            if name in LIMITS:
                v = v.clamp(*LIMITS[name])
            setattr(c, name, v.unsqueeze(-1) if name in _VEC_GAINS else v)
        t = s["target"].clone(); fade = ((s["pos"][:, 2] - t[:, 2]) / 1000).clamp(0, 1).unsqueeze(-1)
        t[:, :2] += AIM * u[:, -2:] * fade
        return c({**s, "target": t})

    def sense(self):
        raw = self.env.state()
        return self.est(raw), self.wind(raw)["wind"]

    def __call__(self, env):
        if float(env.t.max()) < 0.5 * env.ctrl_dt:
            self.k = 0; self.u.zero_()
        s, w = self.sense()
        if self.nets is not None and self.k % self.every == 0:
            self.u = self.plan(*self.features(s, w))
        self.k += 1
        return self.command(s, self.u)


@torch.no_grad()
def collect(env, gains, nets, seed, t_switch=14.0, narrow=0.5, actor=None):
    """One batch of flights: fly the current planner, switch once to perturbed settings, keep them, record the outcome."""
    P = Planner(env, gains, nets, cands=96, margin=0.0, seed=seed, actor=actor); env.reset(); env.abort_climb = True
    n, dev = env.n, env.device
    ks = (P.rand(n) * t_switch / env.ctrl_dt / 10).long() * 10; ks = torch.where(P.rand(n) < 0.3, torch.zeros_like(ks), ks)
    F, U, M = [], [], []
    for k in range(1400):
        s, w = P.sense()
        if k % 10 == 0:
            f, fr = P.features(s, w)
            if nets is not None:
                P.u = torch.where((k <= ks).unsqueeze(-1), P.plan(f, fr), P.u)
            sw = (k == ks)
            pick, sd = P.rand(n, 1), torch.exp(P.rand(n, 1) * 2.7 - 3.0)      # perturbation size 0.05 .. 0.75
            new = torch.where(pick < narrow, P.u + sd * P.randn(n, K), torch.where(pick < narrow + 0.3, 0.4 * P.randn(n, K), 2 * P.rand(n, K) - 1))
            P.u = torch.where(sw.unsqueeze(-1), new.clamp(-1, 1), P.u)
            if k % 20 == 0:
                F.append(f); U.append(P.canon(P.u, fr)); M.append((k >= ks) & ~env.done)
        env.step(P.command(s, P.u), auto_reset=False)
        if k % 20 == 0 and env.done.all():
            break
    y = ((env.code == LANDED) | (env.code == CAUGHT)).float()
    m = torch.stack(M); T = m.shape[0]
    return torch.stack(F)[m], torch.stack(U)[m], y.expand(T, n)[m], y.mean().item()


def fit(nets, data, steps, bs=16384, lr=1e-3, seed=0):
    F, U, Y = data; n = F.shape[0]; dev = F.device; out = []
    for i, net in enumerate(nets):
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3); tot = torch.zeros((), device=dev)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.05)
        for t in range(steps):
            j = torch.randint(0, n, (bs,), device=dev)
            loss = nn.functional.binary_cross_entropy_with_logits(net(torch.cat([F[j], U[j]], -1)), Y[j])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            if t >= steps - 50: tot = tot + loss.detach() / 50
        out.append(round(tot.item(), 4))
    return out


def fit_actor(actor, nets, F, steps, bs=16384, lr=5e-4, kappa=0.5, stay=0.02):
    """Climb the pessimistic ensemble value (mean minus kappa std of the logits); `stay` pulls gently to the tuned gains."""
    for n in nets: n.requires_grad_(False)
    opt = torch.optim.Adam(actor.parameters(), lr=lr); tot = 0.0
    for t in range(steps):
        f = F[torch.randint(0, F.shape[0], (bs,), device=F.device)]; u = actor(f)
        z = torch.stack([torch.sigmoid(n(torch.cat([f, u], -1))) for n in nets])
        loss = -(z.mean(0) - kappa * z.std(0)).mean() + stay * (u ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot = loss.detach()
    for n in nets: n.requires_grad_(True)
    return round(-tot.item(), 4)


def save(path, nets, gains, task, info, actor=None):
    torch.save(dict(actor=actor.state_dict() if actor is not None else None, kind="planner", nets=[n.state_dict() for n in nets], gains=gains, task=task, info=info), path)


def load(path, env, **kw):
    ck = torch.load(path, map_location=env.device, weights_only=False); nets = []
    for sd in ck["nets"]:
        q = Q().to(env.device); q.load_state_dict(sd); nets.append(q)
    if ck.get("actor") is not None:
        kw["actor"] = Actor().to(env.device); kw["actor"].load_state_dict(ck["actor"])
    return Planner(env, ck["gains"], nets, **kw)


@torch.no_grad()
def success(env, act):
    env.reset(); env.abort_climb = True
    for k in range(1400):
        env.step(act(env), auto_reset=False)
        if k % 20 == 0 and env.done.all():
            break
    return ((env.code == LANDED) | (env.code == CAUGHT)).float().mean().item()
