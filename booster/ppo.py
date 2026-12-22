"""PPO for the batched booster env (PyTorch, CPU or CUDA).

Three modes:
  flat     : the policy outputs the whole 7-D action
  residual : action = clip(base(s) + beta * policy(s)), base = CascadeController
             (Johannink et al. 2019 residual RL; Kumar & Dubey 2612.06528 used it for a tower catch)
  guided   : the policy steers at the guidance level (4-D): corrections to the thrust-acceleration
             vector, a glide angle while the engine is off, and the ignition point. The cascade's
             attitude loop turns that into gimbal / fin / RCS commands. The critic (training only)
             also sees wind, true vehicle parameters and the noise-free state.
  sched    : gain scheduling with action chunking. Once per `chunk` control steps (1 s) the policy adjusts the
             tuned cascade's settings (ignition point, braking, lateral gains, wind correction). Zero action is
             exactly the tuned cascade, and exploration noise is held for a whole chunk instead of shaking the stage.

Everything stays on one device: env tensors, rollouts, and the networks, so a 2070 Super can
run ~4k envs at once. Observation normalisation (running mean/std) and per-env return scaling
are included because the raw scales differ by orders of magnitude.
"""
from __future__ import annotations
import math, time, json, os
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn

from .env import BoosterEnv, LANDED, CAUGHT
from .controllers import CascadeController, cascade_from_gains, _VEC_GAINS
from .estimator import StateEstimator
from .vehicles import get_vehicle


@dataclass
class PPOConfig:
    task: str = "drop"
    vehicle: str = "default"      # booster/vehicles.py preset: default, falcon9_b5, superheavy_b2
    mode: str = "residual"        # "flat", "residual", "guided" or "sched"
    beta: float = 0.5             # residual scale
    n_envs: int = 256
    n_steps: int = 64             # rollout length per env (x 0.05 s)
    total_steps: int = 5_000_000  # env control steps
    epochs: int = 5
    minibatches: int = 8
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 256
    init_log_std: float = -1.0
    seed: int = 0
    device: str = "cpu"
    out: str = "runs/ppo"
    log_every: int = 5
    init_from: str = ""           # warm-start checkpoint (curriculum)
    target_kl: float = 0.0        # > 0: adapt the learning rate to this KL
    estimator: bool = False       # guided: base and policy fly on the Kalman filter's state, not the raw sensors
    wind: bool = False            # with estimator: also estimate the wind (for the airflow-aware cascade, gain aero=1)
    gains: str = ""               # guided: JSON of tuned cascade gains for the base (kept in the checkpoint)
    std_floor: float = 0.0        # guided: keep exploration above this fraction of its initial std
    chunk: int = 20               # sched: control steps per decision (20 = 1 s)
    wide: bool = False            # sched: more settings and larger ranges (SCHED_WIDE)
    guide_std: float = 1.0        # guided: multiplies the initial exploration std
    shaping: float = 1.0          # weight of the potential-based shaping reward
    critic_warmup: int = 0        # updates that train only the critic, so a good base is not wrecked by a blind critic
    max_lr: float = 1e-3          # ceiling for the KL-adaptive learning rate
    save_secs: float = 120.0      # checkpoint period (shared filesystem: not every update)
    eval_every: int = 0           # updates between greedy validation runs (0: off); keeps best.pt
    eval_envs: int = 1024
    resume: bool = True           # continue from out/state.pt if it exists (preemptible clusters)


class RunningMeanStd:
    def __init__(self, shape, device):
        self.mean = torch.zeros(shape, device=device)
        self.var = torch.ones(shape, device=device)
        self.count = 1e-4

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot

    def norm(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-10, 10)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d):
        self.mean, self.var, self.count = d["mean"], d["var"], d["count"]


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256, init_log_std=-1.0, extra_obs=0, priv=0):
        super().__init__()
        self.n_actor = obs_dim + extra_obs           # the critic may see `priv` more inputs
        def mlp(out, gain, extra=0):
            m = nn.Sequential(nn.Linear(self.n_actor + extra, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                              nn.Linear(hidden, out))
            for l in m:
                if isinstance(l, nn.Linear):
                    nn.init.orthogonal_(l.weight, math.sqrt(2)); nn.init.zeros_(l.bias)
            nn.init.orthogonal_(m[-1].weight, gain)
            return m
        self.pi = mlp(act_dim, 0.01)
        self.v = mlp(1, 1.0, priv)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def dist(self, x):
        return torch.distributions.Normal(self.pi(x[:, :self.n_actor]), self.log_std.exp().expand(x.shape[0], -1))

    def value(self, x):
        return self.v(x).squeeze(-1)


GUIDE_LOG_STD = (-2.3, -1.5, -1.5, -2.5)
# sched mode: (gain, range); the gain is multiplied by exp(range * a), except the additive ones below
SCHED = (("kv", 0.5), ("tau_v", 0.5), ("tau_hold", 0.7), ("h_null", 0.7), ("a_lat_brake", 0.5), ("tail_margin", 0.6),
         ("brake_frac", 0.25), ("tilt_per_m", 0.5))
SCHED_AERO = SCHED + (("tilt_max", 0.5), ("vh_max", 0.5))     # airflow-aware base: also how far to lean and how fast to divert
SCHED_WIDE = (("kv", 0.6), ("tau_v", 0.7), ("tau_hold", 0.9), ("h_null", 0.9), ("a_lat_brake", 0.9), ("tail_margin", 0.8), ("tilt_max", 0.6),
              ("vh_max", 0.7), ("lat_div", 0.6), ("glide_aoa_max", 1.5), ("brake_frac", 0.4), ("tilt_per_m", 0.8))
N_SCHED = len(SCHED) + 4               # + ignition point (0.15), wind correction (0.6), lateral push x and y (0.8 m/s^2)
SCHED_LOG_STD = -1.4
TAUS = (0.3, 1.0, 3.0)                 # s, filter time constants for the guided features
N_GUIDE = 12 + 5 + 2 + 4 + 6 * len(TAUS)
N_PRIV = 2 + 8 + 2 + 3 + 3 + 1


@torch.no_grad()
def validate(cfg, agent, seed):
    """Greedy success rate on states used neither for training (seed) nor for the final table (12345)."""
    from .evaluate import run_episodes
    env = BoosterEnv(cfg.eval_envs, cfg.task, device=cfg.device, seed=seed, vehicle=get_vehicle(cfg.vehicle))
    res, _ = run_episodes(env, lambda e: agent(e))
    return float(((res["code"] == LANDED) | (res["code"] == CAUGHT)).mean())


class Agent:
    """Policy + normaliser + (optional) residual base. Callable as act_fn(env) for evaluation."""

    def __init__(self, cfg: PPOConfig, env: BoosterEnv):
        self.cfg = cfg
        self.device = env.device
        self.sched = cfg.mode == "sched"
        self.knobs, self.push, self.ign_rng = (SCHED_WIDE, 1.5, 0.22) if cfg.wide else (SCHED, 0.8, 0.15)
        self.guided = cfg.mode in ("guided", "sched")       # both use the guidance-level features and critic
        self.base = CascadeController(env.veh, env.world) if cfg.mode in ("residual", "guided", "sched") else None
        extra, priv, self.act_dim = (env.act_dim if self.base else 0), 0, env.act_dim   # residual also sees the base action
        if self.guided:
            extra, priv, self.act_dim = N_GUIDE + 3 * cfg.estimator + 2 * cfg.wind, N_PRIV, 4
            g = json.loads(cfg.gains) if cfg.gains else {}
            self.base = cascade_from_gains(g, env.veh, env.world)
            if self.sched:
                if self.base.aero > 0:
                    self.knobs, self.push = SCHED_AERO, 2.0
                self.act_dim, self.fly = len(self.knobs) + 4, cascade_from_gains(g, env.veh, env.world)
            self.wide = CascadeController(env.veh, env.world, tilt_per_m=max(0.15, self.base.tilt_per_m),
                                          tilt_max=max(math.radians(20), self.base.tilt_max))
        self.net = ActorCritic(env.obs_dim, self.act_dim, cfg.hidden, cfg.init_log_std, extra, priv).to(self.device)
        self.rms = RunningMeanStd(env.obs_dim + extra + priv, self.device)
        if self.guided:
            # Explore gently. The throttle floor (40%) clips noise on one side, so large noise raises the mean
            # thrust, the stage stops above the deck and climbs away (87% of episodes at std 0.37). Ignition
            # fires on the first crossing and cannot be undone, so noise there means lighting early.
            with torch.no_grad():
                self.net.log_std.copy_(torch.tensor(self.log_std0()) + math.log(cfg.guide_std))

    def log_std0(self):
        return (SCHED_LOG_STD,) * self.act_dim if self.sched else GUIDE_LOG_STD

    # ---- sched mode
    def _sched_action(self, raw, ctx):
        env, s, _, h = ctx
        raw = raw.clamp(-1, 1).to(env.dtype)
        b, c, k = self.base, self.fly, len(self.knobs)
        for i, (name, rng) in enumerate(self.knobs):
            v = getattr(b, name) * torch.exp(rng * raw[:, i])
            setattr(c, name, v.unsqueeze(-1) if name in _VEC_GAINS else v)
        d = s.get("dist", torch.zeros_like(s["pos"]))
        ff = (b.dist_ff + 0.6 * raw[:, k + 1:k + 2]).clamp(0, 1.5)
        c.dist_ff, c.ign_frac = 1.0, (b.ign_frac + self.ign_rng * raw[:, k]).clamp(0.45, 1.1)
        push = self.push * raw[:, k + 2:k + 4]
        if b.aero > 0:
            c.dist_ff, s = ff, {**s, "dist": d, "ah_bias": push}
        else:
            s = {**s, "dist": torch.cat([ff * d[:, :2] - push, d[:, 2:]], -1)}
        aT, ign = c.guidance(s)
        env._filt["a"] = torch.where(s["lit"].unsqueeze(-1), aT, torch.zeros_like(aT))
        return c.act_from_thrust(s, aT, ign)

    def macro_step(self, env, raw, ctx):
        """Fly one chunk with the settings held. Envs that end inside it stay frozen until the chunk is over."""
        rew = torch.zeros(env.n, device=env.device, dtype=env.dtype)
        done = torch.zeros(env.n, dtype=torch.bool, device=env.device)
        for i in range(self.cfg.chunk):
            obs, r, d, info = env.step(self._sched_action(raw, ctx), auto_reset=False)
            rew, done = rew + r, done | d
            if i < self.cfg.chunk - 1:
                ctx = self._guided_features(env, obs)[1]
        if done.any():
            obs = env.reset(done)
        return obs, rew, done, info

    # ---- guided mode
    def _guided_features(self, env, obs):
        """Call exactly once per control step: it also advances small low-pass filters kept on env."""
        s = env.state()
        if self.cfg.estimator:
            if getattr(env, "_est", None) is None:
                env._est = StateEstimator(env, wind=self.cfg.wind)
            s = env._est(s)
        c = self.base
        aT, ign = c.guidance(s)
        r, v = s["pos"] - s["target"], s["vel"]
        dt = env.ctrl_dt
        new = (env.t < 0.5 * dt).unsqueeze(-1)
        f = getattr(env, "_filt", None)
        if f is None:
            f = env._filt = {"r": r.clone(), "a": torch.zeros_like(r), "v": [v.clone() for _ in TAUS],
                             "c": [torch.zeros_like(v) for _ in TAUS], "raw": torch.zeros(env.n, 4, device=env.device, dtype=env.dtype)}
        z = torch.zeros_like(v)
        f["raw"] = torch.where(new, torch.zeros_like(f["raw"]), f["raw"])
        f["a"] = torch.where(new, z, f["a"])
        f["r"] = torch.where(new, r, 0.95 * (f["r"] + v * dt) + 0.05 * r)      # position smoothed with velocity
        est = []
        for i, tau in enumerate(TAUS):    # measured minus commanded acceleration: shows wind, mass and thrust errors
            k = dt / tau
            f["v"][i] = torch.where(new, v, f["v"][i] + k * (v - f["v"][i]))
            f["c"][i] = torch.where(new, z, f["c"][i] + k * (f["a"] - f["c"][i]))
            est += [(v - f["v"][i]) / tau / 10.0, f["c"][i] / 10.0]
        h = c.foot_height(s)
        vdown = (-v[:, 2]).clamp_min(1.0)
        g = torch.cat([aT / 10.0, f["r"].clamp(-20, 20) / 20.0, f["r"].clamp(-4, 4) / 4.0, v.clamp(-8, 8) / 8.0,
                       torch.stack([h.clamp(max=30) / 30.0, h.clamp(max=300) / 300.0, (h / vdown).clamp(max=20) / 20.0,
                                    ign.to(env.dtype), (s["ignite_timer"] >= 0).to(env.dtype)], -1),
                       v[:, :2] * (h / vdown).clamp(max=20).unsqueeze(-1) / 100.0, f["raw"]] + est, -1)
        if self.cfg.estimator:
            g = torch.cat([g, s["dist"] / 2.0], -1)
        if self.cfg.wind:
            g = torch.cat([g, s["wind"][:, :2] / 10.0], -1)
        t, p, V = env.true_state(), env.p, env.veh
        rt = t["pos"] - t["target"]
        rel = [p["dry_mass"] / V.dry_mass, p["thrust_max"] / V.thrust_max, p["isp"] / V.isp,
               p["throttle_tau"] / V.throttle_tau, p["cd_axial"] / V.cd_axial, p["cd_normal"] / V.cd_normal,
               p["fin_cl_max"] / V.fin_cl_max, p["l_cp"] / V.l_cp]
        priv = torch.cat([t["wind"][:, :2] / 10.0, (torch.stack(rel, -1) - 1) * 5.0,
                          p["gimbal_bias_x"].unsqueeze(-1) * 100, p["gimbal_bias_y"].unsqueeze(-1) * 100,
                          rt.clamp(-20, 20) / 20.0, t["vel"].clamp(-8, 8) / 8.0, env.t.unsqueeze(-1) / 30.0], -1)
        return torch.cat([obs, g, priv], -1), (env, s, aT, h)

    def _guided_action(self, raw, ctx):
        env, s, aT, h = ctx
        raw = raw.clamp(-1, 1).to(env.dtype)
        d = torch.cat([5.0 * raw[:, 1:3], 6.0 * raw[:, :1]], -1)
        aT = self.wide.shape(aT + d, h, s["mass"])
        ign = self.base.ignition(h, s["vel"][:, 2], s["mass"], self.base.ign_frac + 0.2 * raw[:, 3])
        env._filt["raw"] = raw
        env._filt["a"] = torch.where(s["lit"].unsqueeze(-1), aT, torch.zeros_like(aT))
        return self.base.act_from_thrust(s, aT, ign, coast_tilt=0.15 * raw[:, 1:3])

    def features(self, env, obs):
        if self.guided:
            return self._guided_features(env, obs)
        if self.base is None:
            return obs, None
        a_base = self.base(env.state())
        return torch.cat([obs, a_base], -1), a_base

    def to_env_action(self, raw, a_base):
        if self.sched:
            return self._sched_action(raw, a_base)
        if self.guided:
            return self._guided_action(raw, a_base)
        if self.base is None:
            return raw.clamp(-1, 1)
        return (a_base + self.cfg.beta * raw.clamp(-1, 1)).clamp(-1, 1)

    @torch.no_grad()
    def __call__(self, env, deterministic=True):
        x, a_base = self.features(env, env.observe())
        x = self.rms.norm(x.float())       # the MuJoCo backend runs in float64
        d = self.net.dist(x)
        raw = d.mean if deterministic else d.sample()
        if self.sched:                     # hold each decision for a chunk (all envs start together here)
            k = 0 if float(env.t.max()) < 0.5 * env.ctrl_dt else env._k + 1
            env._k = k
            if k % self.cfg.chunk == 0:
                env._hold = raw
            raw = env._hold
        return self.to_env_action(raw.to(env.dtype), a_base)

    def save(self, path):
        torch.save({"net": self.net.state_dict(), "rms": self.rms.state_dict(), "cfg": asdict(self.cfg)}, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ck["net"]); self.rms.load_state_dict(ck["rms"])


def train(cfg: PPOConfig):
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.out, exist_ok=True)
    env = BoosterEnv(cfg.n_envs, cfg.task, device=cfg.device, seed=cfg.seed, vehicle=get_vehicle(cfg.vehicle))
    env.shaping_gamma = 1.0 if cfg.mode in ("guided", "sched") else 0.99    # 1.0: no per-step bonus for loitering
    env.abort_climb = cfg.mode in ("guided", "sched")
    env.shaping_scale = cfg.shaping
    agent = Agent(cfg, env)
    if cfg.init_from:
        agent.load(cfg.init_from)
    net, rms = agent.net, agent.rms
    std_min = torch.tensor(agent.log_std0() if agent.guided else GUIDE_LOG_STD, device=env.device) + math.log(cfg.guide_std * (cfg.std_floor or 1.0))
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
    N, T, dev = cfg.n_envs, cfg.n_steps, env.device
    fdim = rms.mean.shape[0]
    buf = {k: torch.zeros(T, N, *s, device=dev) for k, s in
           [("x", (fdim,)), ("raw", (agent.act_dim,)), ("logp", ()), ("rew", ()), ("done", ()), ("val", ())]}
    ret_rms = RunningMeanStd((), dev)
    ret_acc = torch.zeros(N, device=dev)
    obs = env.reset()
    n_updates = cfg.total_steps // (N * T)
    log = []
    start, lr, best = 1, cfg.lr, -1.0
    state_path = os.path.join(cfg.out, "state.pt")
    if cfg.resume and os.path.exists(state_path):     # Slurm requeue after preemption lands here
        st = torch.load(state_path, map_location=dev, weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); rms.load_state_dict(st["rms"])
        ret_rms.load_state_dict(st["ret_rms"]); log = st["log"]; start = st["update"] + 1
        lr, best = st.get("lr", lr), st.get("best", best); torch.manual_seed(cfg.seed * 1000 + start)
        env.gen.manual_seed(cfg.seed + 1_000_003 * start)      # fresh episodes, not a replay of the first ones
        obs = env.reset()
        print(f"resumed from update {st['update']}", flush=True)
    ep_all = []
    ep_codes, ep_ret = [], torch.zeros(N, device=dev)
    ep_returns, n_ep = [], 0
    t0 = t_save = time.time()
    x, a_base = None, None
    if cfg.eval_every and start == 1:      # guided starts out as (almost) the cascade: this must match its score
        best = validate(cfg, agent, 900_000 + cfg.seed); agent.save(os.path.join(cfg.out, "best.pt"))
        print(json.dumps({"update": 0, "val": best}), flush=True)
    for upd in range(start, n_updates + 1):
        frac = 1.0 - (upd - 1) / n_updates
        for g in opt.param_groups:
            g["lr"] = (lr if cfg.target_kl > 0 else cfg.lr) * frac
        with torch.no_grad():
            for t in range(T):
                if x is None:
                    x, a_base = agent.features(env, obs)
                rms.update(x)
                xn = rms.norm(x)
                d = net.dist(xn)
                raw = d.sample()
                buf["x"][t], buf["raw"][t] = xn, raw
                buf["logp"][t] = d.log_prob(raw).sum(-1)
                buf["val"][t] = net.value(xn)
                if agent.sched:
                    obs, rew, done, info = agent.macro_step(env, raw, a_base)
                else:
                    obs, rew, done, info = env.step(agent.to_env_action(raw, a_base))
                x, a_base = agent.features(env, obs)      # once per step (guided mode keeps filters)
                # return-based reward scaling
                ret_acc = ret_acc * cfg.gamma + rew
                ret_rms.update(ret_acc)
                ret_acc = torch.where(done, torch.zeros_like(ret_acc), ret_acc)
                buf["rew"][t] = rew / torch.sqrt(ret_rms.var + 1e-8)
                buf["done"][t] = done.float()
                ep_ret += rew
                if done.any():
                    ep_codes += info["code"][done].tolist()
                    ep_returns += ep_ret[done].tolist()
                    ep_ret[done] = 0
            v_last = net.value(rms.norm(x))
            n_ep += len(ep_codes); ep_all = (ep_all + ep_codes)[-5000:]; ep_codes = []; ep_returns = ep_returns[-5000:]
            adv = torch.zeros(T, N, device=dev)
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv = v_last if t == T - 1 else buf["val"][t + 1]
                nonterm = 1.0 - buf["done"][t]
                delta = buf["rew"][t] + cfg.gamma * nv * nonterm - buf["val"][t]
                gae = delta + cfg.gamma * cfg.lam * nonterm * gae
                adv[t] = gae
            rets = adv + buf["val"]
        # PPO update
        B = T * N
        flat = {k: v.reshape(B, *v.shape[2:]) for k, v in buf.items()}
        fadv, fret = adv.reshape(B), rets.reshape(B)
        mb = B // cfg.minibatches
        kl_sum, kl_n = 0.0, 0
        warm = upd <= cfg.critic_warmup
        for _ in range(cfg.epochs):
            perm = torch.randperm(B, device=dev)
            for i in range(cfg.minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                d = net.dist(flat["x"][idx])
                logp = d.log_prob(flat["raw"][idx]).sum(-1)
                ratio = (logp - flat["logp"][idx]).exp()
                with torch.no_grad():
                    kl_sum = kl_sum + (ratio - 1 - ratio.log()).mean(); kl_n += 1
                a = fadv[idx]; a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
                vl = 0.5 * (net.value(flat["x"][idx]) - fret[idx]).pow(2).mean()
                ent = d.entropy().sum(-1).mean()
                # warm-up: no actor term, so the actor gets no gradient (None) and Adam skips it
                loss = cfg.vf_coef * vl if warm else pg + cfg.vf_coef * vl - cfg.ent_coef * ent
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                opt.step()
                if agent.guided and cfg.std_floor > 0:
                    with torch.no_grad():
                        net.log_std.copy_(torch.maximum(net.log_std, std_min))
        kl = float(kl_sum) / kl_n
        if cfg.target_kl > 0 and not warm:
            lr = max(lr / 1.3, 2e-5) if kl > 1.5 * cfg.target_kl else (min(lr * 1.1, cfg.max_lr) if kl < cfg.target_kl / 1.5 else lr)
        val = None
        if cfg.eval_every and (upd % cfg.eval_every == 0 or upd == n_updates):
            val = validate(cfg, agent, 900_000 + cfg.seed)
            if val > best:
                best = val; agent.save(os.path.join(cfg.out, "best.pt"))
        if upd % cfg.log_every == 0 or upd == n_updates or val is not None:
            steps = upd * B
            t_el = time.time() - t0
            recent = ep_all
            succ = sum(c in (LANDED, CAUGHT) for c in recent) / max(len(recent), 1)
            row = {"update": upd, "steps": steps * (cfg.chunk if agent.sched else 1), "episodes": n_ep, "success_recent": succ,
                   "return_recent": sum(ep_returns[-1000:]) / max(len(ep_returns[-1000:]), 1),
                   "kl": kl, "lr": opt.param_groups[0]["lr"], "val": val,
                   "std": net.log_std.exp().mean().item(), "sps": (upd - start + 1) * B / max(t_el, 1e-6)}
            log.append(row)
            print(json.dumps(row), flush=True)
        if time.time() - t_save > cfg.save_secs or upd == n_updates:
            t_save = time.time()
            agent.save(os.path.join(cfg.out, "last.pt"))
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "rms": rms.state_dict(),
                        "ret_rms": ret_rms.state_dict(), "log": log, "update": upd, "lr": lr, "best": best}, state_path + ".tmp")
            os.replace(state_path + ".tmp", state_path)
    agent.save(os.path.join(cfg.out, "last.pt"))
    with open(os.path.join(cfg.out, "log.json"), "w") as f:
        json.dump({"cfg": asdict(cfg), "log": log}, f, indent=1)
    return agent
