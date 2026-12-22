"""PPO for the batched booster env (PyTorch, CPU or CUDA), with action chunking, a gains mode,
behaviour-cloning warm start and a reverse curriculum.

Kept beside ppo.py, which trained the final models (its "sched" mode is the later version of "gains" here).
scripts/train.py uses this file with --chunked, and booster.policies.load_agent picks the right one for a checkpoint.

Two modes:
  flat     : the policy outputs the whole 7-D action
  residual : action = clip(base(s) + beta * policy(s)), base = CascadeController
             (Johannink et al. 2019 residual RL; Kumar & Dubey 2612.06528 used it for a tower catch)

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
from .controllers import CascadeController, cascade_from_gains


@dataclass
class PPOConfig:
    task: str = "drop"
    mode: str = "residual"        # "flat", "residual" (base + beta*pi) or "gains" (pi sets the cascade's knobs)
    beta: float = 0.5             # residual scale
    chunk: int = 1                # action chunking: one decision = `chunk` control steps (0.05 s each)
    n_envs: int = 256
    n_steps: int = 64             # decisions per env per rollout
    total_steps: int = 5_000_000  # env control steps
    epochs: int = 5
    minibatches: int = 8
    lr: float = 3e-4
    gamma: float = 0.99           # per control step; per decision it is gamma**chunk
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
    resume: bool = True           # continue from out/state.pt if it exists (preemptible clusters)
    vehicle: str = "default"      # booster/vehicles.py preset: default, falcon9_b5, superheavy_b2
    base_gains: str = ""          # key in booster/tuned_gains.json for the residual/gains base controller (default: hand-tuned)
    bc_episodes: int = 0          # behaviour-cloning warm start from the cascade (flat mode), with DAgger rounds
    bc_rounds: int = 2
    curriculum: bool = False      # reverse curriculum: start close to the deck, widen as success climbs
    curriculum_start: float = 0.15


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
    def __init__(self, obs_dim, act_dim, hidden=256, init_log_std=-1.0, extra_obs=0):
        super().__init__()
        def mlp(out, gain):
            m = nn.Sequential(nn.Linear(obs_dim + extra_obs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                              nn.Linear(hidden, out))
            for l in m:
                if isinstance(l, nn.Linear):
                    nn.init.orthogonal_(l.weight, math.sqrt(2)); nn.init.zeros_(l.bias)
            nn.init.orthogonal_(m[-1].weight, gain)
            return m
        self.pi = mlp(act_dim, 0.01)
        self.v = mlp(1, 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def dist(self, x):
        return torch.distributions.Normal(self.pi(x), self.log_std.exp().expand(x.shape[0], -1))

    def value(self, x):
        return self.v(x).squeeze(-1)


# knobs the "gains" policy sets on the cascade, (low, high, shape-in-the-controller)
GAIN_KNOBS = {"brake_frac": (0.55, 0.88, 1), "ign_frac": (0.62, 0.92, 1), "tilt_per_m": (0.03, 0.22, 1),
              "tail_margin": (0.6, 3.0, 1), "h_null": (40.0, 220.0, 1), "lat_div": (2.0, 7.0, 1),
              "tau_v": (0.8, 3.5, 2), "a_lat_brake": (0.2, 1.6, 2)}


class Agent:
    """Policy + normaliser + optional base controller. Callable as act_fn(env) for evaluation
    (it keeps its own chunk counter, so evaluation episodes must start together, as run_episodes does)."""

    def __init__(self, cfg: PPOConfig, env: BoosterEnv):
        self.cfg = cfg
        self.device = env.device
        self.K = max(1, cfg.chunk)
        self.base = make_base(cfg, env) if cfg.mode in ("residual", "gains") else None
        extra = env.act_dim if cfg.mode == "residual" else 0      # residual policy also sees the base action
        out = len(GAIN_KNOBS) if cfg.mode == "gains" else env.act_dim * self.K
        self.out_dim = out
        self.net = ActorCritic(env.obs_dim, out, cfg.hidden, cfg.init_log_std, extra).to(self.device)
        self.rms = RunningMeanStd(env.obs_dim + extra, self.device)
        self._raw, self._k = None, 0
        self.act_dim = env.act_dim

    def features(self, env, obs):
        if self.cfg.mode != "residual":
            return obs, None
        a_base = self.base(env.state())
        return torch.cat([obs, a_base], -1), a_base

    def set_gains(self, raw):
        u = (raw.clamp(-1, 1) + 1) / 2
        for i, (k, (lo, hi, dim)) in enumerate(GAIN_KNOBS.items()):
            v = lo + (hi - lo) * u[:, i]
            setattr(self.base, k, v.unsqueeze(-1) if dim == 2 else v)

    def env_action(self, env, raw, j, a_base=None):
        """Action for sub-step j of the current chunk."""
        m = self.cfg.mode
        if m == "gains":
            if j == 0:
                self.set_gains(raw)
            return self.base(env.state())
        a = raw.view(raw.shape[0], self.K, self.act_dim)[:, j]
        if m == "flat":
            return a.clamp(-1, 1)
        if a_base is None:
            a_base = self.base(env.state())
        return (a_base + self.cfg.beta * a.clamp(-1, 1)).clamp(-1, 1)

    @torch.no_grad()
    def __call__(self, env, deterministic=True):
        if self._raw is None or self._k % self.K == 0 or self._raw.shape[0] != env.n:
            x, _ = self.features(env, env.observe())
            d = self.net.dist(self.rms.norm(x.float()))           # the MuJoCo backend runs in float64
            self._raw = (d.mean if deterministic else d.sample()).to(env.dtype)
            self._k = 0
        a = self.env_action(env, self._raw, self._k)
        self._k += 1
        return a

    def reset_chunk(self):
        self._raw, self._k = None, 0

    def save(self, path):
        torch.save({"net": self.net.state_dict(), "rms": self.rms.state_dict(), "cfg": asdict(self.cfg)}, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ck["net"]); self.rms.load_state_dict(ck["rms"])


def make_base(cfg, env):
    """Base controller for residual/gains RL: the cascade, with search-tuned gains if cfg.base_gains names them."""
    if cfg.base_gains:
        here = os.path.dirname(os.path.abspath(__file__))
        return cascade_from_gains(json.load(open(os.path.join(here, "tuned_gains.json")))[cfg.base_gains]["params"], env.veh, env.world)
    return CascadeController(env.veh, env.world)


def bc_pretrain(agent: Agent, env: BoosterEnv, cfg: PPOConfig):
    """Demo-seeded RL: clone the cascade (flat mode), then DAgger rounds where the student flies and the
    cascade labels the states it visits. Only the actor mean and the obs normaliser are trained."""
    teacher = CascadeController(env.veh, env.world)
    X, Y = [], []
    opt = torch.optim.Adam(agent.net.pi.parameters(), lr=1e-3)
    for rnd in range(cfg.bc_rounds + 1):
        obs = env.reset(); n_ep = 0
        while n_ep < cfg.bc_episodes:
            a_t = teacher(env.state())
            X.append(obs.clone()); Y.append(a_t.repeat(1, agent.K))
            agent.rms.update(obs)
            if rnd == 0:
                a = a_t
            else:
                with torch.no_grad():
                    a = agent.net.pi(agent.rms.norm(obs))[:, :env.act_dim].clamp(-1, 1)
            obs, _, done, _ = env.step(a)
            n_ep += int(done.sum())
        Xa, Ya = torch.cat(X), torch.cat(Y)
        for it in range(1500):
            idx = torch.randint(0, Xa.shape[0], (4096,), device=Xa.device)
            loss = (agent.net.pi(agent.rms.norm(Xa[idx])) - Ya[idx]).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        print(json.dumps({"bc_round": rnd, "samples": int(Xa.shape[0]), "loss": float(loss)}), flush=True)


def train(cfg: PPOConfig):
    from dataclasses import replace as dc_replace
    from .params import get_task
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.out, exist_ok=True)
    base_task = get_task(cfg.task)
    from .vehicles import get_vehicle
    env = BoosterEnv(cfg.n_envs, base_task, device=cfg.device, seed=cfg.seed, vehicle=get_vehicle(cfg.vehicle))
    agent = Agent(cfg, env)
    if cfg.init_from:
        agent.load(cfg.init_from)
    level = cfg.curriculum_start if cfg.curriculum else 1.0

    def apply_level(c):
        lo, hi = base_task.alt; vlo, vhi = base_task.vz; sq = math.sqrt(c)
        env.task = dc_replace(base_task, alt=(lo * c, hi * c), vz=(vlo * sq, vhi * sq),
                              horiz_offset=base_task.horiz_offset * c, horiz_vel=base_task.horiz_vel * sq)
    if cfg.curriculum:
        apply_level(level)
    net, rms = agent.net, agent.rms
    N, T, dev, K = cfg.n_envs, cfg.n_steps, env.device, agent.K
    if cfg.bc_episodes and not cfg.init_from and cfg.mode == "flat":
        bc_pretrain(agent, env, cfg)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
    fdim = rms.mean.shape[0]
    buf = {k: torch.zeros(T, N, *s, device=dev) for k, s in
           [("x", (fdim,)), ("raw", (agent.out_dim,)), ("logp", ()), ("rew", ()), ("done", ()), ("val", ())]}
    ret_rms = RunningMeanStd((), dev)
    ret_acc = torch.zeros(N, device=dev)
    gK = cfg.gamma ** K
    obs = env.reset()
    n_updates = cfg.total_steps // (N * T * K)
    log = []
    start = 1
    state_path = os.path.join(cfg.out, "state.pt")
    if cfg.resume and os.path.exists(state_path):     # Slurm requeue after preemption lands here
        st = torch.load(state_path, map_location=dev, weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); rms.load_state_dict(st["rms"])
        ret_rms.load_state_dict(st["ret_rms"]); log = st["log"]; start = st["update"] + 1
        level = st.get("level", level)
        if cfg.curriculum:
            apply_level(level)
        print(f"resumed from update {st['update']}", flush=True)
    ep_codes, ep_ret, ep_returns = [], torch.zeros(N, device=dev), []
    t0 = time.time()
    for upd in range(start, n_updates + 1):
        frac = 1.0 - (upd - 1) / n_updates
        for g in opt.param_groups:
            g["lr"] = cfg.lr * frac
        with torch.no_grad():
            for t in range(T):
                x, a_base = agent.features(env, obs)
                rms.update(x)
                xn = rms.norm(x)
                d = net.dist(xn)
                raw = d.sample()
                buf["x"][t], buf["raw"][t] = xn, raw
                buf["logp"][t] = d.log_prob(raw).sum(-1)
                buf["val"][t] = net.value(xn)
                r_sum = torch.zeros(N, device=dev); alive = torch.ones(N, dtype=torch.bool, device=dev)
                ended = torch.zeros(N, dtype=torch.bool, device=dev)
                for j in range(K):          # execute the chunk; rewards after an episode ends are dropped
                    a = agent.env_action(env, raw, j, a_base if j == 0 else None)
                    obs, rew, done, info = env.step(a)
                    r_sum += alive.float() * (cfg.gamma ** j) * rew
                    ep_ret += alive.float() * rew
                    new_done = done & alive
                    if new_done.any():
                        ep_codes += info["code"][new_done].tolist()
                        ep_returns += ep_ret[new_done].tolist()
                        ep_ret[new_done] = 0
                    ended |= new_done
                    alive &= ~done
                ret_acc = ret_acc * gK + r_sum
                ret_rms.update(ret_acc)
                ret_acc = torch.where(ended, torch.zeros_like(ret_acc), ret_acc)
                buf["rew"][t] = r_sum / torch.sqrt(ret_rms.var + 1e-8)
                buf["done"][t] = ended.float()
            x_last, _ = agent.features(env, obs)
            v_last = net.value(rms.norm(x_last))
            adv = torch.zeros(T, N, device=dev)
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv = v_last if t == T - 1 else buf["val"][t + 1]
                nonterm = 1.0 - buf["done"][t]
                delta = buf["rew"][t] + gK * nv * nonterm - buf["val"][t]
                gae = delta + gK * cfg.lam * nonterm * gae
                adv[t] = gae
            rets = adv + buf["val"]
        B = T * N
        flat = {k: v.reshape(B, *v.shape[2:]) for k, v in buf.items()}
        fadv, fret = adv.reshape(B), rets.reshape(B)
        mb = B // cfg.minibatches
        for _ in range(cfg.epochs):
            perm = torch.randperm(B, device=dev)
            for i in range(cfg.minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                d = net.dist(flat["x"][idx])
                logp = d.log_prob(flat["raw"][idx]).sum(-1)
                ratio = (logp - flat["logp"][idx]).exp()
                a = fadv[idx]; a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
                vl = 0.5 * (net.value(flat["x"][idx]) - fret[idx]).pow(2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pg + cfg.vf_coef * vl - cfg.ent_coef * ent
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                opt.step()
        if upd % cfg.log_every == 0 or upd == n_updates:
            steps = upd * B * K
            t_el = time.time() - t0
            recent = ep_codes[-1000:]
            succ = sum(c in (LANDED, CAUGHT) for c in recent) / max(len(recent), 1)
            if cfg.curriculum and len(recent) >= 200 and succ > 0.6 and level < 1.0:
                level = min(1.0, level * 1.35); apply_level(level); ep_codes = []
            row = {"update": upd, "steps": steps, "episodes": len(ep_returns), "success_recent": succ,
                   "return_recent": sum(ep_returns[-1000:]) / max(len(ep_returns[-1000:]), 1),
                   "std": net.log_std.exp().mean().item(), "level": level,
                   "sps": (upd - start + 1) * B * K / max(t_el, 1e-6)}
            log.append(row)
            print(json.dumps(row), flush=True)
            agent.save(os.path.join(cfg.out, "last.pt"))
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "rms": rms.state_dict(),
                        "ret_rms": ret_rms.state_dict(), "log": log, "update": upd, "level": level}, state_path + ".tmp")
            os.replace(state_path + ".tmp", state_path)
    agent.save(os.path.join(cfg.out, "last.pt"))
    with open(os.path.join(cfg.out, "log.json"), "w") as f:
        json.dump({"cfg": asdict(cfg), "log": log}, f, indent=1)
    return agent
