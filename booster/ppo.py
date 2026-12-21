"""PPO for the batched booster env (PyTorch, CPU or CUDA).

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
from .controllers import CascadeController


@dataclass
class PPOConfig:
    task: str = "drop"
    mode: str = "residual"        # "flat" or "residual"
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


class Agent:
    """Policy + normaliser + (optional) residual base. Callable as act_fn(env) for evaluation."""

    def __init__(self, cfg: PPOConfig, env: BoosterEnv):
        self.cfg = cfg
        self.device = env.device
        self.base = CascadeController(env.veh, env.world) if cfg.mode == "residual" else None
        extra = env.act_dim if self.base else 0      # residual policy also sees the base action
        self.net = ActorCritic(env.obs_dim, env.act_dim, cfg.hidden, cfg.init_log_std, extra).to(self.device)
        self.rms = RunningMeanStd(env.obs_dim + extra, self.device)

    def features(self, env, obs):
        if self.base is None:
            return obs, None
        a_base = self.base(env.state())
        return torch.cat([obs, a_base], -1), a_base

    def to_env_action(self, raw, a_base):
        if self.base is None:
            return raw.clamp(-1, 1)
        return (a_base + self.cfg.beta * raw.clamp(-1, 1)).clamp(-1, 1)

    @torch.no_grad()
    def __call__(self, env, deterministic=True):
        x, a_base = self.features(env, env.observe())
        x = self.rms.norm(x.float())       # the MuJoCo backend runs in float64
        d = self.net.dist(x)
        raw = d.mean if deterministic else d.sample()
        return self.to_env_action(raw.to(env.dtype), a_base)

    def save(self, path):
        torch.save({"net": self.net.state_dict(), "rms": self.rms.state_dict(), "cfg": asdict(self.cfg)}, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ck["net"]); self.rms.load_state_dict(ck["rms"])


def train(cfg: PPOConfig):
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.out, exist_ok=True)
    env = BoosterEnv(cfg.n_envs, cfg.task, device=cfg.device, seed=cfg.seed)
    agent = Agent(cfg, env)
    if cfg.init_from:
        agent.load(cfg.init_from)
    net, rms = agent.net, agent.rms
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
    N, T, dev = cfg.n_envs, cfg.n_steps, env.device
    fdim = rms.mean.shape[0]
    buf = {k: torch.zeros(T, N, *s, device=dev) for k, s in
           [("x", (fdim,)), ("raw", (env.act_dim,)), ("logp", ()), ("rew", ()), ("done", ()), ("val", ()), ("base", (env.act_dim,))]}
    ret_rms = RunningMeanStd((), dev)
    ret_acc = torch.zeros(N, device=dev)
    obs = env.reset()
    n_updates = cfg.total_steps // (N * T)
    log = []
    start = 1
    state_path = os.path.join(cfg.out, "state.pt")
    if cfg.resume and os.path.exists(state_path):     # Slurm requeue after preemption lands here
        st = torch.load(state_path, map_location=dev, weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); rms.load_state_dict(st["rms"])
        ret_rms.load_state_dict(st["ret_rms"]); log = st["log"]; start = st["update"] + 1
        print(f"resumed from update {st['update']}", flush=True)
    ep_codes, ep_ret = [], torch.zeros(N, device=dev)
    ep_returns = []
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
                obs, rew, done, info = env.step(agent.to_env_action(raw, a_base))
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
            x_last, _ = agent.features(env, obs)
            v_last = net.value(rms.norm(x_last))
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
            steps = upd * B
            t_el = time.time() - t0
            recent = ep_codes[-1000:]
            succ = sum(c in (LANDED, CAUGHT) for c in recent) / max(len(recent), 1)
            row = {"update": upd, "steps": steps, "episodes": len(ep_codes), "success_recent": succ,
                   "return_recent": sum(ep_returns[-1000:]) / max(len(ep_returns[-1000:]), 1),
                   "std": net.log_std.exp().mean().item(), "sps": (upd - start + 1) * B / max(t_el, 1e-6)}
            log.append(row)
            print(json.dumps(row), flush=True)
            agent.save(os.path.join(cfg.out, "last.pt"))
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "rms": rms.state_dict(),
                        "ret_rms": ret_rms.state_dict(), "log": log, "update": upd}, state_path + ".tmp")
            os.replace(state_path + ".tmp", state_path)
    agent.save(os.path.join(cfg.out, "last.pt"))
    with open(os.path.join(cfg.out, "log.json"), "w") as f:
        json.dump({"cfg": asdict(cfg), "log": log}, f, indent=1)
    return agent
