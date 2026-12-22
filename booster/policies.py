"""One place that turns a name into something that flies: make_policy(spec, env) -> (act_fn, label).

  cascade    the original hand-tuned cascade        tuned      search-tuned gains, raw measurements
  tuned_est  search-tuned gains + Kalman filter     aero       airflow-aware steering + filter with wind estimate
  <path>.pt  an RL checkpoint or a learned flight planner
"""
from __future__ import annotations
import json, os
import torch
from .controllers import CascadeController, cascade_from_gains
from .estimator import StateEstimator

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"tuned": ("tuned_gains.json", "Cascade, search-tuned"), "tuned_est": ("tuned_gains_est.json", "Tuned + Kalman filter"),
         "aero": ("tuned_gains_aero.json", "Airflow-aware + wind estimate")}


def load_agent(path, env, device="cpu"):
    """RL checkpoint -> (agent, its config dict). Checkpoints of the chunked trainer carry a bc_episodes setting."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "bc_episodes" in ck["cfg"]:
        from .ppo_chunked import Agent, PPOConfig
    else:
        from .ppo import Agent, PPOConfig
    cfg = {**ck["cfg"], "device": str(device)}
    if cfg["mode"] == "sched":
        from .ppo import SCHED_WIDE
        if ck["net"]["log_std"].shape[0] == len(SCHED_WIDE) + 4:
            cfg["wide"] = True             # the HPC3 checkpoints of the wide version predate the flag
    agent = Agent(PPOConfig(**cfg), env); agent.load(path)
    return agent, ck["cfg"]


def make_policy(spec, env):
    if spec.endswith(".pt"):
        ck = torch.load(spec, map_location="cpu", weights_only=False)
        if ck.get("kind") == "planner":
            from . import planner
            P = planner.load(spec, env)
            return P, "Learned planner on tuned + filter"
        agent, cfg = load_agent(spec, env, env.device)
        return (lambda e: agent(e)), f"RL seed {cfg['seed']} ({cfg['mode']})"
    if spec == "cascade":
        c = CascadeController(env.veh, env.world)
        return (lambda e: c(e.state())), "Cascade, original gains"
    name, label = FILES[spec]
    c = cascade_from_gains(json.load(open(os.path.join(HERE, name)))[env.task.name]["params"], env.veh, env.world)
    if spec == "tuned":
        return (lambda e: c(e.state())), label
    est = StateEstimator(env, wind=spec == "aero")
    return (lambda e: c(est(e.state()))), label
