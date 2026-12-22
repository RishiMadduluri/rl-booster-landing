"""Train PPO (flat or residual) on one curriculum stage.

Examples
  python scripts/train.py --task drop --mode residual --total-steps 3e6
  python scripts/train.py --task terminal --mode flat --n-envs 4096 --device cuda --total-steps 1e8
  python scripts/train.py --task landing_burn --mode residual --init-from runs/terminal_residual_s0/last.pt
  python scripts/train.py --chunked --task landing_burn --mode gains --chunk 20 --gamma 0.999
Re-running the same command resumes from runs/<name>/state.pt (useful after preemption).
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
CHUNKED = "--chunked" in sys.argv          # action chunks, gains mode, cloning warm start, reverse curriculum
if CHUNKED:
    sys.argv.remove("--chunked")
    from booster.ppo_chunked import PPOConfig, train
else:
    from booster.ppo import PPOConfig, train

defaults = PPOConfig().__dict__
p = argparse.ArgumentParser()
for f, v in defaults.items():
    flag = "--" + f.replace("_", "-")
    if isinstance(v, bool):
        p.add_argument(flag, type=lambda x: x.lower() in ("1", "true", "yes"), default=v)
    elif isinstance(v, int):
        p.add_argument(flag, type=lambda x: int(float(x)), default=v)   # accepts 3e6
    else:
        p.add_argument(flag, type=type(v), default=v)
cfg = PPOConfig(**vars(p.parse_args()))
if cfg.out == "runs/ppo":
    cfg.out = f"runs/{cfg.task}_{cfg.mode}_s{cfg.seed}"
print(cfg, flush=True)
train(cfg)
