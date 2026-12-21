"""Measure env throughput on this machine: python scripts/bench.py --device cuda"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from booster.env import BoosterEnv
p = argparse.ArgumentParser(); p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--task", default="terminal"); a = p.parse_args()
for n in [256, 1024, 4096, 16384]:
    if a.device == "cpu" and n > 4096: break
    env = BoosterEnv(n, a.task, device=a.device)
    act = torch.zeros(n, 7, device=a.device); act[:, 0] = 0.2
    for _ in range(5): env.step(act)
    if a.device.startswith("cuda"): torch.cuda.synchronize()
    t = time.time(); k = 50
    for _ in range(k): env.step(act)
    if a.device.startswith("cuda"): torch.cuda.synchronize()
    dt = time.time() - t
    mem = torch.cuda.max_memory_allocated() / 2**20 if a.device.startswith("cuda") else 0
    print(f"{n:6d} envs: {n*k/dt:10.0f} control steps/s ({n*k*env.world.substeps/dt:11.0f} physics steps/s)  GPU mem {mem:.0f} MB")
