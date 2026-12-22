"""Train the learned flight planner (booster/planner.py).
  python scripts/train_planner.py --task landing_burn_sensed --device cuda --seed 0 --minutes 60 --out runs/planner_s0
Training starts use seeds 500000+, validation 900000+seed. The held-out seed 12345 is never touched."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from booster.env import BoosterEnv
from booster.planner import Actor, Q, Planner, collect, fit, fit_actor, save, success

p = argparse.ArgumentParser(); p.add_argument("--task", default="landing_burn_sensed"); p.add_argument("--device", default="cuda"); p.add_argument("--seed", type=int, default=0)
p.add_argument("--minutes", type=float, default=30); p.add_argument("--n-envs", type=int, default=16384); p.add_argument("--batches", type=int, default=4, help="flight batches per round")
p.add_argument("--steps", type=int, default=1500); p.add_argument("--nets", type=int, default=3); p.add_argument("--keep", type=int, default=6000000, help="samples kept")
p.add_argument("--gains", default="booster/tuned_gains_est.json"); p.add_argument("--eval-envs", type=int, default=4096); p.add_argument("--out", required=True)
a = p.parse_args(); torch.manual_seed(a.seed); os.makedirs(a.out, exist_ok=True)
gains = json.load(open(a.gains))[a.task]["params"]; t0 = time.time(); st = os.path.join(a.out, "state.pt")
nets = [Q().to(a.device) for _ in range(a.nets)]; data, r, best, used = None, 0, 0.0, 0.0; actor = Actor().to(a.device)
if os.path.exists(st):                                       # preempted: carry on
    c = torch.load(st, map_location=a.device, weights_only=False); [n.load_state_dict(s) for n, s in zip(nets, c["nets"])]; actor.load_state_dict(c["actor"])
    data, r, best, used = tuple(c["data"]), c["round"], c["best"], c["used"]; print("resumed at round", r, flush=True)
val = lambda act: success(BoosterEnv(a.eval_envs, a.task, device=a.device, seed=900000 + a.seed), act)
if r == 0:
    e = BoosterEnv(a.eval_envs, a.task, device=a.device, seed=900000 + a.seed); print(json.dumps(dict(round=0, val=success(e, Planner(e, gains)))), flush=True)
while used + time.time() - t0 < 60 * a.minutes:
    new, fly = [], []
    for b in range(a.batches * (2 if r == 0 else 1)):
        env = BoosterEnv(a.n_envs, a.task, device=a.device, seed=500000 + 10000 * a.seed + 100 * r + b)
        F, U, Y, m = collect(env, gains, nets if r else None, seed=a.seed * 977 + 100 * r + b, actor=actor); new.append((F, U, Y)); fly.append(m)
    new = [torch.cat(x) for x in zip(*new)]
    data = tuple(new) if data is None else tuple(torch.cat([o, n])[-a.keep:] for o, n in zip(data, new))
    loss = fit(nets, data, a.steps * (2 if r == 0 else 1)); r += 1
    pred = fit_actor(actor, nets, data[0], 1500 if r == 1 else 600)
    e = BoosterEnv(a.eval_envs, a.task, device=a.device, seed=900000 + a.seed); v = success(e, Planner(e, gains, nets, actor=actor))
    info = dict(round=r, val=v, predicted=pred, explore_success=round(sum(fly) / len(fly), 3), samples=data[0].shape[0], loss=loss, minutes=round((used + time.time() - t0) / 60, 1))
    print(json.dumps(info), flush=True); save(os.path.join(a.out, "last.pt"), nets, gains, a.task, info, actor)
    if v > best:
        best = v; save(os.path.join(a.out, "best.pt"), nets, gains, a.task, info, actor)
    torch.save(dict(actor=actor.state_dict(), nets=[n.state_dict() for n in nets], data=data, round=r, best=best, used=used + time.time() - t0), st + ".tmp"); os.replace(st + ".tmp", st)
