"""Build the cinematic showcase page: cascade vs LCvx vs RL on the SAME starting states, in MuJoCo,
plus a wind-robustness sweep and the results table.

  python scripts/build_showcase.py                                  # CPU, uses checkpoints found in runs/
  python scripts/build_showcase.py --rl terminal=runs/terminal_residual_s0/last.pt --rl catch=runs/catch_flat_s0/last.pt
  python scripts/build_showcase.py --episodes 4 --robust-n 200 --recompute-robustness
Writes showcase/index.html (self-contained except three.js from unpkg) and showcase/data.json.
On HPC3: run it after the sweeps finish (hpc3/FIRST_PROMPT.md), then copy showcase/index.html back.
"""
import argparse, glob, json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dataclasses import asdict, replace
import numpy as np
import torch

from booster.env import BoosterEnv, CODE_NAMES, LANDED, CAUGHT
from booster.mujoco_env import MujocoBoosterEnv
from booster.controllers import CascadeController, LCvxController
from booster.evaluate import run_episodes, summarize, wilson
from booster.params import get_task, Vehicle
from booster.ppo import Agent, PPOConfig

ROOT = os.path.join(os.path.dirname(__file__), "..")
NICE = {"landed": "LANDED", "caught": "CAUGHT", "touchdown_fail": "HARD LANDING", "tipped_after_contact": "TIPPED OVER",
        "catch_miss": "MISSED THE ARMS", "hit_tower": "HIT THE TOWER", "tilt_over": "LOST CONTROL",
        "out_of_bounds": "OUT OF BOUNDS", "timeout": "STALLED ABOVE DECK"}
SCENARIOS = [
    ("landing_burn", "Full landing burn", "Starts 2.5-3.5 km up at 200-280 m/s with the engine off, in wind and gusts. "
     "The controller has to pick the moment to light the single engine: too early and it runs out of propellant or "
     "stops in mid-air (it cannot hover), too late and it hits the deck."),
    ("terminal", "Final kilometre", "The last 0.9-1.5 km of a landing burn, up to 60 m off the pad. A 41 m stage with a "
     "5 degree gimbal turns slowly, so the divert has to start early."),
    ("catch", "Chopstick catch", "No legs, no deck: the pins must pass through a 1 m window 50 m up beside a tower, "
     "below 2 m/s down and 1 m/s sideways, as in Kumar & Dubey (2026)."),
    ("landing_burn_dr", "Noisy sensors, uncertain rocket", "The full burn with sensor noise and randomised mass, thrust, "
     "Isp, drag, actuator lag and engine misalignment: the sim-to-real stress test."),
]


def make_rl(path, env):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    agent = Agent(PPOConfig(**{**ck["cfg"], "device": "cpu"}), env); agent.load(path)
    return agent, ck["cfg"]


def cascade_for(task, env):
    """Search-tuned gains (scripts/tune_cascade.py) when they exist for this stage, else the hand-tuned defaults."""
    path = os.path.join(ROOT, "booster", "tuned_gains.json")
    if os.path.exists(path):
        g = json.load(open(path)).get(task)
        if g:
            sys.path.insert(0, os.path.join(ROOT, "scripts"))
            from tune_cascade import make
            return make(g["params"], env), "Cascade (tuned)"
    return CascadeController(env.veh, env.world), "Cascade"


def controllers_for(task, env, rl_paths, lcvx=True):
    out = [("Cascade", lambda e, c=CascadeController(env.veh, env.world): c(e.state()), None)]
    if lcvx:
        lc = LCvxController(env.veh, env.world)
        out.append(("Convex guidance (LCvx)", lambda e, c=lc: c(e.state()), lc.reset))
    if task in rl_paths:
        agent, cfg = make_rl(rl_paths[task], env)
        out.append((f"RL ({'residual PPO' if cfg['mode'] == 'residual' else 'PPO'})", lambda e, a=agent: a(e), None))
    return out


def thin(frames, every=2):
    return frames[::every] + ([frames[-1]] if (len(frames) - 1) % every else [])


def run_scenarios(args, rl_paths):
    scen_out = []
    for task, name, blurb in SCENARIOS:
        if task not in args.scenarios.split(","):
            continue
        T = get_task(task)
        names, eps = [], [dict(runs={}) for _ in range(args.episodes)]
        probe = MujocoBoosterEnv(1, task, seed=args.seed)
        for cname, fn, hook in controllers_for(task, probe, rl_paths, lcvx=not args.no_lcvx):
            env = MujocoBoosterEnv(args.episodes, task, seed=args.seed)        # same seed -> same starts
            if cname.startswith("RL"):
                agent, _ = make_rl(rl_paths[task], env); fn = (lambda e, a=agent: a(e))
            elif cname.startswith("Convex"):
                lc = LCvxController(env.veh, env.world); fn, hook = (lambda e, c=lc: c(e.state())), lc.reset
            else:
                c, cname = cascade_for(task, env); fn = (lambda e, c=c: c(e.state()))
            t0 = time.time()
            res, traj = run_episodes(env, fn, record=args.episodes, reset_hook=hook)
            for i in range(args.episodes):
                code = CODE_NAMES[int(res["code"][i])]
                eps[i]["runs"][cname] = dict(outcome=code, label_outcome=NICE.get(code, code.upper()),
                                             success=code in ("landed", "caught"), frames=thin(traj[i]),
                                             fuel=float(res["fuel"][i]))
            names.append(cname)
            print(f"{task:16s} {cname:24s} {sum(e['runs'][cname]['success'] for e in eps)}/{args.episodes} ({time.time()-t0:.0f}s)", flush=True)
        scen_out.append(dict(id=task, name=name, blurb=blurb, catch=T.catch, controllers=names, episodes=eps))
    return scen_out


def robustness(args, rl_paths):
    path = os.path.join(ROOT, "results", "robustness.json")
    if os.path.exists(path) and not args.recompute_robustness:
        return json.load(open(path))
    task = args.robust_task
    winds = [0, 4, 8, 12, 16, 20]
    series = {}
    for cname in ["Cascade", "Convex guidance (LCvx)", "RL"]:
        if cname == "RL" and task not in rl_paths:
            continue
        if cname.startswith("Convex") and args.no_lcvx:
            continue
        ys = []
        for w in winds:
            T = get_task(task, wind_mean=float(w), gust_sigma=w / 3.0)
            n = args.robust_n_lcvx if cname.startswith("Convex") else args.robust_n
            env = BoosterEnv(n, T, seed=args.seed + 1)
            hook = None
            if cname == "Cascade":
                c = CascadeController(env.veh, env.world); fn = lambda e, c=c: c(e.state())
            elif cname.startswith("Convex"):
                c = LCvxController(env.veh, env.world); fn, hook = (lambda e, c=c: c(e.state())), c.reset
            else:
                agent, cfg = make_rl(rl_paths[task], env); fn = lambda e, a=agent: a(e)
            res, _ = run_episodes(env, fn, reset_hook=hook)
            codes = res["code"].astype(int)
            ys.append(float(np.mean((codes == LANDED) | (codes == CAUGHT))))
            print(f"robustness {task} {cname} wind {w}: {ys[-1]:.2f} (n={n})", flush=True)
        label = cname if cname != "RL" else "RL (residual PPO)"
        series[label] = ys
    out = dict(task=task, wind=winds, series=series,
               note=f"Success rate on the '{task}' stage as the mean wind rises from calm to 20 m/s (gust strength scales "
                    f"with it). {args.robust_n} episodes per point ({args.robust_n_lcvx} for the slower convex planner), PyTorch physics.")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    return out


def results_table():
    rows, seen = [], {}
    p = os.path.join(ROOT, "results", "results.jsonl")
    if not os.path.exists(p):
        return [], None
    for line in open(p):
        s = json.loads(line)
        name = s["name"]
        backend = "MuJoCo" if "[mujoco]" in name else "PyTorch"
        ctrl = name.split(" [")[0]
        seen[(s["task"], ctrl, backend)] = s          # keep the latest of each
    for (task, ctrl, backend), s in seen.items():
        lo, hi = s["ci95"]
        rows.append(dict(stage=task, controller=ctrl, backend=backend, success=s["success"], lo=lo, hi=hi, n=s["n"]))
    order = ["drop", "terminal", "landing_burn", "landing_burn_dr", "catch"]
    rows.sort(key=lambda r: (order.index(r["stage"]) if r["stage"] in order else 9, r["backend"], r["controller"]))
    # by-stage bar chart (PyTorch rows, best of each controller family)
    fam = lambda c: "Cascade" if c.startswith("Cascade") else ("Convex guidance (LCvx)" if c.startswith("LCvx") else ("RL (residual PPO)" if "residual" in c else "RL (PPO)"))
    stages = [s for s in order if any(r["stage"] == s and r["backend"] == "PyTorch" for r in rows)]
    series = {}
    for r in rows:
        if r["backend"] != "PyTorch":
            continue
        f = fam(r["controller"]); series.setdefault(f, [None] * len(stages))
        i = stages.index(r["stage"]); series[f][i] = max(series[f][i] or 0, r["success"])
    return rows, dict(stages=stages, series=series)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--scenarios", default="landing_burn,terminal,catch,landing_burn_dr")
    ap.add_argument("--rl", action="append", default=[], help="task=path/to/checkpoint.pt (repeatable)")
    ap.add_argument("--no-lcvx", action="store_true")
    ap.add_argument("--robust-task", default="terminal")
    ap.add_argument("--robust-n", type=int, default=200)
    ap.add_argument("--robust-n-lcvx", type=int, default=30)
    ap.add_argument("--recompute-robustness", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "showcase"))
    args = ap.parse_args()
    rl_paths = {}
    for task in ["drop", "terminal", "landing_burn", "landing_burn_dr", "catch"]:   # auto: newest checkpoint per task
        c = sorted(glob.glob(os.path.join(ROOT, "runs", f"{task}_*", "last.pt")), key=os.path.getmtime)
        c = [x for x in c if "flat" not in x] or c
        if c:
            rl_paths[task] = c[-1]
    for kv in args.rl:
        k, v = kv.split("=", 1); rl_paths[k] = v
    if "landing_burn_dr" not in rl_paths and "landing_burn" in rl_paths:
        rl_paths["landing_burn_dr"] = rl_paths["landing_burn"]
    print("RL checkpoints:", rl_paths, flush=True)
    scen = run_scenarios(args, rl_paths)
    rob = robustness(args, rl_paths)
    table, by_stage = results_table()
    ctrl_names = []
    for s in scen:
        for c in s["controllers"]:
            if c not in ctrl_names:
                ctrl_names.append(c)
    for c in list((rob or {}).get("series", {}).keys()) + list((by_stage or {}).get("series", {}).keys()):
        if c not in ctrl_names:
            ctrl_names.append(c)
    veh = Vehicle()
    data = dict(
        title="Three ways to land a rocket stage",
        subtitle="The same Falcon 9-class booster and the same starting states, flown by a classical controller, "
                 "convex-optimisation guidance (the method SpaceX says it flies) and a learned policy, in MuJoCo. "
                 "One engine with a 40% throttle floor: it cannot hover, so every landing is a hoverslam.",
        vehicle=asdict(veh), pad_radius=get_task("terminal").pad_radius, tower_xy=list(get_task("catch").tower_xy),
        catch_height=get_task("catch").catch_height, pin_height=get_task("catch").pin_height,
        controllers=ctrl_names, scenarios=scen, robustness=rob, table=table, by_stage=by_stage,
        facts=[["845 kN", "one Merlin-class engine at sea level, throttling only down to 40%"],
               ["6 DoF", "full rigid-body attitude: 2-axis gimbal, four grid fins, cold-gas RCS"],
               ["0.6 s", "ignition delay, plus throttle lag and a 20 deg/s gimbal rate limit"],
               ["10 m", "landing accuracy SpaceX targets on a drone ship (Blackmore 2016)"],
               ["1 m", "catch window at the arm plane, 50 m above the ground"],
               ["4 legs", "real MuJoCo contact: the stage has to stay standing after touchdown"]],
        footer=f"Built {time.strftime('%Y-%m-%d %H:%M')} by scripts/build_showcase.py. Vehicle numbers SpaceX does not publish "
               "(gimbal range, drag coefficients, RCS size, propellant at landing) are estimates. RL policies are short CPU "
               "runs unless trained on HPC3; the table says how many episodes each number rests on.")
    os.makedirs(args.out, exist_ok=True)
    json.dump(data, open(os.path.join(args.out, "data.json"), "w"), separators=(",", ":"))
    tpl = open(os.path.join(ROOT, "booster", "showcase_template.html")).read()
    html = tpl.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    open(os.path.join(args.out, "index.html"), "w").write(html)
    print(f"wrote {args.out}/index.html ({len(html)//1024} KB)")


if __name__ == "__main__":
    main()
