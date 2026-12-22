"""Merge the held-out result files in results/final into one JSON row per line for scripts/plot_results.py.
  python scripts/collect_final.py landing > results/final/landing_rows.jsonl
"""
import glob, json, sys
order = lambda n: next(i for i, k in enumerate(("Cascade, original", "Cascade, search", "Tuned", "RL seed 0", "RL seed 1", "RL seed 2")) if n.startswith(k))
rows = []
for f in sorted(glob.glob(f"results/final/{sys.argv[1]}_torch*.json") + glob.glob(f"results/final/{sys.argv[1]}_mujoco*.json")):
    d = json.load(open(f)); rows += [dict(r, backend=d["backend"], seed=d["seed"], task=d["task"]) for r in d["rows"]]
for r in sorted(rows, key=lambda r: (r["backend"] != "torch", order(r["name"]))):
    print(json.dumps(r))
