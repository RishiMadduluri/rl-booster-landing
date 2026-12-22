"""Figure and markdown table from final_compare rows (one JSON object per line, as printed by hpc3/final.slurm after "ROW").
  python scripts/plot_results.py --rows results/final_12345.jsonl --out figures/final.png --title "Held-out starts"
"""
import argparse, json, os, textwrap
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = argparse.ArgumentParser(); p.add_argument("--rows", required=True); p.add_argument("--out", required=True); p.add_argument("--title", default=""); p.add_argument("--note", default=""); p.add_argument("--verb", default="landed"); p.add_argument("--legend-y", type=float, default=0.0); a = p.parse_args()
V = a.verb.capitalize()
R = [json.loads(l) for l in open(a.rows) if l.strip()]
NAMES = [("RL + classical", "RL", "#257de0"), ("Tuned + filter", "Tuned + Kalman", "#f47230"), ("Tuned", "Cascade, search", "#00b894"), ("Original", "Cascade, original", "#f2a600")]
sel = lambda be, key: [r for r in R if r["backend"] == be and r["name"].startswith(key)]
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.9), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.16)); x = ax[0]
for i, (lab, key, c) in enumerate(NAMES):
    s = [100 * r["success"] for r in sel("torch", key)]
    if not s: continue
    x.barh(-i, np.mean(s), height=0.42, color=c)
    if len(s) == 1: lo, hi = (100 * v for v in sel("torch", key)[0]["ci95"]); x.plot([lo, hi], [-i, -i], color=INK, lw=1.5)
    else: x.plot(s, [-i] * len(s), "o", ms=6, color=INK, mec="white", mew=1.2)
    x.text(max(s) + 2.2, -i, f"{np.mean(s):.0f}%", va="center", weight="bold", fontsize=13); x.text(0, -i + 0.33, lab + (f" (mean of {len(s)} training seeds, dots)" if len(s) > 1 else ""), fontsize=11)
n = sel("torch", "Tuned")[0]["n"]; x.set_xlim(0, 100); x.set_ylim(-len(NAMES) + 0.6, 0.65); x.set_yticks([]); x.set_xlabel(f"Starts {a.verb} (%)"); x.xaxis.grid(True, color=GRID, lw=1); x.set_axisbelow(True)
x.set_title(f"{V}, same {n:,} starts for every controller", loc="left", fontsize=12.5, weight="bold", pad=12)
x = ax[1]; bins = [b for b in range(6) if sel("torch", "Tuned")[0]["wind_bins"][b][2] > 0]; mid = [2 * b + 1 for b in bins]
for lab, key, c in NAMES:
    rr = sel("torch", key)
    if not rr: continue
    y = [100 * sum(r["wind_bins"][b][3] for r in rr) / max(1, sum(r["wind_bins"][b][2] for r in rr)) for b in bins]
    x.plot(mid, y, color=c, lw=2, marker="o", ms=7, mec="white", mew=1.5, solid_capstyle="round", label=lab); x.text(mid[-1] + 0.35, y[-1], lab, va="center", fontsize=10.5)
x.set_xlim(0, (mid[-1] + 1) * 1.2); x.set_xticks(range(0, mid[-1] + 2, 2)); x.set_ylim(0, 100); x.yaxis.grid(True, color=GRID, lw=1); x.set_axisbelow(True); x.tick_params(length=0)
x.set_xlabel("Average wind (m/s)"); x.set_title(f"{V} (%) by wind strength", loc="left", fontsize=12.5, weight="bold", pad=12)
x.legend(frameon=False, fontsize=9.5, loc="lower left", ncol=2, bbox_to_anchor=(0, a.legend_y))
if a.title: fig.suptitle(a.title, x=0.125, y=1.03, ha="left", fontsize=15, weight="bold")
if a.note: fig.text(0.125, -0.03, textwrap.fill(a.note, 150), color=SUB, fontsize=9.5, va="top", linespacing=1.5)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); fig.savefig(a.out, dpi=200, bbox_inches="tight", facecolor="white")
print("| Backend | Controller | Success | 95% CI | Propellant per landing |\n|---|---|---|---|---|")
for r in R: print(f"| {r['backend']} (n={r['n']:,}) | {r['name']} | {100*r['success']:.1f}% | {100*r['ci95'][0]:.1f} to {100*r['ci95'][1]:.1f} | {r['mean_fuel_kg_success']:,.0f} kg |")
