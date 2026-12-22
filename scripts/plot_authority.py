"""Figure: how hard the stage can push itself sideways at each speed, from the nominal force model (booster/params.py).
  python scripts/plot_authority.py --out figures/authority.png"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from booster.params import Vehicle, World
p = argparse.ArgumentParser(); p.add_argument("--out", default="figures/authority.png"); a = p.parse_args()
V, W = Vehicle(), World(); m = V.dry_mass + 0.6 * V.prop_mass; rho = W.rho0 * np.exp(-800 / W.scale_height)
k = 0.5 * rho * V.cd_normal * V.length * 2 * V.radius / m; th = np.radians(np.linspace(-12, 12, 1201)); v = np.linspace(20, 250, 231)
def best(v, w, f): vn = v * np.sin(th) + w * np.cos(th); return (f * V.thrust_max / m * np.sin(th) - k * np.abs(vn) * vn).max()
C = {"off": "#2a6fbb", "on": "#d9622b"}; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for x, w, t in ((ax[0], 0, "Still air"), (ax[1], 12, "12 m/s wind blowing away from the pad")):
    x.axhline(0, color="#999", lw=1); x.plot(v, [best(s, w, 0) for s in v], color=C["off"], lw=2.5); x.plot(v, [best(s, w, 0.6) for s in v], color=C["on"], lw=2.5)
    x.set_title(t, loc="left", fontsize=12); x.set_xlabel("Falling speed (m/s)"); x.set_xlim(250, 20); x.grid(alpha=0.25)
ax[0].set_ylabel("Best sideways push toward the pad (m/s²)")
ax[0].text(205, 7.6, "Engine off: glides", color=C["off"], weight="bold"); ax[0].text(120, 3.1, "Engine at 60%", color=C["on"], weight="bold")
ax[0].annotate("almost no steering", xy=(168, best(168, 0, 0.6)), xytext=(160, -0.9), color="#444", ha="center", fontsize=10, arrowprops=dict(arrowstyle="-", color="#888"))
fig.tight_layout(); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); fig.savefig(a.out, dpi=200)
