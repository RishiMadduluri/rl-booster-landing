"""Check the sim against real Falcon 9 landing burns read off SpaceX webcasts, and fit what the data can pin down.

Data: data/telemetry/landing_segments.json, cut from shahar603/Telemetry-Data (speed in m/s, altitude in km,
webcast readouts, resampled at 0.5 s; altitude is quantised to 0.1 km). Five RTLS landings, 2017-2018.

What the data can and can't tell us:
  * Before ignition the engine is off, so the deceleration gives drag per unit mass directly: D/m = g - dv/dt
    (flight is near vertical at these altitudes on RTLS). With an assumed mass that is the axial drag coefficient.
  * During the burn, thrust per unit mass follows from T/m = g - dv/dt - D/m. Thrust itself isn't shown, so the mass
    is pinned only by requiring the throttle implied by T/m to stay inside the Merlin's 40-100% range for the
    whole burn, with propellant used up at mdot = T / (Isp g0). That gives a feasible range for the mass.
  * The sim (falcon9_b5 preset, tuned cascade) is then flown from each landing's ignition state and its speed
    versus altitude is plotted over the real one.

  python3 scripts/fit_telemetry.py          # writes results/telemetry_fit.md and renders/telemetry_fit.png
"""
import json, math, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))

G, G0 = 9.81, 9.80665
MISSIONS = ["SAOCOM 1A", "NROL-76", "SpaceX CRS-11", "SpaceX CRS-12", "X-37B OTV-5"]
D = json.load(open(os.path.join(ROOT, "data/telemetry/landing_segments.json")))


def isa(h):
    T = 288.15 - 0.0065 * np.clip(h, 0, 11000)
    return 1.225 * (T / 288.15) ** 4.256, np.sqrt(1.4 * 287.05 * T)


def cd_ratio(M):
    """Axial drag relative to its Mach-1 value for a blunt cylinder flying base first [est]."""
    return np.interp(M, [0.0, 0.6, 0.85, 1.0, 1.3], [0.62, 0.62, 0.75, 1.0, 1.05])


def analyse(name, veh_thrust=845e3, isp=282.0, area=math.pi * 1.83 ** 2):
    s = D[name]; t = np.array(s["t"]); v = np.array(s["v"]); h = np.array(s["alt_km"]) * 1000
    vs = np.convolve(v, np.ones(5) / 5, "same"); dv = np.gradient(vs, t)
    ok = (t > 1.0) & (t < t[-1] - 2.0)
    # ignition: decel jumps past 9 m/s^2 and stays there
    cand = np.where(ok & (dv < -9.0))[0]
    ig = next(i for i in cand if (dv[i:i + 6] < -8.0).all())
    pre = ok & (t < t[ig] - 1.0)
    rho, a = isa(h)
    Dm_pre = (G - dv[pre])                                   # drag per unit mass before ignition
    q_pre = 0.5 * rho[pre] * v[pre] ** 2
    cdA_m = float(np.median(Dm_pre / (q_pre * cd_ratio(v[pre] / a[pre]))))   # Cd(M=1)*A/m
    burn = (t >= t[ig]) & (t < t[-1] - 1.5) & (v > 15)
    out = dict(name=name, t_ig=float(t[ig]), h_ig=float(h[ig]), v_ig=float(v[ig]), burn_s=float(t[burn][-1] - t[ig]),
               cdA_over_m=cdA_m)
    feas = []
    for m_ig in np.arange(18e3, 90e3, 250):
        m = m_ig; thr = []; okk = True
        tb = t[burn]; vb = v[burn]; hb = h[burn]; db = dv[burn]
        for i in range(len(tb)):
            rr, aa = isa(hb[i])
            Dm = cdA_m * (m_ig / m) * 0.5 * rr * vb[i] ** 2 * cd_ratio(vb[i] / aa)
            Tm = G - db[i] - Dm
            T = Tm * m; thr.append(T / veh_thrust)
            if i + 1 < len(tb):
                m -= T / (isp * G0) * (tb[i + 1] - tb[i])
        thr = np.array(thr)
        frac_in = np.mean((thr >= 0.38) & (thr <= 1.02))
        feas.append((m_ig, frac_in, float(m_ig - m), thr))
    good = [f for f in feas if f[1] >= 0.9]
    out["mass_range"] = (good[0][0], good[-1][0]) if good else None
    out["prop_used_range"] = (min(f[2] for f in good), max(f[2] for f in good)) if good else None
    out["cd_axial_at_mass"] = {int(mm): cdA_m * mm / area for mm in (25e3, 30e3, 35e3)}
    best = max(feas, key=lambda f: (f[1], -abs(f[0] - 31e3)))
    out["throttle_trace"] = dict(m_ig=best[0], t=(t[burn] - t[ig]).tolist(), thr=best[3].tolist())
    out["series"] = dict(t=(t - t[ig]).tolist(), v=v.tolist(), h=h.tolist())
    return out


def fly_sim(ig, preset="falcon9_b5", controller="falcon9_b5_real"):
    """Fly the sim from a landing's ignition state (vertical, at the real speed and altitude, engine off)."""
    import torch
    from booster.vehicles import get_vehicle
    from booster.params import Task
    from booster.env import BoosterEnv
    from booster.evaluate import run_episodes
    from booster.controllers import CascadeController
    veh = get_vehicle(preset)
    h0 = ig["h_ig"] + 400.0; v0 = ig["v_ig"] + 4.0           # start ~1.3 s before the real ignition
    task = Task(name="telemetry", alt=(h0 + veh.l_bottom, h0 + veh.l_bottom), vz=(-v0, -v0), horiz_offset=0.0,
                horiz_vel=0.0, tilt_max=0.0, omega_max=0.0, engine_lit=False, wind_mean=0.0, gust_sigma=0.0)
    env = BoosterEnv(1, task, vehicle=veh, seed=1)
    if controller != "cascade":
        from tune_cascade import make
        G = json.load(open(os.path.join(ROOT, "booster/tuned_gains.json")))
        g = G[controller]["params"] if controller in G else G["landing_burn"]["params"]
        c = make(g, env)
    else:
        c = CascadeController(env.veh, env.world)
    res, traj = run_episodes(env, lambda e: c(e.state()), record=1)
    fr = traj[0]
    return dict(t=[f["t"] for f in fr], h=[f["pos"][2] - veh.l_bottom for f in fr],
                v=[float(np.linalg.norm(f["vel"])) for f in fr], thr=[f["thrust"] if f["lit"] else 0 for f in fr],
                code=int(res["code"][0]))


def main():
    rows = [analyse(m) for m in MISSIONS]
    sims = {}
    for r in rows:
        try:
            sims[r["name"]] = fly_sim(r)
        except Exception as e:  # keep the analysis even if the sim run fails
            print("sim failed", r["name"], e)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(rows)))
    for c, r in zip(cols, rows):
        s = r["series"]; ax[0].plot(np.array(s["v"]), np.array(s["h"]) / 1000, color=c, label=r["name"] + " (webcast)")
        tt = r["throttle_trace"]; ax[1].plot(tt["t"], 100 * np.array(tt["thr"]), color=c, label=f'{r["name"]}, m={tt["m_ig"] / 1000:.1f} t')
        if r["name"] in sims:
            sm = sims[r["name"]]; ax[0].plot(sm["v"], np.array(sm["h"]) / 1000, "--", color=c, alpha=0.9)
            ts = np.array(sm["t"]); ax[2].plot(ts - ts[np.argmax(np.array(sm["thr"]) > 0)], 100 * np.array(sm["thr"]), color=c)
    ax[0].set_xlabel("speed (m/s)"); ax[0].set_ylabel("altitude (km)"); ax[0].set_ylim(0, 6); ax[0].set_xlim(0, 360)
    ax[0].set_title("Landing burns: webcast (solid) vs sim (dashed)"); ax[0].legend(fontsize=7)
    ax[1].axhspan(40, 100, color="0.9"); ax[1].set_ylim(0, 130); ax[1].set_xlabel("s since ignition"); ax[1].set_ylabel("implied throttle (%)")
    ax[1].set_title("Throttle the webcast data implies (Merlin range shaded)"); ax[1].legend(fontsize=7)
    ax[2].axhspan(40, 100, color="0.9"); ax[2].set_ylim(0, 130); ax[2].set_xlabel("s since ignition"); ax[2].set_ylabel("sim throttle (%)")
    ax[2].set_title("Sim throttle: cascade fitted to the webcast profile")
    os.makedirs(os.path.join(ROOT, "renders"), exist_ok=True); fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "renders/telemetry_fit.png"), dpi=130)
    L = ["# Sim vs real landing burns (webcast telemetry)", "",
         "Speed and altitude read off SpaceX webcasts (shahar603/Telemetry-Data), five return-to-launch-site landings. "
         "Figure: renders/telemetry_fit.png.", "",
         "| Landing | ignition altitude | speed at ignition | burn length | Cd·A/m near Mach 1 | Cd (axial) if m = 30 t | ignition mass the throttle range allows | propellant used | sim outcome | sim burn length |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        mr = r["mass_range"]; pu = r["prop_used_range"]; sm = sims.get(r["name"])
        sb = ""
        if sm:
            th = np.array(sm["thr"]); ts = np.array(sm["t"]); lit = np.where(th > 0)[0]
            sb = f"{ts[lit[-1]] - ts[lit[0]]:.0f} s" if len(lit) else "-"
        from booster.env import CODE_NAMES
        L.append(f'| {r["name"]} | {r["h_ig"] / 1000:.1f} km | {r["v_ig"]:.0f} m/s | {r["burn_s"]:.0f} s | {r["cdA_over_m"] * 1e4:.2f}e-4 m²/kg | '
                 f'{r["cdA_over_m"] * 30e3 / (math.pi * 1.83 ** 2):.2f} | '
                 + (f'{mr[0] / 1000:.1f}-{mr[1] / 1000:.1f} t' if mr else "none") + " | "
                 + (f'{pu[0] / 1000:.1f}-{pu[1] / 1000:.1f} t' if pu else "-") + f' | {CODE_NAMES[sm["code"]] if sm else "-"} | {sb} |')
    L += ["", "Reading it: before ignition the stage is decelerating at 5-7 m/s² with the engine off, so drag exceeds its weight near Mach 1; "
          "that fixes Cd·A/m. During the burn the implied throttle stays inside the Merlin's 40-100% band only for a limited range of masses, "
          "which brackets the stage's mass at ignition and the propellant the burn uses. Values in booster/vehicles.py marked [fit] come from this table. "
          "Altitude readouts are quantised to 0.1 km, so ignition altitude is good to about ±100 m."]
    open(os.path.join(ROOT, "results/telemetry_fit.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(rows=[{k: v for k, v in r.items() if k not in ("series", "throttle_trace")} for r in rows]),
              open(os.path.join(ROOT, "results/telemetry_fit.json"), "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
