"""Side-by-side video of controllers flying the SAME start: renders each flight with the same camera (make_video.py
--no-overlay), lines the clips up on touchdown, and composites them with labels, live readouts and an outcome badge.

  python3 video/compare_video.py --out video/out/compare_45.mp4 \
      --flight "Classical: tuned cascade + Kalman filter=video/traj_rl_v/landing_burn_sensed_Tuned_Kalman_filter_45.json" \
      --flight "Reinforcement learning (gain-scheduling policy)=video/traj_rl_v/landing_burn_sensed_RL_seed_0_sched_45.json" \
      --title "Same start: 9 m/s wind, noisy sensors, randomised rocket"
"""
import argparse, json, math, os, subprocess, sys, shutil
from PIL import Image, ImageDraw
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from make_video import font, Post

ap = argparse.ArgumentParser()
ap.add_argument("--flight", action="append", required=True, help="label=trajectory.json")
ap.add_argument("--out", required=True); ap.add_argument("--title", default="")
ap.add_argument("--camera", default="aerial"); ap.add_argument("--before", type=float, default=12.0)
ap.add_argument("--after", type=float, default=2.6); ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--panel", default="960x720"); ap.add_argument("--samples", type=int, default=10)
ap.add_argument("--workers", type=int, default=4); ap.add_argument("--resume", action="store_true")
ap.add_argument("--trim", type=float, default=0.0, help="seconds to drop from the start when compositing")
ap.add_argument("--composite-only", action="store_true", help="reuse frames already rendered")
a = ap.parse_args()
PW, PH = map(int, a.panel.split("x"))
flights = []
for spec in a.flight:
    label, path = spec.split("=", 1)
    D = json.load(open(path)); fr = D["frames"]; ev = D["events"]
    td = ev.get("touchdown") or fr[-1]["t"]
    t0 = max(0.0, td - a.before); t1 = min(fr[-1]["t"], td + a.after)
    flights.append(dict(label=label, path=path, D=D, td=td, t0=t0, t1=t1))
dur = min(f["t1"] - f["t0"] for f in flights)   # same clip length for every panel, aligned on touchdown
for f in flights:
    f["t0"] = f["td"] - min(a.before, f["td"] - f["t0"]); f["t1"] = f["t0"] + dur
    tag = "cmp_" + os.path.splitext(os.path.basename(f["path"]))[0]
    f["work"] = os.path.join("/tmp/booster_video", tag, "final")
    cmd = [sys.executable, os.path.join(ROOT, "scripts/make_video.py"), "--traj", f["path"], "--edl", f'{a.camera}:{f["t0"]:.3f}:{f["t1"]:.3f}',
           "--res", a.panel, "--samples", str(a.samples), "--workers", str(a.workers), "--no-overlay", "--hold", "0",
           "--out", os.path.join("/tmp/booster_video", tag + ".mp4")] + (["--resume"] if a.resume else [])
    print("render", f["label"], f["t0"], f["t1"], flush=True)
    if not a.composite_only:
        subprocess.run(cmd, check=True, cwd=ROOT)


def state(D, t):
    F = D["frames"]; i = 0
    while i + 1 < len(F) and F[i + 1]["t"] <= t:
        i += 1
    return F[i]


W = PW * len(flights); H = PH + 110
out = "/tmp/booster_video/cmp_final"; shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
fT, fL, fB, fS = font(34, True), font(25, True), font(36, True), font(23, True)
n = min(len(os.listdir(f["work"])) for f in flights)
hold = int(2.0 * a.fps)
k0 = int(a.trim * a.fps)
for k in range(n - k0 + hold):
    kk = min(k + k0, n - 1)
    canvas = Image.new("RGB", (W, H), (8, 14, 22)); d = ImageDraw.Draw(canvas)
    if a.title:
        d.text((24, 12), a.title, font=fT, fill=(235, 240, 245))
        D0 = flights[0]["D"]
        goal = ("Goal: pins onto the arms within 1 m of centre, slow and upright, clear of the tower."
                if D0.get("catch") else f"Goal: touch down inside the inner {D0['pad_radius']:.0f} m ring, upright and slow.")
        d.text((24, 60), goal + " Same wind, noise and rocket for both.", font=fS, fill=(170, 182, 196))
    for i, f in enumerate(flights):
        im = Image.open(os.path.join(f["work"], f"{kk:05d}.png")).convert("RGB")
        canvas.paste(im, (i * PW, 110))
        t = f["t0"] + kk / a.fps; st = state(f["D"], t)
        x0 = i * PW
        pd = ImageDraw.Draw(canvas, "RGBA")
        pd.rectangle((x0, 110, x0 + PW, 110 + 54), fill=(0, 0, 0, 130))
        pd.text((x0 + 18, 120), f["label"], font=fL, fill=(255, 255, 255, 240))
        vx, vy, vz = st["vel"]; spd = math.sqrt(vx * vx + vy * vy + vz * vz) * 3.6
        alt = max(st["pos"][2] - f["D"]["vehicle"]["l_bottom"], 0)
        miss = math.hypot(st["pos"][0], st["pos"][1])
        pd.rectangle((x0, 110 + PH - 56, x0 + PW, 110 + PH), fill=(0, 0, 0, 120))
        if f["D"].get("catch"):
            pin = st["pos"][2] + f["D"]["pin_height"] - f["D"]["catch_height"]
            line = f"{spd:,.0f} km/h    {max(pin, 0):,.0f} m above the arms    {miss:.1f} m off centre"
        else:
            line = f"{spd:,.0f} km/h    {alt:,.0f} m up    {miss:.0f} m from pad centre"
        pd.text((x0 + 18, 110 + PH - 44), line, font=fS, fill=(230, 236, 242, 235))
        t_badge = f["td"] if (f["D"].get("success") or not f["D"].get("catch")) else f["D"]["events"]["end"]
        if t >= t_badge - 0.05:
            ok = f["D"].get("success"); sd = state(f["D"], f["td"]); m0 = math.hypot(sd["pos"][0], sd["pos"][1])
            oc = f["D"].get("outcome")
            if f["D"].get("catch"):
                se = f["D"]["frames"][-1]; me = math.hypot(se["pos"][0], se["pos"][1]); Vr = f["D"]["vehicle"]["radius"]
                col = se["pos"][0] + Vr > f["D"]["tower_xy"][0] + 12.0 - 5.0      # reached the tower column, else an arm
                hit = "HIT THE TOWER" if col else f"HIT AN ARM  {me:.1f} m off centre"
                msg = {"caught": f"CAUGHT  {m0:.1f} m from centre", "hit_tower": hit}.get(oc, "MISSED THE CATCH")
            else:
                msg = (f"LANDED  {m0:.1f} m from centre" if ok else
                       ("TIPPED OVER" if oc == "tipped_after_contact" else f"MISSED THE TARGET RING  {m0:.0f} m off"))
            col = (38, 170, 90, 230) if ok else (220, 60, 50, 230)
            tw = pd.textlength(msg, font=fB)
            yb = 110 + 82
            pd.rounded_rectangle((x0 + PW / 2 - tw / 2 - 18, yb, x0 + PW / 2 + tw / 2 + 18, yb + 60), 10, fill=col)
            pd.text((x0 + PW / 2 - tw / 2, yb + 10), msg, font=fB, fill=(255, 255, 255, 255))
        if i:
            d.line((x0, 110, x0, H), fill=(8, 14, 22), width=4)
    canvas.save(os.path.join(out, f"{k:05d}.png"))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", os.path.join(out, "%05d.png"),
                "-c:v", "libx264", "-crf", "21", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], check=True)
print("WROTE", a.out)
