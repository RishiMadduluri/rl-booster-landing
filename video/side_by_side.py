"""Side-by-side video of two controllers flying the SAME start on one shared clock.

  python3 video/side_by_side.py --out out.mp4 --title "..." --note "..." --before 14 --cams cine:-7,aerial \
      --flight "Tuned classical controller=a.json" --flight "Reinforcement learning=b.json"

--cams: camera[:switch time], the switch time counted from the first flight to finish. A flight that ends first holds its
last simulated frame (dimmed) while the other finishes. Catch flights should come from scripts/extend_catch.py.
"""
import argparse, json, math, os, shutil, subprocess, sys
from PIL import Image, ImageDraw, ImageEnhance
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from make_video import font
ap = argparse.ArgumentParser()
ap.add_argument("--flight", action="append", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--title", default=""); ap.add_argument("--note", default=""); ap.add_argument("--end-note", default="")
ap.add_argument("--cams", default="cine:-7,aerial"); ap.add_argument("--before", type=float, default=14.0)
ap.add_argument("--fps", type=int, default=30); ap.add_argument("--panel", default="960x860"); ap.add_argument("--samples", type=int, default=16)
ap.add_argument("--workers", type=int, default=2); ap.add_argument("--resume", action="store_true"); ap.add_argument("--composite-only", action="store_true")
ap.add_argument("--work", default=os.path.join(ROOT, "work")); ap.add_argument("--hold", type=float, default=2.5); ap.add_argument("--crf", default="16"); ap.add_argument("--ss", type=float, default=1.5, help="render this much larger, then shrink")
a = ap.parse_args(); PW, PH = map(int, a.panel.split("x")); HEAD, FOOT = 124, 96
OUT = {"missed_ship": "MISSED THE SHIP", "landed": "LANDED", "caught": "CAUGHT BY THE TOWER", "hit_tower": "HIT THE TOWER", "catch_miss": "MISSED THE CATCH", "touchdown_fail": "FAILED LANDING",
       "tipped_after_contact": "TIPPED OVER", "tilt_over": "TUMBLED", "out_of_bounds": "FLEW OFF COURSE", "timeout": "RAN OUT OF TIME"}
fl = []
for s in a.flight:
    label, path = s.split("=", 1); D = json.load(open(path)); F = D["frames"]; ev = D["events"]
    fl.append(dict(label=label, path=path, D=D, end=F[-1]["t"], td=(ev.get("captured") or F[-1]["t"]) if D["catch"] else (ev.get("touchdown") or F[-1]["t"])))
first = min(f["td"] for f in fl); T0 = math.floor(max(0.0, first - a.before) * a.fps) / a.fps; T1 = max(f["end"] for f in fl)
cams = [(c.split(":")[0], float(c.split(":")[1]) if ":" in c else None) for c in a.cams.split(",")]
for f in fl:
    n = int((f["end"] - T0) * a.fps + 1e-6); f["end"] = T0 + n / a.fps; t = T0; edl = []
    for c, sw in cams:
        b = f["end"] if sw is None else min(f["end"], T0 + round((first + sw - T0) * a.fps) / a.fps)
        if b - t > 1e-6: edl.append(f"{c}:{t:.5f}:{b:.5f}"); t = b
    tag = "sbs_" + os.path.basename(os.path.dirname(os.path.abspath(f["path"]))) + "_" + os.path.splitext(os.path.basename(f["path"]))[0]
    f["work"] = os.path.join(a.work, tag, "final")
    if not a.composite_only:
        print("render", f["label"], edl, flush=True)
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts/make_video.py"), "--traj", f["path"], "--edl", ",".join(edl), "--res", f"{2 * round(PW * a.ss / 2)}x{2 * round(PH * a.ss / 2)}", "--samples", str(a.samples),
                        "--workers", str(a.workers), "--no-overlay", "--hold", "0", "--work", a.work, "--fps", str(a.fps), "--out", os.path.join(a.work, tag + ".mp4")] + (["--resume"] if a.resume else []), check=True, cwd=ROOT)
    f["n"] = len(os.listdir(f["work"]))


def state(F, t):
    lo, hi = 0, len(F) - 1
    while lo < hi:
        m = (lo + hi + 1) // 2
        if F[m]["t"] <= t: lo = m
        else: hi = m - 1
    A, B = F[lo], F[min(lo + 1, len(F) - 1)]; u = 0 if B["t"] == A["t"] else min(max((t - A["t"]) / (B["t"] - A["t"]), 0), 1)
    return [[x + (y - x) * u for x, y in zip(A[k], B[k])] for k in ("pos", "vel")]


W, H = PW * len(fl), HEAD + PH + FOOT; H += H % 2; out = os.path.join(a.work, "sbs_frames"); shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
fT, fN, fL, fB, fR, fU = font(40, True), font(24), font(30, True), font(42, True), font(32, True), font(20)
N = max(f["n"] for f in fl); hold = int(a.hold * a.fps)
for k in range(N + hold):
    im = Image.new("RGB", (W, H), (9, 13, 20)); d = ImageDraw.Draw(im, "RGBA"); t = T0 + min(k, N - 1) / a.fps
    d.text((32, 18), a.title, font=fT, fill=(240, 244, 248)); d.text((32, 76), a.end_note if (a.end_note and k >= N - 1.5 * a.fps) else a.note, font=fN, fill=(168, 180, 195))
    for i, f in enumerate(fl):
        x0 = i * PW; kk = min(k, f["n"] - 1); D = f["D"]; over = t >= f["td"] - 1e-6
        p = Image.open(os.path.join(f["work"], f"{kk:05d}.png")).convert("RGB").resize((PW, PH), Image.LANCZOS)
        if kk < k and not D["success"]: p = ImageEnhance.Brightness(p).enhance(1 - 0.35 * min((k - kk) / a.fps, 1))
        im.paste(p, (x0, HEAD))
        d.rounded_rectangle((x0 + 24, HEAD + 22, x0 + 56 + d.textlength(f["label"], font=fL), HEAD + 74), 8, fill=(6, 10, 16, 185)); d.text((x0 + 40, HEAD + 30), f["label"], font=fL, fill=(255, 255, 255))
        ps, v = state(D["frames"], min(t, f["td"])); tx, ty = D["tower_xy"] if D["catch"] else (0, 0)
        if D["catch"]:      # the catch is judged at the pins, not at the centre of mass
            w_, x_, y_, z_ = min(D["frames"], key=lambda q: abs(q["t"] - min(t, f["td"])))["quat"]
            ps = [p_ + D["pin_height"] * u_ for p_, u_ in zip(ps, (2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)))]
        h = ps[2] - D["catch_height"] if D["catch"] else ps[2] - D["vehicle"]["l_bottom"]
        cells = [(f"{math.dist(v, (0, 0, 0)) * 3.6:,.0f} km/h", "speed"), (f"{max(h, 0):,.0f} m", "above the arms" if D["catch"] else "altitude"),
                 (f"{math.hypot(ps[0] - tx, ps[1] - ty):.1f} m", "sideways from " + ("the catch point" if D["catch"] else "pad centre"))]
        for j, (big, small) in enumerate(cells):
            cx = x0 + 40 + j * (PW - 40) // 3; d.text((cx, HEAD + PH + 14), big, font=fR, fill=(236, 240, 245)); d.text((cx, HEAD + PH + 58), small, font=fU, fill=(140, 152, 168))
        if over:
            ok = D["success"]; msg = OUT.get(D["outcome"], D["outcome"]) + (f" AT {math.dist(v, (0, 0, 0)) * 3.6:.0f} KM/H" if D["outcome"] == "hit_tower" else ""); w = d.textlength(msg, font=fB); y = HEAD + 100
            d.rounded_rectangle((x0 + 24, y, x0 + 68 + w, y + 72), 10, fill=(24, 138, 72, 240) if ok else (196, 44, 38, 240)); d.text((x0 + 46, y + 10), msg, font=fB, fill=(255, 255, 255))
    d.rectangle((PW - 2, HEAD, PW + 1, H), fill=(9, 13, 20)); im.save(os.path.join(out, f"{k:05d}.png"), compress_level=1)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", os.path.join(out, "%05d.png"), "-c:v", "libx264", "-crf", a.crf, "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], check=True)
print("WROTE", a.out, N + hold, "frames")
