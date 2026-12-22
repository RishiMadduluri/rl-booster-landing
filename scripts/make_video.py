"""Render webcast-style MP4s of a flown landing with Blender, then add a broadcast overlay and encode with ffmpeg.

  python3 scripts/make_video.py --traj video/traj/landing_burn_Cascade_tuned_03.json --cut broadcast --out video/out/broadcast.mp4
  python3 scripts/make_video.py --traj ... --cut onboard_top --out video/out/onboard.mp4      # one camera, whole flight
  python3 scripts/make_video.py --traj ... --cut chase,deck --out video/out/x.mp4 --edl "chase:0:20,deck:20:end"

The broadcast cut switches cameras the way a landing webcast does: long-range tracker for the engine start,
the onboard camera looking down past a grid fin, a chase view, the engine-bay camera for leg deploy, and the
drone-ship deck camera for touchdown. Frames render in parallel Blender processes (one per worker) under xvfb.
"""
import argparse, json, math, os, subprocess, sys, shutil, concurrent.futures as cf
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(ROOT, "video", "blender_scene_v2.py")     # detailed vehicle models; v1 kept for reference


def broadcast_edl(D):
    ev = D["events"]; end = D["frames"][-1]["t"]
    ign = ev.get("ignition") or 0.0; legs = ev.get("legs") or end - 8; td = ev.get("touchdown") or end - 2
    if D.get("catch"):
        cap = ev.get("captured", end)     # built around the low tower shot, then an outside view through the catch and settle
        cuts = [("tracker", 0, 6.0), ("onboard_top", None, 9.0), ("chase", None, 15.0), ("cine", None, cap - 12.0),
                ("tower", None, cap - 2.6), ("catch_wide", None, end)]
    else:
        cuts = [("tracker", 0, max(ign + 2.7, 5.0)), ("onboard_top", None, min(ign + 10, legs - 8)),
                ("cine", None, legs - 2.5), ("onboard_engine", None, legs + 2.6), ("cine", None, td - 2.2),
                ("deck", None, end)]
    out, t = [], 0.0
    for cam, a, b in cuts:
        a = t if a is None else a
        b = min(b, end)
        if b - a > 0.5:
            out.append((cam, a, b)); t = b
    if out[-1][2] < end:
        out[-1] = (out[-1][0], out[-1][1], end)
    return out


def parse_edl(s, end):
    out = []
    for part in s.split(","):
        cam, a, b = part.split(":")
        out.append((cam, float(a), end if b == "end" else float(b)))
    return out


def render_range(args):
    traj, cam, t0, t1, fps, res, samples, prefix = args[:8]
    resume = len(args) > 8 and args[8]
    seg0 = args[9] if len(args) > 9 else t0
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    cmd = ["xvfb-run", "-a", "blender", "-b", "-noaudio", "--python", SCENE, "--", "--traj", traj, "--camera", cam,
           "--start", f"{t0:.4f}", "--end", f"{t1:.4f}", "--fps", str(fps), "--res", res, "--samples", str(samples),
           "--out", prefix, "--seg-start", f"{seg0:.4f}"] + (["--resume"] if resume else [])
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if "DONE" not in r.stdout:
        sys.stderr.write(r.stdout[-2000:] + r.stderr[-2000:])
        raise RuntimeError(f"render failed {cam} {t0}-{t1}")
    return prefix


# ------------------------------------------------------------------ overlay
def font(size, bold=False):
    for f in (["DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"] if bold else ["DejaVuSans.ttf", "LiberationSans-Regular.ttf"]):
        for d in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation"):
            p = os.path.join(d, f)
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
    return ImageFont.load_default()


import numpy as np


class Post:
    """Camera-and-lens finish: a little barrel distortion and colour fringing on the onboard cameras, highlight
    bloom, vignette and fine film grain on everything. Cheap numpy work done after Blender."""

    def __init__(self, W, H, seed=0):
        self.W, self.H = W, H; self.rng = np.random.default_rng(seed)
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        nx, ny = (x - W / 2) / (W / 2), (y - H / 2) / (W / 2)
        r2 = nx * nx + ny * ny
        self.vig = (1.0 - 0.28 * np.clip(r2 / 1.2, 0, 1) ** 1.3)[..., None].astype(np.float32)
        k = 0.16                                  # barrel distortion for the onboard lenses
        f = 1 + k * r2
        self.map = {}
        for ch, sc in ((0, 1.004), (1, 1.0), (2, 0.996)):     # slight lateral colour fringing
            sx = np.clip(W / 2 + nx * f * sc * (W / 2) / (1 + k * 0.55), 0, W - 1)
            sy = np.clip(H / 2 + ny * f * sc * (W / 2) / (1 + k * 0.55), 0, H - 1)
            self.map[ch] = (sy.astype(np.int32), sx.astype(np.int32))

    def __call__(self, im, cam):
        a = np.asarray(im.convert("RGB"), dtype=np.float32)
        if cam.startswith("onboard"):
            a = np.stack([a[self.map[c][0], self.map[c][1], c] for c in range(3)], -1)
        lum = a.mean(-1)
        hi = Image.fromarray(np.clip((a - 232) * 6.0, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(self.W / 70))
        a = a + 0.35 * np.asarray(hi, dtype=np.float32)
        a = a * self.vig
        a = a + self.rng.normal(0, 2.6, a.shape[:2])[..., None]
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


class Overlay:
    """Bottom-of-frame webcast graphic: booster speed and altitude at left, mission clock on a curved
    timeline in the middle with the flight's events as dots, engine and vertical-speed readout at right."""

    def __init__(self, D, W, H):
        self.D, self.W, self.H = D, W, H
        s = H / 720
        self.s = s
        self.f_big, self.f_mid, self.f_small, self.f_tiny = font(int(32 * s), True), font(int(22 * s), True), font(int(16 * s), True), font(int(14 * s), True)
        self.f_lab = font(int(17 * s), True); self.f_banner = font(int(26 * s), True)
        ev = D["events"]; self.events = []
        if ev.get("ignition") is not None and not ev.get("lit_at_start"):
            self.events.append((ev["ignition"], "LANDING BURN"))
        if ev.get("legs") is not None and not D.get("catch"):
            self.events.append((ev["legs"], "LEGS DEPLOY"))
        if ev.get("touchdown") is not None:
            self.events.append((ev["touchdown"], "CATCH" if D.get("catch") else "TOUCHDOWN"))
        self.t_end = D["frames"][-1]["t"]
        self.l_bottom = D["vehicle"]["l_bottom"]

    def state(self, t):
        F = self.D["frames"]
        i = min(int(t * 20), len(F) - 1)
        while i + 1 < len(F) and F[i + 1]["t"] <= t:
            i += 1
        return F[i]

    def draw(self, im, t, cam):
        W, H, s = self.W, self.H, self.s
        st = self.state(t)
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(layer)
        # soft dark band at the bottom so white text reads over a bright plume
        band = Image.new("L", (1, H), 0)
        for y in range(H):
            band.putpixel((0, y), int(150 * max(0, (y - H * 0.72) / (H * 0.28)) ** 1.4))
        shade = Image.new("RGBA", (W, H), (0, 0, 0, 255)); shade.putalpha(band.resize((W, H)))
        im = Image.alpha_composite(im.convert("RGBA"), shade)
        white = (255, 255, 255, 235); grey = (200, 205, 210, 200)
        vx, vy, vz = st["vel"]; speed = math.sqrt(vx * vx + vy * vy + vz * vz) * 3.6
        alt = max(st["pos"][2] - self.l_bottom, 0.0) / 1000.0
        if st.get("landed_hold"):
            speed, alt = 0.0, 0.0
        # left block: booster telemetry
        x0, yb = int(34 * s), H - int(30 * s)
        d.text((x0, yb - int(96 * s)), "BOOSTER", font=self.f_small, fill=grey)
        d.line((x0, yb - int(78 * s), x0 + int(170 * s), yb - int(78 * s)), fill=(255, 255, 255, 120), width=max(1, int(s)))
        d.text((x0, yb - int(70 * s)), "SPEED", font=self.f_tiny, fill=grey)
        d.text((x0, yb - int(56 * s)), f"{speed:,.0f}", font=self.f_big, fill=white)
        sp_s = f"{speed:,.0f}"; d.text((x0 + d.textlength(sp_s, font=self.f_big) + int(6 * s), yb - int(46 * s)), "KM/H", font=self.f_tiny, fill=grey)
        d.text((x0 + int(168 * s), yb - int(70 * s)), "ALTITUDE", font=self.f_tiny, fill=grey)
        if alt >= 1:
            alt_s, unit = f"{alt:.1f}", "KM"
        else:                                    # final approach: metres, like the webcasts switch to
            alt_s, unit = f"{alt * 1000:,.0f}", "M"
        if self.D.get("catch"):                  # for a catch, height of the catch pins above the arms
            pin = st["pos"][2] + self.D["pin_height"] - self.D["catch_height"]
            if pin < 250:
                alt_s = f"{max(pin, 0):,.0f}"; unit = "M TO ARMS"
        d.text((x0 + int(168 * s), yb - int(56 * s)), alt_s, font=self.f_big, fill=white)
        d.text((x0 + int(168 * s) + d.textlength(alt_s, font=self.f_big) + int(6 * s), yb - int(46 * s)), unit, font=self.f_tiny, fill=grey)
        if speed < 100:                          # slow enough that km/h stops meaning much: show the sink rate too
            d.text((x0, yb - int(14 * s)), f"DESCENT {max(-vz, 0):.1f} M/S", font=self.f_tiny, fill=grey)
        # right block: engine and vertical speed
        xr = W - int(34 * s)
        thr = st["thrust"] if st.get("lit", True) else 0.0
        def rtext(y, txt, f, fill):
            d.text((xr - d.textlength(txt, font=f), y), txt, font=f, fill=fill)
        rtext(yb - int(96 * s), "ENGINE", self.f_small, grey)
        d.line((xr - int(170 * s), yb - int(78 * s), xr, yb - int(78 * s)), fill=(255, 255, 255, 120), width=max(1, int(s)))
        rtext(yb - int(70 * s), "THROTTLE", self.f_tiny, grey)
        rtext(yb - int(56 * s), f"{100 * thr:.0f}%" if thr > 0.01 else "OFF", self.f_big, white)
        bx = xr - int(170 * s); by = yb - int(14 * s)
        d.rectangle((bx, by, xr, by + int(4 * s)), fill=(255, 255, 255, 60))
        d.rectangle((bx, by, bx + int(170 * s * min(thr, 1)), by + int(4 * s)), fill=(255, 255, 255, 230))
        # centre: curved timeline with the mission clock
        cx = W / 2; R = 430 * s; cy = H - int(50 * s) + R; A = 38
        deg_per_s = 2.4                  # the arc scrolls: about 16 s either side of now
        arc_box = (cx - R, cy - R, cx + R, cy + R)
        d.arc(arc_box, 270 - A, 270 + A, fill=(255, 255, 255, 110), width=max(2, int(2 * s)))
        # elapsed part of the arc brighter
        start_ang = 270 - min(t * deg_per_s, A)
        d.arc(arc_box, start_ang, 270, fill=(255, 255, 255, 230), width=max(2, int(3 * s)))
        for te, name in self.events:
            ang = 270 + (te - t) * deg_per_s
            if abs(ang - 270) > A - 4:          # keep event labels clear of the arc ends
                continue
            a = math.radians(ang); px, py = cx + R * math.cos(a), cy + R * math.sin(a)
            r = 6 * s; passed = te <= t
            d.ellipse((px - r, py - r, px + r, py + r), outline=(255, 255, 255, 240), width=max(2, int(2 * s)),
                      fill=(255, 255, 255, 240) if passed else (20, 20, 25, 200))
            tw = d.textlength(name, font=self.f_tiny)
            if abs(ang - 270) > 17:               # the clock text sits at the centre of the arc
                d.text((px - tw / 2, py - r - int(17 * s)), name, font=self.f_tiny, fill=white if not passed else grey)
        pass
        clock = "SIM TIME %02d:%02d" % (int(t) // 60, int(t) % 60)
        tw = d.textlength(clock, font=self.f_mid)
        d.text((cx - tw / 2, cy - R + int(10 * s)), clock, font=self.f_mid, fill=white)
        lab = {"onboard_top": "ONBOARD", "onboard_engine": "ONBOARD", "chase": "CHASE", "cine": "CHASE", "deck": "DECK CAM",
               "tracker": "TRACKING", "tower": "TOWER CAM", "arm": "ARM CAM", "catch_wide": "TOWER WIDE", "aerial": "AERIAL"}.get(cam, cam.upper())
        m = int(0.05 * H)                        # 5% safe margins, labels on a dark backing
        for txt, x_right in ((lab, True), ("SIMULATION", False)):
            tw = d.textlength(txt, font=self.f_lab); pad = int(7 * s)
            x = W - m - tw if x_right else m
            d.rounded_rectangle((x - pad, m - pad, x + tw + pad, m + int(20 * s) + pad), int(4 * s), fill=(0, 0, 0, 110))
            d.text((x, m), txt, font=self.f_lab, fill=(255, 255, 255, 230))
        ev = self.D["events"]
        if ev.get("captured") is not None and t >= ev["captured"]:   # after a catch: what is happening now
            msg = "BOOSTER CAPTURED" + ("  ·  ENGINES OFF" if ev.get("shutdown") and t >= ev["shutdown"] else "")
            tw = d.textlength(msg, font=self.f_banner); y = int(0.16 * H)
            d.rounded_rectangle((W / 2 - tw / 2 - 20 * s, y - 12 * s, W / 2 + tw / 2 + 20 * s, y + 40 * s), int(6 * s), fill=(0, 0, 0, 120))
            d.text((W / 2 - tw / 2, y), msg, font=self.f_banner, fill=(255, 255, 255, 240))
        return Image.alpha_composite(im, layer).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True); ap.add_argument("--cut", default="broadcast")
    ap.add_argument("--edl", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=30); ap.add_argument("--res", default="1280x720")
    ap.add_argument("--samples", type=int, default=12); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--work", default="/tmp/booster_video"); ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--hold", type=float, default=1.5, help="seconds to hold the last frame")
    ap.add_argument("--resume", action="store_true", help="keep frames already rendered in the work folder")
    ap.add_argument("--post-only", action="store_true", help="skip Blender; redo graphics and encoding from frames on disk")
    a = ap.parse_args()
    D = json.load(open(a.traj)); end = D["frames"][-1]["t"]
    if a.edl:
        edl = parse_edl(a.edl, end)
    elif a.cut == "broadcast":
        edl = broadcast_edl(D)
    else:
        edl = [(a.cut, 0.0, end)]
    print("EDL:", [(c, round(x, 2), round(y, 2)) for c, x, y in edl])
    tag = os.path.splitext(os.path.basename(a.out))[0]
    work = os.path.join(a.work, tag)
    if not a.resume:
        shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True); shutil.rmtree(os.path.join(work, "final"), ignore_errors=True)
    jobs, order = [], []
    for si, (cam, t0, t1) in enumerate(edl):
        n = int(round((t1 - t0) * a.fps))
        k = max(1, min(a.workers, n // 40))
        # split on whole frames so every hand-over keeps an exact 1/fps step (fractional splits made the picture jump)
        bounds = [t0 + round(n * i / k) / a.fps for i in range(k + 1)]
        for j in range(k):
            # each sub-range renders frames 1..m covering [b_j, b_{j+1}); the last frame of a sub-range is dropped
            pre = os.path.join(work, f"s{si:02d}_{j:02d}", "f_")
            jobs.append((os.path.abspath(a.traj), cam, bounds[j], bounds[j + 1], a.fps, a.res, a.samples, pre, a.resume, t0))
            order.append((si, j, cam, bounds[j], bounds[j + 1]))
    if not a.post_only:
        with cf.ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(render_range, jobs))
    W, H = map(int, a.res.split("x")); ov = Overlay(D, W, H); post = Post(W, H)
    final = os.path.join(work, "final"); os.makedirs(final)
    idx = 0
    for (si, j, cam, t0, t1), job in zip(order, jobs):
        d = os.path.dirname(job[7]); files = sorted(f for f in os.listdir(d) if f.endswith(".png"))
        last_sub = (j == max(jj for s2, jj, *_ in order if s2 == si)) and si == len(edl) - 1
        if not last_sub:
            files = files[:-1]
        for fi, f in enumerate(files):
            t = t0 + fi / a.fps
            im = post(Image.open(os.path.join(d, f)), cam)
            if not a.no_overlay:
                im = ov.draw(im, min(t, end), cam)
            im.save(os.path.join(final, f"{idx:05d}.png")); idx += 1
    last = os.path.join(final, f"{idx - 1:05d}.png")
    for _ in range(int(a.hold * a.fps)):
        shutil.copy(last, os.path.join(final, f"{idx:05d}.png")); idx += 1
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", os.path.join(final, "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-movflags", "+faststart", a.out], check=True)
    print("WROTE", a.out, idx, "frames")


if __name__ == "__main__":
    main()
