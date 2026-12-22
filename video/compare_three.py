"""Join three same-start flights (cmpf/a_, b_, c_ frames, 640x1080 each) into one labelled 1080p comparison."""
import glob, json, math, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from PIL import Image, ImageDraw, ImageFont
F = lambda s, b=True: ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", s, index=1 if b else 0)
P = [("a", "ORIGINAL CONTROLLER", 14), ("b", "TUNED + FILTER", 33), ("c", "RL + CLASSICAL", 31)]
T0, FPS, HOLD = 15.0, 30, 3.0
D = {k: json.load(open(f"cmp_{k}.json")) for k, *_ in P}; N = {k: len(glob.glob(f"cmpf/{k}_*.png")) for k, *_ in P}
n = max(N.values()) + int(HOLD * FPS)
def state(d, t): return min(d["frames"], key=lambda f: abs(f["t"] - t))
def frame(i):
    out = Image.new("RGB", (1920, 1080)); t = T0 + i / FPS
    for j, (k, name, won) in enumerate(P):
        im = Image.open(f"cmpf/{k}_{min(i + 1, N[k]):04d}.png").convert("RGB"); out.paste(im, (640 * j, 0))
    sh = Image.new("RGBA", out.size, (0, 0, 0, 0)); d = ImageDraw.Draw(sh)
    for y in range(210): d.line((0, y, 1920, y), fill=(0, 0, 0, int(150 * (1 - y / 210))))
    for y in range(230): d.line((0, 1079 - y, 1920, 1079 - y), fill=(0, 0, 0, int(190 * (1 - y / 230))))
    for j, (k, name, won) in enumerate(P):
        x = 640 * j + 32; f = state(D[k], t); td = D[k]["events"]["touchdown"]; end = D[k]["frames"][-1]; W = (255, 255, 255, 240); G = (205, 210, 215, 230)
        if j: d.line((640 * j, 0, 640 * j, 1080), fill=(255, 255, 255, 160), width=2)
        d.text((x, 62), name, font=F(34), fill=W); d.text((x, 104), f"Landed {won} of the 48 starts in this set", font=F(20, False), fill=G)
        v = math.sqrt(sum(c * c for c in f["vel"])) * 3.6 if t < td else 0; h = max(f["pos"][2] - D[k]["vehicle"]["l_bottom"], 0) if t < td else 0
        d.text((x, 968), "SPEED", font=F(16), fill=G); d.text((x, 988), f"{v:,.0f} km/h", font=F(32), fill=W)
        d.text((x + 230, 968), "ALTITUDE", font=F(16), fill=G); d.text((x + 230, 988), f"{h:,.0f} m", font=F(32), fill=W)
        if t > td + 0.4:
            m = math.hypot(*end["pos"][:2]); ok = D[k]["success"]
            s = f"LANDED, {m:.1f} m from centre" if ok else f"MISSED THE PAD by {m:.0f} m"
            d.rounded_rectangle((x, 905, x + 40 + d.textlength(s, font=F(26)), 951), 8, fill=(24, 120, 70, 235) if ok else (170, 45, 40, 235)); d.text((x + 20, 914), s, font=F(26), fill=(255, 255, 255, 255))
    d.text((32, 24), "SIMULATION  |  Same start, same 9 m/s wind, noisy sensors, randomised rocket  |  Chosen flight, not the average", font=F(20), fill=(255, 255, 255, 235))
    Image.alpha_composite(out.convert("RGBA"), sh).convert("RGB").save(f"cmpo/{i:05d}.png", compress_level=1)
if __name__ == "__main__":
    os.makedirs("cmpo", exist_ok=True); [os.remove(f) for f in glob.glob("cmpo/*.png")]
    with ProcessPoolExecutor(4) as ex: list(ex.map(frame, range(n) if len(sys.argv) < 3 else map(int, sys.argv[2:]), chunksize=8))
    if len(sys.argv) == 2:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", "cmpo/%05d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-movflags", "+faststart", sys.argv[1]], check=True); print("WROTE", sys.argv[1], n)
