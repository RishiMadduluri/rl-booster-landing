"""Render one flight as a webcast-style MP4: onboard camera on the left, ground / chase / deck cameras on the right,
telemetry strip along the bottom. Physics is MuJoCo; the picture is the showcase page's three.js scene, driven by a
fixed clock and captured frame by frame, so the video is smooth however slow the machine is.

  python scripts/render_video.py --task landing_burn --controller cascade --out videos/cascade.mp4
  python scripts/render_video.py --task landing_burn --checkpoint runs/x/best.pt --out videos/rl.mp4
Needs: pip install playwright, Google Chrome, ffmpeg. --index picks the start; the default is the first success, and
the success count over all --episodes starts is printed so a hand-picked flight is never mistaken for the average.
"""
import argparse, json, os, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

CLOCK = """(() => { let now = 0, cb = null, s = 12345;
  performance.now = () => now;
  window.requestAnimationFrame = f => { cb = f; return 1; };
  Math.random = () => { s = (s * 1664525 + 1013904223) % 4294967296; return s / 4294967296; };
  window.__ready = () => cb !== null;
  window.__step = ms => { now += ms; const f = cb; cb = null; f(now); }; })()"""
CSS = """#stage{position:fixed!important;inset:0;height:100vh!important;border:0!important;z-index:9}
  header,section,#controls,#scenblurb{visibility:hidden} body{overflow:hidden} .badge,.strip .arc{transition:none!important}"""


def fly(a):
    import torch
    from booster.env import CODE_NAMES
    from booster.mujoco_env import MujocoBoosterEnv
    from booster.controllers import CascadeController, cascade_from_gains
    from booster.evaluate import run_episodes
    from booster.ppo import Agent, PPOConfig
    env = MujocoBoosterEnv(a.episodes, a.task, seed=a.seed)
    if a.checkpoint:
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        agent = Agent(PPOConfig(**{**ck["cfg"], "device": "cpu"}), env); agent.load(a.checkpoint)
        fn, label = (lambda e: agent(e)), f"RL ({ck['cfg']['mode']} PPO)"
    else:
        c, label = CascadeController(env.veh, env.world), "Classical cascade"
        if a.gains:
            c, label = cascade_from_gains(json.load(open(a.gains))[a.task]["params"], env.veh, env.world), "Classical cascade (tuned)"
        fn = lambda e: c(e.state())
    label = a.label or label
    res, traj = run_episodes(env, fn, record=a.episodes)
    codes = [CODE_NAMES[int(c)] for c in res["code"]]
    wins = [i for i, c in enumerate(codes) if c in ("landed", "caught")]
    i = a.index if a.index >= 0 else (wins[0] if wins else 0)
    print(f"{label} on {a.task}: {len(wins)}/{len(codes)} starts succeeded (seed {a.seed}); showing start {i}: {codes[i]}", flush=True)
    nice = {"landed": "LANDED", "caught": "CAUGHT", "touchdown_fail": "HARD LANDING", "tipped_after_contact": "TIPPED OVER",
            "catch_miss": "MISSED THE ARMS"}.get(codes[i], codes[i].replace("_", " ").upper())
    run = dict(outcome=codes[i], label_outcome=nice, success=i in wins, frames=traj[i], fuel=float(res["fuel"][i]))
    T = env.task
    return dict(vehicle=asdict(env.veh), pad_radius=T.pad_radius, tower_xy=list(T.tower_xy), catch_height=T.catch_height,
                pin_height=T.pin_height, controllers=[label],
                scenarios=[dict(id=a.task, name=a.task, catch=T.catch, controllers=[label], episodes=[dict(runs={label: run})])])


def capture(job):
    """Render frames [lo, hi) to one lossless-ish segment. Earlier frames are stepped but not saved (plume history)."""
    from playwright.sync_api import sync_playwright
    html, seg, lo, hi, fps, w, h, scale = job
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(fps), "-c:v", "mjpeg", "-i", "-",
                           "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", seg], stdin=subprocess.PIPE)
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", args=["--use-angle=metal"] if sys.platform == "darwin" else ["--use-gl=egl"])
        pg = b.new_page(viewport=dict(width=w, height=h), device_scale_factor=scale)
        errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.add_init_script(CLOCK); pg.goto("file://" + html, wait_until="networkidle"); pg.add_style_tag(content=CSS)
        pg.wait_for_function("window.__ready()", polling=100, timeout=30000)
        pg.evaluate("n => { for (let i = 0; i < n; i++) window.__step(%f) }" % (1000 / fps), lo)
        for _ in range(lo, hi):
            pg.evaluate("window.__step(%f)" % (1000 / fps))
            ff.stdin.write(pg.screenshot(type="jpeg", quality=95))
        b.close()
    ff.stdin.close()
    if ff.wait() or errs:
        raise RuntimeError(f"segment {seg}: {errs}")
    return seg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="landing_burn"); p.add_argument("--controller", default="cascade", choices=["cascade"])
    p.add_argument("--gains", default="", help="JSON of tuned cascade gains"); p.add_argument("--checkpoint", default="")
    p.add_argument("--label", default=""); p.add_argument("--seed", type=int, default=777); p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--index", type=int, default=-1); p.add_argument("--fps", type=int, default=30); p.add_argument("--hold", type=float, default=2.5)
    p.add_argument("--width", type=int, default=1280); p.add_argument("--height", type=int, default=720); p.add_argument("--scale", type=float, default=1.5)
    p.add_argument("--jobs", type=int, default=3); p.add_argument("--out", default="videos/landing.mp4")
    p.add_argument("--seconds", type=float, default=0, help="only the last N seconds (quick look)")
    a = p.parse_args(); t0 = time.time()
    data = fly(a)
    ep = next(iter(data["scenarios"][0]["episodes"][0]["runs"].values()))
    n = int((ep["frames"][-1]["t"] + a.hold) * a.fps); first = max(0, n - int(a.seconds * a.fps)) if a.seconds else 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        tpl = open(os.path.join(ROOT, "booster", "showcase_template.html")).read()
        html = os.path.join(d, "v.html")
        open(html, "w").write(tpl.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")))
        cut = [first + (n - first) * k // a.jobs for k in range(a.jobs + 1)]
        jobs = [(html, os.path.join(d, f"s{k}.mp4"), cut[k], cut[k + 1], a.fps, a.width, a.height, a.scale) for k in range(a.jobs)]
        with ProcessPoolExecutor(a.jobs) as ex:
            segs = list(ex.map(capture, jobs))
        lst = os.path.join(d, "l.txt"); open(lst, "w").write("".join(f"file '{s}'\n" for s in segs))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c:v", "libx264", "-preset", "medium",
                        "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], check=True)
    print(f"wrote {a.out}: {n - first} frames, {(n - first) / a.fps:.1f} s of video in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
