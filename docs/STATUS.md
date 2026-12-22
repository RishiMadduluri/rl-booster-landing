# Status, 2026-12-22 06:40 EST
**Done**
- Final test on never-seen starts for the noisy landing and the tower catch, both simulators: `results/final/README.md`.
- RL catch models retrained against the full-height tower (`bcatch_tower`, on branch `hpc3-models`) replaced the first version (`bcatch_wide`).
- MuJoCo mass bug and fast-simulator tower bug fixed with tests. Branch `accurate-vehicle` still has the old MuJoCo code and needs commit `ccf9faf`.
- Full-quality videos in `videos/` (not in git, two are over GitHub's 100 MB limit), checked for jumps and flicker: `side_by_side_landing`, `side_by_side_catch`, `full_rl_landing`, `full_rl_catch`.
  The catch videos fly the first version of the RL catch models (seed 0). The older videos there came from the faulty MuJoCo model.

- Project page: `page/index.html` with poster images; with its four `.mp4` files (1080p, 10 to 16 MB each) in git. Hosted privately only.

**Next:** anything public waits for Rishi's yes.

**Renderer:** `video/blender5_mac.patch` applies with `patch -p1` on `accurate-vehicle` (Blender 5, macOS, continuous sea, close-up catch camera);
`video/side_by_side.py` makes the comparisons. Full videos: `make_video.py --res 1920x1080 --samples 16 --workers 2 --hold 0` with
`--edl tracker:0:7,onboard_top:7:10,cine_wide:10:26.3,deck:26.3:31.6,aerial:31.6:end` (landing, 3 s of landed pose added) and
`--edl tracker:0:7,cine_wide:7:22,tower:22:30.4,catch_close:30.4:end` (catch).
