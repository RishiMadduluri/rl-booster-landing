# Status, 2026-12-22 06:40 EST
**Done**
- Final test on never-seen starts for the noisy landing and the tower catch, both simulators: `results/final/README.md`.
- RL catch models retrained against the full-height tower (`bcatch_tower`, on branch `hpc3-models`) replaced the first version (`bcatch_wide`).
- MuJoCo mass bug and fast-simulator tower bug fixed with tests.
- Full-quality videos in `videos/` (not in git, two are over GitHub's 100 MB limit), checked for jumps and flicker: `side_by_side_landing`, `side_by_side_catch`, `full_rl_landing`, `full_rl_catch`.
  The catch videos fly the first version of the RL catch models (seed 0). The older videos there came from the faulty MuJoCo model.

- Videos and results are in the README; the clips and four 1080p `.mp4` files (10 to 16 MB each) are in `media/`. The old HTML page was removed on Dec 22; a private hosted copy still exists.

- Branch `merge-accurate-vehicle` brings in the cloud session's `accurate-vehicle` work: sourced Falcon 9 and Super Heavy presets, the webcast
  telemetry fit and new 3D models. The tower and arms now move out with the stage's radius in both simulators. The final models fly exactly as
  before, and the branch's own results (Super Heavy catch 296 of 300, accurate Falcon 9 266 of 500, residual RL 254 of 500) are unchanged.

**Next:** anything public waits for Rishi's yes.

**Renderer:** `video/blender5_mac.patch` applies with `patch -p1` to the renderer at commit `d02385b`, not to later versions (Blender 5, macOS, continuous sea, close-up catch camera);
`video/side_by_side.py` makes the comparisons. Full videos: `make_video.py --res 1920x1080 --samples 16 --workers 2 --hold 0` with
`--edl tracker:0:7,onboard_top:7:10,cine_wide:10:26.3,deck:26.3:31.6,aerial:31.6:end` (landing, 3 s of landed pose added) and
`--edl tracker:0:7,cine_wide:7:22,tower:22:30.4,catch_close:30.4:end` (catch).
