# Status, 2026-12-22 04:10 EST
**Done:** final test on never-seen starts for the noisy landing and the tower catch, both simulators (`results/final/README.md`). MuJoCo mass bug and
fast-simulator tower bug fixed with tests. Branch `accurate-vehicle` still has the old MuJoCo code and needs commit `ccf9faf`.

**Running**
- HPC3 job 60857373 `bcatch_tower` (backup 60857374): catch models trained further against the correct tower. Compare the validation score in
  `train.log` at update 0 with the best one. On success, `push_tower` puts the models on branch `hpc3-models`. If they are better on validation,
  run the held-out catch test for them once and report them beside the current ones.
- Mac: final full-length RL landing (start 56) and RL catch (start 40), `broadcast2_*.mp4` in the session scratchpad (`vid2/`).
  The first versions (`broadcast_*.mp4`) cropped the rocket and are not to be used.

**Finished videos:** `videos/side_by_side_landing.mp4` and `videos/side_by_side_catch.mp4`, checked and sent.

**Next:** check both full-length videos frame by frame, copy to `videos/`, send small copies, final README pass.

**Renderer:** `video/blender5_mac.patch` applies with `patch -p1` on `accurate-vehicle` (Blender 5, macOS, continuous sea, close-up catch camera);
`video/side_by_side.py` makes the comparisons.
