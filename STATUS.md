# Status, 2026-12-22 02:40 EST
**Done:** final test on never-seen starts for the noisy landing and the tower catch, both simulators (`results/final/README.md`). MuJoCo mass bug and
fast-simulator tower bug fixed with tests. Branch `accurate-vehicle` still has the old MuJoCo code and needs commit `ccf9faf`.

**Running**
- HPC3 job 60857373 `bcatch_tower` (backup 60857374): catch models trained further against the correct tower. Compare the validation score in
  `train.log` at update 0 with the best one. On success, `push_tower` puts the models on branch `hpc3-models`. If they are better on validation,
  run the held-out catch test for them once and report them beside the current ones.
- Mac, one render at a time: side-by-sides (landing start 35, catch start 40), then full-length RL landing (start 56) and RL catch (start 40).

**Next:** check every video frame by frame, copy to `videos/`, send small copies, final README pass.

**Renderer:** `video/blender5_mac.patch` applies with `patch -p1` on `accurate-vehicle` (Blender 5, macOS, continuous sea, close-up catch camera);
`video/side_by_side.py` makes the comparisons.
