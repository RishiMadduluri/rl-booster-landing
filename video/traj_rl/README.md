The flights that were here came from the MuJoCo model before its 2026-12-22 mass fix and have been removed.
Corrected flights: `video/traj_landing_rl` (noisy landing) and `video/traj_catch_rl` (tower catch). Each folder's
`summary.json` gives the seed, how many of all starts each controller landed, and which starts were kept (the windiest
starts that the classical controller loses and RL lands).
