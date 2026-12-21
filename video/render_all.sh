#!/bin/bash
# Renders the three landing videos one after another (each uses every core).
cd "$(dirname "$0")/.."
T=${T:-video/traj/landing_burn_Cascade_tuned_03.json}
export OMP_NUM_THREADS=1
python3 scripts/make_video.py --traj $T --cut broadcast   --out video/out/landing_broadcast.mp4
python3 scripts/make_video.py --traj $T --cut onboard_top --out video/out/landing_onboard.mp4
python3 scripts/make_video.py --traj $T --cut chase       --out video/out/landing_chase.mp4
