#!/bin/bash
# Accurate-model renders: broadcast cut, full onboard view, full cinematic chase of one Falcon 9 landing.
cd "$(dirname "$0")/.."
T=${T:-video/traj_f9/landing_burn_f9_Cascade_falcon9_b5_real_06.json}
export OMP_NUM_THREADS=1
python3 scripts/make_video.py --traj $T --cut broadcast   --out video/out/landing_broadcast_v2.mp4
python3 scripts/make_video.py --traj $T --cut onboard_top --out video/out/landing_onboard_v2.mp4
python3 scripts/make_video.py --traj $T --cut cine        --out video/out/landing_cinematic_v2.mp4
