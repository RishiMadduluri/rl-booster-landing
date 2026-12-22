#!/bin/bash
# Follows the broadcast render: Super Heavy catch cut, full onboard, cinematic finish of the Falcon 9 landing.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
while pgrep -f "make_video.py.*landing_broadcast_v2" > /dev/null; do sleep 20; done
T=video/traj_f9/landing_burn_f9_Cascade_falcon9_b5_real_06.json
C=video/traj_sh_ok/catch_sh_Cascade_tuned_12.json
python3 scripts/make_video.py --traj $C --edl "tracker:9:14,onboard_top:14:20,cine:20:25.5,tower:25.5:31,arm:31:end" --samples 10 --out video/out/catch_broadcast_v2.mp4
python3 scripts/make_video.py --traj $T --cut onboard_top --samples 10 --out video/out/landing_onboard_v2.mp4
python3 scripts/make_video.py --traj $T --edl "cine:12.4:end" --samples 10 --out video/out/landing_cinematic_v2.mp4
