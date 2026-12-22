#!/bin/bash
# After the catch onboard fix: resume the full Falcon 9 onboard view, then the cinematic finish.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
while pgrep -f "make_video.py.*catch_onboard_fix" > /dev/null; do sleep 15; done
T=video/traj_f9/landing_burn_f9_Cascade_falcon9_b5_real_06.json
python3 scripts/make_video.py --traj $T --cut onboard_top --samples 10 --resume --out video/out/landing_onboard_v2.mp4
python3 scripts/make_video.py --traj $T --edl "cine:12.4:end" --samples 10 --resume --out video/out/landing_cinematic_v2.mp4
