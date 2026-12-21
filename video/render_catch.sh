#!/bin/bash
# Waits for the landing renders to finish, then renders the tower-catch broadcast cut.
cd "$(dirname "$0")/.."
while pgrep -f render_all.sh > /dev/null; do sleep 30; done
export OMP_NUM_THREADS=1
python3 scripts/make_video.py --traj ${T:-video/traj_catch/catch_Cascade_00.json} --cut broadcast --out video/out/catch_broadcast.mp4
