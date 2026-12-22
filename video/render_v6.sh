#!/bin/bash
# Catch: once the 1080p render finishes, re-render its chase and orbit shots with the wider framing (other frames kept),
# then the start 70 comparison and the 1080p landing.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
while pgrep -f "make_video.py.*catch_broadcast_v4" > /dev/null; do sleep 20; done
rm -rf /tmp/booster_video/catch_broadcast_v4/s02_* /tmp/booster_video/catch_broadcast_v4/s03_*
python3 scripts/make_video.py --traj video/traj_sh_ok/catch_sh_Cascade_tuned_12_ext.json --cut broadcast --res 1920x1080 --samples 8 \
    --hold 0 --resume --out video/out/catch_broadcast_v4.mp4
python3 video/compare_video.py --out video/out/compare_start70.mp4 --samples 10 --workers 4 --resume --trim 4 \
    --flight "Classical controller (tuned cascade + Kalman filter)=video/traj_rl_v2/landing_burn_sensed_Tuned_Kalman_filter_70.json" \
    --flight "Reinforcement learning (gain-scheduling policy)=video/traj_rl_v2/landing_burn_sensed_RL_seed_0_sched_70.json" \
    --title "Same start, two controllers: 12 m/s wind, noisy sensors"
T=video/traj_f9/landing_burn_f9_Cascade_falcon9_b5_real_06.json
python3 scripts/make_video.py --traj $T --cut broadcast --res 1920x1080 --samples 8 --resume --out video/out/landing_broadcast_v3.mp4
echo ALL_DONE
