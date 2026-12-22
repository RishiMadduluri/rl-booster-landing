#!/bin/bash
# After the MuJoCo mass fix: comparisons from the corrected same-start flights, then the catch and landing videos from
# flights re-exported with the fixed model.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
python3 video/compare_video.py --out video/out/compare_landing56.mp4 --samples 10 --workers 4 --resume --trim 4 \
    --flight "Classical controller (tuned cascade + Kalman filter)=video/traj_landing_rl/landing_burn_sensed_Tuned_Kalman_filter_56.json" \
    --flight "Reinforcement learning (gain-scheduling policy)=video/traj_landing_rl/landing_burn_sensed_RL_seed_1_sched_56.json" \
    --title "Same start, two controllers: 11 m/s wind, noisy sensors"
python3 video/compare_video.py --out video/out/compare_catch40.mp4 --camera tower --samples 10 --workers 4 --resume --before 14 --after 1.6 \
    --flight "Classical controller (tuned cascade + Kalman filter)=video/traj_catch_rl/burn_catch_Tuned_Kalman_filter_40.json" \
    --flight "Reinforcement learning (gain-scheduling policy)=video/traj_catch_rl/burn_catch_RL_seed_0_sched_40.json" \
    --title "Same start, two controllers: tower catch, 7 m/s wind, noisy sensors"
python3 scripts/make_video.py --traj video/traj_sh_fix/catch_sh_tuned_13_ext.json --cut broadcast --res 1920x1080 --samples 8 \
    --hold 0 --resume --out video/out/catch_broadcast_v5.mp4
python3 scripts/make_video.py --traj video/traj_f9_fix/landing_burn_f9_tuned_06.json --cut broadcast --res 1920x1080 --samples 8 \
    --resume --out video/out/landing_broadcast_v3.mp4
echo ALL_DONE
