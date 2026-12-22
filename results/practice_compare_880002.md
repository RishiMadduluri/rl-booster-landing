# Practice comparison (seed 880002, NOT the held-out set)

> **Correction, 2026-12-22: ignore the `mujoco` rows below.** The MuJoCo model kept accelerating the stage as if it still had
> its starting mass while propellant burned. Fixed in `booster/mujoco_env.py` with a test; the held-out MuJoCo results were run
> after the fix. The `torch` rows do not use that code and stand.

Noisy sensors, wind up to 12 m/s plus gusts, randomised rocket. All controllers fly the same starts. RL = once-per-second
adjustments to the tuned cascade + Kalman filter, 3 training seeds on HPC3 at about 5e7 decisions. "by wind" is success in
2 m/s bins of mean wind from 0 to 12.

```
torch landing_burn_sensed Tuned + Kalman filter            65.1% [64.1, 66.1] fuel 5033  vs first +44.8 +/- 1.1  by wind: 0.87 0.84 0.78 0.65 0.47 0.30
torch landing_burn_sensed RL seed 2 (sched)                71.7% [70.7, 72.7] fuel 4745  vs first +51.4 +/- 1.1  by wind: 0.90 0.87 0.80 0.73 0.59 0.40
torch landing_burn_sensed RL seed 1 (sched)                72.2% [71.2, 73.1] fuel 4795  vs first +51.8 +/- 1.1  by wind: 0.92 0.88 0.81 0.74 0.58 0.39
torch landing_burn_sensed RL seed 0 (sched)                71.8% [70.8, 72.7] fuel 4743  vs first +51.4 +/- 1.1  by wind: 0.90 0.87 0.81 0.73 0.58 0.40
torch landing_burn_sensed Cascade, search-tuned            38.8% [37.8, 39.9] fuel 5004  vs first +18.4 +/- 1.1  by wind: 0.56 0.54 0.47 0.36 0.25 0.15
torch landing_burn_sensed Cascade, original gains          20.4% [19.5, 21.2] fuel 4549  by wind: 0.29 0.28 0.25 0.20 0.13 0.07
mujoco landing_burn_sensed Tuned + Kalman filter            71.5% [64.9, 77.3] fuel 5120  by wind: 1.00 0.94 0.76 0.71 0.57 0.37
mujoco landing_burn_sensed RL seed 2 (sched)                75.5% [69.1, 80.9] fuel 4883  by wind: 1.00 0.91 0.74 0.86 0.70 0.33
mujoco landing_burn_sensed RL seed 1 (sched)                75.0% [68.6, 80.5] fuel 4933  by wind: 1.00 0.91 0.76 0.86 0.65 0.33
mujoco landing_burn_sensed RL seed 0 (sched)                72.5% [65.9, 78.2] fuel 4859  by wind: 0.96 0.91 0.74 0.80 0.63 0.33
mujoco landing_burn_sensed Cascade, search-tuned            58.0% [51.1, 64.6] fuel 5034  by wind: 0.96 0.78 0.68 0.54 0.37 0.26
mujoco landing_burn_sensed Cascade, original gains          31.5% [25.5, 38.2] fuel 4582  by wind: 0.62 0.41 0.41 0.29 0.15 0.11
```
