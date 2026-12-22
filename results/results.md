> **Correction, 2026-12-22:** the `[mujoco]` rows below predate a fix (the stage kept its starting mass while burning propellant).
> Rerun on the fixed model, 100 starts each: drop cascade 99.0% [94.6, 99.8], terminal cascade 94.0% [87.5, 97.2], terminal
> PPO-residual 96.0% [90.2, 98.4], landing_burn cascade 46.0% [36.6, 55.7] (17 tipped after contact).

### Evaluation 2026-12-21 20:32 (500 held-out episodes each, seed 12345)

| Stage | Controller | Success [95% CI] | median vz at contact (m/s) | median vh (m/s) | median miss (m) | fuel on success (kg) | failure causes |
|---|---|---|---|---|---|---|---|
| drop | Cascade [torch] | 98.6% [97.1, 99.3] | 1.40 | 0.26 | 2.78 | 1876 | {'miss': 7, 'vz': 0, 'vh': 0, 'tilt': 0, 'omega': 0, 'tipped': 0} |
| terminal | Cascade [torch] | 90.0% [87.1, 92.3] | 1.45 | 0.13 | 2.92 | 3150 | {'miss': 50, 'vz': 0, 'vh': 5, 'tilt': 0, 'omega': 0, 'tipped': 0} |
| landing_burn | Cascade [torch] | 41.8% [37.6, 46.2] | 1.39 | 0.44 | 15.99 | 4517 | {'miss': 284, 'vz': 0, 'vh': 122, 'tilt': 0, 'omega': 0, 'tipped': 0} |
| landing_burn_dr | Cascade [torch] | 30.4% [26.5, 34.6] | 1.41 | 0.68 | 24.73 | 4550 | {'miss': 324, 'vz': 3, 'vh': 184, 'tilt': 2, 'omega': 2, 'tipped': 0} |
| catch | Cascade [torch] | 9.2% [7.0, 12.1] | 1.02 | 0.18 | 2.64 | 3321 | {'miss': 63, 'vz': 0, 'vh': 5, 'tilt': 0, 'omega': 0, 'tipped': 0} |

### Evaluation 2026-12-21 20:38 (100 held-out episodes each, seed 12345)

| Stage | Controller | Success [95% CI] | median vz at contact (m/s) | median vh (m/s) | median miss (m) | fuel on success (kg) | failure causes |
|---|---|---|---|---|---|---|---|
| drop | Cascade [mujoco] | 100.0% [96.3, 100.0] | 1.09 | 0.10 | 2.68 | 1882 | {'landed': 100} |
| terminal | Cascade [mujoco] | 95.0% [88.8, 97.8] | 1.20 | 0.18 | 3.29 | 3193 | {'miss': 5, 'vz': 0, 'vh': 0, 'tilt': 0, 'omega': 0, 'tipped': 0} |
| landing_burn | Cascade [mujoco] | 47.0% [37.5, 56.7] | 1.33 | 0.49 | 6.28 | 4648 | {'miss': 27, 'vz': 10, 'vh': 21, 'tilt': 6, 'omega': 11, 'tipped': 13} |

### Evaluation 2026-12-21 20:42 (500 held-out episodes each, seed 12345)

| Stage | Controller | Success [95% CI] | median vz at contact (m/s) | median vh (m/s) | median miss (m) | fuel on success (kg) | failure causes |
|---|---|---|---|---|---|---|---|
| terminal | PPO-residual (terminal) [torch] | 91.6% [88.8, 93.7] | 1.52 | 0.15 | 2.24 | 3175 | {'miss': 42, 'vz': 0, 'vh': 4, 'tilt': 0, 'omega': 0, 'tipped': 0} |

### Evaluation 2026-12-21 20:42 (500 held-out episodes each, seed 12345)

| Stage | Controller | Success [95% CI] | median vz at contact (m/s) | median vh (m/s) | median miss (m) | fuel on success (kg) | failure causes |
|---|---|---|---|---|---|---|---|
| landing_burn | PPO-residual (landing_burn) [torch] | 39.6% [35.4, 44.0] | 1.25 | 0.51 | 15.98 | 4530 | {'miss': 279, 'vz': 43, 'vh': 142, 'tilt': 30, 'omega': 15, 'tipped': 0} |

### Evaluation 2026-12-21 20:42 (500 held-out episodes each, seed 12345)

| Stage | Controller | Success [95% CI] | median vz at contact (m/s) | median vh (m/s) | median miss (m) | fuel on success (kg) | failure causes |
|---|---|---|---|---|---|---|---|
| drop | PPO-flat (drop) [torch] | 0.0% [0.0, 0.8] | nan | nan | nan | nan | {'tilt_over': 498, 'out_of_bounds': 2} |

### Evaluation 2026-12-21 20:46 (100 held-out episodes each, seed 12345)

| Stage | Controller | Success [95% CI] | median vz at contact (m/s) | median vh (m/s) | median miss (m) | fuel on success (kg) | failure causes |
|---|---|---|---|---|---|---|---|
| terminal | LCvx + cascade [torch] | 83.0% [74.5, 89.1] | 1.34 | 0.32 | 3.55 | 3173 | {'miss': 15, 'vz': 0, 'vh': 7, 'tilt': 0, 'omega': 0, 'tipped': 0} |

### Evaluation 2026-12-21 20:50 (100 held-out episodes each, seed 12345)

| Stage | Controller | Success [95% CI] | median vz at contact (m/s) | median vh (m/s) | median miss (m) | fuel on success (kg) | failure causes |
|---|---|---|---|---|---|---|---|
| terminal | PPO-residual (terminal) [mujoco] | 96.0% [90.2, 98.4] | 1.20 | 0.18 | 2.87 | 3215 | {'miss': 4, 'vz': 0, 'vh': 0, 'tilt': 0, 'omega': 0, 'tipped': 0} |

### Evaluation 2026-12-21 21:46 (500 held-out episodes each, seed 12345)

| Stage | Controller | Success [95% CI] | median vz at contact (m/s) | median vh (m/s) | median miss (m) | fuel on success (kg) | failure causes |
|---|---|---|---|---|---|---|---|
| landing_burn | Cascade [torch] | 41.8% [37.6, 46.2] | 1.39 | 0.44 | 15.99 | 4517 | {'miss': 284, 'vz': 0, 'vh': 122, 'tilt': 0, 'omega': 0, 'tipped': 0} |
| landing_burn | PPO-gains (landing_burn) [torch] | 43.6% [39.3, 48.0] | 1.26 | 0.54 | 10.44 | 4445 | {'miss': 254, 'vz': 0, 'vh': 147, 'tilt': 0, 'omega': 0, 'tipped': 0} |
| landing_burn | PPO-residual (landing_burn) [torch] | 40.6% [36.4, 45.0] | 1.37 | 0.56 | 14.43 | 4566 | {'miss': 282, 'vz': 22, 'vh': 149, 'tilt': 10, 'omega': 9, 'tipped': 0} |

### Evaluation 2026-12-21 21:47 (500 held-out episodes each, seed 12345)

| Stage | Controller | Success [95% CI] | median vz at contact (m/s) | median vh (m/s) | median miss (m) | fuel on success (kg) | failure causes |
|---|---|---|---|---|---|---|---|
| catch | Cascade [torch] | 9.2% [7.0, 12.1] | 1.02 | 0.18 | 2.64 | 3321 | {'miss': 63, 'vz': 0, 'vh': 5, 'tilt': 0, 'omega': 0, 'tipped': 0} |
| catch | PPO-residual (catch) [torch] | 10.2% [7.8, 13.2] | 1.57 | 0.14 | 2.65 | 3301 | {'miss': 71, 'vz': 18, 'vh': 19, 'tilt': 0, 'omega': 0, 'tipped': 0} |

### Evaluation 2026-12-21 22:27 (500 held-out episodes each, seed 12345)

| Stage | Controller | Success [95% CI] | median vz at contact (m/s) | median vh (m/s) | median miss (m) | fuel on success (kg) | failure causes |
|---|---|---|---|---|---|---|---|
| landing_burn | PPO-residual (landing_burn) [torch] | 24.8% [21.2, 28.8] | 1.56 | 0.60 | 13.06 | 4489 | {'miss': 271, 'vz': 50, 'vh': 189, 'tilt': 9, 'omega': 235, 'tipped': 0} |

### Evaluation 2026-12-22 02:58 (500 held-out episodes each, seed 12345)

| Stage | Controller | Success [95% CI] | median vz at contact (m/s) | median vh (m/s) | median miss (m) | fuel on success (kg) | failure causes |
|---|---|---|---|---|---|---|---|
| landing_burn_f9 | Cascade (landing_burn_f9) [torch] | 53.2% [48.8, 57.5] | 1.35 | 0.58 | 6.81 | 5196 | {'miss': 201, 'vz': 0, 'vh': 110, 'tilt': 0, 'omega': 0, 'tipped': 0} |
| landing_burn_f9 | PPO-residual (landing_burn_f9) [torch] | 50.8% [46.4, 55.2] | 1.06 | 0.55 | 6.07 | 5211 | {'miss': 164, 'vz': 0, 'vh': 95, 'tilt': 0, 'omega': 0, 'tipped': 0} |
