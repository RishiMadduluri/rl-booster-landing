# Final test on never-seen starts (seed 12345)

Every controller flies the same starts. The RL version was chosen on other starts (seed 895001): mean landed over three
training seeds was 74.8% for this one, 74.2% for the wider version and 74.1% for two decisions per second.

RL here changes the settings of the tuned classical controller once per second; it does not replace it.

## Landing burn with noisy sensors, wind up to 12 m/s plus gusts, randomised rocket

| Controller | Fast simulator, 16,384 starts [95% CI] | MuJoCo, 300 starts [95% CI] | Propellant per landing |
|---|---|---|---|
| Cascade, original gains | 20.8% [20.2, 21.4] | 15.3% [11.7, 19.8] | 4,538 kg |
| Cascade, search-tuned | 39.2% [38.5, 40.0] | 38.7% [33.3, 44.3] | 5,006 kg |
| Tuned + Kalman filter | 64.9% [64.1, 65.6] | 67.0% [61.5, 72.1] | 5,043 kg |
| RL seed 0 (sched) | 74.6% [73.9, 75.2] | 73.0% [67.7, 77.7] | 4,725 kg |
| RL seed 1 (sched) | 75.3% [74.6, 76.0] | 73.7% [68.4, 78.3] | 4,755 kg |
| RL seed 2 (sched) | 75.4% [74.7, 76.0] | 73.3% [68.1, 78.0] | 4,761 kg |

![Landing results](../../figures/final_landing.png)

Why landings failed (fast simulator; one flight can break several limits):

| Controller | Too far from centre | Too fast down | Too fast sideways | Tilted | Spinning |
|---|---|---|---|---|---|
| Cascade, original gains | 10,647 | 5,173 | 7,729 | 3,023 | 1,935 |
| Cascade, search-tuned | 6,575 | 6,579 | 5,224 | 2,888 | 733 |
| Tuned + Kalman filter | 4,617 | 1,065 | 2,818 | 506 | 104 |
| RL seed 0 (sched) | 3,354 | 298 | 2,949 | 184 | 54 |
| RL seed 1 (sched) | 3,262 | 279 | 2,832 | 198 | 71 |
| RL seed 2 (sched) | 3,215 | 347 | 2,842 | 248 | 61 |

RL's remaining failures are mostly the same two as the classical controller's: too far from the centre, or too fast sideways.

## Tower catch from the full burn, wind up to 8 m/s plus gusts

| Controller | Fast simulator, 16,384 starts [95% CI] | MuJoCo, 300 starts [95% CI] | Propellant per catch |
|---|---|---|---|
| Cascade, original gains | 4.0% [3.7, 4.3] | 4.7% [2.8, 7.7] | 4,536 kg |
| Cascade, search-tuned | 79.9% [79.3, 80.5] | 77.3% [72.3, 81.7] | 5,363 kg |
| Tuned + Kalman filter | 81.5% [80.8, 82.0] | 77.0% [71.9, 81.4] | 5,455 kg |
| RL seed 0 (sched) | 91.3% [90.8, 91.7] | 90.3% [86.5, 93.2] | 5,131 kg |
| RL seed 1 (sched) | 91.4% [91.0, 91.9] | 90.0% [86.1, 92.9] | 5,133 kg |
| RL seed 2 (sched) | 91.4% [91.0, 91.8] | 89.7% [85.7, 92.6] | 5,134 kg |

![Catch results](../../figures/final_catch.png)

How catches failed (fast simulator):

| Controller | Hit the tower or an arm | Arrived outside the catch limits | Tipped over in flight |
|---|---|---|---|
| Cascade, original gains | 7,248 | 8,229 | 257 |
| Cascade, search-tuned | 2,273 | 1,016 | 0 |
| Tuned + Kalman filter | 2,231 | 808 | 0 |
| RL seed 0 (sched) | 860 | 567 | 0 |
| RL seed 1 (sched) | 901 | 501 | 0 |
| RL seed 2 (sched) | 856 | 550 | 0 |

These RL models continued training from the first version after the fast simulator got its full-height tower. They replaced it because
they won on selection starts (seed 895001, 16,384 starts): 91.1% against 89.7%, with a gain of 0.5 points required beforehand.

### First version of the RL catch models

Trained while the fast simulator still ignored the top of the tower, tested with the correct tower. On the same starts as the table above
they caught 90.0%, 89.9%, 89.7%. They were first tested on the Mac's GPU, which draws a different set of starts from the same
seed number, so compare rows only within one table:

| Controller | Fast simulator, 16,384 starts [95% CI] | MuJoCo, 300 starts [95% CI] | Propellant per catch |
|---|---|---|---|
| Cascade, original gains | 3.9% [3.6, 4.2] | 4.7% [2.8, 7.7] | 4,543 kg |
| Cascade, search-tuned | 79.6% [79.0, 80.2] | 77.3% [72.3, 81.7] | 5,366 kg |
| Tuned + Kalman filter | 81.2% [80.6, 81.8] | 77.0% [71.9, 81.4] | 5,457 kg |
| RL seed 0 (sched) | 89.6% [89.1, 90.0] | 88.0% [83.8, 91.2] | 5,177 kg |
| RL seed 1 (sched) | 89.4% [88.9, 89.8] | 87.3% [83.1, 90.6] | 5,168 kg |
| RL seed 2 (sched) | 89.1% [88.6, 89.6] | 87.3% [83.1, 90.6] | 5,172 kg |

**MuJoCo correction, 2026-12-22.** Before these runs the MuJoCo model accelerated the stage as if it still had its starting
mass while propellant burned. It is fixed and tested, and every MuJoCo number on this page was run after the fix.
