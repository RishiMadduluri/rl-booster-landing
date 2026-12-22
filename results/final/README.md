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

**MuJoCo correction, 2026-12-22.** Before these runs the MuJoCo model accelerated the stage as if it still had its starting
mass while propellant burned. It is fixed and tested, and every MuJoCo number on this page was run after the fix.
