Same-start MuJoCo flights for the video renderer (`scripts/export_flights.py`, seed 777, noisy sensors, wind, randomised rocket).
RL here is the Mac-trained seed. Over all 48 starts: original 14, tuned + filter 33, RL 31 landed. These four starts were chosen
because the original controller fails and RL lands, so label them as chosen. Start 45: both classical controllers miss, RL lands.

`video/blender5_mac.patch` (for branch accurate-vehicle, `patch -p1`) makes the webcast renderer run on Blender 5 on a Mac and adds a fixed
"aerial" camera; `video/compare_three.py` joins three aerial renders of the same start into one labelled comparison.
