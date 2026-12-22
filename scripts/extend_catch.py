"""Add the moments after a tower catch to a flown catch trajectory, so the video can show them from outside.

The simulation stops when the catch pins reach the arm plane (that is the success test). Real catches go on: the pins
settle onto the arms and the load moves to the tower, the engines shut down, and the stage rocks a little and comes to
rest. This appends those few seconds as a simple animation (not simulated): a short stop of the remaining descent, a
small decaying bob and sway, and the throttle ramping to zero. The added frames carry "epilogue": true, and the events
gain "captured" and "shutdown", so the overlay can label them.

  python3 scripts/extend_catch.py video/traj_sh_ok/catch_sh_Cascade_tuned_12.json video/traj_sh_ok/catch_sh_Cascade_tuned_12_ext.json
"""
import json, math, sys

src, dst = sys.argv[1], sys.argv[2]
hold = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
D = json.load(open(src)); F = D["frames"]; last = F[-1]
assert D["catch"] and D["success"], "only for a successful catch"
dt = F[1]["t"] - F[0]["t"]; t_end = last["t"]
z_end, vz = last["pos"][2], last["vel"][2]
stop = 0.35                                # s for the arms to take the remaining descent (pins seat on the rails)
drop = -vz * stop / 2                      # constant deceleration: distance covered while stopping
t_shut0, t_shut1 = t_end + 0.25, t_end + 0.95
thr0 = last["thrust"]
q0 = last["quat"]


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


out = []
n = int(round(hold / dt))
prev_z = z_end
for k in range(1, n + 1):
    t = t_end + k * dt; u = t - t_end
    if u < stop:
        z = z_end + vz * u - vz * u * u / (2 * stop)          # vz < 0, decelerates to rest
    else:
        z = z_end - drop
    s = max(u - stop * 0.6, 0.0)
    bob = 0.14 * math.exp(-s / 0.8) * math.sin(2 * math.pi * s / 1.05) if u > stop * 0.6 else 0.0
    z -= bob
    sway = math.radians(0.35) * math.exp(-u / 1.1) * math.sin(2 * math.pi * u / 1.6)
    dq = [math.cos(sway / 2), math.sin(sway / 2), 0.0, 0.0]
    if t <= t_shut0:
        thr = thr0
    elif t >= t_shut1:
        thr = 0.0
    else:
        x = (t - t_shut0) / (t_shut1 - t_shut0); thr = thr0 * (1 - x * x * (3 - 2 * x))
    f = dict(last); f["t"] = round(t, 4); f["pos"] = [last["pos"][0], last["pos"][1], z]
    f["vel"] = [0.0, 0.0, (z - prev_z) / dt]; prev_z = z
    f["quat"] = qmul(q0, dq); f["thrust"] = thr; f["lit"] = thr > 0.01; f["gimbal"] = [0.0, 0.0]; f["epilogue"] = True
    out.append(f)
D["frames"] = F + out
D["events"]["captured"] = round(t_end, 3); D["events"]["shutdown"] = round(t_shut1, 3); D["events"]["end"] = round(out[-1]["t"], 3)
D["epilogue_note"] = "frames after the catch are an animation of the stage settling on the arms, not simulated"
json.dump(D, open(dst, "w"), separators=(",", ":"))
print("wrote", dst, len(out), "extra frames, to t =", out[-1]["t"])
