"""The walk's sideways start and speed: a standing G1 is commanded vy (m/s, to its left) from step 50; the pelvis's
lateral speed (20-step windows), the steady speed (the last 2 s) and the start time (the command to 90 % of the steady
speed). The walking limits come from the robot library's body.toml as loaded (an experiment edits a copy).

    python diag/walkstep.py VY [VY ...]
"""
import sys

import numpy as np

sys.path.insert(0, ".")
import match as M  # noqa: E402
import world as W  # noqa: E402

for vy in map(float, sys.argv[1:]):
    w = W.World(M.robot_spec())
    ys = []
    for k in range(450):
        if k == 50:
            why = w.command(0, {"type": "walk", "v": [0.0, vy, 0.0]})
            if why:
                print("refused:", why)
        w.step()
        ys.append(np.asarray(w.ground_xy(0), float))
    ys = np.array(ys)
    d = ys[-1] - ys[50]
    u = d / np.linalg.norm(d)                        # the direction it went
    x = (ys - ys[50]) @ u                            # along it
    t = np.arange(len(x)) * W.DT
    a, b = np.polyfit(t[-200:], x[-200:], 1)         # steady: x = a t + b over the last 2 s
    steady = float(a)
    dead = float(-b / a - 50 * W.DT)                 # the time lost getting going (the line's intercept, from the command)
    v = np.gradient(x, W.DT)
    vs = np.convolve(v, np.ones(10) / 10, mode="same")
    t90 = next((k - 50 for k in range(50, len(vs)) if vs[k] >= 0.9 * steady), None)
    print(f"vy_cmd {vy}: steady {steady:.3f} m/s along its path, dead time {dead:.2f} s, "
          f"to 90 % {None if t90 is None else round(t90 * W.DT, 2)} s")
