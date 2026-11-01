"""The right arm's reach table for the camera reference (builtin_players.REACH_TAB): for contact offsets from a standing
G1's pelvis (right, forward, height) and face normals (elevation above the horizontal, azimuth from straight ahead,
the racket's face towards the net), whether the platform's IK puts the racket head there with that face, clear of the
body (plan.Body.iks + clear: the screen act.lower's stance uses). Prints the table as a Python literal.

    python diag/reachtab.py > /tmp/reach.txt
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import court as C  # noqa: E402
import match as M  # noqa: E402
import plan as PL  # noqa: E402
import robot as RB  # noqa: E402
import world as W  # noqa: E402

RIGHT = (-0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6, 0.75)
FWD = (-0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6)
Z = (0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9)
ELEV = (0, 15, 30, 45, 60, 75)
AZ = (-45, -22.5, 0, 22.5, 45)


def main():
    spec = M.robot_spec()
    body = PL.Body(spec)
    w = W.World(spec)
    w.place(0, 0.0, 0.0, W.FACE)
    for _ in range(100):
        w.step()
    st = w.robot_state(0)
    root = PL.trunk_at(st, 0.0, [], body.vy_gain)
    root[2] = st["z"]
    tp, tR = PL.torso_frame(st, root)
    px, py = st["x"], st["y"]
    seed = np.array(RB.READY)
    out = {}
    for r in RIGHT:
        for f in FWD:
            for z in Z:
                p = np.array([px + r, py + f, z])
                ok = []
                if body.reach_ok(tp, tR, "right", p):
                    for el in ELEV:
                        for az in AZ:
                            e, a = math.radians(el), math.radians(az)
                            n = np.array([math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)])
                            if any(body.clear("right", q) for q in body.iks(tp, tR, "right", p, n, seed, starts=4)):
                                ok.append([el, az])
                out[f"{r},{f},{z}"] = ok
    print(json.dumps({"right": RIGHT, "fwd": FWD, "z": Z, "elev": ELEV, "az": AZ, "ok": out}))


if __name__ == "__main__":
    main()
