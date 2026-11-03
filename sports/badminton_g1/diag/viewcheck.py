"""G1ENG round 2: how long a shuttle-machine shot stays in the G1's head-camera view, for camera / body options
(geometry only: the shuttle's true flight, the cameras' frustum, no occlusion). The robot stands at its receive spot
for the first half second and then at the pelvis target of its contact (the reference walks there).

    python3 diag/viewcheck.py DRILL.json [...]     (engdrill outputs: feeds with p0 / v0 / move)
Options: the mount as it is (tilted up 23 deg), the torso leaned back by the waist pitch (8.6 / 17 / 23 deg, within
the joint's +-0.52 rad), the mount tilted 31 deg, the D435i depth imagers' real 87 deg x 58 deg (16:10) instead of the
4:3 tiles' 73 deg x 58 deg.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SPORT, "practice_player"))   # the Engineer reference (G1FIX 11-02)
for p in (SPORT, os.path.join(SPORT, "..", ".."), os.path.join(SPORT, "..", "..", "framework")):
    sys.path.insert(0, os.path.abspath(p))
import numpy as np  # noqa: E402

import engref as E  # noqa: E402
import match as M  # noqa: E402
import scene as SC  # noqa: E402
import world as W  # noqa: E402


def cam_rel():
    """The left head camera's pose relative to the pelvis of a robot standing at the origin facing +y."""
    w = W.World(M.robot_spec(), "joint")
    w.place(0, 0.0, 0.0, W.FACE)
    m = SC.scene_xml if False else None
    q = w.data.qpos.copy()
    cams = SC.camera_poses(q)
    c = cams[0]
    return np.array(c["pos"]) - np.array([q[0], q[1], 0.0]), np.array(c["forward"]), np.array(c["up"])


def visible(cam_pos, fwd, up, p, half_v, half_h):
    right = np.cross(fwd, up)
    d = p - cam_pos
    z = d @ fwd
    if z <= 0.05:
        return False
    return abs(math.atan2(d @ up, z)) <= half_v and abs(math.atan2(d @ right, z)) <= half_h


def rot_about(axis, v, a):
    axis = axis / np.linalg.norm(axis)
    return v * math.cos(a) + np.cross(axis, v) * math.sin(a) + axis * (axis @ v) * (1 - math.cos(a))


def main():
    rel, fwd0, up0 = cam_rel()
    right0 = np.cross(fwd0, up0)
    waist_z = 0.79                      # the waist joints' height (about the pelvis): the lean's pivot
    hv = math.radians(29.0)
    opts = {"as is (+23 deg, 73 x 58)": (0.0, 0.0, math.atan(4 / 3 * math.tan(hv))),
            "lean back 0.15 rad (8.6 deg)": (0.15, 0.0, math.atan(4 / 3 * math.tan(hv))),
            "lean back 0.30 rad (17 deg)": (0.30, 0.0, math.atan(4 / 3 * math.tan(hv))),
            "lean back 0.40 rad (23 deg)": (0.40, 0.0, math.atan(4 / 3 * math.tan(hv))),
            "mount +31 deg": (0.0, math.radians(8.0), math.atan(4 / 3 * math.tan(hv))),
            "D435i depth 87 x 58 (16:10)": (0.0, 0.0, math.radians(43.5))}
    feeds = []
    for f in sys.argv[1:]:
        feeds += [x for x in json.load(open(f))["feeds"] if x.get("t_contact") and x.get("in")]
    out = {}
    for name, (lean, mount, hh) in opts.items():
        last, n_vis, span = [], [], []
        for fe in feeds:
            spot = np.array([fe["move"][0], fe["move"][1]])     # move = target - spot: rebuild both (spot unknown):
            fl = E.predict(np.array(fe["p0"]), np.array(fe["v0"]), t_max=4.0, dt=0.002, every=10)
            con = fe["t_contact"]
            q_c = next(q for t, q, _ in fl if t >= con)
            target = np.array([q_c[0] - E.HIT_REL[0], q_c[1] - E.HIT_REL[1]])
            start = target - spot
            vis = []
            for t, q, _ in fl:
                if t < 0.08 or t > con:
                    continue
                base = start if t < 0.5 else start + (target - start) * min(1.0, (t - 0.5) / max(0.3, con - 0.8))
                piv = np.array([base[0], base[1], waist_z])
                cp = np.array([base[0], base[1], 0.0]) + rel
                f_, u_ = fwd0, up0
                if lean:
                    a = lean                                    # leaning back turns the view up about the right axis
                    cp = piv + rot_about(right0, cp - piv, a)
                    f_, u_ = rot_about(right0, fwd0, a), rot_about(right0, up0, a)
                if mount:
                    f_, u_ = rot_about(right0, fwd0, mount), rot_about(right0, up0, mount)
                if visible(cp, f_, u_, q, hv, hh):
                    vis.append(t)
            n_vis.append(len(vis))
            last.append(max(vis) if vis else 0.0)
            span.append((max(vis) - min(vis)) if vis else 0.0)
        out[name] = {"feeds": len(feeds), "frames_p50": float(np.median(n_vis)), "last_seen_s_p50": round(float(np.median(last)), 3),
                     "last_seen_s_p10": round(float(np.percentile(last, 10)), 3),
                     "span_s_p50": round(float(np.median(span)), 3),
                     "seen_after_apex_share": round(float(np.mean([l > 0.9 for l in last])), 3)}
        print(name, out[name], flush=True)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
