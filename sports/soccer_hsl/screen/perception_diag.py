"""Screening (HEADLOOK 10-31, D6): the camera reference's ball perception frame by frame against the replay's truth.

Input: a match's data directory (episode.jsonl) and the reference's per-frame log (REF_DIAG_LOG=PATH in the seat:
builtin_players.Reference.perceive writes one line per perceived frame: the frame's step k, each own robot's ball
detection on the ground (team frame) or null, its head angles, the fused estimate). The episode is replayed in this
process (core.episode.replay, the recorded float mode); at every logged step the true ball (team A's frame) and, per
own robot, whether the ball is in its head camera's image (some of its disc inside the tile, in front of the camera,
not hidden: a ray from the camera to the ball centre meets the ball first) are computed from the replayed state.

Each (frame, robot) is one of:
    hit           the ball in view and a detection within --hit-m (default 0.5 m) of the truth
    wrong         the ball in view and a detection farther than that (a false blob, or a bad ray)
    missed        the ball in view, no detection
    false         the ball not in view, a detection anyway (a false detection)
    not_visible   the ball not in view, no detection
and each frame (the team's fused estimate) the same with "in view" = in some robot's view. Printed as JSON: the
shares, the hit error (median, p90), by distance band (the nearest own robot's trunk to the ball: < 0.6 m, 0.6-2,
2-5, > 5 m), and why the ball was not in view (out of the image: below / above / beside; hidden; robot down).

    python3 screen/perception_diag.py DATA_DIR DIAG_LOG [--out OUT.json] [--team A]
Run in the simulator image from the sport directory (PYTHONPATH=.:<repo>), with the match's float settings.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), os.path.dirname(os.path.dirname(os.path.dirname(HERE)))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BANDS = ((0.0, 0.6), (0.6, 2.0), (2.0, 5.0), (5.0, 99.0))
CATS = ("hit", "wrong", "missed", "false", "not_visible")


def band_of(d):
    for lo, hi in BANDS:
        if lo <= d < hi:
            return f"{lo:g}-{hi:g}"
    return "?"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("log")
    ap.add_argument("--out")
    ap.add_argument("--team", default="A")
    ap.add_argument("--hit-m", type=float, default=0.5)
    ap.add_argument("--frames-out", help="also write every frame's truth and detections (JSON lines; fusion studies)")
    a = ap.parse_args(argv)
    import numpy as np
    import mujoco
    from core import episode as E
    import soccer as S
    import soccer_scene as SC

    frames = {}
    for line in open(a.log):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("k") is not None:
            frames[int(r["k"])] = r
    rows = E.read_rows(os.path.join(a.data, "episode.jsonl"))
    plugin = os.path.join(os.path.dirname(HERE), "plugin.py")
    sport = E.load_plugin(plugin)
    K = np.array(SC.intrinsics())
    W, H = SC.TILE
    team = a.team
    truth = {}
    kin = {}

    def observe(match):
        k = int(match.k)
        if k not in frames:
            return
        w = match.w
        m, d = w.m, w.d
        if "d" not in kin:
            kin["d"] = mujoco.MjData(m)
        dk = kin["d"]
        dk.qpos[:] = d.qpos
        mujoco.mj_kinematics(m, dk)
        mujoco.mj_camlight(m, dk)
        b = d.geom_xpos[w._bg].copy()
        bt = S.to_team(team, b[:2])
        out = {"ball": [float(bt[0]), float(bt[1])], "robots": {}}
        for name in S.TEAM_ROBOTS[team]:
            rb = w.rob[name]
            st = {"down": w.fallen[name] is not None or w.penalty[name] is not None}
            c = dk.cam_xpos[rb.cam].copy()
            R = dk.cam_xmat[rb.cam].reshape(3, 3)
            v = R.T @ (b - c)                         # MuJoCo camera frame: x right, y up, looks along -z
            z = -v[2]
            st["dist"] = float(np.hypot(*(rb.xy(d) - b[:2])))
            st["xy"] = [round(float(x), 3) for x in S.to_team(team, rb.xy(d))]
            if z <= 0.05:
                st["why"] = "behind"
            else:
                u = K[0][2] + K[0][0] * v[0] / z
                vv = K[1][2] - K[1][1] * v[1] / z
                rp = K[0][0] * S.BALL_R / max(float(np.linalg.norm(b - c)), 1e-6)   # the ball's radius in pixels
                if vv > H + rp:
                    st["why"] = "below"
                elif vv < -rp:
                    st["why"] = "above"
                elif u < -rp or u > W + rp:
                    st["why"] = "beside"
                else:
                    dirv = (b - c) / max(float(np.linalg.norm(b - c)), 1e-9)
                    gid = np.array([-1], dtype=np.int32)
                    start = c + 0.06 * dirv
                    mujoco.mj_ray(m, dk, start, dirv, None, 1, -1, gid)
                    st["why"] = None if int(gid[0]) == w._bg else "hidden"
            if st["down"]:
                st["why"] = st["why"] or "down"
            st["vis"] = st["why"] is None and not st["down"]
            out["robots"][name[1]] = st
        truth[k] = out

    E.replay(sport, rows, observer=observe)
    if a.frames_out:
        with open(a.frames_out, "w") as fo:
            for k, f in sorted(frames.items()):
                if k in truth:
                    fo.write(json.dumps({"k": k, "t": f.get("t"), "dets": f.get("dets"), "est": f.get("est"),
                                         "truth": truth[k]}) + "\n")
    per_robot = {c: 0 for c in CATS}
    per_frame = {c: 0 for c in CATS}
    band_r = {}
    why = {}
    err_hit, err_frame = [], []
    for k, f in sorted(frames.items()):
        tr = truth.get(k)
        if tr is None:
            continue
        tb = np.array(tr["ball"])
        any_vis = False
        for rn, st in tr["robots"].items():
            if st["down"]:
                continue
            det = (f.get("dets") or {}).get(rn)
            if rn not in (f.get("dets") or {}):
                continue                              # the reference skipped this robot's tile (fallen, penalized)
            vis = st["vis"]
            any_vis |= vis
            if vis and det is not None:
                e = float(np.hypot(*(np.array(det) - tb)))
                cat = "hit" if e <= a.hit_m else "wrong"
                if cat == "hit":
                    err_hit.append(e)
            elif vis:
                cat = "missed"
            elif det is not None:
                cat = "false"
            else:
                cat = "not_visible"
                why[st["why"]] = why.get(st["why"], 0) + 1
            per_robot[cat] += 1
            bd = band_of(st["dist"])
            band_r.setdefault(bd, {c: 0 for c in CATS})[cat] += 1
        est = f.get("est")
        if any_vis and est is not None:
            e = float(np.hypot(*(np.array(est) - tb)))
            cat = "hit" if e <= a.hit_m else "wrong"
            err_frame.append(e)
        elif any_vis:
            cat = "missed"
        elif est is not None:
            cat = "false"
        else:
            cat = "not_visible"
        per_frame[cat] += 1

    def shares(dct):
        n = sum(dct.values()) or 1
        return {c: round(v / n, 4) for c, v in dct.items()} | {"n": sum(dct.values())}

    def q(xs, p):
        xs = sorted(xs)
        return round(xs[min(len(xs) - 1, int(p * (len(xs) - 1)))], 3) if xs else None
    res = {"frames": len(frames), "replayed": len(truth), "per_robot": shares(per_robot),
           "per_frame": shares(per_frame), "by_distance": {b: shares(v) for b, v in sorted(band_r.items())},
           "not_visible_why": why, "hit_error_m": {"p50": q(err_hit, 0.5), "p90": q(err_hit, 0.9)},
           "frame_error_m": {"p50": q(err_frame, 0.5), "p90": q(err_frame, 0.9)}}
    print(json.dumps(res))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
