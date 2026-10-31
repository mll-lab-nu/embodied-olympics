"""Offline (the practice player's author's tool, not its code): measure the practice partner's swings in the match's
physics and write practice_player/partner_strokes.json (practice_player/partner.py reads it). Each swing of screen/practice_player_recipes.json (a windup
posture, then each joint along a minimum-jerk curve of its own duration and delay; partner_body.swing_rows), as found
and slowed (SLOW), is played once by a robot standing still under open robot control (from rest: the windup, the hold,
the swing), and every control step where its right palm's face moves faster than 4 m/s along its normal is kept: the
step after the swing's start, the face's centre, normal and velocity in the robot's frame at the swing's start (x
forward, y left from the pelvis, z up from the ground) and the robot's effective mass there along the normal
(impact.py, the world's own law). The serve's recipe is copied as it is (its search, with the right arm: the toss, the
windup, the swing and the extra hold that meets the ball; start: that arm's posture under the ball; partner.py plays
it mirrored with the left arm, the ball on the left palm).

    python3 sports/beachvolleyball/screen/practice_player_tables.py        (from the repository root; mujoco and the sim needed)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[2] / "framework"), str(HERE.parent), str(HERE.parent / "practice_player")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import impact  # noqa: E402
import partner_body as body  # noqa: E402
import robot as RB  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

RECIPES = HERE / "practice_player_recipes.json"
SLOW = (1.0, 1.6)                                # each swing as found and slowed (its curves' durations, delays x 1.6:
                                                 # a softer ball for the fast ones that would fly long)
OUT = HERE.parent / "practice_player" / "partner_strokes.json"
FAST = 4.0                                       # m/s along the face's normal


def standing():
    sport = load_plugin(str(HERE.parent / "plugin.py"))
    cfg = MatchConfig(sport="beachvolleyball", format="duel", seats=("A", "B"), seed=2, first="A", action_level="low")
    m = sport.build(sport.practice_config(cfg, "A", "practice_player", 5, None))
    m.W.wind = np.zeros(3)
    j = m.robots_of("B")[0]
    for _ in range(30):
        m.W.step()
    return m.W, j


def measure(W0, j, rec, spec):
    W = W0.copy()
    st = W.robot_state(j)
    q17 = np.array(st["targets"][12:29])
    rng = np.array(spec["range_rad"])[12:29]
    vmax = np.array(spec["speed_rad_s"])[12:29]
    nw, nh = int(round(rec["windup_s"] / body.DT)), int(round(rec["hold_s"] / body.DT))
    Qw, Vw = body.hermite(q17[10:], np.zeros(7), np.array(rec["q_w"]), np.zeros(7), nw * body.DT, nw)
    Qs, Vs = body.swing_rows(rec["q_w"], rec["q_e"], rec["T"], rec["d"], 35)
    Q7 = np.vstack([Qw, np.tile(rec["q_w"], (nh, 1)), Qs])
    V7 = np.vstack([Vw, np.zeros((nh, 7)), Vs])
    Q, V = np.tile(q17, (len(Q7), 1)), np.zeros((len(Q7), 17))
    Q[:, 10:], V[:, 10:] = Q7, V7
    why = W.command(j, {"type": "joints", "q": np.clip(Q, rng[:, 0], rng[:, 1]).round(5).tolist(),
                        "qd": np.clip(V, -vmax, vmax).round(4).tolist()})
    if why:
        raise SystemExit(f"refused: {why}")
    site = W.model.site(RB.prefix(j) + "right_palm").id
    bid = W.model.site_bodyid[site]
    out, R0, o0 = [], None, None
    for k in range(1, len(Q7) + 1):
        W.step()
        if k == nw + nh:
            s0 = W.robot_state(j)
            R0, o0 = body.rot((0, 0, 1), s0["yaw"]), np.array([s0["x"], s0["y"], 0.0])
        if k <= nw + nh:
            continue
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(W.model, W.data, mujoco.mjtObj.mjOBJ_SITE, site, v6, 0)
        p, y, v = W.data.site_xpos[site].copy(), W.data.site_xmat[site].reshape(3, 3)[:, 1], v6[3:].copy()
        vn = float(v @ y)
        if abs(vn) < FAST:
            continue
        n = np.sign(vn) * y
        me = impact.effective_mass(W.model, W.data, bid, p, -n, W.dofs[j], W.stops[j])[0]
        out.append([k - nw - nh, *np.round(R0.T @ (p - o0), 4), *np.round(R0.T @ n, 4), *np.round(R0.T @ v, 3),
                    round(float(me), 3)])
    if W.fallen(j):
        raise SystemExit(f"{rec}: the robot fell")
    return out


def main():
    rec = json.loads(RECIPES.read_text())
    W0, j = standing()
    spec = W0.arbs[j].spec()
    out = {"serve": rec["serve"], "returns": []}
    for s in rec["returns"]:
        for f in SLOW:
            r = dict(s["rec"], T=[round(t * f, 3) for t in s["rec"]["T"]], d=[round(d * f, 3) for d in s["rec"]["d"]])
            c = measure(W0, j, r, spec)
            name = s["name"] + ("" if f == 1.0 else f"_x{f:g}")
            if c:
                out["returns"].append({"name": name, "rec": r, "contacts": c})
            print(name, len(c), "moments, fastest", max((abs(np.dot(x[4:7], x[7:10])) for x in c), default=0.0))
    OUT.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
