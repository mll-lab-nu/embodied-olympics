"""The quick throw (throwing.quick_throw: the glove quick sling, the release and the waist's aim chosen for a catch in
the air or on one hop, the closed-loop aim at the drive) in the field: the shortstop to first base and the catcher to
second base, its legs the official opponent's runner (scripted.runner_legs at level 3's caps) or the players' FALCON.

A trial: the thrower (on the open-control arbiter) placed with the ball in its glove, moves (a fielder: a run or a
shuffle to its ball; the catcher: up from its spot, a step or none), stops, turns to the receiver on its walker,
waits until still (scripted.THROW_STILL), then throws; the receiver (the platform's plain arbiter, FALCON, standing
on the bag 0.5 m in front of it, scripted.CATCH_OUT) meets the ball with the platform's reach (fielding.Reacher) at
the point of its predicted flight (throwing._flights from the true state, the hop included) nearest its ready pocket,
crouching first (fielding.crouch) for a hop below its standing reach (fielding.POCKET_STAND).
Per trial: whether the ball came through the receiver's plane within its reach (throwing._caught: across, high,
hops), whether the receiver held it, the thrower's fall, the selection's own expectation (QuickThrow.p).

    python3 sports/baseball/screen/quickthrow.py TASK LEGS SEED0 SEED1 OUT.json [track|single] [LOW]
track / single: the aim kept on to the release or the single correction at the drive (default throwing.TRACK);
LOW: the receiver's lowest pocket on a hop the throw is chosen for (quick_throw low; default throwing.HOP_Z's).
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "framework")]
from core.episode import load_plugin  # noqa: E402

load_plugin(str(SPORT / "plugin.py"))
import numpy as np  # noqa: E402

import ball as BL  # noqa: E402
import field as F  # noqa: E402
import fielding as FD  # noqa: E402
import robots as R  # noqa: E402
import scripted as SC  # noqa: E402
import throwing as TH  # noqa: E402
from world import DT, World  # noqa: E402

TASKS = {"first": (R.FIELDERS[1], R.FIELDERS[0], 1), "second": (R.CATCHER, R.FIELDERS[1], 2)}   # thrower, receiver,
#                                                                                                 the base
POCKET = (0.35, 0.15, 0.95)                     # m: the receiver's ready pocket (forward, left of its pelvis, high)
REPLAN = 5                                      # control steps: the receiver's reach re-aimed this often


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def setup(task: str, legs: str, seed: int):
    """The trial's world, thrower and receiver, the receiver's spot and the throw's target."""
    thr, rec, base = TASKS[task]
    g = np.random.default_rng([seed, 11 if task == "first" else 22, 1 if legs == "runner" else 2])
    w = World(max(thr, rec) + 1, looks=False)
    w.set_control(thr, True, SC.runner_legs(SC.TOOLS_RUNNER) if legs == "runner" else None)
    bag = np.asarray(F.base_xy(base), float)
    if task == "first":
        st = np.asarray(F.default_stations()[1], float)
        frm = st + g.uniform(-1.5, 1.5, 2) - np.array([g.uniform(0.0, 2.0), 0.0])   # where it fields its ball
    else:
        frm = np.asarray(F.CATCHER[:2], float) + g.uniform(-0.1, 0.1, 2)
    to = bag - SC.CATCH_OUT * (bag - frm) / np.linalg.norm(bag - frm)
    w.place(R.BATTER, -12.0, 8.0, 0.0)                 # out of the way (a fresh world's slot 0 parked goes unstable)
    for i in range(1, w.n):
        if i not in (thr, rec):
            w.park(i)
    yaw = math.atan2(to[1] - frm[1], to[0] - frm[0]) + g.uniform(-0.6, 0.6) * (task == "first") + \
        g.uniform(-0.15, 0.15) * (task == "second")
    w.place(thr, float(frm[0]), float(frm[1]), yaw, upper=R.READY[R.PITCHER], stand=False)
    w.place(rec, float(bag[0]), float(bag[1]), math.atan2(frm[1] - bag[1], frm[0] - bag[0]),
            upper=R.READY[R.PITCHER], stand=False)
    w.settle()
    w.hands.give(thr, "glove")
    return w, thr, rec, to, g


def move(w, thr, g, task):
    """The thrower's fielding move (runs or shuffles, the catcher a step or none), then a stop."""
    k = int(g.integers(30, 90))
    for _ in range(k):
        w.step()
    if task == "first":
        v = [g.uniform(0.3, 1.2) * g.choice([1, -1]), g.uniform(-0.4, 0.4), g.uniform(-0.5, 0.5)]
    else:
        v = [g.uniform(0.0, 0.5), 0.0, 0.0]
    w.command(thr, {"type": "joints", "walk": v}, w.team.k)
    for _ in range(int(g.integers(40, 110))):
        w.step()
    w.command(thr, {"type": "joints", "walk": [0.0, 0.0, 0.0]}, w.team.k)
    for _ in range(40):
        w.step()


def face(w, thr, to, steps=400) -> bool:
    """Turn the thrower on its walker to face `to` (within 0.1 rad), then wait as the official opponent's thrower does
    (scripted.SETTLE_S after its last walking command, and still: THROW_STILL, 3 steps running; at most 2 s): did
    it?"""
    team = w.team
    for _ in range(steps):
        x, y = team.pos(thr)
        err = (math.atan2(to[1] - y, to[0] - x) - team.heading(thr) + math.pi) % (2 * math.pi) - math.pi
        if abs(err) < 0.1:
            break
        w.command(thr, {"type": "joints", "walk": [0.0, 0.0, float(np.clip(2.0 * err, -1.0, 1.0))]}, team.k)
        w.step()
    w.command(thr, {"type": "joints", "walk": [0.0, 0.0, 0.0]}, team.k)
    still = 0
    for k in range(200):
        w.step()
        still = still + 1 if math.hypot(*team.vel(thr)) <= SC.THROW_STILL[0] and \
            abs(team.turn_rate(thr)) <= SC.THROW_STILL[1] else 0
        if still >= 3 and (k + 1) * DT >= SC.SETTLE_S:
            return True
    return False


def reach_for(w, rec):
    """The receiver's reach: the point of the ball's predicted flight (its true state, the hop included) within the
    standing reach (throwing.REACH_Y across, HOP_Z low to AIR_Z high) nearest its ready pocket, and when."""
    team = w.team
    (cx, cy), h = team.pos(rec), team.heading(rec)
    c, s = math.cos(h), math.sin(h)
    pocket = np.array([cx + POCKET[0] * c - POCKET[1] * s, cy + POCKET[0] * s + POCKET[1] * c, POCKET[2]])
    Fl = TH._flights(w.ball_pos()[None], w.ball_vel()[None], w.ball_spin()[None])[0]
    Fl = Fl[~np.isnan(Fl[:, 1])]
    P = Fl[:, 1:4]
    ok = (P[:, 2] >= TH.HOP_Z[0]) & (P[:, 2] <= TH.AIR_Z[1]) & (np.hypot(P[:, 0] - cx, P[:, 1] - cy) <= 0.7)
    if not ok.any():
        return None
    j = int(np.flatnonzero(ok)[np.argmin(np.linalg.norm(P[ok] - pocket, axis=1))])
    v = (Fl[min(j + 1, len(Fl) - 1), 1:4] - Fl[max(j - 1, 0), 1:4])
    return P[j], float(Fl[j, 0]), -v / max(np.linalg.norm(v), 1e-9)


def trial(task: str, legs: str, seed: int, track: bool | None = None, low: float = TH.HOP_Z[0]) -> dict:
    w, thr, rec, to, g = setup(task, legs, seed)
    team = w.team
    move(w, thr, g, task)
    faced = face(w, thr, to)
    frm = np.asarray(team.pos(thr), float)
    qt, why = TH.quick_throw(team, thr, "thrower", to, team.k, legs, track=track, low=low)
    out = {"task": task, "legs": legs, "seed": seed, "track": qt.track if qt else track, "low": low, "faced": faced,
           "dist": round(float(np.linalg.norm(to - frm)), 2), "turn_rate": round(float(team.turn_rate(thr)), 3)}
    if qt is None:
        return {**out, "why": why, "reach": False, "caught": False, "fell": False}
    out.update(p=round(qt.p, 3), cell=qt.cell)
    why = w.command(thr, qt.step(team.k, team.heading(thr)), team.k)
    if why:
        return {**out, "why": why, "reach": False, "caught": False, "fell": False}
    bearing = math.atan2(to[1] - frm[1], to[0] - frm[0])
    cb, sb, D = math.cos(bearing), math.sin(bearing), float(np.linalg.norm(to - frm))
    fell, released, cross, hops, prev, last_plan, crouching = False, None, None, 0, None, -99, None
    near, touched = 9.0, False                           # the ball's nearest to the receiver's pocket; touched it
    k0 = team.k
    for k in range(700):
        c = qt.step(team.k, team.heading(thr))
        if c is not None:
            w.command(thr, c, team.k)
        ev = w.step()
        fell = fell or any(e["ev"] == "fall" and e["robot"] == thr for e in ev)
        if released is None and any(e["ev"] == "release" for e in ev):
            released = team.k
        if released is None:
            continue
        if team.k == released + 2:                       # the ball's own flight, 20 ms on: its speed, elevation,
            v = w.ball_vel()                             # heading from the bearing (deg)
            sp = float(np.linalg.norm(v))
            out["flight"] = [round(sp, 2), round(math.degrees(math.asin(v[2] / sp)), 1),
                             round(math.degrees(_wrap(math.atan2(v[1], v[0]) - bearing)), 1)]
        b = w.ball_pos()
        near = min(near, float(np.linalg.norm(w.data.site_xpos[w.hands.pocket[rec]] - b)))
        touched = touched or any(e["ev"] == "touch" and e.get("what") == rec for e in ev)
        along = (b[0] - frm[0]) * cb + (b[1] - frm[1]) * sb
        if prev is not None and prev[2] > BL.RADIUS + 0.004 >= b[2]:
            hops += 1
        if cross is None and prev is not None and prev[3] < D <= along:
            f = (D - prev[3]) / max(along - prev[3], 1e-9)
            lat = (1 - f) * prev[4] + f * (-(b[0] - frm[0]) * sb + (b[1] - frm[1]) * cb)
            z = (1 - f) * prev[2] + f * b[2]
            cross = {"t": round((team.k - k0) * DT, 2), "y": round(float(lat), 3), "z": round(float(z), 3),
                     "hops": hops}
        prev = (*b, along, -(b[0] - frm[0]) * sb + (b[1] - frm[1]) * cb)
        if w.hands.holder is None and team.k - last_plan >= REPLAN and team.k - released >= 2:
            r = reach_for(w, rec)
            if r is not None:
                pt, t, fc = r
                if pt[2] < FD.POCKET_STAND[0] and not crouching:       # a low hop: down to the crouch first
                    arb = team.arbs[rec]
                    w.command(rec, FD.crouch(w.data.qpos[arb.qadr[:12]].tolist(), arb.target()[12:29], arb.lo,
                                             arb.hi), team.k)
                    crouching = team.k
                if not crouching or (team.k - crouching) * DT >= FD.CROUCH_S:
                    w.command(rec, {"type": "reach", "x": float(pt[0]), "y": float(pt[1]), "z": float(pt[2]),
                                    "s": max(0.1, t - 0.05), "face": [float(x) for x in fc]}, team.k)
            last_plan = team.k
        if w.hands.holder is not None and w.hands.holder[0] == rec and cross is not None:
            break
        if cross is not None and team.k - k0 > round(cross["t"] / DT) + 150:
            break
    reach = cross is not None and bool(TH._caught(np.array([[0.0, cross["y"], cross["z"], cross["hops"]]]))[0])
    return {**out, "released": released is not None, "cross": cross, "reach": reach,
            "caught": w.hands.holder is not None and w.hands.holder[0] == rec, "fell": fell,
            "pocket_miss": round(near, 3), "touched": touched, "crouched": crouching is not None,
            "meet_pred": [round(x, 2) for x in qt.meet]}


if __name__ == "__main__":
    task, legs, s0, s1, path = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    track = {"track": True, "match": False}.get(sys.argv[6]) if len(sys.argv) > 6 else None
    low = float(sys.argv[7]) if len(sys.argv) > 7 else TH.HOP_Z[0]
    res = []
    for seed in range(s0, s1):
        try:
            res.append(trial(task, legs, seed, track, low))
        except Exception as e:                                     # noqa: BLE001
            res.append({"task": task, "legs": legs, "seed": seed, "error": repr(e)})
        print(json.dumps(res[-1]), flush=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
