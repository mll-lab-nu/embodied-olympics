"""The receiver (receiving.catch_throw) at its base: the first baseman at first, the cover at second, the catcher at
home, on its walker (FALCON: the players' upper bound; the runner v2 with its height command: the scripted team's),
under open control at its gain caps, catching (truth) either

  launch  a ball put in flight towards it from 8 m up to its carry (9-11.5 m/s, the quick throw's spins) to cross
          the plane 0.5 m in front of it (scripted.CATCH_OUT, where R4's quick throw aims) in the air (0.45-1.4 m high)
          or after one hop (its bounce 0.3-4 m short of that plane), its kind drawn; or
  quick   R4's quick throw (throwing.quick_throw; screen/quickthrow.py's moves): the shortstop to first (first), the
          catcher to second (second), the shortstop home (home), the thrower on the same legs.

Per trial: where the ball would cross the receiver's plane (the line from the thrower; t, across, up, hops, the
bounce's distance short of it), whether that is in reach (throwing._caught at low 0.15 and 0.45), the plan (its kind,
stance), whether it was caught and still held at the end (HOLD_END after the catch), a foot on the bag at the catch
and at the end, the receiver's fall, its power (peak per 10 ms, 1 s mean), the receiver's step's longest time.

    python3 sports/baseball/screen/receive.py MODE TASK LEGS SEED0 SEED1 OUT.json
MODE: launch | quick; TASK: first | second | home; LEGS: falcon | runner.
"""
import json
import math
import sys
import time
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
import receiving as RV  # noqa: E402
import referee as REF  # noqa: E402
import robots as R  # noqa: E402
import rules  # noqa: E402
import scripted as SC  # noqa: E402
import throwing as TH  # noqa: E402
from world import DT, World  # noqa: E402

RECEIVER = {"first": (R.FIELDERS[0], 1), "second": (R.FIELDERS[1], 2), "home": (R.CATCHER, rules.HOME)}
THROWER = {"first": R.FIELDERS[1], "second": R.CATCHER, "home": R.FIELDERS[1]}
HOME_SPOT = (0.35, 0.0)                         # m: the catcher's pelvis receiving at home (a foot on the plate:
                                                # within the referee's HOME_R of its middle)
HOLD_END = 1.0                                  # s: a catch held this long after it counts
LEVEL = 3                                       # the runner's caps (scripted.runner_legs)
TRACE = bool(int(__import__("os").environ.get("RECV_TRACE", "0")))   # per-step diagnostics to stderr


def bag_xy(base: int) -> np.ndarray:
    return np.asarray(HOME_SPOT if base == rules.HOME else F.base_xy(base), float)


def on_bag(w, i, base) -> bool:
    arb = w.team.arbs[i]
    return any(REF.touching(base, *w.data.site_xpos[s][:2]) for s in arb.foot_site.values())


def make_world(task: str, legs: str, frm, g, thrower: bool):
    rec, base = RECEIVER[task]
    thr = THROWER[task]
    w = World(max(rec, thr) + 1, looks=False)
    lg = SC.runner_legs(LEVEL) if legs == "runner" else None
    w.set_control(rec, True, lg)
    if thrower:
        w.set_control(thr, True, lg)
    w.place(R.BATTER, -12.0, 8.0, 0.0)
    for i in range(1, w.n):
        if i != rec and not (thrower and i == thr):
            w.park(i)
    bag = bag_xy(base)
    yaw = math.atan2(frm[1] - bag[1], frm[0] - bag[0]) + g.uniform(-0.15, 0.15)
    w.place(rec, float(bag[0]), float(bag[1]), yaw, upper=R.READY[R.PITCHER], stand=False)
    return w, rec, thr, base, bag


def height_fn(w, rec, legs):
    if legs != "runner":
        return None
    pol = w.team.arbs[rec].rig.policy

    def set_height(h):
        pol.set_height(pol.height_nominal if h is None else h)
    return set_height


def aim_launch(start, target_xy, speed, spin, want) -> tuple[np.ndarray, dict]:
    """A launch from `start` at `speed` with `spin` towards the receiver at target_xy: its velocity, aimed (bisection
    on the elevation, the heading turned by the miss across) to cross the receiver's plane `want` ("air": at height
    z, across y) or to land `bounce` m short of it (then whatever height the hop gives)."""
    start, target_xy = np.asarray(start, float), np.asarray(target_xy, float)
    D = float(np.linalg.norm(target_xy - start[:2]))
    bearing = math.atan2(*(target_xy - start[:2])[::-1])
    az = bearing + math.atan2(want["y"], D)
    v = None
    for _ in range(3):
        lo, hi = -10.0, 42.0
        for _ in range(30):
            el = math.radians(0.5 * (lo + hi))
            v = speed * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            tr = RV.predict(start, v, spin, t_max=3.0, h=0.002)
            along = (tr[:, 1] - start[0]) * math.cos(bearing) + (tr[:, 2] - start[1]) * math.sin(bearing)
            if want["kind"] == "air":
                j = np.flatnonzero((along >= D) & (tr[:, 4] == 0))
                high = len(j) and tr[j[0], 3] > want["z"]
                lo, hi = (lo, 0.5 * (lo + hi)) if high else (0.5 * (lo + hi), hi)
            else:
                j = np.flatnonzero(tr[:, 4] > 0)
                far = len(j) and along[j[0]] > D - want["bounce"]
                lo, hi = (lo, 0.5 * (lo + hi)) if far else (0.5 * (lo + hi), hi)
        cross = np.flatnonzero(along >= D)
        if not len(cross):
            break
        across = -(tr[cross[0], 1] - start[0]) * math.sin(bearing) + (tr[cross[0], 2] - start[1]) * math.cos(bearing)
        az -= (across - want["y"]) / D
    return v, {"D": round(D, 2)}


def crossing(path, frm, to_xy) -> dict | None:
    """Where a flight's points (t, x, y, z, hops) first reach the receiver's plane (perpendicular to frm -> to at
    to): t, across (left of the thrower's way), up, hops, and its bounce's distance short of the plane."""
    frm, to_xy = np.asarray(frm, float), np.asarray(to_xy, float)
    D = float(np.linalg.norm(to_xy - frm))
    b = math.atan2(*(to_xy - frm)[::-1])
    c, s = math.cos(b), math.sin(b)
    along = (path[:, 1] - frm[0]) * c + (path[:, 2] - frm[1]) * s
    j = np.flatnonzero(along >= D)
    if not len(j) or j[0] == 0:
        return None
    j = j[0]
    f = (D - along[j - 1]) / max(along[j] - along[j - 1], 1e-9)
    p = path[j - 1] + f * (path[j] - path[j - 1])
    hop = np.flatnonzero(path[:j + 1, 4] > 0)
    out = {"t": round(float(p[0]), 3), "y": round(float(-(p[1] - frm[0]) * s + (p[2] - frm[1]) * c), 3),
           "z": round(float(p[3]), 3), "hops": int(path[j, 4])}
    if len(hop):
        out["bounce"] = round(float(D - along[hop[0]]), 2)
    return out


def classify(c: dict | None) -> str:
    if c is None:
        return "none"
    if c["hops"] == 0:
        return "air high" if c["z"] >= 1.0 else ("air chest" if c["z"] >= 0.7 else "air knee")
    if c["hops"] > 1:
        return "two hops"
    b = c.get("bounce", 9.0)
    return "short hop" if b < 0.7 else ("in-between hop" if b < 1.5 else "long hop")


def in_reach(c: dict | None, low: float) -> bool:
    if c is None:
        return False
    return bool(TH._caught(np.array([[0.0, c["y"], c["z"], c["hops"]]]), low)[0])


def run(w, rec, base, legs, k_stop, frm, to_xy, path0=None, thrower=None, qt=None) -> dict:
    """The receiver's catch from now (the ball in flight, or thrown by qt): the trial's record."""
    team = w.team
    rc = RV.catch_throw(team, rec, R.POSITIONS.get(rec, "r"), team.k, legs, height_fn(w, rec, legs), face_from=frm)
    path, caught_k, fell, events, stepms, plans, vel = [], None, False, [], [], [], []
    peak, sust, released = 0.0, 0.0, qt is None
    bag_catch = None
    for _ in range(k_stop):
        k = team.k
        if qt is not None:
            c = qt.step(k, team.heading(thrower))
            if c is not None:
                why = w.command(thrower, c, k)
                assert why is None, why
        holding = w.hands.holder is not None and w.hands.holder[0] == rec and w.hands.holder[1] == "glove"
        t0 = time.thread_time()                          # the planner's own CPU time: a loaded node's waits not counted
        cmd = rc.step(k, ball=(w.ball_pos(), w.ball_vel(), w.ball_spin()) if released else None, holding=holding)
        stepms.append(1e3 * (time.thread_time() - t0))
        if rc.goal is not None and (not plans or plans[-1][1:] != (rc.goal["kind"], rc.goal["s"])):
            plans.append((k, rc.goal["kind"], rc.goal["s"]))
        if cmd is not None:
            why = w.command(rec, cmd, k)
            assert why is None, why
        ev = w.step()
        if not released and any(e["ev"] == "release" for e in ev):
            released = True
        for e in ev:
            if e["ev"] in ("catch", "spill", "drop", "slip", "fall", "power", "touch") and \
                    (e.get("robot") == rec or e.get("what") == rec):
                events.append({k2: e[k2] for k2 in ("ev", "n", "cap", "w", "speed") if k2 in e})
            if e["ev"] == "catch" and e["robot"] == rec and caught_k is None:
                caught_k = team.k
                bag_catch = on_bag(w, rec, base)
            if e["ev"] == "fall" and e["robot"] == rec and not fell:
                fell = (rc.phase, None if caught_k is None else team.k - caught_k)
        peak, sust = max(peak, float(w.power[rec])), max(sust, float(w.power_1s()[rec]))
        if TRACE and (team.k % 5 == 0 or any(e["ev"] in ("catch", "spill", "fall") for e in ev)) and \
                (rc.goal is not None or rc.phase != "track"):
            Rm = w.data.xmat[team.pelvis[rec]].reshape(3, 3)
            arb = team.arbs[rec]
            fw, sd = RV.models().balance(*rc._base(), w.data.qpos[arb.qadr])
            print(f"  k{team.k} {rc.phase:5s} {rc.stance:6s} tilt {math.degrees(math.acos(min(1.0, Rm[2, 2]))):5.1f} "
                  f"com {fw - (rc.com0 or (0, 0))[0]:+.3f} {sd - (rc.com0 or (0, 0))[1]:+.3f} legs {arb.owner['legs']}"
                  f" ball-pocket {np.linalg.norm(w.ball_pos() - w.data.site_xpos[w.hands.pocket[rec]]):.3f}",
                  [e["ev"] for e in ev if e["ev"] in ("catch", "spill", "fall")],
                  {k2: (v["events"], v["worst_pairs"][:2]) for k2, v in team.self_collisions(rec).items()},
                  f"load {w.hands.glove_load[-1] if w.hands.glove_load else 0:.1f}", file=sys.stderr)
        if released and w.hands.holder is None:
            b = w.ball_pos()
            path.append((team.k * DT, *b, 0))
            vel.append(w.ball_vel())
        if caught_k is not None and team.k - caught_k >= round(HOLD_END / DT):
            break
        if caught_k is None and released and path and len(path) > 30 and w.ball_pos()[2] <= BL.RADIUS + 0.005 and \
                np.linalg.norm(w.ball_vel()) < 0.5:
            break
    held = w.hands.holder is not None and w.hands.holder[0] == rec
    P = np.array(path, float).reshape(-1, 5)
    if len(P):                                      # the hops along the true path (its landings)
        low = P[:, 3] <= BL.RADIUS + 0.004
        P[:, 4] = np.cumsum(np.r_[0, (low[1:] & ~low[:-1])])
    cross = crossing(P, frm, to_xy) if len(P) else None
    if cross is None and len(P):                    # caught before the plane: the rest of its flight predicted
        v = vel[-1]                                 # the ball's own velocity at its last free sample
        rest = RV.predict(P[-1, 1:4], v, w.ball_spin())
        rest[:, 0] += P[-1, 0]
        rest[:, 4] = np.where(rest[:, 4] > 0, P[-1, 4] + rest[:, 4], P[-1, 4])
        cross = crossing(np.vstack([P, rest]), frm, to_xy)
    if path0 is not None and cross is None:
        cross = crossing(path0, frm, to_xy)
    aim = crossing(path0, frm, to_xy) if path0 is not None else cross   # a launch: its own flight's (the receiver's
    #                                                                     touches before the catch deflect the path)
    return {"cross": cross, "kind": classify(aim), "reach15": in_reach(aim, 0.15), "reach45": in_reach(aim, 0.45),
            "caught": caught_k is not None, "held": bool(held and caught_k is not None), "fell": bool(fell),
            "fall_at": fell or None,
            "bag_catch": bag_catch, "bag_end": on_bag(w, rec, base), "peak_w": round(peak), "sust_w": round(sust),
            "step_ms": round(max(stepms), 2), "step_ms_p99": round(float(np.percentile(stepms, 99)), 2),
            "plans": plans[:6], "miss": None if rc.goal is None else round(rc.goal["miss"], 4),
            "events": events[:12]}


def carry(z0: float, speed: float, el_deg: float = 40.0) -> float:
    """How far a launch from z0 high at speed and el_deg up flies before it lands (no spin)."""
    e = math.radians(el_deg)
    tr = RV.predict((0.0, 0.0, z0), (speed * math.cos(e), 0.0, speed * math.sin(e)), (0.0, 0.0, 0.0), t_max=3.0)
    j = np.flatnonzero(tr[:, 4] > 0)
    return float(tr[j[0] - 1, 1]) if len(j) else float(tr[-1, 1])


def launch_trial(task: str, legs: str, seed: int) -> dict:
    """A ball launched at the receiver (the module's text): its speed and height, its kind (air: the plane crossed at
    0.45-1.4 m, D 8 m up to its carry less 0.5 m; a hop: its bounce 0.3-0.7 (short), 0.7-1.5 (in-between), 1.5-4 m
    (long) short of the plane, landing 7.5 m or more away within its carry), from the infield's side of the base."""
    g = np.random.default_rng([seed, 31, {"first": 1, "second": 2, "home": 3}[task], 1 if legs == "runner" else 2])
    rec, base = RECEIVER[task]
    bag = bag_xy(base)
    speed, z0 = g.uniform(9.0, 11.5), g.uniform(0.8, 1.4)
    kind = g.choice(["air", "air", "short", "between", "long", "long"])
    C = carry(z0, speed)
    if kind == "air":
        D = g.uniform(8.0, max(8.1, C - 0.5))
        want = {"kind": "air", "z": g.uniform(0.45, 1.4), "y": g.uniform(-0.45, 0.45)}
    else:
        bounce = {"short": g.uniform(0.3, 0.7), "between": g.uniform(0.7, 1.5), "long": g.uniform(1.5, 4.0)}[kind]
        D = bounce + g.uniform(min(7.5, C - 0.5), C - 0.2)
        want = {"kind": "hop", "bounce": bounce, "y": g.uniform(-0.45, 0.45)}
    bearing = (0.0 if base == rules.HOME else math.atan2(-bag[1], -bag[0])) + g.uniform(-0.5, 0.5)   # the infield's
    #                                                                                               side
    frm = bag + D * np.array([math.cos(bearing), math.sin(bearing)])
    w, rec, _, base, bag = make_world(task, legs, frm, g, thrower=False)
    w.settle()
    for _ in range(round(1.0 / DT)):                                         # the walker settles (1 s)
        w.step()
    start = np.r_[frm, z0]
    left = np.array([-math.sin(bearing + math.pi), math.cos(bearing + math.pi), 0.0])
    spin = g.uniform(-20.0, 20.0) * left + np.array([0.0, 0.0, g.uniform(-12.0, 12.0)])
    to = bag - SC.CATCH_OUT * (bag - frm) / np.linalg.norm(bag - frm)       # the plane R4's reach is judged at
    v, info = aim_launch(start, to, speed, spin, want)
    w.put_ball(start, v, spin)
    path0 = RV.predict(start, v, spin, t_max=3.0, h=0.002)
    out = run(w, rec, base, legs, round(4.5 / DT), frm, to, path0=path0)
    return {"mode": "launch", "task": task, "legs": legs, "seed": seed, "want": {k: (round(float(x), 3) if
            not isinstance(x, str) else x) for k, x in want.items()}, "speed": round(speed, 2), **info, **out}


def quick_trial(task: str, legs: str, seed: int) -> dict:
    """R4's quick throw (screen/quickthrow.py's setup and moves, the receiver ours)."""
    import quickthrow as QT
    g = np.random.default_rng([seed, 11 if task == "first" else 22 if task == "second" else 33,
                               1 if legs == "runner" else 2])
    rec, base = RECEIVER[task]
    thr = THROWER[task]
    bag = bag_xy(base)
    if task == "second":
        frm = np.asarray(F.CATCHER[:2], float) + g.uniform(-0.1, 0.1, 2)
    else:
        st = np.asarray(F.default_stations()[1], float)
        frm = st + g.uniform(-1.5, 1.5, 2) - np.array([g.uniform(0.0, 2.0), 0.0])
    to = bag - SC.CATCH_OUT * (bag - frm) / np.linalg.norm(bag - frm)
    w, rec, thr, base, bag = make_world(task, legs, frm, g, thrower=True)
    yaw = math.atan2(to[1] - frm[1], to[0] - frm[0]) + g.uniform(-0.6, 0.6) * (task != "second") + \
        g.uniform(-0.15, 0.15) * (task == "second")
    w.place(thr, float(frm[0]), float(frm[1]), yaw, upper=R.READY[R.PITCHER], stand=False)
    w.settle()
    w.hands.give(thr, "glove")
    QT.move(w, thr, g, "first" if task != "second" else "second")
    QT.face(w, thr, to)
    team = w.team
    frm = np.asarray(team.pos(thr), float)
    qt, why = TH.quick_throw(team, thr, "thrower", to, team.k, legs)
    head = {"mode": "quick", "task": task, "legs": legs, "seed": seed, "D": round(float(np.linalg.norm(to - frm)), 2)}
    if qt is None:
        return {**head, "why": why, "caught": False, "held": False, "reach15": False, "reach45": False, "kind": "none"}
    out = run(w, rec, base, legs, round(7.0 / DT), frm, to, thrower=thr, qt=qt)
    return {**head, "p": round(qt.p, 3), **out}


if __name__ == "__main__":
    mode, task, legs, s0, s1, path = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), \
        sys.argv[6]
    RV.warm()
    res = []
    for seed in range(s0, s1):
        try:
            res.append((launch_trial if mode == "launch" else quick_trial)(task, legs, seed))
        except Exception as e:                                     # noqa: BLE001
            import traceback
            res.append({"mode": mode, "task": task, "legs": legs, "seed": seed, "error": traceback.format_exc()[-800:]})
        print(json.dumps(res[-1]), flush=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
