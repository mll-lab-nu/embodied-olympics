"""The platform's skill layer (the Athlete track): act, move, toss and none as the robot's low-level commands.

act {t, pos, normal, vel, base?}: the racket's state at contact t s after the act takes effect (the head centre, the
face normal, the head velocity; the robot's own frame) and optionally where its pelvis stands then. Lowered on a copy
of the robot at the act's effect step (the plan worker restores the seat's world from the snapshot of the step the act
arrived at and steps it to the effect step with the commands in force; the shuttle plays no part):
  * the stance: the act's base, else the platform's (stance(): the robot stays if the arm reaches the contact with
    that face from where it stands, else the first of strokes.STANCE_OFFSETS the predicted walk reaches by the contact
    from which it does, the fewest metres of walk error first; else it stays),
  * the swing: plan.swing (IK to the head centre and face, the joint-space swing, previewed on the copy and corrected
    up to plan.CORRECT rounds; self-collision and joint speeds checked),
  * the delivered state's scatter (seeded, the side's own stream): the request is scattered before it is planned
    (SCATTER: 5 mm, 0.5 degrees, 2 % of the velocity; tennis_h1's and the Franka sports' order of magnitude).
The result: one `stroke` command, the walk to the stance (walk_plan goal from the effect step) and the arms' plan rows
(from plan.LEAD steps after it), with the stroke's notes (the planned contact, the stance, the preview's errors). Move
first (10-28): when the platform finds no stance in time and no swing from where the robot stands (and the act names
no base), the stroke is a walk towards the contact (approach(): APPROACH from it) with no swing, and the notes say so:
the program sends the act again as the robot closes in. Otherwise the reason it cannot be done (not executed: the
robot keeps what it was doing).
"""
from __future__ import annotations

import math

import numpy as np

import plan as PL
import robot as RB
import strokes as SK
import world as W

SCATTER = dict(pos=0.005, ang_deg=0.5, speed=0.02)
STAY = 0.05                         # m: an act's base this close to the pelvis: the robot stays (no walk: a serve)
READY_ROWS = 50                     # the arms' return to the ready posture after a stroke (0.5 s)


def scatter(act, rng):
    pos, nrm, vel = (np.asarray(act[k], float) for k in ("pos", "normal", "vel"))
    pos = pos + rng.normal(0.0, SCATTER["pos"], 3)
    axis = np.cross(nrm, rng.normal(0.0, 1.0, 3))
    axis /= max(1e-9, np.linalg.norm(axis))
    ang = math.radians(rng.normal(0.0, SCATTER["ang_deg"]))
    nrm = nrm * math.cos(ang) + np.cross(axis, nrm) * math.sin(ang)
    vel = vel * (1.0 + rng.normal(0.0, SCATTER["speed"]))
    return dict(act, pos=pos.tolist(), normal=(nrm / np.linalg.norm(nrm)).tolist(), vel=vel.tolist())


def ready_rows(q0, n=READY_ROWS):
    q0, q1 = np.asarray(q0, float), np.asarray(W.World.ready_arms(), float)
    return [q0 + (q1 - q0) * (0.5 - 0.5 * math.cos(math.pi * (k + 1) / n)) for k in range(n)]


def stance(w, body, p, n, in_s):
    """(stance or None, why): see the module text."""
    st0 = w.robot_state(0)
    root0 = PL.trunk_at(st0, in_s, w.walk_ahead(0), body.vy_gain)
    root0[2] = st0["z"]
    tp, tR = PL.torso_frame(st0, root0)
    if body.reach_ok(tp, tR, "right", p) and \
            any(body.clear("right", qq) for qq in body.iks(tp, tR, "right", p, n, np.array(RB.READY), starts=4)):
        return None, "reachable from where the robot stands: it stays"
    best = []
    for off in SK.STANCE_OFFSETS:
        s = np.asarray(p[:2], float) - np.array([off[1], off[0]])
        st, rows = SK.walk_prediction(w, s)
        root = PL.trunk_at(st, in_s, rows, body.vy_gain)
        err = float(np.hypot(root[0] - s[0], root[1] - s[1]))
        if err <= SK.NEAR:
            root[2] = st["z"]
            best.append((err, s, st, root))
    for err, s, st, root in sorted(best, key=lambda x: x[0]):
        tp, tR = PL.torso_frame(st, root)
        if body.reach_ok(tp, tR, "right", p) and \
                any(body.clear("right", qq) for qq in body.iks(tp, tR, "right", p, n, np.array(RB.READY), starts=4)):
            return s, f"the platform's stance (walk error {err:.2f} m)"
    return None, "no stance reachable in time: the robot stays"


def lower(w, body, act, rng=None) -> dict:
    """The act planned on World w at its effect step (w is changed: a planning copy). {status, stroke | why, info}.
    The stroke's commands carry k0 relative to the effect step (`rel`)."""
    if rng is not None:
        act = scatter(act, rng)
    T = float(act["t"])
    p = np.asarray(act["pos"], float)
    n = np.asarray(act["normal"], float)
    n = n / np.linalg.norm(n)
    vel = np.asarray(act["vel"], float)
    if float(vel @ n) < 0:
        n = -n
    if T - PL.LEAD * W.DT - PL.CRUISE < 0.05:
        return {"status": "refused", "why": f"not executed: the contact is too soon (t must be at least "
                                            f"{PL.LEAD * W.DT + PL.CRUISE + 0.05:.2f} s)"}
    if act.get("base") is not None and float(np.hypot(*(np.asarray(act["base"], float) - w.ground_xy(0)))) < STAY:
        s, why_s = None, "the act's base: where the robot stands (it does not walk)"
    elif act.get("base") is not None:
        s, why_s = np.asarray(act["base"], float), "the act's base"
    else:
        s, why_s = stance(w, body, p, n, T)
    cmds = []
    if s is not None:
        walk = {"type": "walk_plan", "goal": [float(s[0]), float(s[1]), 0.8], "face": W.FACE, "hold_face": True}
        w.command(0, walk)
        cmds.append(dict(walk, rel=0))
        st, rows = SK.walk_prediction(w, s)
    else:
        rows = w.walk_ahead(0)
    got = PL.swing(body, w, 0, {"in_s": T, "arm": "right", "p": p, "n": n, "vel": vel}, rows)
    if got["cmd"] is None:
        if s is None and act.get("base") is None:      # move first: walk towards the contact, ask again closer in
            a = approach(p)
            return {"status": "ok", "stroke": {"type": "stroke", "cmds": [dict(move_command(a), rel=0)]},
                    "info": {"contact_in_steps": None, "moving_toward": [round(float(x), 3) for x in a],
                             "why": f"no stroke yet ({got['why']}): the robot walks towards the contact; send the act "
                                    "again as it closes in"}}
        return {"status": "refused", "why": f"not executed: {got['why']}"}
    q = np.asarray(got["cmd"]["q"], float)
    q = np.vstack([q, ready_rows(q[-1])])
    c = W.arm_plan(q[0], q, body.vmax)
    arms = {"type": "plan", "groups": ["arms"], "q": q.round(5).tolist(),
            "qd": np.vstack([got["cmd"]["qd"], c["qd"][len(got["cmd"]["qd"]):]]).round(5).tolist(),
            "kp": W.ARM_KP, "kd": W.ARM_KD, "rel": PL.LEAD}
    cmds.append(arms)
    e = got["err"]
    info = {"contact_in_steps": int(round(T / W.DT)), "pos": [round(float(x), 4) for x in p],
            "normal": [round(float(x), 4) for x in n], "vel": [round(float(x), 3) for x in vel],
            "stance": None if s is None else [round(float(x), 3) for x in s], "stance_from": why_s,
            "pos_err_m": round(float(np.linalg.norm(e[0])), 4),
            "normal_err_deg": round(math.degrees(2 * math.asin(min(1.0, float(np.linalg.norm(e[1])) / 2))), 2),
            "vel_err_mps": round(float(np.linalg.norm(e[2])), 3), "preview_miss": round(float(got["miss"]), 3)}
    return {"status": "ok", "stroke": {"type": "stroke", "cmds": cmds}, "info": info}


APPROACH = (0.5, 0.25)              # m: (right, forward) of the contact from the pelvis that move-first walks to


def approach(p):
    """Where move-first walks (no stroke reachable yet): the pelvis APPROACH left of and behind the contact, inside
    the area a move may name."""
    return np.array([min(1.5, max(-1.5, float(p[0]) - APPROACH[0])), min(-0.4, max(-3.4, float(p[1]) - APPROACH[1]))])


def stroke_commands(stroke, k_eff):
    """A stroke's world commands with absolute k0 (its rel offsets from the effect step k_eff)."""
    out = []
    for c in stroke["cmds"]:
        c = dict(c)
        c["k0"] = int(k_eff) + int(c.pop("rel", 0))
        out.append(c)
    return out


def move_command(base):
    return {"type": "walk_plan", "goal": [float(base[0]), float(base[1]), 0.8], "face": W.FACE, "hold_face": True}


def none_command(w):
    st = w.robot_state(0)
    c = W.arm_plan(st["arm_targets"], ready_rows(st["arm_targets"]), w.arb.speed[W.ARM])
    return {"type": "plan", "groups": ["arms"], "q": np.asarray(c["q"]).round(5).tolist(),
            "qd": np.asarray(c["qd"]).round(5).tolist(), "kp": W.ARM_KP, "kd": W.ARM_KD}
