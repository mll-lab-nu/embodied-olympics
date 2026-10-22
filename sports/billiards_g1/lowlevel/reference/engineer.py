"""Our reference program's strokes under open robot control (the engineer task; builtin_players.OpenReference): a shot
-> one low-level stroke command, from the toolkit only. skill.py beside this file (the platform's planning, copied by
`lowlevel/evaluator.py make-reference`) plans the stroke on the table as perceived; the toolkit's stroke stage
(/opt/robot/stage.py: the match's physics, bit for bit) rehearses it with the plan's closed loop (skill.StrokeController
on the robot's own sensors), and the corrections it makes become the command's plan updates. Sent as one open-loop
command, the match plays the same stroke: the rehearsal applies exactly what is sent (every number rounded to 6 digits
as the low level reads it), and each part is sent only as far as it is used: an update supersedes the plan from its
step on, so the first plan and every update keep their rows up to the next update's step (the last keeps the rest),
and gains that do not change within a part go as one row. Where the cue ball really is (perception) decides where the
tip meets it."""
import math
import os
import sys

import numpy as np

UPDATE_KEYS = ("rows", "qd", "tau", "kp", "kd")
STROKE_S = 10.0                                   # the stroke's time (the low level's shot clock)
HOLD_STANCE = [-0.8, 1.0, 0.0]                    # a legal stance for either bridge, clear of the table (the fallback)


def library(spec, here=None):
    """skill.py beside this file, with the toolkit (spec["toolkit"]: its manifest; /opt/robot in the seat) on the path
    for its stroke stage, the robot library and kit.grip."""
    here = here or os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    root = os.path.dirname(spec["toolkit"])
    if os.path.isdir(root) and root not in sys.path:
        sys.path.append(root)
    import skill
    return skill


def r6(v):
    """Rounded as the low level reads a command (Python's round to 6 digits, element by element)."""
    if np.ndim(v) == 0:
        return round(float(v), 6)
    return np.array([r6(x) for x in v], float)


class Rehearsal:
    """stage.run's controller in the rehearsal: the plan's closed loop (its period), each correction rounded as the low
    level reads it and applied whole (`updates`: {k, every column})."""

    def __init__(self, ctl):
        self.ctl, self.period, self.updates = ctl, ctl.period, []

    def step(self, sensors):
        new = self.ctl.step(sensors)
        if new is None:
            return None
        n, nj = np.shape(new["rows"])
        u = {c: np.array(np.broadcast_to(r6(new[c]), (n, nj))) for c in UPDATE_KEYS}
        self.updates.append({"k": int(sensors["step"]), **u})
        return u


def part(plan: dict, n: int) -> dict:
    """The first n rows of a plan's columns (all of them: None), as sent: a gain that does not change in them as one
    row."""
    out = {}
    for c in UPDATE_KEYS:
        v = plan[c][:n]
        out[c] = v[0].tolist() if c in ("kp", "kd") and (v == v[0]).all() else v.tolist()
    return out


def stroke(SK, pos: dict, aim_deg, speed, spin_x, spin_y, bridge):
    """(the stroke command, the rehearsal's result) for a shot on the table `pos` as seen ({ball: (x, y)} with the cue
    ball), or (None, None) if the planning finds no stroke (skill.Infeasible)."""
    try:
        p = SK.plan(pos, aim_deg % 360.0, speed, spin_x, spin_y, bridge)
    except SK.Infeasible:
        return None, None
    x, y, yaw = p["stance"]
    stance = [r6(x), r6(y), r6(math.degrees(yaw))]
    plan = {c: r6(p[c]) for c in UPDATE_KEYS}
    rehearsal = Rehearsal(p["controller"])
    st = SK.ST.run(pos, bridge, [stance[0], stance[1], math.radians(stance[2])], plan["rows"], qd=plan["qd"],
                   kp=plan["kp"], kd=plan["kd"], cap_s=STROKE_S, tau=plan["tau"], grip_m=r6(p["grip_m"]),
                   ext_m=r6(p["ext_m"]) if p.get("ext_m") else 0.0, controller=rehearsal)
    ups = rehearsal.updates
    ends = [u["k"] for u in ups[1:]] + [None]          # each part runs up to the next update's step
    cmd = {"type": "stroke", "stance": stance, "bridge": bridge, "grip_m": r6(p["grip_m"]),
           **part(plan, ups[0]["k"] if ups else None)}
    if p.get("ext_m"):
        cmd["ext_m"] = r6(p["ext_m"])
    if ups:
        cmd["updates"] = [{"k": u["k"], **part(u, None if end is None else end - u["k"])} for u, end in zip(ups, ends)]
    return cmd, st


def hold(spec, bridge) -> dict:
    """A stroke that never reaches the cue ball (the carry posture held at a legal stance): the shot when no stroke is
    found (a shot-clock foul, never a stalled match)."""
    return {"type": "stroke", "stance": list(HOLD_STANCE), "bridge": bridge, "rows": [spec["robot"]["carry"][bridge]]}
