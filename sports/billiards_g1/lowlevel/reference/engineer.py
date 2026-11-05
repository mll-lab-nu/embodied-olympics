"""Our reference program's strokes under open robot control (the engineer task; builtin_players.Lowered): a shot -> one
low-level stroke command, from the toolkit only. skill.py beside this file (the platform's planning, copied by
`lowlevel/evaluator.py make-reference`) plans the stroke on the table as perceived; the toolkit's stroke stage
(/opt/robot/stage.py: the match's physics, bit for bit) rehearses it with the plan's closed loop (skill.StrokeController
on the robot's own sensors). What the arbiter received at every 10 ms control step of that rehearsal (the plan in force
after the loop's updates: q targets, qd, tau, kp, kd), up to the tip's contact, is the stroke sent: open loop, in the
compact form (/opt/robot/stroke_codec.py: rows_z, qd_z, tau_z, kd_z, kp_z; a gain that never changes as one row). The
grid moves it a little, so the stroke is rehearsed once more open loop exactly as sent (the decoded commands): the match
plays that rehearsal bit for bit. Where the cue ball really is (perception) decides where the tip meets it."""
import math
import os
import sys

import numpy as np

COLUMNS = ("rows", "qd", "tau", "kp", "kd")
STROKE_S = 15.0                                   # the stroke's time (the low level's shot clock: plugin.STROKE_S)
AFTER = 3                                         # rows sent past the rehearsal's contact step
HOLD_STANCE = [-0.8, 1.0, 0.0]                    # a legal stance for either bridge, clear of the table (the fallback)


def library(spec, here=None):
    """skill.py beside this file, with the toolkit (spec["toolkit"]: its manifest; /opt/robot in the seat) on the path
    for its stroke stage, its stroke codec, the robot library and kit.grip."""
    here = here or os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    root = os.path.dirname(spec["toolkit"])
    if os.path.isdir(root) and root not in sys.path:
        sys.path.append(root)
    import skill
    return skill


def r6(v):
    """Rounded as the low level reads a plain number (Python's round to 6 digits)."""
    return round(float(v), 6)


class Rehearsal:
    """stage.run's controller in the closed-loop rehearsal: the plan's closed loop (its period); the plan in force
    tracked as stage.run tracks it (`force`: every column, one row per control step)."""

    def __init__(self, ctl, plan: dict):
        self.ctl, self.period = ctl, ctl.period
        n, nj = np.shape(plan["rows"])
        self.force = {c: np.array(np.broadcast_to(np.asarray(plan[c], float), (n, nj))) for c in COLUMNS}

    def step(self, sensors):
        new = self.ctl.step(sensors)
        if new is None:
            return None
        k, n = int(sensors["step"]), len(new["rows"])
        out = {c: np.array(np.broadcast_to(np.asarray(new[c], float), (n, self.force[c].shape[1]))) for c in COLUMNS}
        for c in COLUMNS:
            self.force[c] = np.vstack([self.force[c][:k], out[c]])
        return out


def stroke(SK, pos: dict, aim_deg, speed, spin_x, spin_y, bridge):
    """(the stroke command, the rehearsal of exactly that command) for a shot on the table `pos` as seen ({ball: (x, y)}
    with the cue ball), or (None, None) if the planning finds no stroke (skill.Infeasible) or the arbiter refuses it."""
    import stroke_codec as Z
    try:
        p = SK.plan(pos, aim_deg % 360.0, speed, spin_x, spin_y, bridge)
    except SK.Infeasible:
        return None, None
    x, y, yaw = p["stance"]
    stance = [r6(x), r6(y), r6(math.degrees(yaw))]
    run = dict(pos=pos, bridge=bridge, stance=[stance[0], stance[1], math.radians(stance[2])], cap_s=STROKE_S,
               grip_m=r6(p["grip_m"]), ext_m=r6(p["ext_m"]) if p.get("ext_m") else 0.0)
    loop = Rehearsal(p["controller"], {c: p[c] for c in COLUMNS})
    st = SK.ST.run(run["pos"], bridge, run["stance"], p["rows"], qd=p["qd"], kp=p["kp"], kd=p["kd"], cap_s=STROKE_S,
                   tau=p["tau"], grip_m=run["grip_m"], ext_m=run["ext_m"], controller=loop)
    n = len(loop.force["rows"])
    if st["contact"]:
        n = min(n, int(math.ceil(st["t_contact_s"] / SK.ST.BODY.dt)) + AFTER)
    cmd = {"type": "stroke", "stance": stance, "bridge": bridge, "grip_m": run["grip_m"]}
    if run["ext_m"]:
        cmd["ext_m"] = run["ext_m"]
    sent = {}
    for c in COLUMNS:
        v = loop.force[c][:n]
        if c in ("kp", "kd") and (v == v[0]).all():
            cmd[c] = [r6(x) for x in v[0]]                  # one row for every row (a plain list: 6 digits)
            sent[c] = np.array(cmd[c], float)
        else:
            cmd[c + "_z"] = Z.encode(v, Z.SCALES[c])
            sent[c] = Z.decode(cmd[c + "_z"], Z.SCALES[c])
    if SK.ST.check_plan(bridge, run["stance"], sent["rows"], sent["qd"], sent["kp"], sent["kd"], tau=sent["tau"],
                        grip_m=run["grip_m"], ext_m=run["ext_m"]):
        return None, None                            # the service would refuse it (the stance as sent, the rows)
    st = SK.ST.run(run["pos"], bridge, run["stance"], sent["rows"], qd=sent["qd"], kp=sent["kp"], kd=sent["kd"],
                   cap_s=STROKE_S, tau=sent["tau"], grip_m=run["grip_m"], ext_m=run["ext_m"])
    if st["refused"]:
        return None, None
    return cmd, st


def hold(spec, bridge, break_shot: bool = False) -> dict:
    """A stroke that never reaches the cue ball (the carry posture held at a legal stance), called safety after the
    break, no cue placement: the shot when no stroke is found or the service keeps refusing (a shot-clock foul the
    rules always accept, never a stalled match)."""
    return {"type": "stroke", "stance": list(HOLD_STANCE), "bridge": bridge, "rows": [spec["robot"]["carry"][bridge]],
            **({} if break_shot else {"call": "safety"})}
