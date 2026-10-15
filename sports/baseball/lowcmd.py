"""The low level's commands (the robot library's arbiter, bodies/control/arbiter.py, and walk_plan, walkplan.py: as in
every G1 sport of ours, field hockey's plugin), their schema and their form; the arbiter checks their values when they
are applied. Baseball's own: a plan's or walk_plan's `open` (the robot lets the ball go that many seconds after its
row 0: its throwing hand opens, or its glove turns the ball out; a throw, 1 ms resolution), `drop_bat` and `reach`
(the platform's IK: the glove's pocket to a point, closed on the pelvis as it moves: fielding.Reacher).
"""
from __future__ import annotations

import numpy as np

import robots as R
from core.sport import LowLayer, Refused, check_command

GROUPS = ("legs", "waist", "arms")                  # the arbiter's joint groups
PLAN_FIELDS = ("groups", "q", "qd", "tau", "kp", "kd", "k0", "open")
MAX_ROWS = R.B.decl["lowlevel"]["max_rows"]


def schema(entities) -> dict:
    """The low level's command types for a seat commanding `entities` (its robots' roles now)."""
    ents = list(entities) or ["batter"]
    ent = {"type": "enum", "values": ents, "default": ents[0], "doc": "which of your robots (its role)"}
    rows = {"type": "rows", "max_rows": MAX_ROWS}
    plan = {"q": {**rows, "unit": "rad", "doc": "one row of joint targets per 10 ms control step (each held for its "
                                                 "step) from the next one, or from step k0: the groups' joints side by "
                                                 "side"},
            "qd": {**rows, "unit": "rad/s", "doc": "optional velocity targets"},
            "tau": {**rows, "unit": "N m", "doc": "optional feed-forward torques"},
            "kp": {"type": "number or list", "doc": "optional: one gain or one per joint"},
            "kd": {"type": "number or list", "doc": "optional: one gain or one per joint"},
            "k0": {"type": "integer", "doc": "optional: the control step of row 0 (rows of steps past are skipped)"},
            "open": {"type": "number", "unit": "s",
                     "doc": "optional: the robot lets the ball go this long after row 0 starts (its throwing hand "
                            "opens, or its glove turns it out; 1 ms resolution; the ball's direction "
                            "scattered, D9): a throw"}}
    v = {"type": "vector", "len": 3, "unit": "[m/s, m/s, rad/s]",
         "doc": "the walking policy's velocity command [vx forward, vy left, wz] in the robot's frame"}
    return {"walk": {"entity": ent, "v": {**v, "doc": v["doc"] + ", held until replaced; the legs go (back) to "
                                                                 "the walking policy"}},
            "plan": {"entity": ent, "groups": {"type": "list", "doc": "some of legs, waist, arms, in that order"},
                     **plan},
            "release": {"entity": ent, "group": {"type": "enum", "values": list(GROUPS),
                                                 "doc": "legs back to the walker (the handover), waist / arms held"},
                        "k0": {"type": "integer", "default": None,
                               "doc": "optional: the control step it happens (now if past)"}},
            "walk_plan": {"entity": ent,
                          "v": {**v, "type": "vector or rows", "doc": v["doc"] + ": held, or one row per control "
                                "step from the next (standing after the last); exactly one of v and goal"},
                          "goal": {"type": "vector", "len": 3, "unit": "[m, m, m/s]",
                                   "doc": "walk to (x, y) at most `speed` by the platform's navigation (navigate.py)"},
                          "face": {"type": "number", "unit": "rad", "doc": "optional with goal: the heading to turn "
                                                                           "to there"},
                          "hold_face": {"type": "bool", "doc": "optional with face: face it all the way"},
                          "wait": {"type": "bool", "doc": "optional with goal, face and q: the rows start 60 steps "
                                                          "after it has been there facing face"},
                          "groups": {"type": "list", "doc": "the arm part (optional): some of waist, arms"},
                          **plan},
            "reach": {"entity": ent, "x": _m(-5, 25, "the pocket's point"), "y": _m(-25, 25, "the pocket's point"),
                      "z": _m(0.03, 1.6, "the pocket's point"),
                      "s": {"type": "number", "min": 0.1, "max": 2.0, "unit": "s", "doc": "the time to get there"},
                      "k0": {"type": "integer", "default": None,
                             "doc": "optional: the control step it starts (now if past)"},
                      "face": {"type": "vector", "len": 3, "default": None,
                               "doc": "optional: the way the glove's opening faces (default forwards, 45 deg up)"}},
            "drop_bat": {"entity": ent, "k0": {"type": "integer", "default": None,
                                               "doc": "optional: the control step the hands let go (now if past)"}},
            "align": {"stations": {"type": "rows", "max_rows": 3, "unit": "m",
                                   "doc": "[[x, y], ...]: fielder1-3's stations from the next pitch on (fair, at least "
                                          "the pitching distance from home)"}},
            "batch": {"cmds": {"type": "list", "doc": "up to 4 of these commands, applied in order at one step"}}}


def _m(lo, hi, doc) -> dict:
    return {"type": "number", "min": lo, "max": hi, "unit": "m", "doc": doc}


def numbers(v, what, rows=False):
    """v as finite floats (a list of rows of equal length with rows=True), or Refused."""
    try:
        a = np.asarray(v, float)
    except (TypeError, ValueError):
        raise Refused(f"{what} must be numbers") from None
    if (rows and a.ndim != 2) or not np.isfinite(a).all():
        raise Refused(f"{what} must be {'rows of ' if rows else ''}finite numbers")
    return a.tolist()


def plan_part(body, groups) -> dict:
    """A plan's fields checked for their form (the arbiter checks their values), or Refused."""
    g = body.get("groups")
    if not isinstance(g, list) or not g or any(x not in groups for x in g):
        raise Refused(f"groups must be a list of some of {list(groups)}")
    out = {"groups": g}
    for k in ("q", "qd", "tau"):
        if k in body or k == "q":
            out[k] = numbers(body.get(k), k, rows=True)
    for k in ("kp", "kd"):
        if k in body:
            out[k] = numbers(body[k], k)
    if "k0" in body:
        if isinstance(body["k0"], bool) or not isinstance(body["k0"], (int, float)) or body["k0"] != int(body["k0"]):
            raise Refused("k0 must be an integer (a control step)")
        out["k0"] = int(body["k0"])
    if "open" in body:
        t = numbers(body["open"], "open")
        if np.ndim(t) != 0 or not 0.0 <= t <= MAX_ROWS * 0.01:
            raise Refused(f"open must be a time within the rows: 0 to {MAX_ROWS * 0.01:g} s")
        out["open"] = t
    return out


def walk_part(body) -> dict:
    """A walk_plan's walk part (v, or goal with face?, hold_face?, wait?) checked for its form, or Refused."""
    if ("v" in body) == ("goal" in body):
        raise Refused("a walk_plan has exactly one of v and goal")
    if "v" in body:
        v = numbers(body["v"], "v", rows=isinstance(body["v"], list) and bool(body["v"]) and
                    isinstance(body["v"][0], list))
        if np.shape(v)[-1] != 3 or not 0 < len(v) <= MAX_ROWS:
            raise Refused("v must be [vx, vy, wz] or 1 to max_rows rows of it")
        if any(k in body for k in ("face", "hold_face", "wait")):
            raise Refused("face, hold_face and wait go with goal")
        return {"v": v}
    goal = numbers(body["goal"], "goal")
    if len(goal) != 3 or goal[2] <= 0:
        raise Refused("goal must be [x, y, speed] with speed > 0")
    out = {"goal": goal}
    if "face" in body:
        out["face"] = numbers(body["face"], "face")
        if np.ndim(out["face"]) != 0:
            raise Refused("face must be a number (rad)")
    for k in ("hold_face", "wait"):
        if k in body:
            if not isinstance(body[k], bool):
                raise Refused(f"{k} must be true or false")
            if body[k] and "face" not in body:
                raise Refused(f"{k} needs a face")
            out[k] = body[k]
    if out.get("wait") and "q" not in body:
        raise Refused("wait needs an arm part (groups, q)")
    return out


class PlanLayer(LowLayer):
    """The low level: the arbiter's commands and baseball's (their content is checked when applied: a refused one is
    answered with the reason and changes nothing)."""

    def __init__(self):
        super().__init__(None)

    def schema(self, match, seat):
        return schema(match.entities(seat))

    def parse(self, seat, body, match, ctx):
        if not isinstance(body, dict):
            raise Refused("the action must be a JSON object")
        kinds = self.schema(match, seat)
        kind = body.get("type")
        ent = {"entity": kinds["walk"]["entity"]}
        if kind == "walk":
            out = check_command({"walk": ent}, {k: v for k, v in body.items() if k != "v"})
            v = numbers(body.get("v"), "v")
            if len(v) != 3:
                raise Refused("v must be [vx, vy, wz]")
            return {**out, "v": v}
        if kind == "plan":
            out = check_command({"plan": ent}, {k: v for k, v in body.items() if k not in PLAN_FIELDS})
            return {**out, **plan_part(body, GROUPS)}
        if kind == "walk_plan":
            fields = ("v", "goal", "face", "hold_face", "wait", *PLAN_FIELDS)
            out = check_command({"walk_plan": ent}, {k: v for k, v in body.items() if k not in fields})
            arm = plan_part(body, GROUPS[1:]) if any(k in body for k in PLAN_FIELDS) else {}
            return {**out, **walk_part(body), **arm}
        if kind in ("drop_bat", "reach"):
            return check_command({kind: kinds[kind]}, body)
        if kind == "align":
            st = numbers(body.get("stations"), "stations", rows=True)
            if np.shape(st) != (3, 2) or set(body) - {"type", "stations"}:
                raise Refused("align takes stations: three [x, y] (fielder1-3)")
            return {"type": "align", "stations": st}
        if kind == "batch":
            cmds = body.get("cmds")
            if not isinstance(cmds, list) or not 0 < len(cmds) <= 4 or set(body) - {"type", "cmds"}:
                raise Refused("batch takes cmds: 1 to 4 commands")
            if any(not isinstance(c, dict) or c.get("type") == "batch" for c in cmds):
                raise Refused("a batch's commands are commands (no batch)")
            return {"type": "batch", "cmds": [self.parse(seat, c, match, ctx) for c in cmds]}
        return check_command({"release": kinds["release"]}, body)
