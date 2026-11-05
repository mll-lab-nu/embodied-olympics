"""The low level's commands (the robot library's arbiter, bodies/control/arbiter.py, and walk_plan, walkplan.py: as in
every G1 sport of ours, field hockey's plugin), their schema and their form; the arbiter checks their values when they
are applied. Under open robot control (sport.toml [modes.low] official = "open": a low-level player's robots on the
library's OpenArbiter, bodies/control/opencontrol.py) also `joints` (OpenArbiter.command, passed unchanged: every
joint's target, or the walker). Baseball's own: a plan's, walk_plan's or joints' `open` (the robot lets the ball go
that many seconds after its row 0: its throwing hand opens, or its glove turns the ball out; the hand's own actuator,
2 ms resolution: the physics step) and `drop_bat` (the batter's hands let the bat go). No skill: the platform's reach (the glove's
pocket by IK, fielding.Reacher) is the high level's and the scripted team's, not a low-level command.
"""
from __future__ import annotations

import numpy as np

import robots as R
import simplify
from core.sport import LowLayer, Refused, check_command

GROUPS = ("legs", "waist", "arms")                  # the arbiter's joint groups
PLAN_FIELDS = ("groups", "q", "qd", "tau", "kp", "kd", "k0", "open")
MAX_ROWS = R.B.decl["lowlevel"]["max_rows"]
DT, MS = simplify.CTRL_S, simplify.CTRL_MS          # s, ms: the control step (one row each)
from walkplan import STILL_S  # noqa: E402
MAX_BATCH = 9                                       # commands in one batch: one for each of the robots on the field


JOINTS_DOC = ("open robot control (bodies/control/opencontrol.py OpenArbiter.command, passed unchanged): q = joint "
              "targets in /spec open_control joints order, all 29 (the legs become yours) or the 17 of the waist and "
              f"arms (the legs keep their owner), one row or up to {MAX_ROWS} rows (one per {MS} ms control step from the next; "
              "the last row stays the target); walk = the walking service's command [vx, vy, wz] (the legs to the "
              "walker from the next step; with 29 targets their leg values are ignored); qd = optional velocity "
              "targets (q's shape or one row); open = optional: the robot lets the ball go this long after the next "
              "step starts (as a plan's); tau = optional feed-forward torques (N m, q's shape or one row; clipped to "
              "the motors' effort); kp / kd = optional gains (one number or one per joint of q, any "
              "non-negative value; kp above the simulator's stability bound /spec open_control pd kp_max is clipped "
              "to it and reported; default the platform's, /spec open_control pd kp / kd). Targets are saturated at the joint ranges and speed "
              "limits, not refused")


def schema(entities, open_control: bool = False, walker: bool = True) -> dict:
    """The low level's command types for a seat commanding `entities` (its robots' roles now); with open_control also
    joints (open robot control: OpenArbiter.command); walker False (a player's open robots: no walking policy, sport.toml
    [seat.low] policies = []): no walk, no walk_plan, no joints walk, no legs' release."""
    ents = list(entities) or ["b1"]
    ent = {"type": "enum", "values": ents, "default": ents[0], "doc": "which of your robots (its role)"}
    rows = {"type": "rows", "max_rows": MAX_ROWS}
    plan = {"q": {**rows, "unit": "rad", "doc": f"one row of joint targets per {MS} ms control step (each held for "
                                                 "its step) from the next one, or from step k0: the groups' joints "
                                                 "side by side"},
            "qd": {**rows, "unit": "rad/s", "doc": "optional velocity targets"},
            "tau": {**rows, "unit": "N m", "doc": "optional feed-forward torques"},
            "kp": {"type": "number or list", "doc": "optional: one gain or one per joint"},
            "kd": {"type": "number or list", "doc": "optional: one gain or one per joint"},
            "k0": {"type": "integer", "doc": "optional: the control step of row 0 (rows of steps past are skipped)"},
            "open": {"type": "number", "unit": "s",
                     "doc": "optional: the robot lets the ball go this long after row 0 starts (its throwing hand "
                            "opens, or its glove turns it out; 2 ms resolution; its timing "
                            "scattered, D9): a throw"}}
    v = {"type": "vector", "len": 3, "unit": "[m/s, m/s, rad/s]",
         "doc": "the walking policy's velocity command [vx forward, vy left, wz] in the robot's frame"}
    joints = {"joints": {"entity": ent, "q": {"type": "vector or rows", "unit": "rad", "doc": JOINTS_DOC},
                         "walk": {**v, "doc": "the walking service's command (the legs to the walker)"},
                         "qd": {"type": "vector or rows", "unit": "rad/s", "doc": "optional velocity targets"},
                         "tau": {"type": "vector or rows", "unit": "N m", "doc": "optional feed-forward torques"},
                         "kp": {"type": "number or list", "doc": "optional: one gain or one per joint of q (>= 0; "
                                                                  "clipped at /spec open_control pd kp_max)"},
                         "kd": {"type": "number or list", "doc": "optional: one gain or one per joint of q (>= 0)"},
                         "open": {**plan["open"], "doc": "optional: the robot lets the ball go this long after the "
                                                         "next control step starts (its throwing hand opens, or its "
                                                         "glove turns it out; 2 ms resolution; its timing "
                                                         "scattered, D9)"}}}
    if not walker:
        joints["joints"].pop("walk")
    out = (joints if open_control else {}) | {
            "walk": {"entity": ent, "v": {**v, "doc": v["doc"] + ", held until replaced; the legs go (back) to "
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
                          "wait": {"type": "bool", "doc": "optional with goal, face and q: the rows start "
                                                          f"{STILL_S:g} s after it has been there facing face"},
                          "groups": {"type": "list", "doc": "the arm part (optional): some of waist, arms"},
                          **plan},
            "drop_bat": {"entity": ent, "k0": {"type": "integer", "default": None,
                                               "doc": "optional: the control step the hands let go (now if past)"}},
            "align": {"stations": {"type": "rows", "max_rows": 3, "unit": "m",
                                   "doc": "[[x, y], ...]: first's, short's and centre's stations from the next pitch on "
                                          "(fair, at least the pitching distance from home)"}},
            "batch": {"cmds": {"type": "list", "doc": f"up to {MAX_BATCH} of these commands, applied in order at one "
                                                      "step"}}}
    if not walker:
        out.pop("walk")
        out.pop("walk_plan")
        out["release"]["group"] = {"type": "enum", "values": list(GROUPS[1:]), "doc": "waist / arms held where they are"}
    return out


def numbers(v, what, rows=False):
    """v as finite floats (a list of rows of equal length with rows=True), or Refused."""
    try:
        a = np.asarray(v, float)
    except (TypeError, ValueError):
        raise Refused(f"{what} must be numbers") from None
    if (rows and a.ndim != 2) or not np.isfinite(a).all():
        raise Refused(f"{what} must be {'rows of ' if rows else ''}finite numbers")
    return a.tolist()


def open_part(body) -> float:
    """A command's `open` (s after its row 0), or Refused."""
    t = numbers(body["open"], "open")
    if np.ndim(t) != 0 or not 0.0 <= t <= MAX_ROWS * DT:
        raise Refused(f"open must be a time within the rows: 0 to {MAX_ROWS * DT:g} s")
    return t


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
        out["open"] = open_part(body)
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
        opened = getattr(match, "open", False)
        return schema(match.entities(seat), opened, walker=not opened)

    def parse(self, seat, body, match, ctx):
        if not isinstance(body, dict):
            raise Refused("the action must be a JSON object")
        kinds = self.schema(match, seat)
        kind = body.get("type")
        ent = {"entity": kinds["plan"]["entity"]}
        if kind in ("walk", "walk_plan") and kind not in kinds:
            raise Refused(f"{kind}: there is no walking policy (your program drives the legs: joints)")
        if kind == "joints" and "joints" in kinds:       # open control: to the arbiter as it is (its checks)
            fields = ("q", "walk", "qd", "tau", "kp", "kd", "open")
            out = check_command({"joints": ent}, {k: v for k, v in body.items() if k not in fields})
            for k in fields[:-1]:
                if k in body:
                    out[k] = numbers(body[k], k)
            if "walk" in out and "walk" not in kinds["joints"]:
                raise Refused("joints walk: there is no walking policy (send 29 targets: the legs are yours)")
            if "q" not in out and "walk" not in out:
                raise Refused("joints needs q, walk or both")
            if "open" in body:
                out["open"] = open_part(body)
            return out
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
        if kind == "drop_bat":
            return check_command({kind: kinds[kind]}, body)
        if kind == "align":
            st = numbers(body.get("stations"), "stations", rows=True)
            if np.shape(st) != (3, 2) or set(body) - {"type", "stations"}:
                raise Refused("align takes stations: three [x, y] (first, short, centre)")
            return {"type": "align", "stations": st}
        if kind == "batch":
            cmds = body.get("cmds")
            if not isinstance(cmds, list) or not 0 < len(cmds) <= MAX_BATCH or set(body) - {"type", "cmds"}:
                raise Refused(f"batch takes cmds: 1 to {MAX_BATCH} commands")
            if any(not isinstance(c, dict) or c.get("type") == "batch" for c in cmds):
                raise Refused("a batch's commands are commands (no batch)")
            return {"type": "batch", "cmds": [self.parse(seat, c, match, ctx) for c in cmds]}
        return check_command({"release": kinds["release"]}, body)
