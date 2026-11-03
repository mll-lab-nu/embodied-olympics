"""baseball's skill API (docs/framework_zh.md §6.3; framework/skilleval/README.md): the high level's acts, one contract each.
The high level's acts ARE these skills (the platform implements them: skills.py; plugin.HighLayer); their act schema
is built from this file (skills.schema). The low level is open robot control (sport.toml [modes.low] official =
"open"): its players drive their robots' joints themselves from the toolkit (seat/toolkit.toml), no skill given (no
reach either); pitch and swing of these contracts (/app/output/skill/pitch.py) are an optional diagnostic, evaluated
after the match on hidden requests if delivered (the API test: lowlevel/evaluator.py), not scored.

    pitch(speed, elevation, azimuth, *, state, spec) -> a list of low-level commands
    swing(t, height, y, *, state, spec) -> a list of low-level commands

This file is the contracts' single source: the request ranges, what is measured, the tolerances and what counts as
success (framework/skilleval/contract.py). Standard library only."""
from __future__ import annotations

from skilleval.contract import SkillContract, Tolerance

import field as F

SPEED = (2.0, 16.0)                              # m/s: the throws' speeds (the calibrations' range)
SWING_MIN_MPS = 6.0                              # m/s: a swing's sweet spot at the contact at least this fast
HIGH_ONLY = "not measured (a high-level act: no API test)"


def num(lo, hi, unit, doc) -> dict:
    return {"type": "number", "min": lo, "max": hi, "unit": unit, "doc": doc}


X, Y = (F.BACKSTOP, F.FENCE), (-F.FENCE, F.FENCE)  # m: a point on the field: the backstop net to the fence (was -5 to
                                                   # 25 on the 10 m diamond: second base on Little League's, 25.9 m,
                                                   # was out of a move's range)


XY = {"x": num(*X, "m", "where to"), "y": num(*Y, "m", "where to")}
POCKET = {"x": num(*X, "m", "the pocket's point"), "y": num(*Y, "m", "the pocket's point")}
RELEASE = {"speed": num(*SPEED, "m/s", "the ball's speed at the release"),
           "elevation": num(-20.0, 45.0, "deg", "the ball's elevation at the release"),
           "azimuth": num(-180.0, 180.0, "deg", "the ball's heading at the release (the field's frame: 0 = from home "
                                                "towards second base, counter-clockwise)")}

MOVE = SkillContract(
    name="move",
    call="move(entity, x, y, face=None, speed=0.8, hold_face=False)",
    args={**XY, "face": {**num(-3.141592653589793, 3.141592653589793, "rad", "the heading to turn to there"),
                         "default": None},
          "speed": {**num(0.2, 0.8, "m/s", "at most"), "default": 0.8},
          "hold_face": {"type": "bool", "default": False,
                        "doc": "with face: facing it all the way (stepping sideways or back), not turning to it "
                               "there"}},
    returns="a walk_plan: goal [x, y, speed] (the platform's navigation around the other robots) and the upper body "
    "eased to the ready pose, once a swing, pitch or throw under way has run",
    measured=HIGH_ONLY,
)
GLOVE = SkillContract(
    name="glove",
    call="glove(entity, x, y, z)",
    args={**POCKET, "z": num(0.03, 1.6, "m", "the pocket's point"),
          "face": {"type": "vector", "len": 3, "default": None,
                   "doc": "optional: the way the glove's opening faces (towards the ball coming; default "
                          "forwards, 45 deg up)"}},
    returns="a reach: the glove's pocket to the point in 0.3 s and kept there 2 s (the platform's IK, closed on the "
    "pelvis as it moves; open forwards, 45 deg up; standing it reaches 0.45-1.4 m up within 0.65 m of the pelvis)",
    measured=HIGH_ONLY,
)
SCOOP = SkillContract(
    name="scoop",
    call="scoop(entity, x, y)",
    args={"x": num(*X, "m", "the ball's point on the ground"), "y": num(*Y, "m", "the ball's point on the ground")},
    returns="crouched (a crouch first if standing: 1.0 s), the glove down on the ground just behind the ball in "
    "0.65 s (its fingers down, open forwards: the left arm alone, the waist kept); crouched, the glove takes a ball "
    "0.25-0.5 m in front of the pelvis and 0.22-0.36 m to its left",
    measured=HIGH_ONLY,
)
CROUCH = SkillContract(name="crouch", call="crouch(entity)", args={},
                       returns="a plan of every group: down to the crouch in 1.0 s", measured=HIGH_ONLY)
STAND = SkillContract(name="stand", call="stand(entity)", args={},
                      returns="a plan of every group back to the stance in 1.0 s, held there 0.3 s, then the legs "
                      "released",
                      measured=HIGH_ONLY)
ALIGN = SkillContract(
    name="align",
    call="align(stations)",
    args={"stations": {"type": "rows", "max_rows": 3, "doc": "[[x, y], ...] for first, short and centre"}},
    returns="the fielders' stations from the next pitch on (D11)",
    measured=HIGH_ONLY,
)
THROW = SkillContract(
    name="throw",
    call="throw(entity, speed, elevation, azimuth)",
    args=dict(RELEASE),
    returns="a fielder's throw, standing: the set position first (the hands together: the ball goes from the glove to "
    "the throwing hand, 0.4 s), then the hand's throw (the pitcher's motion), its release at the speed and "
    "direction asked (about 2.1 s after the command, 0.67 m up, 0.21 m in front of the pelvis and 0.2 m to its "
    "right; the walking policy keeps the robot's balance)",
    measured=HIGH_ONLY,
)
PITCH = SkillContract(
    name="pitch",
    call="pitch(speed, elevation, azimuth)",
    args=dict(RELEASE),
    returns="the pitcher's low-level commands (plan, release, walk_plan; `open`: the hand's opening) for the pitcher "
    "standing on the rubber with the ball in its right hand, as placed for a pitch",
    measured="the ball's velocity when the hand opens (no execution scatter, D9): its speed, elevation and heading "
    "(the field's frame) against the request",
    tolerances=(Tolerance("speed_err_mps", 0.15, rel=0.03, rel_to="speed", two_sided=True,
                          text="speed within 0.15 m/s + 3 %"),
                Tolerance("elevation_err_deg", 2.0, two_sided=True, text="elevation within 2 deg"),
                Tolerance("azimuth_err_deg", 2.0, two_sided=True, text="heading within 2 deg")),
    must_be_zero=("refused", "fell", "slipped", "no_release"),
    feasible="every API-test request is one our implementation (the platform's pitch) delivers within the tolerances",
    replaces="refused without the ball in the hand; once thrown the ball is gone (one pitch a pitch)",
)
SWING = SkillContract(
    name="swing",
    call="swing(t, height, y)",
    args={"t": num(0.0, 1e6, "s", "the match time of the contact"),
          "height": num(0.3, 0.8, "m", "the sweet spot's height at the contact"),
          "y": {**num(-0.4, 0.4, "m", "the sweet spot's place across the plate at the contact (0: its middle; +: "
                                      "towards the batter)"), "default": 0.0}},
    returns="the batter's low-level commands (plan, release, walk_plan) from its stance in the box with its bat, as "
    "placed for a pitch",
    measured="the sweet spot's closest pass, within 0.15 s of t and over the plate (0 <= x <= 0.5 m), to the line a "
    "pitch through (height, y) travels (parallel to x): its distance from it, its time from t, its speed then",
    tolerances=(Tolerance("miss_m", 0.04, text="the sweet spot within 4 cm of the line"),
                Tolerance("time_err_s", 0.01, two_sided=True, text="at t within 10 ms"),
                Tolerance("slow_mps", 0.0, text=f"at least {SWING_MIN_MPS:g} m/s (slow_mps = {SWING_MIN_MPS:g} - its "
                                                 "speed, if positive)")),
    must_be_zero=("refused", "fell"),
    feasible="every API-test request is one our implementation (the platform's swing) delivers within the tolerances",
    replaces="a new swing's plan replaces the one under way from its own start step; refused when that start is past",
)
BAIL = SkillContract(name="bail", call="bail()", args={},
                    returns="the batter's low-level commands (plan, release) from its stance in the box: its pelvis "
                    "0.05 m back from the plate and 0.09 m down in 0.3 s, its feet where they stand, the waist leaning "
                    "0.3 rad forward, the arms where they are; held 0.8 s, then the legs released (its trunk about "
                    "0.11 m from where it stood by 0.4 s: out of a pitch's way, D18)",
                    measured=HIGH_ONLY)

CONTRACTS = {"move": MOVE, "glove": GLOVE, "scoop": SCOOP, "crouch": CROUCH, "stand": STAND, "align": ALIGN,
             "throw": THROW, "pitch": PITCH, "swing": SWING, "bail": BAIL}
ENTITY_FREE = ("align", "pitch", "swing", "bail")   # acts without an entity (the batter's, the pitcher's, the side's)
