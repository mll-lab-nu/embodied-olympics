"""baseball's skill API (docs/framework_zh.md §6.3; skilleval/README.md): the high level's acts, one contract each.
The high level's acts ARE these skills (the platform implements them: skills.py; plugin.HighLayer); their act schema
is built from this file (skills.schema). The low level's players implement pitch and swing themselves
(/app/output/skill/pitch.py, swing.py) from the toolkit (seat/toolkit.toml); the others are the low level's own
commands there (walk_plan's goal, reach, plans), not evaluated. pitch and swing are evaluated after the match (the API
test on hidden requests: lowlevel/evaluator.py).

    pitch(speed, elevation, azimuth, *, state, spec) -> a list of low-level commands
    swing(t, height, y, *, state, spec) -> a list of low-level commands

This file is the contracts' single source: the request ranges, what is measured, the tolerances and what counts as
success (skilleval/contract.py). Standard library only."""
from __future__ import annotations

from skilleval.contract import SkillContract, Tolerance

SPEED = (2.0, 16.0)                              # m/s: the throws' speeds (the calibrations' range)
SWING_MIN_MPS = 6.0                              # m/s: a swing's sweet spot at the contact at least this fast
HIGH_ONLY = "not measured (a high-level act: no API test)"


def num(lo, hi, unit, doc) -> dict:
    return {"type": "number", "min": lo, "max": hi, "unit": unit, "doc": doc}


XY = {"x": num(-5, 25, "m", "where to"), "y": num(-25, 25, "m", "where to")}
POCKET = {"x": num(-5, 25, "m", "the pocket's point"), "y": num(-25, 25, "m", "the pocket's point")}
RELEASE = {"speed": num(*SPEED, "m/s", "the ball's speed at the release"),
           "elevation": num(-20.0, 45.0, "deg", "the ball's elevation at the release"),
           "azimuth": num(-180.0, 180.0, "deg", "the ball's heading at the release (the field's frame: 0 = from home "
                                                "towards second base, counter-clockwise)")}

MOVE = SkillContract(
    name="move",
    call="move(entity, x, y, face=None, speed=0.8)",
    args={**XY, "face": {**num(-3.141592653589793, 3.141592653589793, "rad", "the heading to turn to there"),
                         "default": None},
          "speed": {**num(0.2, 0.8, "m/s", "at most"), "default": 0.8}},
    returns="a walk_plan: goal [x, y, speed] (the platform's navigation around the other robots) and the upper body "
    "eased to the ready pose (a ball in the stick's pocket carried up first), once a swing, pitch or sling under way "
    "has run",
    measured=HIGH_ONLY,
)
GLOVE = SkillContract(
    name="glove",
    call="glove(entity, x, y, z)",
    args={**POCKET, "z": num(0.03, 1.6, "m", "the pocket's point")},
    returns="a reach: the stick's pocket to the point in 0.3 s (the platform's IK, closed on the pelvis as it moves)",
    measured=HIGH_ONLY,
)
SCOOP = SkillContract(
    name="scoop",
    call="scoop(entity, x, y)",
    args={"x": num(-5, 25, "m", "the ball's point on the ground"), "y": num(-25, 25, "m", "the ball's point on the "
                                                                                   "ground")},
    returns="a reach: the stick's pocket down to the ground at the point in 0.65 s",
    measured=HIGH_ONLY,
)
CROUCH = SkillContract(name="crouch", call="crouch(entity)", args={},
                       returns="a plan of every group: down to the crouch in 1.5 s", measured=HIGH_ONLY)
STAND = SkillContract(name="stand", call="stand(entity)", args={},
                      returns="a plan of every group back to the stance in 1.5 s, then the legs released",
                      measured=HIGH_ONLY)
ALIGN = SkillContract(
    name="align",
    call="align(stations)",
    args={"stations": {"type": "rows", "max_rows": 3, "doc": "[[x, y], ...] for fielder1-3"}},
    returns="the fielders' stations from the next pitch on (D11)",
    measured=HIGH_ONLY,
)
THROW = SkillContract(
    name="throw",
    call="throw(entity, speed, elevation, azimuth)",
    args=dict(RELEASE),
    returns="a fielder's sling from its stick's pocket (the legs held where they stand), its release at the speed and "
    "direction asked",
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

CONTRACTS = {"move": MOVE, "glove": GLOVE, "scoop": SCOOP, "crouch": CROUCH, "stand": STAND, "align": ALIGN,
             "throw": THROW, "pitch": PITCH, "swing": SWING}
ENTITY_FREE = ("align", "pitch", "swing")       # acts without an entity (the batter's, the pitcher's, the side's)
