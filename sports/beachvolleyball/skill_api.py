"""The skill API of beach volleyball (framework/skilleval/contract.py): one skill, hit, the core motor skill of volleyball for a
humanoid robot (a bump, a set, an attack and a service are all hits; where the ball should go is the player's
decision, how the palm gets there is the skill). The high level's act `hit` IS the skill (the platform implements it:
plan.py, previewed on the world: an IK swing, a stroke of its library (strokes.py) above 5 m/s, a block for a still
palm); the low level's players implement it (/app/output/skill/hit.py) from the toolkit; it
is evaluated after the match (API test on hidden requests, competition test: our fixed reference strategy with the
player's hit).

    hit(in_s, arm, p, n, speed, *, state, spec) -> a low-level command or None
    step(*, state, spec) -> a low-level command or None         (optional: every 20 ms after hit(), until 0.3 s after
                                                                  the contact)

The palm's centre (arm "both": the point between the two palms side by side) is at p (world) in_s from the call, its
face normal along n, moving at `speed` along n; what the palm does before and after is the skill's. The walking (the
legs) is not part of the skill: a strategy moves the robot, the hit swings the arms (and may use the waist).
"""

from __future__ import annotations

from skilleval.contract import SkillContract, Tolerance

AFTER_S = 1.0  # the robot must stay up this long after the contact
NUM = {"type": "number", "digits": 4}
VEC = {"type": "vector", "len": 3}

HIT = SkillContract(
    name="hit",
    call="hit(in_s, arm, p, n, speed)",
    args={
        "in_s": {**NUM, "min": 0.05, "max": 3.0, "unit": "s", "doc": "when, from now"},
        "arm": {"type": "enum", "values": ["left", "right", "both"]},
        "p": {**VEC, "unit": "m", "doc": "the palm's centre (both: the point between the palms)"},
        "n": {**VEC, "doc": "the palm's normal (towards the ball)"},
        "speed": {**NUM, "min": -5.0, "max": 15.0, "unit": "m/s",
                  "doc": "the palm's speed along n at that moment (only this part acts on the ball)"},
    },
    returns="one low-level command (joints or plan: the low level's act body) or None; then step() "
    "every 20 ms returns the next command or None, until 0.3 s after the contact (optional function: a diagnostic "
    "after the match, not scored; its ranges do not limit your hits in the match)",
    measured="the robot alone (robot 1 of the match's world, the other robots parked out of the way, no ball), "
    "standing at the case's spot facing its heading, the arms at rest, still for 0.3 s; hit() at that moment, then "
    "step() every 20 ms; at the control step in_s after the call (10 ms resolution): the palm's centre (both: the "
    "middle of the two), its normal (the face towards n) and its velocity along n against the request; the robot "
    f"watched {AFTER_S} s after the contact",
    tolerances=(
        Tolerance("pos_err_m", 0.05, text="the palm's centre within 5 cm of p (the palm is 13 x 10.4 cm: the ball "
                  "still meets it)"),
        Tolerance("normal_err_deg", 8.0, text="its normal within 8 degrees of n"),
        Tolerance("speed_err_mps", 0.3, rel=0.1, rel_to="speed", two_sided=True,
                  text="its speed along n within 0.3 m/s + 10 % of the requested speed"),
    ),
    must_be_zero=("refused", "fell"),
    metrics=("closest_dt_s",),
    feasible="every hidden request was taken from our reference players' matches and kept only if the platform's "
    "implementation (plan.py, the high level's: the swing previewed) delivered it within the tolerances in the "
    "simulator (skilleval cases); the G1's real limits (bodies/unitree_g1: joint ranges and speeds, Unitree's motor "
    "curves, the URDF effort; the arbiter's plan rules) bound every command",
    replaces="a new hit() call replaces a hit under way (the deliverable keeps its own state between calls)",
    notes={"both": "the two palms side by side, 8 cm either side of p across the stroke (as the platform's)",
           "fell": "the pelvis below 0.45 m before the robot has been watched AFTER_S s after the contact"},
)

CONTRACTS = {"hit": HIT}
