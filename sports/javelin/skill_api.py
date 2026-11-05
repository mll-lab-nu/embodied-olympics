"""javelin's skill API (docs/framework_zh.md §6.3; framework/skilleval/README.md): one skill, `throw`, the same in both modes.

  high  Agent as Athlete: the act {type: throw, speed, angle, heading} IS the skill; the platform implements it
        (kit.throwing.sport.HighLayer: the nearest throw of the event's library, from its own stance turned for the
        heading)
  low   Agent as Robotics Engineer: the player implements throw(speed, angle, heading, *, state, spec) itself from the
        toolkit (seat/toolkit.toml), at /app/output/skill/throw.py: how the robot gets there is its own (a standing
        throw, a turn, a run-up of its own: there is no walking policy)

This file is the contract's single source: the request ranges (the high level's act schema is built from them), what
is measured, the tolerances and what counts as success (framework/skilleval/contract.py). Standard library only."""

from skilleval.contract import SkillContract, Tolerance

THROW = SkillContract(
    name="throw",
    call="throw(speed, angle, heading)",
    args={
        "speed": {"type": "number", "min": 0.0, "max": 40.0, "digits": 4, "unit": "m/s",
                  "doc": "the javelin's speed as the hand lets it go"},
        "angle": {"type": "number", "min": -30.0, "max": 80.0, "digits": 4, "unit": "deg",
                  "doc": "the release velocity above horizontal"},
        "heading": {"type": "number", "min": -180.0, "max": 180.0, "digits": 4, "unit": "deg",
                    "doc": "the release velocity's direction: 0 = +x (the middle of the sector), + = left"},
    },
    returns="one low-level command (game spec at the low level: a plan of the joint arbiter with release_s, a "
    "handback of the waist or the arms) or None; the optional step(*, state, spec) is called every 20 ms after it until the trial ends and "
    "returns the next command or None",
    measured="the javelin's state as the hand lets it go (the robot's own measurement, observation body.last_release) "
    "in still air and with no gripper timing error, the trial run from the robot standing ready where the case says "
    "until it ends: speed_err_m_s = |speed - request|, angle_err_deg, heading_err_deg (the smaller way round); "
    "fouls = a touch of the rim's top or the ground outside the circle, a fall, or no release within trial_cap_s; "
    "where the javelin lands is not judged here (the competition test and the match judge it)",
    tolerances=(Tolerance("speed_err_m_s", 0.3, rel=0.03, rel_to="speed", text="within 0.3 m/s + 3 % of the speed"),
                Tolerance("angle_err_deg", 3.0, text="the release angle within 3 deg"),
                Tolerance("heading_err_deg", 3.0, text="the release heading within 3 deg")),
    must_be_zero=("refused", "fouls"),
    feasible="every API-test request comes from our reference player's own matches and the platform's "
    "implementation delivers it within the tolerances (the B9 test re-runs every hidden one)",
    replaces="one throw per trial: a second request in the same trial is refused",
)
CONTRACTS = {"throw": THROW}
