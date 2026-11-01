"""curling_g1's skill API (docs/framework_zh.md §6.3; framework/skilleval/README.md): one skill, `throw`, the same in both modes.

  high  Agent as Athlete: the act {type: throw, speed, angle, spin} IS the skill: the stone's state at the release line;
        the platform implements it (skill.py: the G1's slide with the calibrated push-off, delivery angle, start
        offset and the standard handle turn, lowered to one `deliver` command)
  low   Agent as Robotics Engineer: the player implements throw(speed, angle, spin, *, state, spec) itself from the
        toolkit (seat/toolkit.toml), at /app/output/skill/throw.py: it returns the `deliver` command (push-off, delivery
        angle, start offset, the upper body's plan: the handle turn) that releases the stone so

This file is the contract's single source: the request ranges (the high level's act schema is built from them), what
is measured, the tolerances and what counts as success (framework/skilleval/contract.py). Standard library only.

The tolerances, from what the game already adds and what the platform reaches (noiseless, skill.py: 0.0001 m/s,
0.031 deg at the slowest cw throws, where the turn under the robot's 10 ms control steps shakes the stone, 0.8 mm):
the declared execution scatter of the player's delivery is 0.0076 m/s and 0.1031 deg (1 sigma, sport.toml [spec]
execution_noise_1sigma: DigitalCurling3's default player, curling_g1-12; was 0.004 m/s and 0.03 deg), so an
implementation within these adds at most one sigma of what every throw gets anyway (about 30 cm of length for a draw
and 5.4 cm sideways at the tee); the release point's sideways tolerance is what 0.1031 deg of direction moves the
stone sideways over the 29.9 m from the release line to the tee (29.9 tan 0.1031 deg = 5.38 cm). The spin must be the requested one (the curl's direction), and the delivery must not end
in a fault (the stone is removed from play)."""

from skilleval.contract import SkillContract, Tolerance

Y_RELEASE = 8.5                       # m: the release line (curling.RELEASE_Y, delivery.Y_RELEASE)

THROW = SkillContract(
    name="throw",
    call="throw(speed, angle, spin)",
    args={
        "speed": {"type": "number", "min": 0.5, "max": 3.2, "unit": "m/s",
                  "doc": f"the stone's speed at the release line (y = {Y_RELEASE} m)"},
        "angle": {"type": "number", "min": -5.0, "max": 5.0, "unit": "deg",
                  "doc": "the delivery line from the centre line, + = to the right (+x): the robot slides along it "
                         "from the hack and releases the stone where it crosses the release line; the release "
                         "direction"},
        "spin": {"type": "enum", "values": ["ccw", "cw"], "doc": "ccw curls to the left (-x), cw to the right (+x)"},
    },
    returns="one low-level command {type: deliver, accel, angle, release_s, start_x, plan: {k0, rows, kp, kd, tau}} "
    "(game spec at the low level: the push, one acceleration per 20 ms, the delivery angle, when the hand lets go, the "
    "start offset along the hack and the upper body's joint targets, one row of 17 per 20 ms from step k0, with their "
    "gains and feed-forward torques; the hand off the handle after the release is the command's own)",
    measured="the stone's state at the release in the delivery WITHOUT execution scatter, from the robot ready in "
    "the hack (the command through the low level's own check, then the sport's delivery, the robot simulated 1 s after "
    "the release): speed_err_m_s = |release speed - speed|, direction_err_deg = |release direction - angle|, "
    f"release_x_err_m = |release x - {Y_RELEASE} tan(angle)| (the release point P(angle) every planner aims from); "
    "wrong_spin = 1 unless the spin rule's verdict (the stone's yaw rate at the release, |omega| >= 0.5 rad/s, its "
    "sign) is the requested spin; faults = 1 for a delivery fault (the robot fell before the release, the stone reached "
    "the near hog line or stopped still held, or the robot touched the moving stone after the release); fell (after the release: recorded only) is "
    "reported, not judged; where the stone comes to rest is not judged here (the competition test and the match "
    "judge it)",
    tolerances=(Tolerance("speed_err_m_s", 0.0076, text="the release speed within 0.0076 m/s (the execution "
                          "scatter's 1 sigma)"),
                Tolerance("direction_err_deg", 0.1031, text="the release direction within 0.1031 deg (the execution "
                          "scatter's 1 sigma)"),
                Tolerance("release_x_err_m", 0.054, text="the release point within 54 mm of P(angle) sideways (what "
                          "0.1031 deg of direction makes at the tee)")),
    must_be_zero=("refused", "faults", "wrong_spin"),
    metrics=("fell",),
    feasible="every API-test request comes from real matches (our reference player's and the scripted team's throws, "
    "each with its mirror) or the scripted planner's draw and guard lines on a bare sheet, and the platform's "
    "implementation delivers it within the tolerances (tests/test_lowlevel.py re-runs every hidden one)",
)
CONTRACTS = {"throw": THROW}
