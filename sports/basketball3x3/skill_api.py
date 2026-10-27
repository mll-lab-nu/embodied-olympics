"""The skill API of basketball3x3 (framework/skilleval/contract.py): one skill, throw, the core motor skill of basketball for a
humanoid robot (a shot and a pass are both throws; where to throw is the player's decision, how to throw is the skill).
The low level's players may implement it (/app/output/skill/throw.py) from the toolkit; it is an optional diagnostic,
evaluated after the match (API test on hidden requests, competition test: our fixed reference strategy with the
player's throw), never scored.

    throw(speed, elevation_deg, azimuth_deg, release_point, *, state, spec) -> a low-level command or None
    step(*, state, spec) -> a low-level command or None        (optional: after throw(), until STEP_AFTER_S after
                                                                 the release, or RELEASE_MAX_S without one; every
                                                                 20 ms in the API test, every 0.1 s in the competition
                                                                 test)

Called when the robot holds the ball and stands; the skill winds up, throws and opens the hand: the ball's velocity at
the release is what is measured (speed, elevation above the horizontal, azimuth relative to the pelvis' heading when
throw() was called, counter-clockwise) and where the ball is then: within RELEASE_TOL_M of the requested release
point (release_point: ahead, left of the pelvis where it was at the call, in the frame of its heading then, and the
height above the floor). Low-10: the request carries its release point (the reference's whole-body throws release
from 0.11-0.45 m ahead, up to 0.36 m to the right and 0.72-1.35 m high depending on the throw, not from one point any
more); our reference strategy asks for the release state of one of its table throws (builtin_players THROW_TABLE).
The calls' cadence differs between the tests (API_STEP_S, COMPETITION_STEP_S): a skill times itself from state["t"],
the world's clock, never by counting calls.
"""

from __future__ import annotations

import math

from skilleval.contract import SkillContract, Tolerance

RELEASE_MAX_S = 2.5  # the release within this of the call
AFTER_S = 1.5  # the robot must stay up this long after the release (low-10: 1.0; the whole-body throw's recovery)
STEP_AFTER_S = 1.0  # step() is called until this long after the release (low-10: 0.5; the legs back to the walker)
API_STEP_S = 0.02  # the API test calls step() at every world step
COMPETITION_STEP_S = 0.1  # the competition test at every team-program tick (core local.play's 5 world steps)
RELEASE_TOL_M = 0.05


def release_point(pose: dict, request: dict) -> tuple[float, float, float]:
    """The requested release point in the court's frame for a call with the pelvis at pose {x, y, yaw}: ahead along
    the pelvis' heading at the call, left across it, the height above the floor."""
    h = float(pose["yaw"])
    a, lft, z = (float(v) for v in request["release_point"])
    c, s = math.cos(h), math.sin(h)
    return float(pose["x"]) + c * a - s * lft, float(pose["y"]) + s * a + c * lft, z


THROW = SkillContract(
    name="throw",
    call="throw(speed, elevation_deg, azimuth_deg, release_point)",
    args={
        "speed": {
            "type": "number",
            "min": 2.0,
            "max": 12.0,
            "unit": "m/s",
            "doc": "the ball's speed when it leaves the hand",
        },
        "elevation_deg": {
            "type": "number",
            "min": 10.0,
            "max": 89.0,
            "unit": "deg",
            "doc": "the ball's velocity above the horizontal at the release",
        },
        "azimuth_deg": {
            "type": "number",
            "min": -180.0,
            "max": 180.0,
            "unit": "deg",
            "doc": "the ball's horizontal direction relative to the robot's heading (its pelvis' +x) "
            "when throw() is called, counter-clockwise",
        },
        "release_point": {
            "type": "vector",
            "len": 3,
            "min": -0.6,
            "max": 1.6,
            "box": [[-0.3, 0.8], [-0.6, 0.6], [0.3, 1.6]],
            "unit": "m",
            "doc": "where the ball's centre is when it leaves the hand: [ahead, left] of the pelvis where it was at "
            "the call, in the frame of its heading then, and the height above the floor",
        },
    },
    returns="one low-level command (walk, plan, release, grip: the game's act body) or None; then step() returns the "
    "next command or None, until 1 s after the hand opens (optional function), called every 20 ms in the API test "
    "and every 0.1 s in the competition test: time the throw from state['t'] (notes: timing), never by counting calls",
    measured="the ball's velocity at the 1 ms physics step its hand opens, and the ball's centre then: its distance "
    "from the requested release point (notes: release_point) (the robot alone on the court, standing at a reference "
    "match's shooting spot with the ball in its closed right hand in the carry pose, placed 1 s before the call, "
    "standing on the walker); throw() then step() every "
    f"20 ms; the release within {RELEASE_MAX_S} s of the call; the robot watched {AFTER_S} s after it",
    tolerances=(
        Tolerance(
            "speed_err_mps",
            0.10,
            rel=0.02,
            rel_to="speed",
            two_sided=True,
            text="speed within 0.10 m/s + 2 % of the requested speed",
        ),
        Tolerance("elevation_err_deg", 2.0, two_sided=True, text="elevation within 2 degrees"),
        Tolerance("azimuth_err_deg", 2.0, two_sided=True, text="azimuth within 2 degrees"),
        Tolerance(
            "release_point_err_m",
            RELEASE_TOL_M,
            text=f"the ball leaves the hand within {RELEASE_TOL_M:.2f} m of the release point (notes: release_point)",
        ),
    ),
    must_be_zero=("refused", "fell", "slipped", "no_release", "travelled"),
    metrics=("release_s", "release_height_m"),
    feasible="every hidden request is a shot of our reference strategy (one of its table throws' release states, at "
    "a spot the throw serves) and was kept only if our implementation (lowlevel/reference/throw.py) delivered it "
    "within the tolerances in the simulator (skilleval cases); the G1's real limits (bodies/unitree_g1: joint speeds, "
    "Unitree's motor curves, the URDF effort) bound every command",
    replaces="a new throw() call replaces a throw under way (the deliverable keeps its own state between calls)",
    notes={
        "hand": "the ball leaves the hand when the hand opens: hand.open_latency_s (0.05 s) after its open event (a "
        "grip event of a plan, 1 ms resolution, or a grip command at a world step), exactly in this test (in a game "
        "with the seeded jitter of D18); a ball pulled out by more than the hand's grip force slips (counted)",
        "travelled": "the pelvis more than 0.5 m from where it was at the call before the release (a throw is "
        "made standing)",
        "release_point": "the ball's centre when it leaves the hand, as requested: release_point [ahead, left] of "
        "the pelvis where it was at the throw() call (in the frame of its heading then) and its height above the "
        "floor; our reference strategy asks for the release state (velocity and point) of one of its own table "
        "throws (low-10: 0.11-0.45 m ahead, up to 0.36 m to the right, 0.72-1.35 m high, by throw), chosen so that "
        "the ball comes down through the ring, so a release 0.2 m away moves the ball's path by about as much, more "
        "than the ring's inner radius (0.169 m); our throw leaves it within 0.05 m",
        "competition": "the competition test: our reference strategy (camera-only) on all six robots of a 3 v 3 "
        "match, team A's throws by your implementation, each of its three robots with its own process of it "
        "(module-level memory per robot and match); throw() when the robot holds the ball in its right hand in the "
        "carry pose, standing still on the walker (at least 0.8 s, and 1 s after a placement) with the ring at the "
        "requested throw's bearing; then step() every "
        f"{COMPETITION_STEP_S} s "
        "(each team-program tick, 5 world steps), not every world step as in the API test, until "
        f"{STEP_AFTER_S} s after the ball leaves the hand, or {RELEASE_MAX_S} s without that, each command through "
        "the low level's checks",
        "timing": f"step() comes every {API_STEP_S} s (each world step) in the API test and every "
        f"{COMPETITION_STEP_S} s (each team-program tick) in the competition test, so a skill must time itself from "
        "the state it is given, never by counting calls: state['t'] is the world's clock in seconds (a multiple of "
        "0.02 s, the observation's t; the same in both tests), and state['plans'] tells how many rows of each plan "
        "in force have run; a plan's rows (10 ms each) and grip events (1 ms) run on their own between the calls",
    },
)

CONTRACTS = {"throw": THROW}
