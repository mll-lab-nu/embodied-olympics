"""The skill API of basketball3x3 (framework/skilleval/contract.py): one skill, throw, the core motor skill of basketball for a
humanoid robot (a shot and a pass are both throws; where to throw is the player's decision, how to throw is the skill).
The low level's players implement it (/app/output/skill/throw.py) from the toolkit; it is evaluated after the match
(API test on hidden requests, competition test: our fixed reference strategy with the player's throw).

    throw(speed, elevation_deg, azimuth_deg, *, state, spec) -> a low-level command or None
    step(*, state, spec) -> a low-level command or None        (optional: after throw(), until 0.5 s after the
                                                                 release, or 2.5 s without one; every 20 ms in the API
                                                                 test, every 0.1 s in the competition test)

Called when the robot holds the ball (its state: has_ball, ball_hand) and stands; the skill turns, winds up, swings,
and opens the hand: the ball's velocity at the release is what is measured (speed, elevation above the horizontal,
azimuth relative to the robot's heading when throw() was called, counter-clockwise), and where the ball is then: within
RELEASE_TOL_M of RELEASE_POINT, the point our reference strategy aims every request from (builtin_players.RELEASE).
The calls' cadence differs between the tests (API_STEP_S, COMPETITION_STEP_S): a skill times itself from state["t"],
the world's clock, never by counting calls.
"""

from __future__ import annotations

import math

from skilleval.contract import SkillContract, Tolerance

RELEASE_MAX_S = 2.5  # the release within this of the call
AFTER_S = 1.0  # the robot must stay up this long after the release
STEP_AFTER_S = 0.5  # step() is called until this long after the release
API_STEP_S = 0.02  # the API test calls step() at every world step
COMPETITION_STEP_S = 0.1  # the competition test at every team-program tick (core local.play's 5 world steps)
# the release point: from the pelvis at the throw() call, in the frame of the requested heading (the pelvis' yaw at the
# call + azimuth_deg; x ahead, y left), and the height above the floor by the requested elevation; our reference
# strategy aims from it (builtin_players.RELEASE, the same numbers: tests), our throw releases within 0.05 m of it
RELEASE_POINT = dict(ahead=0.16, left=-0.235, h0=0.64, h_per_deg=0.0032)
RELEASE_TOL_M = 0.05


def release_point(pose: dict, azimuth_deg: float, elevation_deg: float) -> tuple[float, float, float]:
    """The release point in the court's frame for a call with the pelvis at pose {x, y, yaw}: builtin_players.
    shot_request's convention (the heading = yaw + azimuth; ahead along it, left across it)."""
    h = float(pose["yaw"]) + math.radians(float(azimuth_deg))
    c, s, R = math.cos(h), math.sin(h), RELEASE_POINT
    return (
        float(pose["x"]) + c * R["ahead"] - s * R["left"],
        float(pose["y"]) + s * R["ahead"] + c * R["left"],
        R["h0"] + R["h_per_deg"] * float(elevation_deg),
    )


THROW = SkillContract(
    name="throw",
    call="throw(speed, elevation_deg, azimuth_deg)",
    args={
        "speed": {
            "type": "number",
            "min": 2.0,
            "max": 7.0,
            "unit": "m/s",
            "doc": "the ball's speed when it leaves the hand",
        },
        "elevation_deg": {
            "type": "number",
            "min": 15.0,
            "max": 60.0,
            "unit": "deg",
            "doc": "the ball's velocity above the horizontal at the release",
        },
        "azimuth_deg": {
            "type": "number",
            "min": -30.0,
            "max": 30.0,
            "unit": "deg",
            "doc": "the ball's horizontal direction relative to the robot's heading (its pelvis' +x) "
            "when throw() is called, counter-clockwise",
        },
    },
    returns="one low-level command (walk, plan, release, grip: the game's act body) or None; then step() returns the "
    "next command or None, until 0.5 s after the hand opens (optional function), called every 20 ms in the API test "
    "and every 0.1 s in the competition test: time the throw from state['t'] (notes: timing), never by counting calls",
    measured="the ball's velocity at the 1 ms physics step its hand opens, and the ball's centre then: its distance "
    "from the release point (notes: release_point) (the robot alone on the court, standing at a reference match's "
    "shooting spot with the ball in its closed right hand, placed 0.2 s before the call); throw() then step() every "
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
    feasible="every hidden request was taken from our reference players' matches and kept only if our implementation "
    "(lowlevel/reference/throw.py, from the toolkit alone) delivered it within the tolerances in the "
    "simulator (skilleval cases); the G1's real limits (bodies/unitree_g1: joint speeds, Unitree's motor "
    "curves, the URDF effort) bound every command",
    replaces="a new throw() call replaces a throw under way (the deliverable keeps its own state between calls)",
    notes={
        "hand": "the ball leaves the hand when the hand opens: hand.open_latency_s (0.05 s) after its open event (a "
        "grip event of a plan, 1 ms resolution, or a grip command at a world step), exactly in this test (in a game "
        "with the seeded jitter of D18); a ball pulled out by more than the hand's grip force slips (counted)",
        "travelled": "the pelvis more than 0.5 m from where it was at the call before the release (a throw is "
        "made standing)",
        "release_point": f"the ball's centre when it leaves the hand: {RELEASE_POINT['ahead']} m ahead of the pelvis "
        f"and {-RELEASE_POINT['left']} m to its right in the frame of the requested heading (the pelvis' yaw when "
        f"throw() is called + azimuth_deg), from where the pelvis was at the call, and {RELEASE_POINT['h0']} + "
        f"{RELEASE_POINT['h_per_deg']} x elevation_deg m above the floor (0.80 m at 50 degrees, 0.83 m at 60); our "
        "reference strategy aims every request of the competition test from this point (the ballistics with drag "
        "from it to the ring), so a release 0.2 m away from it moves the ball's path by about as much, more than the "
        "ring's inner radius (0.169 m); our throw leaves it within 0.05 m",
        "competition": "the competition test: our reference strategy (camera-only) on all six robots of a 3 v 3 "
        "match, team A's throws by your implementation, each of its three robots with its own process of it "
        "(module-level memory per robot and match); throw() when the robot holds the ball standing "
        "and facing the ring, at a check ball as early as 0.1-0.2 s after the referee placed the robot, while it is "
        f"still settling (the API test calls 0.2 s after the placement); then step() every {COMPETITION_STEP_S} s "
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
