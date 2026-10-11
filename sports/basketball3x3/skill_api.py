"""The skill API of basketball3x3 (skilleval/contract.py): one skill, throw, the core motor skill of basketball for a
humanoid robot (a shot and a pass are both throws; where to throw is the player's decision, how to throw is the skill).
The low level's players implement it (/app/output/skill/throw.py) from the toolkit; it is evaluated after the match
(API test on hidden requests, competition test: our fixed reference strategy with the player's throw).

    throw(speed, elevation_deg, azimuth_deg, *, state, spec) -> a low-level command or None
    step(*, state, spec) -> a low-level command or None        (optional: every 20 ms after throw(), until 0.5 s
                                                                 after the release, or 2.5 s without one)

Called when the robot holds the ball (its state: has_ball, ball_hand) and stands; the skill turns, winds up, swings,
and opens the hand: the ball's velocity at the release is what is measured (speed, elevation above the horizontal,
azimuth relative to the robot's heading when throw() was called, counter-clockwise).
"""

from __future__ import annotations

from skilleval.contract import SkillContract, Tolerance

RELEASE_MAX_S = 2.5  # the release within this of the call
AFTER_S = 1.0  # the robot must stay up this long after the release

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
    returns="one low-level command (walk, plan, release, grip: the game's act body) or None; then step() every 20 ms "
    "returns the next command or None, until 0.5 s after the hand opens (optional function)",
    measured="the ball's velocity at the 1 ms physics step its hand opens (the robot alone on the court, standing at "
    "a reference match's shooting spot with the ball in its closed right hand, still for 0.2 s); "
    f"the release within {RELEASE_MAX_S} s of the call; the robot watched {AFTER_S} s after it",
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
    },
)

CONTRACTS = {"throw": THROW}
