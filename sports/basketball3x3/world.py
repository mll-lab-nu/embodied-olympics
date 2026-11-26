"""The basketball3x3 world (Engineer track: open joint-level control): six Unitree G1 of the robot library
(bodies/unitree_g1, 3 v 3, each with the Dex3-1's mass in its hands) on the official FIBA 3x3 half court (court.py:
15 x 11 m, the ring 3.05 m high; the ball and the ring sized by the hand, D1), one ball, the referee.

Every robot is driven only through the robot library's open-control arbiter (bodies/control/opencontrol.py
OpenArbiter, through RobotArbiter below: the library's control logic unchanged, plus the referee's two physical states):
every one of its 29 joints is the player's, legs included; FALCON's released walking policy (the library's, on the
legs only: rig walker [modes.low] walker) is an optional walking service whose use is recorded (walker_usage). The
player's commands: joints (OpenArbiter.command: all 29 targets take the legs from the walker, 17 = the waist and the
arms; rows, one per 10 ms control step; saturated at the joint ranges and speed limits and counted, not refused;
optional walk, qd, tau, kp, kd), walk (the walking service: the legs to FALCON at once), plan (the arbiter's checked
rows for some of legs / waist / arms, refused beyond the real limits), release of a group, and the hands (the Dex3-1
grip, D18; a joints command or a plan may carry the hands' events at 1 ms resolution). Every motor torque goes through
the library's output stage (bodies/servo.py: Unitree's motor torque-speed curves and the URDF effort). There are no
skills: a throw, a dribble, a catch, a pickup, a gait are the player's own joint trajectories (or FALCON's walk); the
ball, the hoop, the floor, the hands and every contact are MuJoCo physics.

One world step (CONTROL_DT = 20 ms) = 2 control steps of the arbiter (10 ms: one row each) x 10 physics steps of
1 ms. Commands take effect at a world step. Per physics step: every robot's PD (the arbiter), the hands' scheduled
grip events (a plan's or a joints command's `grip` list, 1 ms resolution), the ball's drag / Magnus / rolling force,
mj_step, the made-basket test, contacts, catches (a closed hand reaching a slow enough ball) and slips (the ball pulled
out of a hand by more than the hand's grip force). After the step: falls, the referee.

The referee (FIBA 3x3 Rules 2024 with the deviations of sport.toml): the game is GAME_UNITS check balls, one team's
and the other's in turn (the owner 2026-10-31, D2): each starts with the scheduled team's check ball at the top of the
arc (the holder 8.4-8.6 m from the ring, low-11) and ends at a made basket (by either team) or at any stoppage, and the
next one is the other team's whoever caused it; a foul on the scheduled team (its ball by the foul rule) replays it,
not counted (D6); the GAME_UNITS-th ends the game: more points wins, if level a draw where the fixture allows one,
otherwise the seeded coin toss. Within a check ball play is live: field goals 1 point inside the arc, 2 outside (the
shooter's pelvis at the release); a ball that rises up through the ring has entered the basket from below (FIBA OBR
Art. 31, interference): a violation, never a basket; the
ball cleared beyond the arc after a change of possession; the 12 s shot clock; walking with the ball is dribbling, a
dribbled ball can be stolen by an opponent's closed hand, a second dribble is travelling (D19); out of bounds; pushing
fouls (D6: a fall within 0.5 s of a contact, judged on the approaches before the impact; the ball's holder on any
approach above PUSH_MOVING_V, at the contact itself whether or not anyone falls; D25: a defender down or not upright
whose body moves into the ball's holder or the held ball faster than DOWN_MOVING_V), team fouls (from a team's TEAM_FOUL_PENALTY-th each foul, that one included, also gives
the fouled team PENALTY_POINTS); held ball (a ball on the floor is live: a robot may pick it up, D22 dropped in
low-10). A stoppage freezes the world for the reviews (the first MAX_REVIEWED_STOPS; every later one restarts at once,
D23). The world ends at TIME_CAP_S of world time (D23) if the check balls have not ended it.
The hand (D18): a hand opens HAND_OPEN_S after its command (in a game with a seeded jitter per team).
"""

from __future__ import annotations

import hashlib
import json
import math
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

import court as C
from bodies import load_body
from bodies import selfcollision as SC
from bodies.control.arbiter import Arbiter
try:                                  # the native PD step (bodies/control/native_pd.py; opt-in)
    from bodies.control import native_pd as _NPD
except ImportError:
    _NPD = None
from bodies.control.opencontrol import SAT_KINDS, OpenArbiter, walker_usage
from bodies.selfcollision import Monitor as _Monitor
from bodies.sensing import JointSensing as _JointSensing
from bodies.servo import Actuators as _Actuators

TEAMS = ("A", "B")
OTHER = {"A": "B", "B": "A"}
TEAM_ROBOTS = {"A": ("A1", "A2", "A3"), "B": ("B1", "B2", "B3")}
ROBOTS = TEAM_ROBOTS["A"] + TEAM_ROBOTS["B"]
TEAM_RGBA = {"A": (0.12, 0.32, 0.92, 1.0), "B": (0.88, 0.12, 0.12, 1.0)}
PHYS_DT = 0.001
ARB_STEPS = 2  # arbiter control steps (10 ms) per world step
CONTROL_DT = 0.02
MODES = {"3v3": ROBOTS, "solo": ("A1",), "A": TEAM_ROBOTS["A"], "B": TEAM_ROBOTS["B"]}  # "A" / "B": one team on the
# court and nobody else (the practice world's opponent none, devworld.py: the other team is not built), a game whose
# check balls are all that team's; a match never builds one

GAME_UNITS = 16  # the game (D2, the owner 2026-10-31): 16 check balls, one team's and the other's in turn from
# FIRST_PLAYER's team (8 each), each ended by a made basket or a stoppage; a foul on the scheduled team replays it (not
# counted); the 16th ends the game: more points wins, if level a draw where the fixture allows one (core 0.5.2
# draw_after), else the seeded coin toss. FIBA 3x3: 10 minutes or 21 points,
# overtime; low-10 / low-11 played 4 minutes or 11 points with overtime and FIBA's possessions (after a basket the
# other team took the ball under the ring), where each team's walk-in success and the first possession decided (with
# both teams at 96 % the first team won 82 %; the camera reference coach against L3 won 5 of 10 with the first check
# ball, 2 of 10 without). No game clock bound: TIME_CAP_S (D23) is the only one, and 16 check balls fit it
TEAM_FOUL_PENALTY, PENALTY_POINTS = 7, 1  # team fouls (FIBA 3x3 Art. 15: from a team's 7th foul two free throws):
# from its 7th foul of the game each of its fouls also gives the fouled team 1 point (the owner 2026-10-31; the
# fouled team keeps the ball: its check ball replayed, or the next one is its own anyway); a double foul gives none
SHOT_CLOCK_S = 12.0  # FIBA 3x3 Art. 7 (low-10: D3, 24 s, dropped; study C 5: a clear-and-shoot possession on the
# official floor takes 8.5-10.5 s at the G1's 2 m/s, Unitree)
FALL_Z, GETUP_S = 0.45, 3.0  # a fallen robot (pelvis below, or the body on the floor) is stood up after 3 s (D20;
# FALL_RULE "D", a world with plain robots: nobody is lifted during live play, the next check ball places everyone)
TRAVEL_M = 1.0  # D19: once its dribble has ended, a holder's pelvis more than this from where it stopped: travelling
DRIBBLE_START_M = 0.15  # D19: walking with the ball is dribbling (the G1 has no dribble): a holder that walks (its
# walking command non-zero) or whose pelvis gets this far from where it took the ball is dribbling ...
DRIBBLE_STOP_S, DRIBBLE_STOP_M = 0.5, 0.05  # ... until for this long it has not walked and its pelvis has moved less
# than this (a holder blocked while it walks dribbles on): the dribble has ended and it may not dribble again (FIBA's
# double dribble) before the ball leaves its hands
STEAL_FREE_S = 1.0  # D19: a ball taken by a steal cannot be stolen back for this long (screening step 4: pressing
# teams otherwise traded a dribbled ball back and forth, up to 99 steals in a game)
LOOSE_S = 10.0  # nobody holds the ball for 10 s: held ball (D11; a ball on the floor is live and may be picked up:
# study C 5, a joint-level squat takes it off the floor in about 2.9 s): it ends the check ball
LODGED_S, LODGED_Z = 2.0, C.RIM_Z - 0.8  # a ball resting this high (on the ring, the bracket or the board) for 2 s
# (After a made basket the check ball ends: nobody takes the ball under the ring. low-10 / low-11 played FIBA Art.
# 9.1's live ball there, the other team took it and cleared it, a ball nobody took a held ball after LOOSE_S; low-9's
# referee handed it over after TAKE_S = 4 s. Both gone with the 16 check balls, the owner 2026-10-31.)
PUSH_WINDOW_S, PUSH_MIN_V = 0.5, 0.15  # D6: a robot that falls within the window of a contact with an opponent that
# came towards it faster than it came towards the opponent by PUSH_MIN_V (its own speed away counts as 0) was pushed
PUSH_WINDOW_K = int(round(PUSH_WINDOW_S / CONTROL_DT))  # ... the window in world steps: a contact at most 25 steps
# before the fall's step (agent BR 2026-11-01: it was 27, 0.54 s)
DOWN_MOVING_V = 0.10  # D25 (low-19, decided 11-06): a down or not-upright defender's contacting body must move into the
# holder or the held ball faster than this (D6's PUSH_MOVING_V floor: a lying body pushed by the holder moves away)
PUSH_MOVING_V = 0.10  # ... and the ball's holder whenever the opponent came towards it (the owner 2026-10-31: whatever
# its speed, the relative speed no longer matters) faster than this, at a contact while it held the ball: a floor
# above a standing robot's sway and below FALCON's slowest walk (agent BX 2026-11-01, low-12, the pre-contact measure
# below: a robot standing on FALCON 0.5-1 s after a placement at most 0.062 m/s, later at most 0.032; a standing
# robot walked into by the holder at 0.6-1.0 m/s at most 0.054 before any of its contacts; FALCON walking at 0.2 m/s
# into a standing robot 0.107-0.181, at 0.3 m/s 0.23-0.26). Since low-13 (the owner 2026-11-02) the holder's contact
# itself is a foul at this floor, fall or not (_holder_contacts: called at the contact, once per impact; no offensive
# foul): the floor stays above a standing robot struck by a walker at every impact measured anew (agent BJ, m3: at
# most 0.077 m/s, 216 runs) and above a standing defender walked into by the check ball's holder (agent BJ, m4)
PUSH_PRE_S = 0.1  # D6 (agent BR's review, 2026-11-01): the approaches are measured before the impact: each robot's mean
# pelvis velocity along the line to the other over the 0.1 s before the pair's contact (the pair out of contact for
# that long; a contact within 0.1 s of the pair's last one is the same impact). At the fall (low-10 to low-11's
# measure) a robot that walked into a standing opponent and fell away from it had the opponent "faster by" its own
# speed away (on low-12 called in 11 of 12 such falls, agent BX), and a standing robot's balance reaction to being
# walked into crossed PUSH_MOVING_V after the impact (BR, low-11: 0.125-0.191 m/s at the contacts; low-12: 0.105-0.146
# at the fall). Over 0.1 s a standing robot sways at most 0.062 m/s; over 0.2 s a 0.2 m/s walk measured 0.065; one
# 20 ms step alone takes a single step's jolt (the settle after a placement: 0.26 against 0.17 over 0.1 s)
PUSH_PRE_K = int(round(PUSH_PRE_S / CONTROL_DT))
PUSH_SETTLE_S = 0.5  # a robot's motion within this of the referee placing it (a check ball, a get-up: FALCON settling
# the placed robot, up to 0.17 m/s over 0.1 s; the check ball is not live yet) is no approach
PUSH_SETTLE_K = int(round(PUSH_SETTLE_S / CONTROL_DT))
PUSH_FALLEN = 0.0  # a fallen robot's approach at every impact while it lies (World.fallen: limp on the floor, its
# player's commands refused, until the referee stands it up GETUP_S later): its motion is the floor's and the other
# robots' doing, never its approach (agent BJ 2026-11-01: in the a8c0fec77 baselines L1's B1, lying limp 1.3 s after
# its own slip and fall, was called for pushing reflex's A1, which tripped over it: A1's kick on its knee set the limp
# body rolling, 0.27 m/s towards A1 over the 0.1 s before A1's next touch 21 steps later, an impact measured anew)
# The termination rule (D23, the owner 2026-10-22: a finite evaluation bound; sport.toml [termination] is derived from
# these, tests/test_basketball3x3.py test_termination_bounds_follow_the_rules): at most MAX_REVIEWED_STOPS stoppages
# freeze the world for a review; every later one restarts at once (its game rules still apply: the check ball, the
# ball to the team the rule names); the world ends at TIME_CAP_S of world time (every 20 ms world step, the check
# ball's 0.5 s before it is live included): more points wins, if level a draw or the seeded coin toss (_game_over).
MAX_REVIEWED_STOPS = 40
TIME_CAP_S = 480.0
TIME_CAP_K = int(round(TIME_CAP_S / CONTROL_DT))  # the world step at which the cap ends the match
# a stoppage after the cap: "in_step" (default) = restarted inside the world step that stopped (no unit end, so the
# core counts at most MAX_REVIEWED_STOPS + 1 units); "unit" = a unit end that nobody reviews (soccer_hsl's shoot-out
# kicks: the core resumes after its barrier lead, acts in flight are dropped; the units are then bounded only by the
# world-time cap, so [termination] max_units would have to be re-derived)
UNREVIEWED_RESTART = "in_step"
CHECK = dict(
    holder_r=(8.40, 8.60),  # the holder's spot: this far from the ring's centre, 1.65-1.85 m behind the arc (FIBA 3x3:
    # the check ball behind the arc at the top; low-11, the owner 2026-10-31, from the probe of that day): a standing
    # throw from 8.5 m needs at least 11.9 m/s (from any release height 0.78-1.35 m at least 11.44), above the probe's
    # upper-bound thrower's about 11.6 m/s (not a bound on every throw: the 4 h match of 2026-11-04 scored from the
    # spot, README "The check ball 8.4-8.6 m"); an upper-bound walk-in player (the true state,
    # FALCON's walk to about 7.05 m, a closed-loop aim under the 2 ms release jitter, the other robots on the
    # sidelines) made 72 of 72 from 8.5 m (2026-10-31: the check-ball probe and its upper bound, README "The check
    # ball 8.4-8.6 m"). low-10: ARC_R + 0.20 to + 0.50 (6.95-7.25 m, where a standing throw scored 0.95 and
    # nothing made the holder move; low-9: 0.17-0.47 m behind its 2.53 m arc) ...
    holder_angle=0.6,  # ... within this angle (rad) of the top of the arc, both drawn by the seed
    holder_yaw=0.35,  # its facing: towards the ring +- this (rad)
    guard_ahead=1.10,  # the holder's defender stands this far in front of it, towards the ring (screening step 4:
    # pressing teams scored 4-7 % of the check-ball shots with it 0.95 m away, 54 % at 1.1 m, 70-80 % at 1.2 m or more).
    # low-11 kept it (and holder_angle, holder_yaw, live_s); OPEN: with the holder at 8.4-8.6 m this defender (7.3-7.5 m
    # from the ring) stands in the holder's walking path to a 2-point shot (about 7.05 m); whether that matters is
    # being measured (agent R1, 2026-10-31) and the owner may change it
    live_s=0.5,  # the ball is live this long after the placement: until then the holder's hand does not let it go,
    # it cannot be taken, and the game and shot clocks do not run (the defence sets, as at FIBA's check-ball exchange
    # with the defender; screening step 4: without it a shot at once went in 83 %, the defence only cost points; with
    # 1 s or more the defence smothered every check-ball shot, 9 points a game or fewer)
    mates=((3.086, 6.172), (3.086, -6.172)),  # the wings: 0.15 m behind the arc at 1.107 rad from the court's axis
    # (low-9's spots, (1.2, +-2.4) behind its 2.53 m arc, at the same angle and distance behind the arc)
    guards=((2.93, 2.67), (2.93, -2.67)),  # their defenders, between the ring and the wings (low-9's (1.1, +-1.0) with
    # its floor's scale undone: x 1 / 0.375)
    jitter=0.10,
)
HEAD_PITCH = (
    0.30  # rad: the head camera's tilt (a mount parameter of bodies/unitree_g1: the hoop and the floor in view)
)

# the hand (D18): the Unitree Dex3-1 (three fingers, 7 DOF, 0.71 kg; unitree.com/Dex3-1) stands for the G1's grip.
# Its fingers are not simulated: a hand is open or closed, and a closed hand holds the ball by a point constraint.
HAND_BOX = (0.066, 0.034, 0.053)  # half sizes of the hand's collision box (the Dex3-1: 175 x 88 x 77 mm; massless:
HAND_POS = {"left": (0.107, -0.0115, 0.01), "right": (0.107, 0.0115, 0.01)}  # it only adds contact geometry where the
PALM = {"left": (0.107, -0.045, 0.01), "right": (0.107, 0.045, 0.01)}  # library's rubber hand has none)
# The hand's mass (D18, low-10): the library's wrist-yaw link (0.254576 kg) is Unitree's wrist-yaw link (0.08458 kg)
# with its 0.17 kg rubber hand (g1_29dof_rev_1_0.urdf); the Dex3-1 weighs 0.71 kg (unitree.com/Dex3-1, "Weight 710g"),
# so it adds 0.54 kg per hand (the robot: 34.42 kg). Its distribution is Unitree's g1_29dof_with_hand_rev_1_0.urdf
# (unitree_rl_gym 276801e4, the commit of bodies/unitree_g1 S2 / S5: the palm and the 7 finger links at their zero
# angles, 0.6966 kg there) scaled to the vendor's 0.71 kg and combined with the wrist-yaw link: the composite link
# below (mass, centre of mass and inertia about it in the wrist-yaw link's frame; study C, scripts/handmass.py). The
# robot library has no Dex3-1 attachment yet (bodies/ is shared code: a proposal for the maintainers), so the sport sets
# these inertials in its scene (scene_xml) and in the toolkit's robot model (toolkit_build.py). HAND_MASS = False: the
# library's rubber hand (low-9).
HAND_MASS = True
DEX3_LINK = {  # side -> (mass kg, centre of mass (m), inertia about it: ixx, iyy, izz, ixy, ixz, iyz (kg m^2))
    "left": (0.79457647, (0.0989924, -0.00444143, -9.0483e-05),
             (8.278831e-04, 2.229979e-03, 2.257700e-03, -2.720706e-04, 6.102795e-06, -4.086423e-07)),
    "right": (0.79457647, (0.0989924, 0.00444143, -9.0483e-05),
              (8.278831e-04, 2.229979e-03, 2.257700e-03, 2.720706e-04, 6.102795e-06, 4.086423e-07)),
}


def dex3_inertials(root, prefix=""):
    """Both wrist-yaw links of the robot with `prefix` in an MJCF tree get the Dex3-1's composite inertial
    (HAND_MASS)."""
    if not HAND_MASS:
        return
    bodies = {b.get("name"): b for b in root.iter("body")}
    for side, (mass, com, I) in DEX3_LINK.items():
        inr = bodies[f"{prefix}{side}_wrist_yaw_link"].find("inertial")
        for k in list(inr.attrib):
            del inr.attrib[k]
        inr.set("pos", " ".join(f"{v:.8g}" for v in com))
        inr.set("mass", f"{mass:.8g}")
        inr.set("fullinertia", " ".join(f"{v:.7g}" for v in I))
PALM_N = {"left": (0.0, -1.0, 0.0), "right": (0.0, 1.0, 0.0)}  # the palm's normal in the wrist-yaw link's frame
HOLD_GAP = 0.005  # the held ball's surface this far from the palm
REACH_M = C.BALL_R + 0.05  # a closed hand takes a ball whose centre is this close to its palm point ...
CATCH_VREL = 4.0  # ... moving at most this fast relative to the palm (ESTIMATE: Dex3-1 fingers close in about 0.05 s,
# the arm gives; B9: at 3.0 m/s no 3 m pass of the upper-bound passer was caught, at 4.0 all 28 of 2-3 m)
GRIP_SLIP_N = 30.0  # the ball slips out when holding it takes more force (ESTIMATE from Dex3-1's finger torques)
GRIP_SETTLE_S = 0.10  # a caught ball is drawn into the palm over this time
HAND_OPEN_S = 0.05  # an opening hand lets the ball go this long after its command or plan event (ESTIMATE: Dex3-1)
RELEASE_JITTER_S = 0.002  # in a game that latency varies, N(0, this) per opening, each team its own stream (ESTIMATE)
EXCLUDE_S = 0.2  # after a release the ball ignores the releasing robot for this long
FALL_BODIES = (
    "pelvis",
    "torso_link",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
)
# the check-ball holder's right arm: the forearm forward at waist height, the ball in the right palm (palm up)
CARRY_R = (-0.6, -0.15, 0.0, 0.9, 1.48, 0.0, 0.0)
SHOT_CONE_DEG = 35.0  # statistics: an upward release towards the ring within this cone is a shot ...
SHOT_MAX_D = math.hypot(C.TOP_X, C.HALF_W) + 1.0  # ... from anywhere on the court (12.0 m to its far corners)
GROUPS = ("legs", "waist", "arms")
GRIP_STATES = ("open", "close")
# MuJoCo's friction cone for every contact (the feet on the floor above all): "elliptic" (isotropic: mu N in every
# direction, as a real floor) or "pyramidal" (MuJoCo's default, low-9 and earlier: four edges along the world's x and y,
# so a foot's friction is mu N along them and mu N / sqrt(2) along the diagonals; the same joint commands then give a
# different throw when the robot faces 45 degrees: low-10, a 0.6 m shot's release velocity off by 0.3 m/s sideways)
FRICTION_CONE = "elliptic"

B = load_body("unitree_g1")
_ACT_WRITE, _ACT_LIMIT, _SENSE_MEASURE = _Actuators.write, _Actuators.limit, _JointSensing.measure
X1_BATCH = True  # BatchPD / selfcol_update_all / the vectorised contact scan (bit-identical; False: the per-robot loops)

# the open control's settings (sport.toml [modes.low]: walker, gains, feedforward; switchable there)
_LOW = tomllib.loads((Path(__file__).resolve().parent / "sport.toml").read_text())["modes"]["low"]
WALKER = _LOW.get("walker", "falcon_legs")  # the optional walking service: FALCON on the legs only (the library's)
GAINS = _LOW.get("gains", "capped")  # "capped": the player's kp / kd within body.toml [lowlevel]; "fixed": the platform's
FEEDFORWARD = bool(_LOW.get("feedforward", True))  # feed-forward torques (Unitree's LowCmd tau) allowed
WARM_START = bool(_LOW.get("walker_warm_start", True))  # the walker's observation history filled at a placement
# the joint sensors (low-12; #416 / #417, bodies/sensing.py, body.toml [sensing]: the encoder's quantum, Gaussian
# position and velocity noise): with capped gains or feed-forward the open-control arbiter's PD, the walker and the
# observed joints read them (OpenArbiter's rule). "match": each robot's stream seeded from the match (World.stream
# ("sensing"), so a hidden seed stays hidden) and its role (robot 1-3: A1 and B1 the same stream, both sides alike,
# bodies/sensing.py's parity rule); "off": the exact state (comparisons only)
SENSING = str(_LOW.get("sensing", "match"))
LIMP_KD = 2.0  # a fallen robot's joints: no stiffness, this damping (N m s / rad)
# The Engineer seat's robots are "plain" (low-15, STANDARDS C4 of 2026-11-03: the seat gets environments and general
# libraries only, no walking or balance policy; World(plain=...): every seat robot): FALCON never runs for a plain
# robot, not at a placement, not in the shadow. Every placement (each check ball; a get-up when FALL_RULE is "getup")
# holds each joint where the referee put it by plain joint PD (tau = kp (q_target - q) - kd qd: no gravity
# compensation, no feed-forward, no balance term) at PLAIN_GAINS = the interface's default gains (OpenArbiter open_kp /
# open_kd: the legs at Unitree's deployment PD, the waist and the arms at Unitree's walking-deployment gains, #417), as
# tennis_g1 holds its seat robot and badminton_g1's JointArbiter a placed robot: alone it lets a placed G1 sink and fall
# in about 1.1-1.3 s (test_placement_hold_alone_falls_and_nobody_lifts); the player's commands replace the hold. The
# scripted team (format match) keeps FALCON on its legs (a world scripted opponent: the platform's side).
# Falls ([modes.low] fall_rule): "D" (rule D, badminton_g1's D10, 10-30): in a world with plain robots nobody lifts
# a fallen robot during live play, on either team: a plain robot stays its program's (no limp, its commands keep
# running) and gets up by itself (upright: the pelvis at least UP_Z high, the trunk within UP_TILT of vertical, no fall
# body on the floor) or stays down; a FALCON robot (the scripted team) lies limp; every check ball (the start, every
# stoppage's restart) stands up and places all six robots, fallen or not (D5, D20). "getup": as before low-15, the
# referee stands a fallen robot up where it lies GETUP_S later (a plain robot on the plain hold again).
FALL_RULE = str(_LOW.get("fall_rule", "D"))
if FALL_RULE not in ("D", "getup"):
    raise ValueError(f"[modes.low] fall_rule must be D or getup, not {FALL_RULE!r}")
PLAIN_HOLD = "plain"
UP_Z, UP_TILT = 0.60, math.radians(34.0)  # rule D: up again (badminton_g1 robot.py UP_Z, UP_TILT)
N_JOINTS = 29  # the G1's actuated joints (the arbiter's order: legs 12, waist 3, arms 14)


class BatchPD:
    """All robots' Arbiter.apply in one pass (x1 speed, bit-identical): the same element-wise arithmetic as
    bodies/control/arbiter.py Arbiter.apply, bodies/sensing.py JointSensing.measure and bodies/servo.py
    Actuators.write, on the six robots' joints concatenated (one numpy call per operation instead of six), each robot's
    sensor stream drawn from its own generator as before, each robot's counters as before. Only for the stage this
    sport uses (implicit damping, no rate limit, no thermal or bus model, one envelope setting for all); anything else
    goes through each arbiter's own apply."""

    def __init__(self):
        self._key, self._c = None, None

    @staticmethod
    def eligible(arbs) -> bool:
        if not arbs or any(a is None for a in arbs):
            return False
        sens = {a.sense is None for a in arbs}
        env = {bool(a.use_envelope) and a._env is not None for a in arbs}
        sub = {a.substeps for a in arbs}
        dts = {float(a.act.dt) for a in arbs}
        flats = {(a.act._bias[0].__array_interface__["data"][0], a.act._bias[0].size) for a in arbs if a.act.implicit}
        return (len(sens) == 1 and len(env) == 1 and len(sub) == 1 and len(flats) == 1 and len(dts) == 1 and all(
            type(a).apply is Arbiter.apply and a.act.implicit and a.act.step_max is None and a.act.thermal is None
            and a.act.power is None and type(a.act).write is _ACT_WRITE and type(a.act).limit is _ACT_LIMIT
            and (a.sense is None or type(a.sense).measure is _SENSE_MEASURE)
            and not {"apply"} & vars(a).keys() and not {"write", "limit", "_curve"} & vars(a.act).keys()
            and (a.sense is None or "measure" not in vars(a.sense)) for a in arbs))  # an instance override: its own path

    def _consts(self, arbs):
        key = tuple((id(a), id(a.act), id(a.sense), id(a.act.tau_max), id(a.act.inertia), id(a.act._curve())
                     if a.use_envelope and a._env is not None else 0) for a in arbs)
        if key != self._key:
            cat = np.concatenate
            c = {"qadr": cat([a.qadr for a in arbs]), "vadr": cat([a.vadr for a in arbs]),
                 "avadr": cat([a.act.vadr for a in arbs]), "aid": cat([a.act.aid for a in arbs]),
                 "ix": cat([a.act._bias[1] for a in arbs]), "flat": arbs[0].act._bias[0],
                 "tau_max": cat([a.act.tau_max for a in arbs]),
                 "inertia": cat([a.act.inertia if a.act.inertia is not None else np.full(len(a.act.aid), np.inf)
                                 for a in arbs]),
                 "has_inertia": any(a.act.inertia is not None for a in arbs)}
            n = [len(a.qadr) for a in arbs]
            c["seg"] = [slice(o, o + k) for o, k in zip(np.cumsum([0] + n[:-1]), n)]
            na = [len(a.act.aid) for a in arbs]
            c["aseg"] = [slice(o, o + k) for o, k in zip(np.cumsum([0] + na[:-1]), na)]
            if arbs[0].sense is not None:
                c["quantum"] = cat([a.sense.quantum for a in arbs])
                c["q_std"] = cat([a.sense.q_std for a in arbs])
                c["q_std_v"] = cat([a.sense.q_std_v for a in arbs])
                c["qd_std"] = cat([a.sense.qd_std for a in arbs])
            if arbs[0].use_envelope and arbs[0]._env is not None:
                cc = [a.act._curve() for a in arbs]
                c["curve"] = tuple(cat([x[f] for x in cc]) for f in range(5))
            self._key, self._c = key, c
        return self._c

    def begin(self, arbs):
        """After the control step's begin_step: the arbiters' targets, gains and feed-forward of this control step,
        concatenated once (nothing changes them between its physics steps: the grip and the ball never touch them)."""
        cat = np.concatenate
        q_a = cat([a.q_a for a in arbs])
        self._step = {"q_a": q_a, "dq": cat([a.q_b for a in arbs]) - q_a, "kp": cat([a.kp for a in arbs]),
                      "kd": cat([a.kd for a in arbs]), "qd_des": cat([a.qd_des for a in arbs]),
                      "ff": cat([a.ff for a in arbs]), "wrist_ff": cat([a.wrist_ff for a in arbs]),
                      "bias_mask": cat([a.bias_mask for a in arbs])}

    def apply(self, arbs, d, j):
        c = self._consts(arbs)
        cat = np.concatenate
        P = self._step
        q, qd = d.qpos[c["qadr"]], d.qvel[c["vadr"]]
        if arbs[0].sense is not None:  # JointSensing.measure, each robot's 2n draws from its own generator
            zs = [a.sense.rng.standard_normal(2 * a.sense.n) for a in arbs]
            zq = cat([z[: a.sense.n] for z, a in zip(zs, arbs)])
            zd = cat([z[a.sense.n:] for z, a in zip(zs, arbs)])
            quant = c["quantum"]
            qm = q + (c["q_std"] + c["q_std_v"] * np.abs(qd)) * zq
            qm = np.where(quant > 0, np.round(qm / np.where(quant > 0, quant, 1.0)) * quant, qm)
            qdm = qd + c["qd_std"] * zd
            for a, sl in zip(arbs, c["seg"]):
                a.sense.last = (qm[sl], qdm[sl])
                a.sense.samples += 1
            q, qd = qm, qdm
        s = j / arbs[0].substeps
        q_des = P["q_a"] + P["dq"] * s
        kd = P["kd"]
        tau = P["kp"] * (q_des - q) + kd * (P["qd_des"] - qd) + P["ff"] + P["wrist_ff"]
        tau = tau + np.where(P["bias_mask"], d.qfrc_bias[c["vadr"]], 0.0)
        # Actuators.write (implicit stage: the envelope, the torque limit, the implicit damping)
        t = t_in = tau
        aqd = d.qvel[c["avadr"]]
        tmax = c["tau_max"]
        env = "curve" in c
        for a in arbs:
            a.act.env = a._env if a.use_envelope else None
            a.act.stats["steps"] += 1
        if env:
            X1, X1s, D, Y1, Y2m = c["curve"]
            ab = np.abs(aqd)
            fall = np.minimum(np.maximum(1.0 - (ab - X1s) / D, 0.0), 1.0)
            k = np.where(ab < X1, 1.0, fall)
            along, against = np.minimum(Y1 * k, tmax), Y2m
            lim = np.where(t * aqd > 0, along, against)
            cl = np.minimum(np.maximum(t, -lim), lim)
            hit = (np.abs(cl) < np.abs(t) - 1e-12) & (lim < tmax)
            for a, sl in zip(arbs, c["aseg"]):
                a.act.stats["envelope_clipped"] += int(hit[sl].any())
            t = cl
        cl = np.minimum(np.maximum(t, -tmax), tmax)
        ne = cl != t
        for a, sl in zip(arbs, c["aseg"]):
            a.act.stats["torque_clipped"] += int(ne[sl].any())
            if a.act._nt[0] is not a.act.tau_max:
                a.act._nt = (a.act.tau_max, -a.act.tau_max)
        t = cl
        for a, sl in zip(arbs, c["aseg"]):
            a.act.tau = t[sl]
        free = t == t_in
        if c["has_inertia"]:
            free |= (t * aqd < 0) & (np.abs(aqd) * c["inertia"] < arbs[0].act.dt * np.abs(t))
        kk = np.where(free, kd, 0.0)
        c["flat"][c["ix"]] = -kk
        d.ctrl[c["aid"]] = t + kk * aqd


def legs_only_forward(pol):
    """x1 speed, bit-identical: FALCON with walker "falcon_legs" (arm_actor False) zeroes its arm actor's output
    (bodies/unitree_g1/falcon.py Falcon.step: action[N_LOWER:] = 0, never applied, never fed back), so the arm actor's
    MLP is not evaluated: the lower actor's output clipped as Falcon.forward clips it, zeros in the arm actor's place."""
    from bodies.unitree_g1 import falcon as _F

    if not isinstance(pol, _F.Falcon) or pol.arm_actor or type(pol).forward is not _F.Falcon.forward:
        return False
    n_up = len(pol.upper[-1][1])

    def forward(obs):
        return np.clip(np.r_[_F.mlp(pol.lower, obs), np.zeros(n_up)], -pol.clip, pol.clip)
    pol.forward = forward
    return True


def selfcol_update_all(mons, d):
    """Every robot's self-collision Monitor fed one physics step (bodies/selfcollision.py Monitor.update, the same
    bookkeeping): the contacts' pair keys computed once for all monitors (x1 speed); nothing changes the simulation."""
    n = d.ncon
    if n == 0:
        for mo in mons:
            if mo.keys.size == 0 or not mo.open:
                mo.t += 1
            else:
                mo.update(d)
        return
    g = d.contact.geom[:n]
    k = np.minimum(g[:, 0], g[:, 1]).astype(np.int64) * mons[0].m.ngeom + np.maximum(g[:, 0], g[:, 1])
    for mo in mons:
        if mo.keys.size == 0:
            mo.t += 1
            continue
        pos = np.searchsorted(mo.keys, k)
        if not mo.open and not (mo.keys[np.minimum(pos, mo.keys.size - 1)] == k).any():
            mo.t += 1  # no contact of its pairs and no event running: Monitor.update does nothing else
            continue
        mo.update(d)


class RobotArbiter(OpenArbiter):
    """The library's open-control arbiter (bodies/control/opencontrol.py, its control logic unchanged) with the
    referee's physical states of this sport: limp (a fallen robot, D20), hold_arms (the check ball's carry pose, placed
    by the referee) and the walker's warm start after a placement.

    Warm start ([modes.low] walker_warm_start): the referee's placement is a teleport, after which the library's
    walker starts from a zero observation history (as FALCON's deployment script boots), and that transient turns a
    standing robot by about 0.1 rad in its first second (0.19 rad in 4 s in the carry pose; 2026-10-22). With the warm
    start the walker's first step after a reset fills its history with that step's observation frame (the robot
    standing there, as if it had stood there all along: low-8's own FALCON port did the same): 0.02 rad in 1 s. Only at a
    reset: the walker keeps its own history when it takes the legs back from the player (it runs in the shadow)."""

    def __init__(self, rig, gains="capped", feedforward=True, warm_start=WARM_START, sensing=None, plain=False):
        self.warm_start = bool(warm_start)
        self._warm = False
        self.plain = bool(plain)  # an Engineer seat's robot: no walker ever (plain_hold)
        super().__init__(rig, gains=gains, feedforward=feedforward, sensing=sensing)

    def reset(self, d, legs="walk"):
        super().reset(d, "agent" if self.plain else legs)
        self._warm = self.warm_start and not self.plain
        if self.plain:
            self.plain_hold(d, PLAIN_HOLD + ":placement")

    def plain_gains(self):
        """PLAIN_GAINS in the arbiter's joint order (kp, kd): the interface's default gains (open_kp / open_kd: the legs
        at Unitree's deployment PD, the waist and the arms at Unitree's walking-deployment gains, #417), checked against
        the simulator's stability bound (kp_max; kd_max is infinite with the implicit damping)."""
        kp, kd = self.open_kp.copy(), self.open_kd.copy()
        if (kp > self.kp_max + 1e-9).any() or (kd > self.kd_max + 1e-9).any():
            raise ValueError("the plain hold's gains exceed the simulator's stability bound")
        return kp, kd

    def plain_hold(self, d, why, q=None, gains=None):
        """Every joint held at q (default: where it is) by plain joint PD (no gravity compensation, feed-forward or
        walker) at `gains` (default PLAIN_GAINS), each group a one-row plan of the player's side marked as the
        platform's hold (plans[g]["platform"] = why: the match record's plain_hold_steps); the player's next command
        for a group replaces it."""
        kp, kd = self.plain_gains() if gains is None else gains
        q0 = d.qpos[self.qadr].copy() if q is None else np.asarray(q, float).copy()
        for g, ix in self.GROUPS.items():
            self.plans[g] = dict(Q=q0[ix][None], QD=None, TAU=None, i=0, kp=np.asarray(kp, float)[ix].copy(),
                                 kd=np.asarray(kd, float)[ix].copy(), clip=True, take=False, platform=why)
            self._set_owner(g, "plan", why)
        self.q_a[:] = self.q_b[:] = q0
        self.kp[:], self.kd[:] = kp, kd
        self.qd_des[:] = 0.0
        self.ff[:] = 0.0
        self.bias_mask[:] = False
        self.cmd_req = np.zeros(3)

    def on_platform_hold(self):
        """The platform's plain hold this robot is on (a group's plan is the platform's), else None."""
        return next((P["platform"] for P in self.plans.values() if P.get("platform")), None)

    def _walk_targets(self, d):
        if self.plain:  # FALCON never runs for a plain robot (its memory stays as reset; no shadow targets)
            return
        if self._warm and self.k_walk % 2 == 0:  # the walker's first policy step after the reset
            self._warm = False
            pol, rig, G = self.rig.policy, self.rig, self.GROUPS
            if all(hasattr(pol, a) for a in ("frame", "history", "history_len")):  # FALCON (bodies/unitree_g1/falcon.py)
                j, v = rig.fqadr, rig.fvadr
                jq, jqd = self.measured(d)  # the joint sensors' reading (the exact state right after a placement)
                f, _ = pol.frame(d.qpos[j + 3 : j + 7], d.qvel[v + 3 : v + 6], jq, jqd,
                                 self.cmd, self.q_b[G["arms"]], self.q_b[G["waist"][0]])
                pol.history = np.tile(f, pol.history_len)
        super()._walk_targets(d)

    def limp(self, d):
        """A fallen robot: every joint at zero stiffness and light damping, held by the body (owner hold: neither the
        player's nor the walker's), the walker's command zeroed; the referee stands it up (place) GETUP_S later."""
        q = d.qpos[self.qadr].copy()
        self.plans.clear()
        self.q_a[:] = self.q_b[:] = q
        self.qd_des[:] = 0.0
        self.kp[:], self.kd[:] = 0.0, LIMP_KD
        self.ff[:] = 0.0
        self.bias_mask[:] = False
        self.cmd_req = np.zeros(3)
        self.ho = self.settle = self.kicker = None
        for g in self.GROUPS:
            self._set_owner(g, "hold", "fallen")

    def hold_arms(self, d, q):
        """The arms held (owner hold, the body's servo gains with gravity compensation) at q (14 values); a plain
        robot's by plain PD at the placement hold's gains (plain_gains: the platform's hold, no gravity compensation)."""
        ix = self.GROUPS["arms"]
        if self.plain:
            P = self.plans.get("arms") or {}
            kp, kd = self.plain_gains()
            self.plans["arms"] = dict(Q=np.asarray(q, float)[None].copy(), QD=None, TAU=None, i=0, kp=kp[ix].copy(),
                                      kd=kd[ix].copy(), clip=True, take=False,
                                      platform=P.get("platform") or PLAIN_HOLD + ":placement")
            self.q_a[ix] = self.q_b[ix] = np.asarray(q, float)
            self.kp[ix], self.kd[ix] = kp[ix], kd[ix]
            self.bias_mask[ix] = False
            self.ff[ix] = 0.0
            self.qd_des[ix] = 0.0
            self._set_owner("arms", "plan", "placed (plain)")
            return
        self.plans.pop("arms", None)
        self.q_a[ix] = self.q_b[ix] = np.asarray(q, float)
        self.kp[ix], self.kd[ix] = self.servo_kp[ix], self.servo_kd[ix]
        self.bias_mask[ix] = True
        self.ff[ix] = 0.0
        self.qd_des[ix] = 0.0
        self._set_owner("arms", "hold", "placed")

    def stepping(self) -> bool:
        """The walker has the legs and its command makes it step (the walker's own rule: FALCON stands below 0.2 m/s
        and, with no speed, below 0.2 rad/s; body.toml [walk.falcon])."""
        if self.owner["legs"] != "walk":
            return False
        pol = self.rig.policy
        c = pol.command(self.cmd_req) if hasattr(pol, "command") else self.cmd_req
        return bool(np.any(np.asarray(c) != 0.0))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def jdefault(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def scene_xml(robots=ROBOTS, lod="standard", court=True) -> str:
    """The MJCF of the court with `robots` (library G1s, prefix "<name>_"): each hand gets the Dex3-1's mass
    (dex3_inertials), a massless collision box and its palm site (the Dex3-1 stand-in, D18); the ball's grip
    constraints; the ball's explicit contact pairs. The robots' contact bits are set on the compiled model
    (contact_bits). court=False: the floor and the robots only (no ball, hoop or lines: the GPU twin's model,
    seat/make_twin.py; the match always has court=True)."""
    if len(robots) > 6:
        raise ValueError("at most 6 robots (contact bits)")
    root = ET.fromstring(
        f'<mujoco model="basketball3x3"><compiler angle="radian" autolimits="true"/>'
        f'<option timestep="{PHYS_DT:g}" integrator="implicitfast" cone="{FRICTION_CONE}"/><visual>{C.VISUAL}</visual>'
        "<default/><asset/><worldbody/></mujoco>"
    )
    wb = root.find("worldbody")
    ET.SubElement(wb, "light", pos=f"{(C.BASE_X + C.TOP_X) / 2:.3f} 0 10", dir="0 0 -1", diffuse="0.5 0.5 0.5",
                  castshadow="false")
    ET.SubElement(
        wb,
        "geom",
        name="floor",
        type="plane",
        size=f"{C.FLOOR_HALF:g} {C.FLOOR_HALF:g} 1",
        contype=str(C.FLOOR_BIT),
        conaffinity=str(C.ROBOT_MASK),
        condim="3",
        rgba=C.WOOD,
    )
    if court:
        for e in ET.fromstring(f"<w>{C.world_xml()}</w>"):
            wb.append(e)
    for k, r in enumerate(robots):
        x = 2.0 + 0.6 * k
        B.mount(root, f"{r}_", (x, 3.5, 0.0), 0.0, hand=None, lod=lod, accent=TEAM_RGBA[r[0]], head_pitch=HEAD_PITCH,
                self_collision=False)  # the pairs below, once the hands' boxes are on
    bodies = {b.get("name"): b for b in wb.iter("body")}
    for r in robots:
        dex3_inertials(root, f"{r}_")
        for side in ("left", "right"):
            wy = bodies[f"{r}_{side}_wrist_yaw_link"]
            ET.SubElement(
                wy,
                "geom",
                name=f"{r}_{side}_hand",
                type="box",
                size=" ".join(map(str, HAND_BOX)),
                pos=" ".join(map(str, HAND_POS[side])),
                contype="4",  # the library's robot convention (contact_bits sets the match's bits): compiled with a
                conaffinity="0",  # contype, so that MuJoCo's mid-phase (each body's BVH, built by the compiler from its
                mass="0",  # collidable geoms) tests the box; compiled with 0 / 0 (low-10) it touched nothing
                rgba="0 0 0 0",
                group="3",
            )
            ET.SubElement(
                wy, "site", name=f"{r}_{side}_palm", pos=" ".join(map(str, PALM[side])), size="0.01", group="5"
            )
    root.append(ET.fromstring(f"<contact>{C.contact_xml() if court else ''}</contact>"))
    for r in robots:  # self-collision (bodies/selfcollision.py, body.toml [self_collision]), the hands' boxes included
        SC.add_pairs(root, self_collision_plan(root, f"{r}_"))
    if court:
        root.append(ET.fromstring(f"<equality>{C.equality_xml(robots)}</equality>"))
    act = root.find("actuator")
    root.remove(act)
    root.append(act)
    return ET.tostring(root, encoding="unicode")


def self_collision_plan(root, prefix):
    """The robot's self-collision pairs in an MJCF tree (the library's declaration): its collision geoms and the
    hands' boxes (the match's bits come from contact_bits), arm x body, arm x arm, leg x leg."""
    hands = (f"{prefix}left_hand", f"{prefix}right_hand")
    return SC.plan(
        root,
        B.decl["self_collision"],
        prefix=prefix,
        select=lambda a: SC.is_collision_geom(a) or a.get("name") in hands,
    )


FOOT_SHIFT = 9  # the feet's boxes get contact bits 1 << (9 + k) (court.py uses bits 0-8)
FOOT_MASK = 0b111111 << FOOT_SHIFT


def contact_bits(m, robots=ROBOTS):
    """Robot k's collision geoms (the library's, its hand boxes) get contact bit k: they touch the other robots, the
    floor and the ball, never their own robot through the bits (its self-collision: the explicit pairs of scene_xml).
    A geom must be compiled with non-zero bits to be tested at all (MuJoCo's mid-phase: each body's BVH holds only the
    geoms that were collidable at compile time), so the hands' boxes are compiled with the library's 4 / 0 (low-11:
    with 0 / 0 they touched nothing, the ball passed through the hand).
    The library's convention, contype 4 / conaffinity 0, keeps robots apart from each other; basketball needs their
    contacts. A foot stands on its 4 sole spheres; its box (the library's kick strike box, the drawn foot's size) gets
    foot bit k: it touches the other robots, their feet and the ball, never the floor (without it two robots' feet
    passed through each other by up to 5 cm, screening 2026-10-14)."""
    moved = set()
    for k, r in enumerate(robots):
        bit = 1 << k
        root_b = m.body(f"{r}_pelvis").id
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            while b > 0 and b != root_b:
                b = int(m.body_parentid[b])
            if b != root_b:
                continue
            name = m.geom(g).name
            hand = name in (f"{r}_left_hand", f"{r}_right_hand")
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 and not hand:
                continue  # visual
            if m.geom_contype[g] == 8 and not hand:  # the foot's box
                fb = 1 << (FOOT_SHIFT + k)
                m.geom_contype[g] = fb
                m.geom_conaffinity[g] = (C.ROBOT_MASK & ~bit) | C.BALL_BIT | (FOOT_MASK & ~fb)
            else:
                m.geom_contype[g] = bit
                m.geom_conaffinity[g] = (C.ROBOT_MASK & ~bit) | C.BALL_BIT
            moved.add(int(m.geom_bodyid[g]))
    # MuJoCo's broad phase also filters body pairs by body_contype / body_conaffinity, which the compiler set from the
    # XML's geoms (the library's 4 / 0: robot x robot always filtered out); the robots' bodies follow their new bits
    for b in moved:
        gs = m.geom_bodyid == b
        m.body_contype[b] = int(np.bitwise_or.reduce(m.geom_contype[gs]))
        m.body_conaffinity[b] = int(np.bitwise_or.reduce(m.geom_conaffinity[gs]))


class World:
    def __init__(self, seed=1, first="A", stream=None, mode="3v3", lod="standard", draws=False, plain=()):
        """stream(name) -> numpy Generator (core.rng.stream bound to the match config); mode: a key of MODES ("solo":
        one robot, no referee: the skill tests); draws: the match's fixture allows a draw (core 0.5.2 MatchConfig.draws,
        sport.toml [tiebreaks] draw_after = "points"): a level score at the end is a draw, no coin is tossed; plain: the
        robots that never have FALCON (the Engineer seats' robots; their placements hold them by plain PD)."""
        self.seed, self.first, self.mode = int(seed), first, mode
        self.draws = bool(draws)
        self.plain = frozenset(plain)
        self.rule_d = bool(self.plain) and FALL_RULE == "D"  # falls rule D: nobody lifts during live play
        self.robots = MODES[mode]
        self.team_robots = {t: tuple(r for r in self.robots if r[0] == t) for t in TEAMS}
        self.game = mode != "solo"  # 3v3, or one team alone (MODES "A" / "B": the practice world's opponent none)
        if stream is None:
            from core.rng import stream as _s

            stream = lambda name: _s(self.seed, name)  # noqa: E731
        self.stream = stream
        self.xml = scene_xml(self.robots, lod)
        self.m = m = mujoco.MjModel.from_xml_string(self.xml)
        contact_bits(m, self.robots)
        self.d = mujoco.MjData(m)
        self.idx = {r: i for i, r in enumerate(self.robots)}
        self.rigs = [B.rig(m, f"{r}_", hand=None, walker=WALKER) for r in self.robots]
        self._batch_pd = BatchPD()
        if X1_BATCH:
            for rig in self.rigs:
                legs_only_forward(getattr(rig, "policy", None))
        bj = m.joint("ball")
        self.bq, self.bv = int(m.jnt_qposadr[bj.id]), int(m.jnt_dofadr[bj.id])
        self.bb, self.bg = m.body("ball").id, m.geom("ball").id
        self.grip_eq = {r: (m.equality(f"{r}_grip_left").id, m.equality(f"{r}_grip_right").id) for r in self.robots}
        self.hand_body = {
            r: (m.body(f"{r}_left_wrist_yaw_link").id, m.body(f"{r}_right_wrist_yaw_link").id) for r in self.robots
        }
        self.palm = np.array([[m.site(f"{r}_left_palm").id, m.site(f"{r}_right_palm").id] for r in self.robots])
        self.hold_anchor = [
            np.array(PALM["left"]) + np.array(PALM_N["left"]) * (C.BALL_R + HOLD_GAP),
            np.array(PALM["right"]) + np.array(PALM_N["right"]) * (C.BALL_R + HOLD_GAP),
        ]
        self.rim_geoms = {m.geom(f"rim{i}").id for i in range(C.RIM_SEGMENTS)}
        self.oob_geoms = {m.geom(n).id for n in ("pole", "pole_arm")}
        self.floor = m.geom("floor").id
        self.torso = [m.body(f"{r}_torso_link").id for r in self.robots]  # rule D: upright()
        self.geom_robot, self.fall_geom = {}, {}
        for i, r in enumerate(self.robots):
            pre = f"{r}_"
            fall_ids = {m.body(pre + b).id for b in FALL_BODIES}
            for g in range(m.ngeom):
                if m.geom_contype[g] == (1 << i):
                    self.geom_robot[g] = r
                    if int(m.geom_bodyid[g]) in fall_ids:
                        self.fall_geom[g] = i
        # D25: every colliding geom of a robot (its shell and the feet's strike boxes, which geom_robot leaves out for D6)
        self.down_geom = {g: r for g in range(m.ngeom) for r in self.robots
                          if m.geom(g).name.startswith(r + "_") and (m.geom_contype[g] or m.geom_conaffinity[g])}
        self.robot_geoms = {r: {g for g, x in self.down_geom.items() if x == r} for r in self.robots}
        self._down_v, self._vres = {}, np.zeros(6)  # D25: this world step's impacts' speeds (_down_first)
        self._down_seen, self._down_last = set(), {}  # D25: (robot, the holder): touched this step / its last step
        A = math.pi * C.BALL_R**2
        self.k_drag = 0.5 * C.AIR_RHO * C.BALL_CD * A
        # the joint sensors' seed (SENSING "match"): one draw of the match's own stream, the role picks the stream
        self.sense_seed = int(self.stream("sensing").integers(0, 2**62)) if SENSING == "match" else None
        self.k_magnus = C.MAGNUS_K * 0.5 * C.AIR_RHO * A * C.BALL_R
        self.rr_force = C.BALL_KG * C.ROLL_DECEL * 5.0 / 3.0
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.k = 0  # world steps
        self.n = 0  # physics steps
        self.period_k = 0  # the game clock: the live ball's time (no bound: the game is GAME_UNITS check balls)
        self.score = {"A": 0, "B": 0}
        # the check balls (D2): the schedule (FIRST_PLAYER's team first, then in turn), how many have counted, how many
        # were replayed (a foul on the scheduled team: D6), whether the one under way replays one
        self.schedule = [self.first if i % 2 == 0 else OTHER[self.first] for i in range(GAME_UNITS)]
        if self.game and not self.team_robots[OTHER[self.first]]:  # one team alone: every check ball its own
            self.schedule = [self.first] * GAME_UNITS
        self.played, self.replays, self.replaying = 0, 0, False
        self.team_fouls = {"A": 0, "B": 0}  # D6: every called foul; from TEAM_FOUL_PENALTY each one costs a point
        self.penalty_points = {"A": 0, "B": 0}  # the points a team got from the other's team fouls
        self.acts, self.events, self.stops = [], [], []
        self.reviewed, self.units = 0, 0  # stoppages reviewed so far (D23); units ended (the reviewed ones + the end)
        self.stopped, self.done, self.winner, self.end_reason = None, False, None, None
        self.fallen = {r: None for r in self.robots}
        self.down_k = {r: 0 for r in self.robots}  # rule D: world steps each robot spent down during live play
        self.getups = {r: 0 for r in self.robots}  # rule D: times a robot got up by itself
        self.hands = np.zeros((len(self.robots), 2), bool)  # closed?
        self.grip_events = {r: [] for r in self.robots}  # (physics step, hand index, closed?)
        self.holder, self.ball_hand = None, None
        self.grip_k, self.grip_from = None, None
        self.exclude = {}  # robot -> the last world step of its release window (EXCLUDE_S)
        self._set_ball_contacts()
        self.rel = None  # the last release: robot, k, touched (by anything but the floor)
        self.last_throw, self.last_touch = None, None
        self.release_ball = None
        self.possession, self.cleared = None, True
        self.shot_clock_k, self.shot_clock_on = 0, True
        self.live_k = 0  # the control step from which the check ball is live (CHECK live_s)
        self.steal_free_k = 0  # the control step from which a stolen ball can be stolen again (STEAL_FREE_S)
        self.rim_touched = False
        self.hold_xy = None  # where the hold began, then where the dribble ended (D19)
        self.hold_state, self.hold_hist = None, []  # "held" (not dribbled yet), "dribbling", "ended"
        self.loose_k = self.lodged_k = 0
        self.in_net = False  # the ball went down through the ring and is still in the net
        self.from_below = False  # the solo world: the ball rose up through the ring (its next way down is no basket)
        # the hand's opening jitter (D18): one stream per team, the first team's "1" and the other's "2", so the two
        # matches of a pair swap them; off outside a game (the skill and feasibility tests are deterministic)
        self.hand_rng = {t: self.stream(f"hand{1 if t == self.first else 2}") for t in TEAMS} if self.game else None
        # D6: the robot-robot contacts of the check ball's live chains (_record_contact): (k, a, b, a's approach, b's
        # approach, the holder at the start of the world step, at its end, the step of the chain's first contact); a
        # chain = a pair's contacts each within PUSH_WINDOW_S of the last; the approaches are its impact's
        self.contacts = []
        self.track = {r: [] for r in self.robots}  # each pelvis's xy at the last PUSH_PRE_K + 1 world-step boundaries
        self.placed_k = {r: 0 for r in self.robots}  # the world step of each robot's last placement by the referee
        self.review_hist = []
        self.refusals = {r: 0 for r in self.robots}
        self.stats = {
            r: dict(
                points=0,
                fga=0,
                fgm=0,
                two_pa=0,
                two_pm=0,
                passes=0,
                catches=0,
                steals=0,
                blocks=0,
                rebounds=0,
                turnovers=0,
                fouls=0,
                falls=0,
                dribbles=0,
                slips=0,
                distance_m=0.0,
            )
            for r in self.robots
        }
        mujoco.mj_resetData(self.m, self.d)
        self.arbs = [None] * len(self.robots)
        self.owner_logs = [[] for _ in self.robots]  # each robot's owner log before each placement (the arbiter's
        # restarts at every reset): the whole match's, for walker_usage
        self.sat_total = np.zeros((len(self.robots), len(SAT_KINDS), N_JOINTS), dtype=np.int64)  # the match's
        # saturations before the current placement (per kind and joint; the arbiter's own count restarts at a reset)
        self.sat_step = [set() for _ in self.robots]  # the joints saturated in the current world step
        self.placements = {r: 0 for r in self.robots}  # each robot's placements so far (the match record's
        # falcon_legs_steps: FALCON holds a placed robot standing until its player's first command; plugin.py)
        for i, r in enumerate(self.robots):
            self.place(r, 2.0 + 0.6 * i, 3.0, 0.0, fresh=True)
        if self.game:
            self._check_ball(self.first, "start")
            self.event("tipoff", team=self.first)
        mujoco.mj_forward(self.m, self.d)

    def place(self, name, x, y, yaw, fresh=False):
        """Robot `name` standing at (x, y) facing yaw: the arms at rest, FALCON fresh on the legs (the walker holds it
        standing until its player commands the legs), the waist and the arms held by the body; a plain robot: every
        joint held there by plain joint PD (RobotArbiter.plain_hold), no walker."""
        i = self.idx[name]
        rig = self.rigs[i]
        rig.place(self.d, rig.rest, pos=(x, y, 0.793), yaw=yaw)
        mujoco.mj_kinematics(self.m, self.d)
        if fresh or self.arbs[i] is None:
            sense = None if self.sense_seed is None else (self.sense_seed, int(name[1]) - 1)
            self.arbs[i] = RobotArbiter(rig, gains=GAINS, feedforward=FEEDFORWARD, sensing=sense,
                                        plain=name in self.plain)
        else:
            a = self.arbs[i]
            self.owner_logs[i] += a.owner_log
            self.sat_total[i] += a.sat_counts
        self.arbs[i].reset(self.d)
        self.placements[name] = self.placements.get(name, 0) + 1
        self.hands[i] = False
        self.grip_events[name] = []
        self.fallen[name] = None
        # D6: a placed robot starts afresh: no contact before the placement, its track from here (PUSH_SETTLE_S)
        self.contacts = [c for c in self.contacts if name not in (c[1], c[2])]
        self._down_last = {k: v for k, v in self._down_last.items() if name not in k}  # D25 likewise
        self.track[name], self.placed_k[name] = [], self.k

    def _check_ball(self, team, why):
        """The check ball (FIBA 3x3 Art. 9.4: the start and after a dead ball; D5), the start of each of the game's
        GAME_UNITS units (D2: `team` the schedule's, or the same team's again when a foul on it replays its unit):
        `team`'s robot 1 holds the ball on a seeded spot behind the arc (CHECK holder_r: 8.4-8.6 m from the ring, low-11;
        within 0.6 rad of the top, facing the ring +- 0.35 rad), its mates on the wings behind the arc; the defence in front (its robot 1 1.1 m in front of the
        holder); positions jittered by the seed. The ball is live CHECK live_s after the placement."""
        rng = self.stream(f"check{len(self.stops)}")
        j = CHECK["jitter"]
        o, dfn = self.team_robots[team], self.team_robots[OTHER[team]]
        r0 = float(rng.uniform(*CHECK["holder_r"]))
        a0 = float(rng.uniform(-CHECK["holder_angle"], CHECK["holder_angle"]))
        hx, hy = r0 * math.cos(a0), r0 * math.sin(a0)
        f = (r0 - CHECK["guard_ahead"]) / r0
        spots = list(zip(o[1:], CHECK["mates"]))
        if dfn:  # (one team alone: no defence)
            spots += [(dfn[0], (hx * f, hy * f))] + list(zip(dfn[1:], CHECK["guards"]))
        self.place(o[0], hx, hy, math.atan2(-hy, -hx) + float(rng.uniform(-CHECK["holder_yaw"], CHECK["holder_yaw"])))
        for r, (x, y) in spots:
            x, y = x + j * float(rng.uniform(-1, 1)), y + j * float(rng.uniform(-1, 1))
            face = math.atan2(-y, -x) if r[0] == team else math.atan2(hy - y, hx - x)
            self.place(r, x, y, face)
        self.release_all()
        self.hand_ball(o[0])
        # nothing of the check ball before carries over (agent BR 2026-11-01): the contacts (D6: a fall is judged on
        # this check ball's only) and the steal protection (D19: it guards a stolen ball, not the check ball's)
        self.contacts, self.steal_free_k = [], 0
        self.live_k = self.k + int(round(CHECK["live_s"] / CONTROL_DT))
        self.possession, self.cleared = team, True
        self.shot_clock_k, self.shot_clock_on, self.rim_touched = 0, True, False
        self.last_throw, self.last_touch = None, o[0]
        self.loose_k = self.lodged_k = 0
        self.in_net, self.from_below = False, False
        self.event("check_ball", team=team, n=self.played + 1, of=GAME_UNITS, replay=self.replaying, why=why)
        mujoco.mj_forward(self.m, self.d)

    def hand_ball(self, name):
        """Robot `name` holds the ball in its closed right hand, the right arm in the carry pose (the check ball)."""
        m, d = self.m, self.d
        i = self.idx[name]
        arb = self.arbs[i]
        arms = d.qpos[arb.qadr[arb.GROUPS["arms"]]].copy()
        arms[7:14] = CARRY_R
        d.qpos[arb.qadr[arb.GROUPS["arms"]]] = arms
        d.qvel[arb.vadr[arb.GROUPS["arms"]]] = 0.0
        arb.hold_arms(d, arms)
        self.rigs[i].sync(d)
        mujoco.mj_kinematics(m, d)
        b = self.hand_body[name][1]
        d.qpos[self.bq : self.bq + 3] = d.xpos[b] + d.xmat[b].reshape(3, 3) @ self.hold_anchor[1]
        d.qpos[self.bq + 3 : self.bq + 7] = (1, 0, 0, 0)
        d.qvel[self.bv : self.bv + 6] = 0.0
        self.hands[i, 1] = True
        self.possession = name[0]
        self._attach(name, 1, instant=True)
        mujoco.mj_forward(m, d)

    # ------------------------------------------------------------------ the ball and the hands
    def ball_pos(self):
        return self.d.qpos[self.bq : self.bq + 3].copy()

    def ball_vel(self):
        return self.d.qvel[self.bv : self.bv + 3].copy()

    def _set_ball_contacts(self):
        """The ball ignores the robot that holds it (its holding hand must not fight the grip's point constraint) and,
        for EXCLUDE_S after it let the ball go (an opening, a slip, a fall, a steal), the robot that released it: every
        geom of theirs (links, the hands' boxes, the feet's boxes). Every other robot touches the ball (contact_bits):
        a held ball can be knocked loose by an opponent's hand (the grip's 30 N), a loose one bounces off any robot."""
        m = self.m
        out = {r for r, k in self.exclude.items() if k > self.k}  # a window ends at world step exclude[r] (low-10's)
        if self.holder is not None:
            out.add(self.holder)
        if not out:
            m.geom_contype[self.bg] = C.BALL_BIT
            m.geom_conaffinity[self.bg] = C.ROBOT_MASK
            return
        bits = 0
        for r in out:
            k = self.idx[r]
            bits |= (1 << k) | (1 << (FOOT_SHIFT + k))
        m.geom_contype[self.bg] = 0  # the robots' geoms have BALL_BIT in their conaffinity: the ball's own mask decides
        m.geom_conaffinity[self.bg] = (C.ROBOT_MASK | FOOT_MASK) & ~bits

    def _attach(self, name, hand, instant=False):
        """Hand `hand` (0 left, 1 right) of `name` takes the ball, anchored where the ball is (then drawn into the
        palm over GRIP_SETTLE_S)."""
        m, d = self.m, self.d
        mujoco.mj_kinematics(m, d)
        c = self.ball_pos()
        b = self.hand_body[name][hand]
        anchor = d.xmat[b].reshape(3, 3).T @ (c - d.xpos[b])
        for h in (0, 1):
            e = self.grip_eq[name][h]
            if h == hand:
                m.eq_data[e, 0:3] = anchor
                m.eq_data[e, 3:6] = 0.0
                d.eq_active[e] = 1
            else:
                d.eq_active[e] = 0
        i = self.idx[name]
        regrip = self.rel is not None and self.rel["robot"] == name and not self.rel["touched"]
        same = self.holder == name or regrip  # hand to hand, or a toss or bounce caught back untouched: the same hold
        self.holder, self.ball_hand, self.grip_k = name, hand, self.k
        self.grip_from = anchor.copy()
        self._set_ball_contacts()
        if self.rim_touched:
            self.shot_clock_k, self.shot_clock_on, self.rim_touched = 0, True, False
        if self.possession != name[0]:
            self._new_possession(name[0], name)
        if not same or self.hold_xy is None:  # a new hold: it may dribble (D19)
            self.hold_xy = self.xy(i)
            self.hold_state, self.hold_hist = "held", []
        self.last_touch = name
        self.loose_k = 0
        self.in_net = self.from_below = False
        self.rel = None
        if instant:
            self.grip_from = self.hold_anchor[hand].copy()
            self._settle_grip(1.0)
            mujoco.mj_kinematics(m, d)
            d.qpos[self.bq : self.bq + 3] = d.xpos[b] + d.xmat[b].reshape(3, 3) @ self.hold_anchor[hand]
            d.qvel[self.bv : self.bv + 6] = 0.0

    def _settle_grip(self, u):
        name = self.holder
        if name is None:
            return
        h = self.ball_hand
        self.m.eq_data[self.grip_eq[name][h], 0:3] = self.grip_from + u * (self.hold_anchor[h] - self.grip_from)

    def release(self, name, how):
        """`name` lets go of the ball (its hand opens, it slips, the robot falls): the ball keeps the velocity the
        hand gave it."""
        if self.holder != name:
            return
        for e in self.grip_eq[name]:
            self.d.eq_active[e] = 0
        hand = self.ball_hand
        self.holder, self.ball_hand = None, None
        self.exclude[name] = self.k + int(round(EXCLUDE_S / CONTROL_DT))
        self._set_ball_contacts()
        self.rel = dict(robot=name, k=self.k, touched=False)
        self.loose_k = 0
        if how not in ("open", "slip"):
            return
        i = self.idx[name]
        v, p = self.ball_vel(), self.xy(i)
        sp = float(np.linalg.norm(v))
        vh = math.hypot(v[0], v[1])
        heading = math.atan2(v[1], v[0])
        bp = self.ball_pos()
        to_ring = math.atan2(-bp[1], -bp[0])
        if v[2] < -0.3:
            kind = "dribble"
        elif (
            v[2] > 0.3
            and vh > 0.3
            and abs(wrap(heading - to_ring)) < math.radians(SHOT_CONE_DEG)
            and float(np.hypot(*bp[:2])) < SHOT_MAX_D
        ):
            kind = "shoot"
        else:
            kind = "pass"
        info = dict(
            robot=name,
            kind=kind,
            k=self.k,
            n=self.n,
            speed=round(sp, 3),
            angle_deg=round(math.degrees(math.atan2(v[2], vh)), 2),
            heading_deg=round(math.degrees(heading), 2),
            release_height=round(float(bp[2]), 3),
            at=[round(float(x), 3) for x in p],
            two_point=C.is_two_point(*p),
            cleared=self.cleared,
            hand=("left", "right")[hand],
            slipped=how == "slip",
        )
        self.last_throw = info
        self.release_ball = [float(x) for x in bp]  # the ball's centre at the release (the skill evaluation's
        # release point, lowlevel/evaluator.py; not observed, not in the events)
        self.rim_touched = False
        st = self.stats[name]
        if kind == "shoot":
            st["fga"] += 1
            st["two_pa"] += int(info["two_point"])
        elif kind == "pass":
            st["passes"] += 1
        else:
            st["dribbles"] += 1
        if how == "slip":
            st["slips"] += 1
        self.event("release", **{k: v for k, v in info.items() if k not in ("k", "n")})

    def release_all(self):
        for r in self.robots:
            for e in self.grip_eq[r]:
                self.d.eq_active[e] = 0
        self.holder, self.ball_hand = None, None
        self.exclude, self.rel = {}, None
        self._set_ball_contacts()

    def _open_delay(self, name):
        """How long after its command an opening hand lets go (D18): HAND_OPEN_S, in a game with the team's jitter
        (drawn when the command takes effect: a refused command draws nothing)."""
        if self.hand_rng is None:
            return HAND_OPEN_S
        return max(0.0, HAND_OPEN_S + RELEASE_JITTER_S * float(self.hand_rng[name[0]].standard_normal()))

    def _set_hand(self, i, h, closed):
        name = self.robots[i]
        if self.holder == name and self.ball_hand == h and not closed:
            other = 1 - h
            if (
                self.hands[i, other]
                and np.linalg.norm(self.d.site_xpos[self.palm[i, other]] - self.ball_pos()) <= REACH_M
            ):
                self.hands[i, h] = False
                self._attach(name, other)  # hand to hand
                self.event("catch", robot=name, hand=("left", "right")[other], **{"from": "hand"})
                return
            self.hands[i, h] = False
            self.release(name, "open")
            return
        self.hands[i, h] = closed

    def _grip_catch(self):
        """Every physics step: a closed hand within reach of a loose ball moving slowly enough relative to the palm
        takes it (the nearest such hand); a dribbled ball (D19: out of the hand much of the time) is taken so by an
        opponent's hand, a steal."""
        steal = self.holder is not None
        if (steal and (self.hold_state != "dribbling" or self.k < max(self.live_k, self.steal_free_k))) \
                or not self.hands.any():
            return
        m, d = self.m, self.d
        bp = d.qpos[self.bq : self.bq + 3]
        bv = d.qvel[self.bv : self.bv + 3]
        best = None
        vel = np.zeros(6)
        for i, name in enumerate(self.robots):
            if not self.hands[i].any() or self.fallen[name] is not None or self.exclude.get(name, -1) >= self.k:
                continue
            if steal and name[0] == self.holder[0]:
                continue
            for h in (0, 1):
                if not self.hands[i, h]:
                    continue
                dist = float(np.linalg.norm(d.site_xpos[self.palm[i, h]] - bp))
                if dist > REACH_M or (best is not None and dist >= best[0]):
                    continue
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, int(self.palm[i, h]), vel, 0)
                if float(np.linalg.norm(bv - vel[3:])) <= CATCH_VREL:
                    best = (dist, i, h)
        if best is None:
            return
        _, i, h = best
        name = self.robots[i]
        if steal:
            victim = self.holder
            for e in self.grip_eq[victim]:
                d.eq_active[e] = 0
            self.stats[victim]["turnovers"] += 1
            self.rel = None
            self.exclude[victim] = self.k + int(round(EXCLUDE_S / CONTROL_DT))  # its release window (its hand at the
            # ball's surface must not fight the thief's grip)
            self._attach(name, h)  # a new possession: _new_possession counts the steal
            self.steal_free_k = self.k + int(round(STEAL_FREE_S / CONTROL_DT))
            self.event("steal", robot=name, hand=("left", "right")[h], victim=victim)
            return
        low = float(bp[2]) < C.BALL_R + 0.03
        self._attach(name, h)
        self.stats[name]["catches"] += 1
        self.event("catch", robot=name, hand=("left", "right")[h], **{"from": "floor" if low else "air"})

    def grip_force(self) -> float:
        """The force (N) the holding hand's constraint exerts on the ball now."""
        if self.holder is None:
            return 0.0
        d = self.d
        e = self.grip_eq[self.holder][self.ball_hand]
        sel = (d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id[: d.nefc] == e)
        return float(np.linalg.norm(d.efc_force[: d.nefc][sel]))

    # ------------------------------------------------------------------ robots
    def xy(self, i):
        rig = self.rigs[i]
        return self.d.qpos[rig.fqadr : rig.fqadr + 2].copy()

    def yaw(self, i):
        rig = self.rigs[i]
        return yaw_of(self.d.qpos[rig.fqadr + 3 : rig.fqadr + 7])

    def height(self, i):
        return float(self.d.qpos[self.rigs[i].fqadr + 2])

    def upright(self, i) -> bool:
        """Rule D: robot i is up on its feet: the pelvis at least UP_Z high, the trunk within UP_TILT of vertical, no
        fall body on the floor (badminton_g1 world.upright, plus this sport's floor test)."""
        T = self.d.xmat[self.torso[i]].reshape(3, 3)
        return bool(self.height(i) >= UP_Z and T[2, 2] >= math.cos(UP_TILT) and i not in self.floor_hits)

    # ------------------------------------------------------------------ commands
    def command(self, name, cmd) -> dict:
        """A robot's joint-level command, taking effect at this world step. Returns {} or {"refused": reason} (a plan
        the arbiter refuses: its checks are the real limits; a malformed joints command; nothing changes then)."""
        if self.stopped or self.done:
            raise RuntimeError("the world is stopped")
        self.acts.append((self.k, name, cmd))
        return self._apply(name, cmd)

    def why_not(self, name, cmd):
        """Why a command cannot be carried out now (None if it can): the robot's own state only. Rule D: a fallen
        plain robot stays its program's (it gets up by itself); a fallen FALCON robot waits for the next check ball."""
        f = self.fallen[name]
        if f is not None and self.rule_d:
            if name in self.plain:
                return None
            return f"robot {name[1]} has fallen; nobody lifts it during live play: it is placed at the next check ball"
        if f is not None:
            left = max(0.0, GETUP_S - (self.k - f) * CONTROL_DT)
            return f"robot {name[1]} has fallen; it is stood up in {left:.2f} s"
        return None

    def _apply(self, name, cmd):
        i, t = self.idx[name], cmd["type"]
        arb, d = self.arbs[i], self.d
        why = None
        if t == "walk":
            why = arb.walk(d, cmd["v"])
        elif t == "joints":  # open control: the library's OpenArbiter.command, unchanged (saturated, counted)
            why = arb.command(d, **{k: cmd.get(k) for k in ("q", "walk", "qd", "tau", "kp", "kd")})
            if why is None:
                self._schedule_grip(name, cmd.get("grip"))
        elif t == "plan":
            groups = list(cmd["groups"])
            why = arb.plan(d, groups, cmd["q"], cmd.get("qd"), cmd.get("tau"), cmd.get("kp"), cmd.get("kd"))
            if why is None:
                self._schedule_grip(name, cmd.get("grip"))
        elif t == "release":
            why = arb.release(d, cmd["group"])
        elif t == "grip":
            self.grip_events[name] = []
            for h, side in enumerate(("left", "right")):
                if side not in cmd:
                    continue
                if cmd[side] == "close":
                    self._set_hand(i, h, True)
                else:
                    self.grip_events[name].append((self.n + int(round(self._open_delay(name) / PHYS_DT)), h, False))
            self.grip_events[name].sort()
        else:
            why = f"unknown command {t!r}"
        if why:
            self.refusals[name] += 1
            self.event("refused", robot=name, cmd=t, why=why)
            return {"refused": why}
        return {}

    def _schedule_grip(self, name, events):
        """A joints command's or a plan's hand events [[t_s, hand, state], ...] from now (1 ms resolution): they replace
        the hand events still to come; an opening lets go its latency later (D18)."""
        if events is None:
            return
        n0 = self.n
        self.grip_events[name] = [e for e in self.grip_events[name] if e[0] < n0]
        for tt, hand, state in events:
            for h in (0, 1) if hand == "both" else ((0,) if hand == "left" else (1,)):
                late = 0.0 if state == "close" else self._open_delay(name)
                at = n0 + int(round((float(tt) + late) / PHYS_DT))
                self.grip_events[name].append((at, h, state == "close"))
        self.grip_events[name].sort()

    # ------------------------------------------------------------------ physics
    def _ball_forces(self):
        d, b = self.d, self.bb
        d.xfrc_applied[b, :] = 0.0
        if self.holder is not None:
            return
        v = d.qvel[self.bv : self.bv + 3]
        w = d.qvel[self.bv + 3 : self.bv + 6]
        sp = float(np.linalg.norm(v))
        f = -self.k_drag * sp * v + self.k_magnus * np.cross(w, v)
        if self.in_net:  # through the ring: the net slows it until it falls out of the net's bottom (court.py)
            if d.qpos[self.bq + 2] < C.RIM_Z - C.NET_DEPTH or v[2] > 0.0:
                self.in_net = False
            else:
                f -= C.BALL_KG * v / np.array([C.NET_TAU_H, C.NET_TAU_H, C.NET_TAU_Z])
        if d.qpos[self.bq + 2] < C.BALL_R + 0.005:
            vh = float(math.hypot(v[0], v[1]))
            if vh > 1e-6:
                f[:2] -= self.rr_force * min(1.0, vh / 0.05) * v[:2] / vh
        d.xfrc_applied[b, :3] = f

    def advance(self):
        if self.stopped or self.done:
            raise RuntimeError("the world is stopped")
        m, d = self.m, self.d
        nr = len(self.robots)
        if self.holder is not None and self.grip_k is not None:
            self._settle_grip(min(1.0, (self.k - self.grip_k + 1) * CONTROL_DT / GRIP_SETTLE_S))
        touched = set()
        floor_hit = set()
        xy0 = [self.xy(i) for i in range(nr)]
        holder0 = self.holder  # D6: the ball's holder at the step's start (a contact's holder: at its start or end)
        for i, r in enumerate(self.robots):  # D6: the pelvises at the step's start, for the approaches before a contact
            self.track[r] = (self.track[r] + [(self.k, xy0[i])])[-(PUSH_PRE_K + 1):]
        bg, fl = self.bg, self.floor
        self._down_v = {}  # D25: (robot, ball | holder) -> its contacting body's speed into it at the impact (_down_first)
        self._down_seen = set()
        down_hg = self.robot_geoms[holder0] if (holder0 is not None and self.game) else None
        sub = B.substeps
        for i in range(nr):
            self.sat_step[i] = set()
        for _ in range(ARB_STEPS):
            for i, a in enumerate(self.arbs):
                a.begin_step(d)
                if a.saturated:
                    self.sat_step[i].update(j for j, _ in a.saturated)
            # with the native PD step (bodies/control/native_pd.py) each robot's own apply is faster
            # than the numpy batch and gives the same bits; the batch stays the numpy path's
            batch = X1_BATCH and not (_NPD is not None and _NPD.installed()) and BatchPD.eligible(self.arbs)
            if batch:
                self._batch_pd.begin(self.arbs)
            mons = [rig.selfcol for rig in self.rigs]
            fast_mon = X1_BATCH and all(type(mo) is _Monitor for mo in mons)
            for j in range(1, sub + 1):
                if batch:
                    self._batch_pd.apply(self.arbs, d, j)
                else:
                    for a in self.arbs:
                        a.apply(d, j)
                self._grip_events()
                self._ball_forces()
                z0 = d.qpos[self.bq + 2]
                p0 = self.ball_pos()
                mujoco.mj_step(m, d)
                self.n += 1
                if fast_mon:  # self-collision contacts (recorded: bodies/selfcollision.py Monitor)
                    selfcol_update_all(mons, d)
                else:
                    for rig in self.rigs:
                        rig.selfcol.update(d)
                self._basket_test(p0, z0)
                for g1, g2 in (d.contact.geom[: d.ncon].tolist() if X1_BATCH else
                               [(int(d.contact[c].geom1), int(d.contact[c].geom2)) for c in range(d.ncon)]):
                    if down_hg is not None and (g1, g2) not in touched:  # a geom pair's first contact of the step
                        self._down_first(g1, g2, holder0, down_hg)
                    touched.add((g1, g2))
                    if self.rel is not None and (g1 == bg or g2 == bg) and fl not in (g1, g2):
                        self.rel["touched"] = True  # by a robot, the ring or the board (a floor bounce: a dribble)
                    if g1 == fl and g2 in self.fall_geom:
                        floor_hit.add(self.fall_geom[g2])
                    elif g2 == fl and g1 in self.fall_geom:
                        floor_hit.add(self.fall_geom[g1])
                if self.done or self.stopped:
                    break
                self._grip_catch()
                if (
                    self.holder is not None
                    and self.k >= self.live_k
                    and (self.k - self.grip_k) * CONTROL_DT >= GRIP_SETTLE_S
                    and self.grip_force() > GRIP_SLIP_N
                ):
                    h = self.holder
                    self.hands[self.idx[h], self.ball_hand] = False
                    self.release(h, "slip")
                    self.event("slip", robot=h)
            if self.done or self.stopped:
                break
        self.floor_hits = floor_hit
        for i in range(nr):
            self.stats[self.robots[i]]["distance_m"] += float(np.hypot(*(self.xy(i) - xy0[i])))
        self.k += 1
        if self.k > self.live_k:  # the game clock runs while the ball is live
            self.period_k += 1
        if not (self.stopped or self.done):
            self._after_step(touched, holder0)
        self._termination()
        self.snap()

    def _termination(self):
        """D23 after every world step of a game: a stoppage beyond MAX_REVIEWED_STOPS restarts at once (its check ball,
        the schedule's; UNREVIEWED_RESTART "in_step"), and at TIME_CAP_K world steps the match ends if the check balls
        have not ended it (_game_over: more points wins, if level a draw or the seeded coin toss; a stoppage of this
        very step is moot)."""
        if not self.game or self.done:
            return
        st = self.stopped
        if st is not None and not st["reviewed"] and UNREVIEWED_RESTART == "in_step":
            self.event("restart", kind=st["kind"], team=st["restart"], reviewed=False)
            self.resume()
        if self.k >= TIME_CAP_K:
            self.stopped = None
            self._game_over("time_cap")

    def _grip_events(self):
        n = self.n
        for i, name in enumerate(self.robots):
            ev = self.grip_events[name]
            while ev and ev[0][0] <= n:
                _, h, closed = ev.pop(0)
                if not closed and self.k < self.live_k and name == self.holder and h == self.ball_hand:
                    continue  # the check ball is not live yet: the hand holding it stays closed
                if self.fallen[name] is None:
                    self._set_hand(i, h, closed)

    def snap(self):
        if self.stopped or self.done or self.k % 5 == 0:
            self.review_hist = [dict(k=self.k, qpos=self.d.qpos.copy())]

    # ------------------------------------------------------------------ the referee
    def t(self):
        return self.k * CONTROL_DT

    def clock(self):
        return self.period_k * CONTROL_DT

    def shot_clock(self):
        return max(0.0, SHOT_CLOCK_S - self.shot_clock_k * CONTROL_DT)

    def event(self, ev, **kw):
        self.events.append({**dict(ev=ev, k=self.k, t=round(self.t(), 3), clock=round(self.clock(), 2)), **kw})

    def _new_possession(self, team, by=None):
        old = self.possession
        self.possession = team
        self.shot_clock_k, self.shot_clock_on = 0, True
        if old != team:
            gained_outside = by is not None and C.is_two_point(*self.xy(self.idx[by]))
            self.cleared = bool(gained_outside) if old is not None else True
            if by is not None and old is not None:
                lt = self.last_throw
                if lt and lt["kind"] == "shoot" and lt["robot"][0] == old and self.rel is not None:
                    self.stats[by]["rebounds"] += 1
                else:
                    self.stats[by]["steals"] += 1
            self.event("possession", team=team, robot=by, cleared=self.cleared)

    def _basket_test(self, p0, z0):
        """A made basket: the ball's centre passes down through the ring's plane inside the ring (the solo world only
        records it: the skill and feasibility tests). A ball whose centre passes UP through the ring's plane inside the
        ring has entered the basket from below (FIBA OBR Art. 31, interference; a real net mostly stops it, this net
        is not cloth): never a basket; in a game a violation, the ball to the team that did not touch it last; in the
        solo world the event from_below and its next way down through the ring does not count."""
        if self.holder is not None or self.stopped or self.done:
            return
        p1 = self.ball_pos()
        down = z0 >= C.RIM_Z > p1[2]
        if not down and not (z0 < C.RIM_Z <= p1[2]):
            return
        f = (z0 - C.RIM_Z) / (z0 - p1[2]) if z0 != p1[2] else 0.0
        x, y = p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1])
        inside = math.hypot(x, y) < C.RIM_R
        if not down:
            if inside:
                self._from_below()
            return
        if self.from_below:  # the solo world: up through the ring before, so this way down is no basket
            self.from_below = False
            if inside:
                self.event("basket_not_counted", robot=(self.last_throw or {}).get("robot"), why="from_below")
            return
        if not inside:
            return
        self.in_net = True
        lt = self.last_throw
        if lt is None:
            return
        if not self.game:
            self.event("basket", robot=lt["robot"], solo=True)
            return
        team, shooter = lt["robot"][0], lt["robot"]
        if not lt["cleared"]:
            self.event("basket_not_counted", robot=shooter, why="not cleared")
            self._stop("violation", restart=OTHER[team], why="not_cleared", robot=shooter)
            return
        pts = 2 if lt["two_point"] else 1
        self.score[team] += pts
        self.stats[shooter]["points"] += pts
        if lt["kind"] == "shoot":
            self.stats[shooter]["fgm"] += 1
            self.stats[shooter]["two_pm"] += int(lt["two_point"])
        self.event("basket", robot=shooter, team=team, points=pts, score=dict(self.score), shot=lt["kind"])
        # a made basket ends the check ball (D2, D5; the owner 2026-10-31): nobody takes the ball under the ring, the
        # next check ball is the schedule's (FIBA Art. 9.1 would give the other team the ball there: `restart`)
        self._stop("basket", restart=OTHER[team], why="made basket", robot=shooter, team=team, points=pts)

    def _from_below(self):
        """The ball rose up through the ring (_basket_test): FIBA OBR Art. 31, a ball that enters the basket from
        below."""
        who = self.last_touch or ((self.last_throw or {}).get("robot"))
        self.event("from_below", robot=who)
        if not self.game:
            self.from_below = True
            return
        team = OTHER[who[0]] if who else (OTHER[self.possession] if self.possession else self.first)
        self._stop("violation", restart=team, why="from_below", robot=who)

    def _after_step(self, touched, holder0=None):
        """The referee after each world step (_referee_step), then D25's down contact: while play is still live after
        it, a robot of the team without the ball that is down (fallen) or not upright (rule D's test, upright) and
        whose body moved into the ball's holder or the ball this world step (DOWN_MOVING_V), the ball held at the step's
        start, fouls the holder (_contact_down). A ball in flight or loose that hits a lying robot is no foul (nobody
        held it at the step's start); neither is a lying robot that touches nobody, nor one the holder walks into."""
        down = self._down_touches(holder0) if self.game and holder0 is not None else None
        self._referee_step(touched, holder0)
        if down and not self.stopped and not self.done:
            self._contact_down(down, holder0)

    def _down_first(self, g1, g2, holder0, hg):
        """D25: a robot of the team without the ball touching the ball or the holder `holder0` (its geoms `hg`) at a geom
        pair's first contact in this world step (the physics substep's state, as its contacts). At the impact only (its
        first contact with the holder or the ball it holds, one target, in the step, and none within PUSH_WINDOW_K world
        steps before: D6's chain; as D6 judges an
        approach before the impact, never what the contact itself sets moving), its contacting body's world velocity
        towards the ball's centre or the holder's touched geom (self._down_v). The record starts afresh at every
        check-ball placement (as D6's). Reads the state only."""
        bg, gr, d = self.bg, self.down_geom, self.d
        for a, b in ((g1, g2), (g2, g1)):
            r = gr.get(a)
            if r is None or r[0] == holder0[0]:
                continue
            if b == bg:
                on, tgt = "ball", d.xpos[self.bb]
            elif b in hg:
                on, tgt = "holder", d.geom_xpos[b]
            else:
                continue
            key = (r, holder0)  # the holder and the ball it holds: one target, one chain (whichever it touches first)
            if key in self._down_seen:  # not its first contact with them in this step
                continue
            self._down_seen.add(key)
            last, self._down_last[key] = self._down_last.get(key), self.k
            if last is not None and self.k - last <= PUSH_WINDOW_K:  # the chain goes on: no new impact
                continue
            mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, int(self.m.geom_bodyid[a]), self._vres, 0)
            u = tgt - d.geom_xpos[a]
            n = float(np.linalg.norm(u))
            v = float(self._vres[3:] @ u) / n if n > 1e-9 else 0.0
            self._down_v[(r, on)] = v

    def _down_touches(self, holder0):
        """D25's candidates of this world step: ({(robot, ball | holder): its body's speed into it} above DOWN_MOVING_V,
        the robots not upright at the step's end), from _down_first's record."""
        cand = {k: v for k, v in self._down_v.items() if v > DOWN_MOVING_V}
        if not cand:
            return None
        notup = {r for i, r in enumerate(self.robots) if not self.upright(i)}
        return cand, notup

    def _contact_down(self, down, holder0):
        """D25 (low-19, decided 11-06): a defender down (fallen) or not upright whose body moved into the held ball or the
        ball's holder (faster than DOWN_MOVING_V at the contact) fouls the holder (a falling or lying body is no approach
        under D6, yet it knocks the ball loose): the first such robot, a touch of the ball before one of the holder,
        called as a holder contact (_pushing: the holder's team's check ball replayed, team fouls and their points as for
        any foul; rule contact_down, the approach its body's speed). A holder that walks into a still lying robot draws
        nothing from D25 (the lying body does not move into it)."""
        cand, notup = down
        for on in ("ball", "holder"):
            for (r, o), v in sorted(cand.items()):
                if o == on and (r in notup or self.fallen[r] is not None):
                    self.event("contact_down", robot=r, fouled=holder0, on=on, approach=round(v, 3))
                    self._pushing([], [(v, r, holder0, "contact_down")])
                    return

    def _referee_step(self, touched, holder0=None):
        # the robot-robot contacts of the step (a game), recorded before its falls are judged (D6: a contact in the
        # fall's own step counts), each pair once with the ball's holder at the step's start and at its end
        if self.game:
            pairs = set()
            for g1, g2 in touched:
                ra, rb = self.geom_robot.get(g1), self.geom_robot.get(g2)
                if ra and rb and ra != rb:
                    pairs.add((min(ra, rb), max(ra, rb)))
            for ra, rb in sorted(pairs):
                self._record_contact(ra, rb, holder0, self.holder)
            last = {}  # a chain is kept while its last contact is within the window (PUSH_WINDOW_K)
            for c in self.contacts:
                last[(c[1], c[2], c[7])] = c[0]
            self.contacts = [c for c in self.contacts if last[(c[1], c[2], c[7])] >= self.k - PUSH_WINDOW_K]
        # falls and get-ups (every mode); the falls of one step are judged together (_pushing)
        fell = []
        for i, name in enumerate(self.robots):
            if self.fallen[name] is None and (self.height(i) < FALL_Z or i in self.floor_hits):
                self._fall(i)
                fell.append(i)
            elif self.fallen[name] is not None and self.rule_d:  # rule D: nobody lifts it during live play
                self.down_k[name] += 1
                if name in self.plain and self.upright(i):  # its program got it up
                    self.fallen[name] = None
                    self.getups[name] += 1
                    self.event("got_up", robot=name)
            elif self.fallen[name] is not None and (self.k - self.fallen[name]) * CONTROL_DT >= GETUP_S:
                x, y = self.xy(i)
                self.place(
                    name,
                    float(np.clip(x, C.BASE_X + 0.3, C.TOP_X - 0.3)),
                    float(np.clip(y, -C.HALF_W + 0.3, C.HALF_W - 0.3)),
                    self.yaw(i),
                )
                mujoco.mj_forward(self.m, self.d)
                self.event("get_up", robot=name)
        hc = self._holder_contacts() if self.game else []
        if (fell or hc) and self.game:
            self._pushing(fell, hc)
            if self.stopped or self.done:
                return
        self._set_ball_contacts()  # a release window may have ended with this step
        if not self.game:
            return
        robots_touched = set()
        for g1, g2 in touched:
            for a, b in ((g1, g2), (g2, g1)):
                if a == self.bg:
                    if b in self.geom_robot:
                        robots_touched.add(self.geom_robot[b])
                    elif b in self.rim_geoms:
                        if not self.rim_touched:
                            self.rim_touched = True
                            self.shot_clock_on = False
                            self.event("rim")
                    elif b in self.oob_geoms:
                        return self._out_of_bounds("stanchion")
                    elif b == self.floor:
                        bp = self.ball_pos()
                        if not C.in_court(bp[0], bp[1]):
                            return self._out_of_bounds("floor")
        for r in sorted(robots_touched):
            if self.exclude.get(r, -1) >= self.k:
                continue
            lt = self.last_throw
            if lt and lt["kind"] == "shoot" and r[0] != lt["robot"][0] and self.last_touch == lt["robot"]:
                self.stats[r]["blocks"] += 1
                self.event("blocked", robot=r)
            self.last_touch = r
        bp, bv = self.ball_pos(), self.ball_vel()
        if self.holder is None and not C.in_court(bp[0], bp[1], -0.3) and bp[2] < 0.5:
            return self._out_of_bounds("left the court")
        if self.holder and not C.in_court(*self.xy(self.idx[self.holder])):
            self.last_touch = self.holder
            return self._out_of_bounds("the ball carrier stepped out")
        if self.holder is not None:
            h = self.idx[self.holder]
            if not self.cleared and self.possession == self.holder[0] and C.is_two_point(*self.xy(h)):
                self.cleared = True
                self.event("cleared", team=self.possession)
            xy, walking = self.xy(h), self._walking(h)
            self.hold_hist = (self.hold_hist + [(xy, walking)])[-(int(round(DRIBBLE_STOP_S / CONTROL_DT)) + 1) :]
            if self.hold_state == "held" and (walking or np.hypot(*(xy - self.hold_xy)) > DRIBBLE_START_M):
                self.hold_state = "dribbling"  # D19: walking with the ball
                self.event("dribble", robot=self.holder)
            elif (
                self.hold_state == "dribbling"
                and len(self.hold_hist) * CONTROL_DT > DRIBBLE_STOP_S
                and not any(wk for _, wk in self.hold_hist)
                and max(np.hypot(*(p - xy)) for p, _ in self.hold_hist) < DRIBBLE_STOP_M
            ):
                self.hold_state, self.hold_xy = "ended", xy  # stopped: no second dribble, travel from here
                self.event("dribble_end", robot=self.holder)
            elif self.hold_state == "ended" and np.hypot(*(xy - self.hold_xy)) > TRAVEL_M:
                self.stats[self.holder]["turnovers"] += 1
                return self._stop("violation", restart=OTHER[self.holder[0]], why="travelling", robot=self.holder)
            self.loose_k = 0
        else:
            self.loose_k += 1
            if self.loose_k * CONTROL_DT >= LOOSE_S:  # a held ball (D11): it ends the check ball
                return self._stop("held_ball", restart=self._defence(), why="loose ball")
        if self.holder is None and bp[2] > LODGED_Z and np.linalg.norm(bv) < 0.05:
            self.lodged_k += 1
            if self.lodged_k * CONTROL_DT >= LODGED_S:
                return self._stop("held_ball", restart=self._defence(), why="ball lodged")
        else:
            self.lodged_k = 0
        if self.shot_clock_on and self.possession is not None and self.k > self.live_k:
            self.shot_clock_k += 1
            if self.shot_clock() <= 0:
                return self._stop("violation", restart=OTHER[self.possession], why="shot_clock")

    def _record_contact(self, a, b, h0, h1):
        """Robots a and b (a < b) touch in this world step (D6): one record a pair a step, with the ball's holder at the
        step's start (h0) and at its end (h1: a ball knocked loose in the step still makes its robot the holder at the
        contact). A contact within PUSH_WINDOW_S of the pair's last one continues its chain, within PUSH_PRE_S its
        impact (the approaches of the impact); otherwise the approaches are measured anew (_approach_before)."""
        last = next((c for c in reversed(self.contacts) if c[1] == a and c[2] == b), None)
        if last is not None and self.k - last[0] <= PUSH_WINDOW_K:
            chain = last[7]
            va, vb = (last[3], last[4]) if self.k - last[0] <= PUSH_PRE_K else self._approach_before(a, b)
        else:
            chain = self.k
            va, vb = self._approach_before(a, b)
        self.contacts.append((self.k, a, b, va, vb, h0, h1, chain))

    def _approach_before(self, ra, rb):
        """(ra's approach to rb, rb's to ra) before this world step's contact (D6): each pelvis's mean horizontal
        velocity along the line between them (at the step's start) over the PUSH_PRE_S before the step, from the robots'
        tracks; a robot's motion within PUSH_SETTLE_S of its placement by the referee does not count (0 if no time
        is left), nor a fallen robot's (0: lying limp until the referee stands it up, PUSH_FALLEN)."""
        tr = {r: self.track[r] for r in (ra, rb)}
        here = {r: (tr[r][-1][1] if tr[r] else self.xy(self.idx[r])) for r in (ra, rb)}
        dvec = here[rb] - here[ra]
        nn = dvec / max(float(np.linalg.norm(dvec)), 1e-6)
        out = []
        for r, u in ((ra, nn), (rb, -nn)):
            if self.fallen[r] is not None:  # a fallen robot comes towards nobody
                out.append(PUSH_FALLEN)
                continue
            pts = [(k, xy) for k, xy in tr[r] if k >= self.placed_k[r] + PUSH_SETTLE_K]
            if len(pts) < 2:
                out.append(0.0)
                continue
            (k0, p0), (k1, p1) = pts[0], pts[-1]
            out.append(float((p1 - p0) @ u) / ((k1 - k0) * CONTROL_DT))
        return out[0], out[1]

    def _defence(self):
        """FIBA 3x3 Art. 12's team for a held ball (the defence: the team that did not have the last possession); the
        next check ball is the schedule's whatever it is (D2, _stop)."""
        return OTHER[self.possession] if self.possession else self.first

    def _walking(self, i):
        """Robot i walks by the walker (D19's dribble): FALCON has the legs and its command makes it step (a robot
        walking by its own joint commands dribbles by the pelvis's displacement, DRIBBLE_START_M)."""
        return self.arbs[i].stepping()

    def _fall(self, i):
        name = self.robots[i]
        self.fallen[name] = self.k
        self.stats[name]["falls"] += 1
        self.hands[i] = False
        self.grip_events[name] = []
        if self.holder == name:
            self.release(name, "fall")
        if not (self.rule_d and name in self.plain):  # rule D: a plain robot stays its program's (no limp)
            self.arbs[i].limp(self.d)
        self.event("fall", robot=name)

    def _holder_contacts(self):
        """D6's holder contact (the owner 2026-11-02: contact with the ball's holder is a foul without a fall): this
        world step's contacts at which an opponent came towards the ball's holder faster than PUSH_MOVING_V, the holder
        as the holder rule's (holding the ball at the start or the end of the contact's world step), the approach the
        impact's (_record_contact: measured before it; a lying robot comes towards nobody). The first such contact of
        an impact stops play, so an impact is called once. -> [(the opponent's approach, the opponent, the holder)]"""
        out = []
        for c in self.contacts:
            if c[0] != self.k:
                continue
            for name, f, vf in ((c[1], c[2], c[4]), (c[2], c[1], c[3])):
                if name in (c[5], c[6]) and f[0] != name[0] and vf > PUSH_MOVING_V:
                    out.append((vf, f, name))
        return out

    def _pushing(self, fell, contact=()):
        """The robots that fell in this step, judged together (no robot goes first; D6) on their contacts with an
        opponent whose chain reaches into the window (its last contact at most PUSH_WINDOW_K world steps before the
        fall's step; the chain's earlier impacts count too), each impact's approaches as measured before it
        (_approach_before): a robot was pushed when, at one of the impacts, the opponent came towards it faster than
        it came towards the opponent by more than PUSH_MIN_V (its own speed away counts as 0: a robot's retreat never
        makes the opponent culpable); the ball's holder also when the opponent came towards it faster than
        PUSH_MOVING_V at a contact while it held the ball (at the start or the end of that contact's world step),
        whatever its own speed (the owner 2026-10-31). Per team the hardest push is its foul (team fouls: from a team's
        TEAM_FOUL_PENALTY-th, each of its fouls, that one included, also gives the fouled team PENALTY_POINTS). One
        team fouled: the ball to the fouled team (its check ball replayed, or the next one its own anyway: _stop);
        both: a double foul (both counted, no points), the ball stays with the team in possession. `contact`: this step's
        holder contacts (_holder_contacts: the owner 2026-11-02, a foul whether or not anyone falls; rule "contact"),
        judged with the step's falls (a fall's own rule first at the same speed)."""
        fouls = {}  # the fouling team -> (speed, pusher, fallen robot, rule)
        k0 = self.k - PUSH_WINDOW_K
        for i in fell:
            name = self.robots[i]
            chains = {}  # (opponent, the chain's first step) -> its contacts
            for c in self.contacts:
                if name not in (c[1], c[2]):
                    continue
                f = c[2] if c[1] == name else c[1]
                if f[0] != name[0]:
                    chains.setdefault((f, c[7]), []).append(c)
            for (f, _), cs in sorted(chains.items()):
                if max(c[0] for c in cs) < k0:
                    continue
                # per contact: (the opponent's approach to `name`, name's to the opponent, name held the ball then)
                vs = [((c[4], c[3]) if c[1] == name else (c[3], c[4])) + (name in (c[5], c[6]),) for c in cs]
                held = [vf for vf, _, h in vs if h]
                rel = max(vf - max(0.0, vv) for vf, vv, _ in vs)
                hard = None
                if held and max(held) > PUSH_MOVING_V:
                    hard = (max(held), "holder")
                if rel > PUSH_MIN_V and (hard is None or rel > hard[0]):
                    hard = (rel, "relative")
                if hard is not None and (f[0] not in fouls or hard[0] > fouls[f[0]][0]):
                    fouls[f[0]] = (hard[0], f, name, hard[1])
        for c in contact:  # (approach, opponent, holder[, rule]): D6's holder contacts, D25's contact_down
            v, f, name = c[:3]
            if f[0] not in fouls or v > fouls[f[0]][0]:
                fouls[f[0]] = (v, f, name, c[3] if len(c) > 3 else "contact")
        if not fouls:
            return
        for t, (_, f, _, _) in fouls.items():
            self.stats[f]["fouls"] += 1
            self.team_fouls[t] += 1
        tf = dict(self.team_fouls)
        if len(fouls) == 2:
            keep = self.possession or self.first
            self._stop("foul", restart=keep, why="double_foul", robots=sorted(f for _, f, _, _ in fouls.values()),
                       team_fouls=tf)
            return
        v, f, name, rule = next(iter(fouls.values()))
        pts = PENALTY_POINTS if self.team_fouls[f[0]] >= TEAM_FOUL_PENALTY else 0
        if pts:  # team fouls (FIBA 3x3 Art. 15): from the 7th, a point to the fouled team
            self.score[name[0]] += pts
            self.penalty_points[name[0]] += pts
            self.event("foul_point", team=name[0], points=pts, robot=f, team_fouls=self.team_fouls[f[0]],
                       score=dict(self.score))
        self._stop("foul", restart=name[0], why="pushing", robot=f, fouled=name, team_fouls=tf, penalty=pts, rule=rule,
                   approach=round(float(v), 3))

    def _out_of_bounds(self, why):
        last = self.last_touch
        team = OTHER[last[0]] if last else (OTHER[self.possession] if self.possession else self.first)
        if last:
            self.stats[last]["turnovers"] += int(last[0] == self.possession)
        self._stop("out_of_bounds", restart=team, why=why, robot=last)

    def _stop(self, kind, restart, **info):
        """A stoppage (a made basket included) ends the check ball under way (D2, the owner 2026-10-31). `restart` is
        the team FIBA's rule gives the ball to; it decides only a foul's: a foul whose ball goes to the scheduled team
        (the other team fouled it; a double foul while it had the ball) replays its check ball, not counted; any other
        stoppage counts it, and the next check ball is the schedule's, whoever caused the stoppage (the record's
        restart); the GAME_UNITS-th counted one ends the game (_game_over). The first MAX_REVIEWED_STOPS freeze the
        world for a review (a unit end), every later one is restarted at once (D23: _termination)."""
        self.release_all()
        replay = kind == "foul" and restart == self.schedule[self.played]
        if not replay:
            self.played += 1
            if self.played >= GAME_UNITS:  # the last check ball: the end of the game (no review, no restart)
                return self._game_over("check_balls", last=dict(kind=kind, **info))
        self.replays += int(replay)
        self.replaying = replay
        nxt = self.schedule[self.played]
        reviewed = self.reviewed < MAX_REVIEWED_STOPS
        unit = reviewed or UNREVIEWED_RESTART == "unit"
        self.reviewed += int(reviewed)
        self.units += int(unit)
        self.stopped = dict(kind=kind, restart=nxt, score=dict(self.score), k=self.k, reviewed=reviewed,
                            replay=replay, check_ball=self.played + 1, **info)
        self.stops.append(dict(self.stopped, unit=unit))
        self.event("stoppage", **{k: v for k, v in self.stopped.items() if k != "k"})

    def unit_stops(self):
        """The stoppages that ended a unit (the reviewed ones; UNREVIEWED_RESTART "unit": every one) and the end."""
        return [s for s in self.stops if s.get("unit", True)]

    def _game_over(self, after, last=None):
        """The end of the game (D2): after the GAME_UNITS-th check ball ("check_balls"), or at the world-time cap (D23,
        "time_cap"): more points wins; a level score (also 0 : 0) is a draw where the match's fixture allows one
        (self.draws, core 0.5.2: end_reason "draw", no winner, no coin), otherwise it goes to the seeded fair coin toss,
        the last resort (end_reason "coin_toss"); either way the record's level_score, which analyses and the screening
        count as a draw (the owner 2026-10-31)."""
        a, b = self.score["A"], self.score["B"]
        if a != b:
            return self._finish(after, winner="A" if a > b else "B", last=last)
        if self.draws:
            return self._finish("draw", winner=None, after=after, last=last)
        coin = "A" if self.stream("coin_toss").uniform() < 0.5 else "B"
        return self._finish("coin_toss", winner=coin, after=after, last=last)

    def _finish(self, how, winner, **info):
        self.release_all()
        self.done, self.winner, self.end_reason = True, winner, how
        self.units += 1
        info = {k: v for k, v in info.items() if v is not None}
        self.stops.append(dict(kind="end", how=how, winner=winner, score=dict(self.score), k=self.k, unit=True,
                               check_balls=self.played, **info))
        self.event("end", how=how, winner=winner, score=dict(self.score), check_balls=self.played,
                   **({"after": info["after"]} if "after" in info else {}))

    def resume(self):
        st = self.stopped
        self.stopped = None
        self._check_ball(st["restart"], st["kind"])

    # ------------------------------------------------------------------ digests and reports
    def state_sha(self):
        h = hashlib.sha256()
        for a in (
            self.d.qpos,
            self.d.qvel,
            self.d.act,
            np.array([self.d.time, self.k, self.n, self.score["A"], self.score["B"]]),
            self.hands.astype(float),
        ):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        for a in self.arbs:
            h.update(np.ascontiguousarray(a.memory(), dtype=np.float64).tobytes())
        return h.hexdigest()

    def acts_sha(self):
        return hashlib.sha256(json.dumps(self.acts, sort_keys=True, default=jdefault).encode()).hexdigest()

    def summary(self):
        return dict(
            score=dict(self.score),
            winner=self.winner,
            end_reason=self.end_reason,
            steps=self.k,
            check_balls=dict(played=self.played, of=GAME_UNITS, replays=self.replays, first=self.first),
            team_fouls=dict(self.team_fouls),
            penalty_points=dict(self.penalty_points),
            stops=self.stops,
            stats=self.stats,
            owners={r: self.arbs[i].events[-20:] for i, r in enumerate(self.robots)},
            self_collisions={r: self.rigs[i].self_collisions() for i, r in enumerate(self.robots)},
        )

    def walker_usage(self, i) -> dict:
        """Robot i's use of the walking service over the whole match (opencontrol.walker_usage on its owner logs of
        every placement: the arbiter's own log restarts at each reset): control steps with the legs per owner (walk:
        FALCON; plan: the player; hold: the body, a fallen robot), FALCON's share, used, the legs' owner switches."""
        log = SimpleNamespace(owner_log=self.owner_logs[i] + self.arbs[i].owner_log)
        log.switches = lambda: Arbiter.switches(log)
        return walker_usage(log)

    def saturation(self, i) -> dict:
        """Robot i's saturated targets over the whole match (OpenArbiter: a joints command's rows clipped at the
        ranges and speed limits, qd at the speed limits, tau at the effort): per kind, the control steps per joint."""
        arb = self.arbs[i]
        c = self.sat_total[i] + arb.sat_counts
        return {k: {arb.JOINTS[j]: int(row[j]) for j in np.flatnonzero(row)} for k, row in zip(SAT_KINDS, c)}

    def self_state(self, name):
        """What a robot knows about itself: its joints and IMU (the G1's LowState), its exact pose (D-localisation),
        its hands, who controls each joint group, the plan in force, the walking service (its command, whether it
        has the legs, its latest leg targets: computed in the shadow while the player has them) and the joints whose
        targets were saturated in the last world step. Nothing of the ball (but its own hold) or of other robots."""
        i = self.idx[name]
        d, rig, arb = self.d, self.rigs[i], self.arbs[i]
        qa = rig.fqadr
        quat = d.qpos[qa + 3 : qa + 7]
        w, x, y, z = quat
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        yaw = yaw_of(quat)
        R4 = lambda a: [round(float(v), 4) for v in a]  # noqa: E731
        R3 = lambda a: [round(float(v), 3) for v in a]  # noqa: E731
        f = self.fallen[name]
        Rp = d.xmat[rig.base_body].reshape(3, 3)
        plans = {g: dict(rows=len(p["Q"]), done=int(p["i"])) for g, p in arb.plans.items()}
        jq, jqd = arb.measured(d)  # the joint sensors' latest reading (SENSING; the exact state when off)
        return dict(
            robot=int(name[1]),
            pose=dict(
                x=round(float(d.qpos[qa]), 4),
                y=round(float(d.qpos[qa + 1]), 4),
                z=round(float(d.qpos[qa + 2]), 4),
                yaw=round(yaw, 4),
                quat=R4(quat),
            ),
            velocity=dict(
                linear=R3(d.qvel[rig.fvadr : rig.fvadr + 3]), angular_body=R3(d.qvel[rig.fvadr + 3 : rig.fvadr + 6])
            ),
            imu=dict(gravity=R4(-Rp[2, :]), roll=round(roll, 4), pitch=round(pitch, 4), yaw=round(yaw, 4)),
            joints=dict(
                q=R4(jq), dq=R3(jqd), tau=R3(d.actuator_force[arb.aid]), target=R4(arb.q_b)
            ),
            owners=dict(arb.owner),
            plans=plans,
            walk=dict(command=R3(arb.cmd), requested=R3(arb.cmd_req)),
            walker=dict(name=WALKER, active=arb.owner["legs"] == "walk", targets=R4(arb.walker_q)),
            saturated=sorted(self.sat_step[i], key=arb.JOINTS.index),
            palms=dict(left=R3(d.site_xpos[self.palm[i, 0]]), right=R3(d.site_xpos[self.palm[i, 1]])),
            pelvis_height=round(self.height(i), 4),
            fallen=f is not None,
            getup_in_s=None if f is None or self.rule_d else round(max(0.0, GETUP_S - (self.k - f) * CONTROL_DT), 2),
            has_ball=self.holder == name,
            ball_hand=None if self.holder != name else ("left", "right")[self.ball_hand],
            dribble=None if self.holder != name else self.hold_state,  # D19: held (may dribble), dribbling, ended
            hands=dict(left="closed" if self.hands[i, 0] else "open", right="closed" if self.hands[i, 1] else "open"),
            grip_events=len(self.grip_events[name]),
        )

    def referee(self, team):
        o = OTHER[team]
        lt = self.last_throw
        last = (
            None
            if not lt or lt["robot"][0] != team
            else {k: v for k, v in lt.items() if k not in ("robot", "k", "n")} | {"robot": int(lt["robot"][1])}
        )
        n = min(self.played, GAME_UNITS - 1)
        rest = self.schedule[n:]
        return dict(
            score=dict(us=self.score[team], them=self.score[o]),
            clock_s=round(self.clock(), 2),  # the live ball's time so far (informational: no bound, D2)
            shot_clock_s=round(self.shot_clock(), 2),
            live_in_s=round(max(0, self.live_k - self.k) * CONTROL_DT, 2),
            possession=None if self.possession is None else ("us" if self.possession == team else "them"),
            cleared=self.cleared if self.possession == team else None,
            check_ball=dict(  # D2: the game is GAME_UNITS check balls in turn; this one, and how many are left
                n=n + 1,
                of=GAME_UNITS,
                team="us" if self.schedule[n] == team else "them",
                replay=self.replaying,
                left=dict(us=rest.count(team), them=rest.count(o)),
            ),
            team_fouls=dict(us=self.team_fouls[team], them=self.team_fouls[o], penalty_from=TEAM_FOUL_PENALTY),
            last_release=last,
            reviews_left=max(0, MAX_REVIEWED_STOPS - self.reviewed),  # D23: later stoppages restart at once
            world_time_left_s=round(max(0, TIME_CAP_K - self.k) * CONTROL_DT, 2),  # D23: the match ends at 0
            done=self.done,
        )

    def truth(self):
        """Privileged state for tests and the skill evaluation (never in an observation)."""
        return dict(
            ball=self.ball_pos(),
            ball_v=self.ball_vel(),
            holder=self.holder,
            robots={
                r: dict(xy=self.xy(i), yaw=self.yaw(i), fallen=self.fallen[r] is not None)
                for i, r in enumerate(self.robots)
            },
        )
