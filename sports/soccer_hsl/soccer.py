"""Robot soccer world: N v N Booster T1 lower bodies (N = SOCCER_TEAM_SIZE: 2 or 5), one ball, a referee (RoboCup HSL
rules with the deviations of the README); the scripted coach (the single-player opponent team) is coach.py.

Everything that changes the world happens in World.advance() (one 20 ms control step = 10 physics steps of 2 ms) and
in World.command() (a robot's new command, applied at a control-step boundary). The referee's decisions (fouls, falls,
goals, restarts, the penalty shoot-out) and the scripted team are deterministic functions of the simulator state, so
the logged (step, robot, command) list replays the match bit-exactly in a fresh process (replay.py).

Coordinates: world frame of soccer_scene.py (team A attacks +x). A team's own frame is the world for A and the world
turned by 180 degrees about z for B; every team attacks +x in its own frame. Functions with `tf` take/return team
frame values.

Walking: the released Booster T1 lower-body walking policy (SaiResearch/booster_soccer_models, MIT; models/), the
earlier soccer tasks' controller: body-frame velocity command (vx, vy, wz) in [-1, 1] m/s, m/s, rad/s; 50 Hz policy,
PD torques at 500 Hz. The four robots' policies are evaluated together in one batch (same order every step).

Real limits (soccer-2v2-4; bodies/booster_t1/body.toml through bodies/servo.py Actuators and WalkCommand, the robot
library's one limit path; sport.toml [legs] body): the leg motors' torques are the
Booster URDF's (45 / 30 / 30 / 60 / 24 / 15 N m; the sai-mujoco model's ctrlrange is higher and not used), a torque
that drives a joint in its direction of motion is limited by a linear torque-speed envelope (full torque up to 64 % of
the URDF joint speed, none at it), each motor's torque limit folds back to its rated (continuous) torque, 60 % of the
URDF torque, when its I^2 t thermal state is used up (the peak from a cold motor lasts about 5 s), and a robot's 12 leg
motors share a 1 kW bus (soccer-2v2-10; all ESTIMATES of bodies/booster_t1 [motors]), and the walking command a policy sees moves toward the requested one by at
most 2 m/s^2, 2 m/s^2, 4 rad/s^2 (ESTIMATE, the G1 joystick's). The feet meet the turf with a near-rigid contact
(soccer-2v2-11, soccer_scene.FLOOR_SOLREF: no creep inside the friction cone).

Kick (style "swing", the default): the right leg's model-based swing kick (swing_kick.py): once the walking controller
has stopped the robot and the ball is (nearly) still (else the kick is called off after 1 s), the legs leave the
policy (stance, weight onto the left foot, wind-up, a minimum-jerk swing through the ball as it lies when the kick
starts, along the heading turned by `aim` with the foot turned to it, retract, lower, a joint-space return to the
policy's standing targets, a stability check), then the policy takes the legs again and steps in place for 0.6 s;
`power` in [0, 1] sets the swing's nominal peak foot speed 0.8 + 3.2 power m/s. Style "push": the earlier tasks'
toe-poke (stand 0.5 s, restart the gait clock, run straight at
v = 0.6 + 0.4 power holding the heading until a foot is past the ball's centre, at most twice the nominal 1.32 m run,
stand 0.5 s).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import deque

import numpy as np

import mujoco
import soccer_scene as SC
import step_kick as STK
import swing_kick as SK
from soccer_scene import BALL_R, CENTER_R, GOAL_H, GOAL_W, HALF_L, HALF_W, PEN_MARK, ROBOTS
from soccer_scene import (BOARDS, GOAL_AREA, GOAL_D, PEN_AREA, PLAY_X, PLAY_Y, TEAM_SIZE)

HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(HERE)               # sim/ in a task (bodies/ next to sport/); sports/ in a checkout
sys.path.insert(0, _ROOT if os.path.isdir(os.path.join(_ROOT, "bodies")) else os.path.dirname(_ROOT))
from bodies import servo as SV  # noqa: E402
import tomllib  # noqa: E402

T1 = tomllib.loads(open(os.path.join(os.path.dirname(SV.__file__), "booster_t1", "body.toml"), "rb").read().decode())
# soccer-rc-7 (world soccer-rc-6, Chi 2026-10-25): the T1's leg torques are Booster's newer published ones (body.toml
# [limits.leg_published] / [motors_published]: booster_assets T1_23dof + booster_train: hip pitch E8112 98.8, hip roll /
# yaw E6408 68, knee E8116 130.5, the parallel ankle as series joints 73.1 / 17.2 N m; HSL 2026 team specs agree)
# instead of booster_gym's URDF (45 / 30 / 30 / 60 / 24 / 15, up to soccer-rc-6a); speeds and the curve's shape (an
# estimate) unchanged. SOCCER_T1_TORQUE=booster_gym gives the older table (screening comparisons only).
T1_TORQUE = os.environ.get("SOCCER_T1_TORQUE", "published")
if T1_TORQUE == "published":
    T1["limits"]["leg"]["torque_nm"] = list(T1["limits"]["leg_published"]["torque_nm"])
    for _k, _v in T1["motors_published"].items():
        T1["motors"][_k].update(_v)
LEG_KEYS = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"] * 2   # JOINT_NAMES' motors
MODELS_DIR = os.environ.get("RCB_SOCCER_MODELS", os.path.join(HERE, "models"))
PHYS_DT, SUB = 0.002, 10
CONTROL_DT = PHYS_DT * SUB                  # 20 ms: one control step = one walking-policy tick
TEAMS = ("A", "B")
OTHER = {"A": "B", "B": "A"}
TEAM_ROBOTS = {t: tuple(r for r in ROBOTS if r[0] == t) for t in "AB"}
N = TEAM_SIZE
REVISION = "soccer-rc-7"                    # soccer-rc-7 (Chi 2026-10-26): the ball rolls at 0.30 m/s^2 (ROLL_DECEL), the
                                            # in-walk kick at a target ball speed (kick_speed), its direction scatter
                                            # (KICK_AIM_SD); soccer-rc-6 (Chi 2026-10-25): the learned in-walk kick by default (KICK_RL),
                                            # the T1's published leg torques (T1_TORQUE); RoboCup HSL Rule Book 2026 v1.1.1, Large division, M-Field (any team size;
                                            # 3 v 3 = the official formats); up to soccer-2v2-11 the compact 2 v 2 rules
GOALKEEPER = 1 if N >= 3 else None           # HSL Law 3: at most one designated goalkeeper (robot 1; 5 v 5)
JOINT_NAMES = ["Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw", "Left_Knee_Pitch", "Left_Ankle_Pitch",
               "Left_Ankle_Roll", "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw", "Right_Knee_Pitch",
               "Right_Ankle_Pitch", "Right_Ankle_Roll"]

# ---- match format (README "Rules") ---------------------------------------------------------------------------------
HALF_S = float(os.environ.get("SOCCER_HALF_S", "600"))   # HSL Law 7.2: two halves of 10 minutes (soccer-rc-1; 5 up to
                                                         # soccer-2v2-11, 2.5 up to -4)
MERCY_DIFF = 10                             # HSL Law 7 mercy rule
KICKOFF_FREE_S = 10.0                       # HSL Law 8.1: the ball is in play after 10 s at the latest
BALL_STOP_EXT_S = 3.0                       # HSL Law 7 ball stop rule: a period runs on at most 3 s while the ball moves
# HSL Law 7.6 Allowance for time lost ("wasting time", "any other cause"; the head referee's, "always expressed in whole
# minutes", added "immediately after an incident" in exceptional circumstances): ours is automatic for global game stuck
# (world soccer-rc-5, D4): each call adds the time nobody played the ball (GLOBAL_STUCK_S) and the dropped ball's ready
# and set (READY_S + SET_S; the clock runs, Law 7.5) to the period's time lost (either kind: nobody within
# GLOBAL_STUCK_NEAR_M, or the ball still for STILL_STUCK_S whoever is near); the period lasts HALF_S plus that total
# rounded up to whole minutes, from the call on, at most ALLOWANCE_MAX_S a period (the match stays finite: sport.toml
# [termination]). Without it a leading team gained the clock by keeping every robot off a still ball
# (ADHOC-20261023T202822-eeb89a: 3 calls, about 3 x 77 s of the second half, E31)
ALLOWANCE_ROUND_S, ALLOWANCE_MAX_S = 60.0, 300.0
FALL_Z = 0.40                               # imu height below which a robot has fallen
GETUP_S = 3.0                               # a fallen robot is stood up where it lies after 3 s
PENALTY_S, PENALTY_INC_S = 45.0, 10.0       # HSL Law 12.2 standard removal penalty: 45 s + 10 s per counted team offense
INPLACE_S = 15.0                            # HSL Law 12.1 in-place penalty (motion in set)
READY_S, PK_READY_S, SET_S = 45.0, 30.0, 2.0   # HSL Law 7.1 ready 45 s (Law 14.1: 30 s before a penalty kick); the set
                                            # state until the whistle (the referee's choice in HSL; here 2 s)
SET_SETTLE_S, SET_MOVE_M = 1.0, 0.10        # motion in set: a robot that moves more than 0.1 m after the first second of set
REENTRY_GRACE_S = 20.0                      # a robot back from a removal penalty this recently is not illegally positioned
PK_TIME_S = 60.0                            # HSL Law 14.1 penalty kick time limit
HOLD_R, HOLD_S = 0.16, 5.0                  # ball holding: ball centre within 0.16 m of a standing robot's trunk, 5 s
HOLD_KEEPER_S = 10.0                        # HSL Law 12: the goalkeeper in its own penalty area may hold 10 s
FOOT_TOL_M = 0.15                           # a robot's feet reach about 0.15 m beyond its trunk (D5: the referee's allowance;
                                            # the goalkeeper's 10 s apply with a foot in its penalty area, world soccer-rc-4)
PUSH_WINDOW_S, PUSH_MIN_V, PUSH_LONG_S = 0.5, 0.15, 5.0
PUSH_GAP_S, PUSH_DISPLACE_M = 0.5, 0.6     # one contact survives gaps <= 0.5 s; pushing an opponent 0.6 m back is pushing
# HSL Law 8.3 game stuck with the GameController autoreferee's numbers (world soccer-rc-3; game_controller_autoreferee
# check_game_stuck): local = the ball moved at most 0.1 m in 10 s while a robot is within 0.5 m of it, measured from
# the robot's edge (its trunk centre within ROBOT_R + 0.5 m): the nearest is removed (not counted); global = no robot
# within 1 m of the ball (from its edge) for 30 s: dropped ball. Up to soccer-rc-2: 0.3 m, 1.0 m from the trunk centre
# (15 s in soccer-2v2-4..11 for the 5 s swing kick)
LOCAL_STUCK_S, LOCAL_STUCK_M, GLOBAL_STUCK_S = 10.0, 0.1, 30.0
LOCAL_STUCK_NEAR_M, GLOBAL_STUCK_NEAR_M = 0.5, 1.0          # from the robot's edge (the autoreferee's distances)
# world soccer-rc-4 (D5, E32): local game stuck's 10 s are 10 s of a still ball WITH a robot in proximity (Law 8.3.1:
# "the ball has not moved significantly for 10 s while robots are in proximity to the ball"); with nobody within
# LOCAL_STUCK_NEAR_M for more than LOCAL_STUCK_GAP_S the count starts again. The autoreferee times the ball's stillness
# alone: a ball left still for 10 s removed any robot the moment it came within 0.5 m, and the next one 10 s later
# (ADHOC-20261024T024609-b75bfe: all three of a team at once, an empty-net goal; a Persistent run: 12 removals of both
# teams in turn at one ball over 290 s)
LOCAL_STUCK_GAP_S = 1.0
# ... and a ball that has not moved LOCAL_STUCK_M in STILL_STUCK_S of play is a global game stuck (dropped ball) whoever is
# near it (our reading of Law 8.3 "play has stalled and intervention is required"; HL 2025 Law 8, virtual competition:
# a dropped ball when "the ball has moved less than 5 centimeters in the last 2 minutes of play"): without it robots
# waiting 0.5-1 m from a ball that nobody plays stop both the local and the global count (a stall of 357 s in the
# screening) and the carousel at one ball is at most two removals long
STILL_STUCK_S = GLOBAL_STUCK_S
ROBOT_R = 0.20                              # the autoreferee's PlayerPose radius: a robot's approximate radius at ground
                                            # level standing upright (ESTIMATE for the T1: the circle round its standing
                                            # footprint, feet 0.22 m long, outer edges about 0.32 m apart)
# Clear Ball (HSL Law 12.5 ball holding: a ball stuck between a robot's legs is not ball holding, the referee calls
# "Clear Ball"; the autoreferee's clear_ball): the ball touching a robot (contacts within 0.2 s) with its centre within
# ROBOT_R of the robot's trunk for 1 s is placed 0.1 m in front of the robot's edge (ROBOT_R + BALL_R + 0.1 m ahead of
# the trunk along its heading, kept on the field), no penalty
CLEAR_BALL_S, CLEAR_BALL_M, TOUCH_DEBOUNCE_S = 1.0, 0.1, 0.2
# Untangling (HSL Law 12.8): two opponents locked together (in contact with each other, or both touching the ball wedged
# between them) for 3 s with neither trunk nor the ball moving more than 0.1 m are separated: each moved straight away
# from the ball to at least 0.5 m from it (from its edge; and 2 ROBOT_R + 0.2 m from each other), heading unchanged, no
# penalty (Law 12.8 leaves "entangled" to the referee; this is our reading, D5)
UNTANGLE_S, UNTANGLE_MOVE_M, UNTANGLE_BALL_M = 3.0, 0.1, 0.5
PEN_AREA_X, PEN_AREA_Y = HALF_L - PEN_AREA[0], PEN_AREA[1] / 2   # the penalty area (team frame: x < -PEN_AREA_X,
                                            # |y| < PEN_AREA_Y; the goal included)
GOAL_AREA_X, GOAL_AREA_Y = HALF_L - GOAL_AREA[0], GOAL_AREA[1] / 2
MAX_IN_AREA = 1 if N == 2 else 3            # illegal defence: 2 v 2 at most one robot in the own penalty area; 5 v 5
                                            # (HSL Law 12 illegal positioning) at most three in the own goal area
FREE_KICK_S = 45.0                          # HSL Law 13: a free kick's ball is in play after 45 s at the latest
FK_LEAVE_S = 5.0                            # an opponent inside the avoidance region has this long to leave it
FK_GRACE_M = 0.2                            # an opponent is penalized only when clearly inside the avoidance radius
GOAL_STUCK_S = 5.0                          # HSL Law 12 leaving the field: in the goal (net, posts) more than 5 s
BOARD_ZONE_M, BOARD_STUCK_S, BOARD_MOVE_M = 0.3, 3.0, 1.0   # a ball resting at a board is moved 1 m inwards
CROWD_S = 5.0                               # illegal defence: both robots of a team in their own penalty area > 5 s
PSO_KICKS, PSO_SD_ROUNDS, PSO_TIME_S = 3, 3, 60.0   # HSL Law 14.2 (20 s up to soccer-2v2-11)
KEEPER_LINE_M = 0.30                        # a penalty-kick goalkeeper keeps its trunk within this of its goal line
PSO_CATEGORIES = ["goal", "saved", "post", "wide", "other", "no_kick"]    # HSL Law 14 sudden death ranking
PSO_AIM_Y = 0.9                             # the scripted shoot-out striker aims at a corner (y = +-0.9 on the line)
STAGE_M = 0.30                              # the scripted kicker lines up this far behind its kick spot first
CONTEST_M = 1.5                             # an opponent this near the ball: the scripted striker pushes (style push)
SHOT_AIM_Y = 0.8                            # the scripted striker's shots: at y = +-0.8 on the goal line
# the kick skill (README "Kick"): style "swing" (default, swing_kick.py) or "push" (the earlier toe-poke)
SWING = dict(speed_min=0.8, speed_max=4.0,  # nominal peak foot speed of the swing: speed_min + (max - min) power (m/s)
             aim_max=0.6,                   # aim: the kick's direction relative to the heading (soccer-2v2-7; 0.2 before):
             aim_in_max=0.3,                # up to 0.6 rad away from the support foot's side (right foot: to the right),
                                            # up to 0.3 rad across it (the step-2 drill: wider inward kicks fall on landing)
             at_t_max=6.0,                  # the timed kick (`at`): the strike at most 6 s after the command
             z_off=0.0, gap=0.03,           # strike point: the ball's centre height, 3 cm behind its surface
             ready_v=0.06, ready_w=9.0, ready_max_s=1.0,   # the kick starts when the robot has stopped and the
             ball_still_v=0.15, cancel_late=True,          # ball rolls slower than 0.15 m/s; else called off at 1 s
             recover_s=0.6)                 # after the hand-back the policy steps in place this long
# the in-walk kick (style "step"). soccer-rc-7 (Chi 2026-10-25): the learned kick of rl_kick.py (rl/kick/<version>/
# kick.npz; review doc rlkick) plays it by default: inside the capture zone (the ball at most 1 m ahead, 0.35 m off the
# kicking foot's line) it steers the approach and strikes; outside it the robot walks on as commanded and the kick is
# called off. SOCCER_KICK_RL=<version> picks the weights (v2: the published torques, the default; v1: trained on
# booster_gym's torques, a comparison), SOCCER_KICK_RL=off the scripted kick of step_kick.py, which then steers its
# approach and kicks with either foot (the tactics study's prototype, SOCCER_KICK_PROTO=track,auto, the default
# fallback; SOCCER_KICK_PROTO=off the soccer-rc-6a kick)
KICK_RL = os.environ.get("SOCCER_KICK_RL", "v3")
KICK_RL = "" if KICK_RL == "off" else KICK_RL
KICK_PROTO = {}
for _f in filter(None, os.environ.get("SOCCER_KICK_PROTO", "track,auto").replace("off", "").split(",")):
    KICK_PROTO.update({"track": dict(track=True), "auto": dict(auto_foot=True),
                       "quick": dict(n_wind=5, n_retract=6)}[_f])
if KICK_PROTO.get("track") and T1_TORQUE == "published":   # the fallback on the published torques: aimed kicks (aim
    KICK_PROTO["vel_frac"] = 0.7                             # -0.6) reached 1.03 x the URDF speed at 0.8 (rlkick)
if os.environ.get("SOCCER_KICK_PARAMS"):                 # screening sweeps: step_kick.PARAMS overrides (JSON)
    KICK_PROTO.update(json.loads(os.environ["SOCCER_KICK_PARAMS"]))
# the in-walk kick (style "step", step_kick.py; soccer-2v2-8): aim limits as the swing kick's; the walking command
# while it waits for the kicking foot's swing when the robot was not walking
STEP = dict(aim_max=0.6, aim_in_max=0.3, v_default=(0.3, 0.0, 0.0),
            line_m=0.16, stage_m=0.7, lat_tol=0.05, yaw_tol=0.15, approach_v=0.5,   # the scripted players' use of it
            strike_s=1.0,                   # (the reference's pass timing: about this long from command to contact)
            recover_s=0.6)                  # after the kick the policy steps to a stop (zero command) this long
STEP_DOC = ("approach: the walking policy walks on with the command's v until the kicking foot lifts off with the ball "
            "in reach (at most 2 s, else kick_cancelled); wind-up (0.08 s, the walking policy keeps the support leg "
            "and balance); swing through the ball (about 0.1-0.2 s); the foot back to a short step (0.08 s); the policy "
            "puts it down and steps to a stop (0.6 s); the kicking leg's joints stay within their speed limits; contact "
            "typically 0.5-1.5 s after the command")
STEP_DOC_PROTO = ("approach: the walking policy walks on with the command's v; once the ball is inside the kick's capture "
                  "zone (at most 1 m ahead of the trunk, at most 0.35 m off a kicking foot's line) the kick steers the "
                  "walk onto it (sideways onto the foot's line, slower in the last half metre) and the first lift-off of "
                  "either foot that finds the ball in reach (0.16-0.40 m ahead of the support foot, 0.08 m of the foot's "
                  "line) swings through it; a ball outside the zone is not chased; at most 2 s, else kick_cancelled; "
                  "the policy then steps to a stop (0.6 s)")
STEP_DOC_RL = ("the robot walks on with the command's v until the ball is inside the kick's capture zone: its centre at "
               "most 1 m ahead of the trunk and at most 0.35 m off the kicking foot's line (about 0.16 m right of the "
               "trunk for the right foot, mirrored for the left; foot = the preferred foot, either may strike); there "
               "the skill aligns itself and kicks (a learned in-walk kick on top of the walking policy: it steers the "
               "walk and moves the legs within the motors' limits); contact typically 0.8-1.5 s after the command, the "
               "ball off at the target speed (speed 0.5-3.5 m/s for a pass, or the strong kick of about 5.5 m/s; from "
               "power: 0.5 + 3 power m/s, power 1 the strong kick), its direction scattered by about 7 deg (sd, the real "
               "robot's); 0.4 s after the strike the walking "
               "policy, still corrected by the kick, steps to a stop (0.6 s). "
               "A ball outside the zone is not chased: walk there yourself; no ball in the zone within 2 s, or no "
               "strike within 2 s once it is: kick_cancelled")
if KICK_RL:
    STEP_DOC = STEP_DOC_RL
elif KICK_PROTO.get("track"):
    STEP_DOC = STEP_DOC_PROTO
# the in-walk kick's ball speed (soccer-rc-8, Chi 2026-10-26, review doc t1kickreal): a pass at a continuous target
# speed off the foot, 0.5-3.5 m/s (B-Human's T1 kick network: kickVelocityRange 500-3400 mm/s), or the strong kick
# (about 5.5 m/s; B-Human rlKickStrong 5.4 m/s). The command's `speed` (m/s; above 3.5: the strong kick); else from `power`:
# 0.5 + 3 power m/s, power 1 = the strong kick. KICK_AIM_SD: the execution scatter of the kick's direction (rad, sd;
# real T1 kicks: direction cosine 0.94-0.99, UT Austin Villa ICRA 2026; off by 10 deg misses, Tsinghua 2026): 7 deg.
KICK_SPEED = dict(min=0.5, max=3.5, strong=5.5)
KICK_AIM_SD = math.radians(float(os.environ.get("SOCCER_KICK_AIM_SD_DEG", "7.0")))


def kick_speed(cmd):
    """the in-walk kick's target ball speed (m/s) from a kick command (speed / strong / power)"""
    if cmd.get("strong"):
        return KICK_SPEED["strong"]
    if cmd.get("speed") is not None:                     # above the passes' range: the strong kick
        v = float(cmd["speed"])
        return KICK_SPEED["strong"] if v > KICK_SPEED["max"] + 1e-9 else max(v, KICK_SPEED["min"])
    p = float(np.clip(cmd.get("power", 1.0), 0.0, 1.0))
    return KICK_SPEED["strong"] if p >= 0.999 else KICK_SPEED["min"] + (KICK_SPEED["max"] - KICK_SPEED["min"]) * p


SWING_ZONE = dict(ahead=(0.26, 0.38), right=(0.02, 0.10))   # where the ball should lie for a swing (robot frame)
SWING_NOMINAL_S = 0.01 * sum(v for k, v in SK.PARAMS.items() if k.startswith("n_")) + 0.2   # + the swing
# where the ball's centre should lie (robot frame: ahead, left) for a swing at a given aim (step-2 drill, right foot;
# the left foot mirrored): the swing's line moves outward with the aim (soccer-2v2-7)
SWING_ZONE_AIM = ((-0.6, 0.294, -0.258), (-0.5, 0.306, -0.233), (-0.4, 0.314, -0.207), (-0.3, 0.320, -0.181),
                  (-0.2, 0.324, -0.153), (-0.1, 0.324, -0.126), (0.0, 0.322, -0.099), (0.1, 0.317, -0.072),
                  (0.2, 0.310, -0.046), (0.3, 0.300, -0.020))


def swing_zone(aim, foot="right"):
    """the ball's ideal place (ahead, left of the trunk, m) for a swing kick at `aim` with `foot`"""
    a = float(aim) if foot == "right" else -float(aim)
    xs = [r[0] for r in SWING_ZONE_AIM]
    x = float(np.interp(a, xs, [r[1] for r in SWING_ZONE_AIM]))
    y = float(np.interp(a, xs, [r[2] for r in SWING_ZONE_AIM]))
    return x, (y if foot == "right" else -y)


KICKOFF_SPOT = (0.32, 0.06)                 # the kick-off robot: the ball this far ahead and to its right
SWING_DOC = ("ready: the walking controller stops the robot (at most 0.6 s); stance on both feet (0.4 s, longer until the "
             "feet are still, at most +0.6 s); weight onto the left foot (1.1 s) and balance (0.3 s); lift the right foot "
             "and wind back (0.3 s); swing through the ball (0.1-0.4 s: the ball is hit 2.4-2.9 s after the command); "
             "follow through, retract and lower the foot (0.8 s); back to the walking controller's standing pose on both "
             "feet (0.4 s) and a stability check (0.1-0.4 s); 0.6 s of recovery steps in place; about 4.7-5.6 s in all")
KICK = dict(stand_s=0.5, run_m=1.32, after_s=0.5, run_max_factor=2.0, through_m=0.0)       # the push
STRIKE_ZONE = dict(ahead=(0.90, 1.05), right=(0.10, 0.20))   # where the ball should lie for a push (robot frame)
CMD_LIMITS = dict(vx=1.0, vy=1.0, wz=1.0)
# The joint level (pilot, soccer-joint): a robot under joint control takes rows of 12 leg joint targets (JOINT_NAMES'
# order) instead of the walking policy's; each row is limited (at most the URDF speed x 20 ms from the row before,
# inside the joint ranges, a non-finite value keeps the previous one), then the same PD (Booster's deployment gains,
# the walking policy's) and the same motors (bodies/servo.py Actuators). After every placement (kick-off, restart,
# get-up, back from a penalty) the referee holds the trunk where it put it for PLACE_HOLD_S while the rows already act
# (an assistant referee steadying the robot; the user's decision 3 of 2026-10-13); on the bench a robot stays held.
PLACE_HOLD_S = 1.0                          # (not HOLD_S: that is the ball-holding rule's 5 s)
TRAJ_MAX = 50                               # rows in one plan (1 s)
ROW_STEP = np.tile(np.asarray(T1["limits"]["leg"]["speed_rad_s"], float), 2) * CONTROL_DT
ROLL_DECEL = float(os.environ.get("SOCCER_ROLL_DECEL", "0.30"))
# the ball's rolling deceleration on the turf (m/s^2; a world parameter, SOCCER_ROLL_DECEL for screening). soccer-rc-8
# (Chi 2026-10-26, review doc t1kickreal): 0.30, B-Human's ball model for the T1 / K1 fields of HSL 2026
# (BHumanCodeRelease coderelease2026 Config/Locations/Default/T1/ballSpecification.cfg: friction -0.3 m/s^2): the
# RoboCup carpet is short and smooth; up to soccer-rc-7 0.52, the low end of the FIFA turf roll test (a ball off a 1 m
# ramp, about 3.2 m/s, rolls 4-10 m: 0.51-1.28 m/s^2). A kicked ball first skids (the turf's friction, mu 1.0, spins
# it up in about 0.1 s) and rolls on at about 0.55 of its speed off the foot (a thin shell: 0.6 in theory); then this
# constant deceleration. A ball off the foot at 3.5 m/s rolls about 6.5 m, the strong kick (5.5 m/s) about 15 m.

SEED = int(os.environ.get("SOCCER_SEED", os.environ.get("MATCH_SEED", "1")))
FIRST_KICKOFF = os.environ.get("FIRST_KICKOFF", "A")
LEVEL = int(os.environ.get("MATCH_LEVEL", "0") or 0)       # 0: no scripted team (duel / team formats)


def in_own_area(p, margin=0.0):
    """A team-frame point inside that team's own penalty area (or its goal)."""
    return p[0] < -(PEN_AREA_X - margin) and abs(p[1]) < PEN_AREA_Y + margin


def in_own_goal_area(p, margin=0.0):
    """A team-frame point inside that team's own goal area (or its goal)."""
    return p[0] < -(GOAL_AREA_X - margin) and abs(p[1]) < GOAL_AREA_Y + margin


def in_goal(p):
    """A world point behind a goal line between the posts (inside a goal)."""
    return abs(p[0]) > HALF_L and abs(p[1]) < GOAL_W / 2 + 0.05


def off_carpet(p):
    """A robot's trunk (world xy) off the area robots may stand on: beyond the border strip (5 v 5) or over a board
    (2 v 2), not counting the goals."""
    if in_goal(p):
        return abs(p[0]) > HALF_L + GOAL_D + 0.3
    return abs(p[0]) > PLAY_X + 0.1 or abs(p[1]) > PLAY_Y + 0.1



def _in_hull(pts, q):
    """q inside the convex hull of 2-D points (Andrew's monotone chain)."""
    P = sorted(set(map(tuple, np.round(pts, 6))))
    if len(P) < 3:
        return False

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    H = lo[:-1] + hi[:-1]
    return all(cross(H[i], H[(i + 1) % len(H)], q) >= 0 for i in range(len(H)))

def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def yaw_of(q) -> float:
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def to_team(team, xy):
    """World -> team frame (positions; for velocities use the same, it is a rotation)."""
    xy = np.asarray(xy, float)
    return xy if team == "A" else -xy


from_team = to_team                                  # the 180 degree turn is its own inverse


def yaw_to_team(team, yaw):
    return float(yaw) if team == "A" else float(_wrap(yaw + np.pi))


def jdefault(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


# ---------------------------------------------------------------------------------------------- walking policy
class Policy:
    """The released Booster T1 lower-body walking policy, for all robots in one batch."""

    def __init__(self, n=len(ROBOTS), models_dir=MODELS_DIR):
        import torch
        import yaml
        torch.set_num_threads(1)
        self.torch = torch
        c = self.cfg = yaml.safe_load(open(os.path.join(models_dir, "config", "lower_t1.yaml")))
        self.model = torch.jit.load(os.path.join(models_dir, "robot", "lower_t1_control.pt"))
        self.model.eval()
        dja = c["init_state"]["default_joint_angles"]
        self.default = np.array([next((v for k, v in dja.items() if k in nm), dja["default"]) for nm in JOINT_NAMES],
                                dtype=np.float32)
        st, dp = c["control"]["stiffness"], c["control"]["damping"]
        self.kp = np.array([next(v for k, v in st.items() if k in nm) for nm in JOINT_NAMES], dtype=np.float32)
        self.kd = np.array([next(v for k, v in dp.items() if k in nm) for nm in JOINT_NAMES], dtype=np.float32)
        self.nrm = c["normalization"]
        self.gait_f = float(np.average(c["commands"]["gait_frequency"]))
        self.n = n
        self.actions = np.zeros((n, 12), np.float32)
        self.gait = np.zeros(n)                      # gait phase in [0, 1)
        self.freq = np.zeros(n)

    def get(self, i):
        return (self.actions[i].copy(), float(self.gait[i]), float(self.freq[i]))

    def set(self, i, s):
        self.actions[i] = s[0]; self.gait[i] = s[1]; self.freq[i] = s[2]

    @staticmethod
    def _rot_inv(q_xyzw, v):
        qw, qv = q_xyzw[-1], q_xyzw[:3]
        return v * (2.0 * qw ** 2 - 1.0) - np.cross(qv, v) * (qw * 2.0) + qv * (np.dot(qv, v) * 2.0)

    def infer(self, cmds, dof_pos, dof_vel, quats_xyzw, gyros, gait_on=None):
        """One policy tick for all robots: cmds (n, 3); gait_on (n,): step in place even at a zero command (the
        recovery steps after a kick); returns nothing (actions updated)."""
        nrm = self.nrm
        obs = np.zeros((self.n, 47), np.float32)
        for i in range(self.n):
            vx, vy, wz = (float(x) for x in cmds[i])
            on = gait_on is not None and gait_on[i]
            self.freq[i] = 0.0 if (vx == 0 and vy == 0 and wz == 0 and not on) else self.gait_f
            obs[i, 0:3] = self._rot_inv(quats_xyzw[i], np.array([0.0, 0.0, -1.0])) * nrm["gravity"]
            obs[i, 3:6] = gyros[i] * nrm["ang_vel"]
            obs[i, 6], obs[i, 7], obs[i, 8] = vx * nrm["lin_vel"], vy * nrm["lin_vel"], wz * nrm["ang_vel"]
            on = self.freq[i] > 1e-8
            obs[i, 9] = np.cos(2 * np.pi * self.gait[i]) * on
            obs[i, 10] = np.sin(2 * np.pi * self.gait[i]) * on
            obs[i, 11:23] = (dof_pos[i] - self.default) * nrm["dof_pos"]
            obs[i, 23:35] = dof_vel[i] * nrm["dof_vel"]
            obs[i, 35:47] = self.actions[i]
        with self.torch.no_grad():
            a = self.model(self.torch.from_numpy(obs)).numpy()
        self.actions[:] = np.clip(a, -nrm["clip_actions"], nrm["clip_actions"])

    def targets(self):
        return self.default[None, :] + self.cfg["control"]["action_scale"] * self.actions

    def advance_gait(self):
        self.gait = np.fmod(self.gait + PHYS_DT * self.freq, 1.0)


class Robot:
    """Index helpers of one T1 in the scene."""

    def __init__(self, m, name, idx):
        self.name, self.idx, self.team = name, idx, name[0]
        self.num = int(name[1:])
        p = name + ":"
        self.jq = np.array([m.jnt_qposadr[m.joint(p + n).id] for n in JOINT_NAMES])
        self.jv = np.array([m.jnt_dofadr[m.joint(p + n).id] for n in JOINT_NAMES])
        self.act = np.array([m.actuator(p + n).id for n in JOINT_NAMES])
        self.tau = np.tile(np.asarray(T1["limits"]["leg"]["torque_nm"], float), 2)   # the real motors' torques
        root = m.joint(p + "root")
        self.rq, self.rv = int(m.jnt_qposadr[root.id]), int(m.jnt_dofadr[root.id])
        s = lambda n: int(m.sensor_adr[m.sensor(p + n).id])  # noqa: E731
        self.s_quat, self.s_gyro, self.s_acc = s("torso_quat"), s("torso_gyro"), s("accelerometer")
        self.imu = m.site(p + "imu").id
        bodies = {i for i in range(m.nbody) if m.body(i).name.startswith(p)}
        self.gset = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies and m.geom_contype[g]}
        self.gsorted = sorted(self.gset)
        self.cam = m.camera(p + "egocentric").id
        self.feet = (m.site(p + "left_foot").id, m.site(p + "right_foot").id)

    def xy(self, d):
        return d.qpos[self.rq:self.rq + 2].copy()

    def yaw(self, d):
        return yaw_of(d.sensordata[self.s_quat:self.s_quat + 4])

    def vel(self, d):
        return d.qvel[self.rv:self.rv + 2].copy()

    def height(self, d):
        return float(d.site_xpos[self.imu][2])


# ---------------------------------------------------------------------------------------------- the world
class World:
    def __init__(self, level=LEVEL, seed=SEED, first_kickoff=FIRST_KICKOFF, scripted=None, joint=()):
        """scripted: {team: Coach level} for teams the world itself plays (the single-player opponent); joint: the
        robots under joint control (the joint level; the others are on the walking policy)."""
        self.m = SC.build_model()
        self.d = mujoco.MjData(self.m)
        m, d = self.m, self.d
        self.seed, self.first_kickoff = int(seed), first_kickoff
        self.rob = {r: Robot(m, r, i) for i, r in enumerate(ROBOTS)}
        self.joint = tuple(r for r in ROBOTS if r in set(joint) or r[0] in set(joint))
        self.pol = Policy(len(ROBOTS))
        bj = m.joint("ball")
        self._bq, self._bv = int(m.jnt_qposadr[bj.id]), int(m.jnt_dofadr[bj.id])
        self._bg = m.geom("ball").id
        self._bb = int(m.geom_bodyid[self._bg])
        bm = float(m.body_mass[self._bb])
        self._rr_force = bm * ROLL_DECEL * (1.0 + float(m.body_inertia[self._bb][0]) / (bm * BALL_R ** 2))
        self._post = {m.geom(n).id: n for n in (f"post_{t}_{s}" for t in "AB" for s in "LR")}
        self._post.update({m.geom(f"bar_{t}").id: f"bar_{t}" for t in "AB"})
        self._goal_geoms = set(self._post) | {g for g in range(m.ngeom) if m.geom(g).name.startswith("netc_")}
        self._geom_robot = {}
        for r in self.rob.values():
            for g in r.gset:
                self._geom_robot[g] = r.name
        self.scripted = dict(scripted or {})
        # {team: level} or {team: (level, style)} (style: the 5 v 5 team plan of the feasibility study)
        if self.scripted:                               # the scripted team: coach.py (private_official), imported
            import coach as _coach                      # only here, so the world builds without it (practice)
            self.coaches = {t: (_coach.Coach(t, *lv) if isinstance(lv, (tuple, list)) else _coach.make_coach(t, lv))
                            for t, lv in self.scripted.items()}
        else:
            self.coaches = {}
        for t, c in self.coaches.items():               # a joint-level opponent: its team under joint control
            if getattr(c, "joint", False):
                self.joint = tuple(r for r in ROBOTS if r in self.joint or r[0] == t)
        rs = list(self.rob.values())                       # the legs of all robots as (4, 12) index arrays
        self._jq = np.array([r.jq for r in rs])
        self._jv = np.array([r.jv for r in rs])
        self._act = np.array([r.act for r in rs])
        # the legs' output stage, all four robots (bodies/servo.py: the motors' torque-speed curves of booster_t1
        # [motors] and the torque limit; the only writer of the legs' actuators) and each robot's walking command
        self.motors = SV.Actuators(m, self._act.reshape(-1), self._jv.reshape(-1),
                                   np.concatenate([r.tau for r in rs]), PHYS_DT,
                                   **SV.motor_model(T1, LEG_KEYS * len(rs),
                                                    groups=[np.arange(12) + 12 * i for i in range(len(rs))]))
        if T1_TORQUE == "published":                       # the model's actuator ranges carry the old torques
            for r in rs:
                m.actuator_ctrlrange[r.act, 0], m.actuator_ctrlrange[r.act, 1] = -r.tau, r.tau
        self.cmd_lim = {r: SV.WalkCommand(T1["limits"]["walk"], CONTROL_DT) for r in ROBOTS}
        self._kin = mujoco.MjData(m)                       # the swing kick's kinematics (never the world's data)
        self._jlo = {r: m.jnt_range[[m.joint(r + ":" + n).id for n in JOINT_NAMES], 0].copy() for r in ROBOTS}
        self._jhi = {r: m.jnt_range[[m.joint(r + ":" + n).id for n in JOINT_NAMES], 1].copy() for r in ROBOTS}
        self.jrow, self.jplan, self.held, self.held_pose = {}, {}, {}, {}
        self._jstance = self._joint_stance()
        self.prog = {r: dict(type="stand") for r in ROBOTS}
        self._settled = self._settle()
        self._stand_targets = (self.pol.default + self.pol.cfg["control"]["action_scale"] *
                               self._settled["pol"][0]).astype(np.float64)   # the policy's standing joint targets
        self.kick_geom = self._kick_geometry()
        self.reset()

    # ------------------------------------------------------------------ placement
    def _settle(self):
        """One standing robot's settled state (1.5 s of the zero command), placed anywhere by place()."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        for i, r in enumerate(self.rob.values()):          # far apart, all at yaw 0
            d.qpos[r.rq:r.rq + 7] = [-3.0 + 2.0 * i, 0.0, 0.70, 1, 0, 0, 0]
        d.qpos[self._bq:self._bq + 7] = [0, 3.0, BALL_R, 1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        zero = np.zeros((len(ROBOTS), 3))
        for _ in range(75):
            self._physics_tick(zero)
        r = self.rob["A1"]
        q = d.qpos[r.rq:r.rq + 7].copy()
        tilt = _quat_mul(_yaw_quat(-yaw_of(q[3:])), q[3:])
        com_z = float(d.subtree_com[m.body("A1:Trunk").id][2])
        return dict(z=float(q[2]), tilt=tilt, joints=d.qpos[r.jq].copy(), pol=self.pol.get(r.idx), com_z=com_z)

    def _joint_stance(self):
        """The joint level's placed stance: Booster's default joint angles (the deployment's standing pose, knees
        bent; the walking policy's settled stance is nearly straight-legged), the trunk upright at the height where
        the lowest sole corner touches the floor."""
        m = self.m
        kd = mujoco.MjData(m)                          # its own data: self._kin's state is the kicks' (golden replays)
        r = self.rob["A1"]
        kd.qpos[:] = m.qpos0
        kd.qpos[r.rq:r.rq + 7] = [0, 0, 0, 1, 0, 0, 0]
        kd.qpos[r.jq] = self.pol.default
        mujoco.mj_kinematics(m, kd)
        low = 0.0
        for g in r.gset:
            if not m.body(int(m.geom_bodyid[g])).name.endswith("foot_link"):
                continue
            if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_BOX):
                R, c, h = kd.geom_xmat[g].reshape(3, 3), kd.geom_xpos[g], m.geom_size[g]
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        for sz in (-1, 1):
                            low = min(low, float((c + R @ (h * np.array([sx, sy, sz])))[2]))
            else:
                low = min(low, float(kd.geom_xpos[g][2] - m.geom_rbound[g]))
        return dict(z=-low + 0.0005, joints=self.pol.default.astype(float).copy())

    def _kick_geometry(self):
        """The T1's constants of the swing kick, from the model (swing_kick.SwingKick geom): the linear inverted
        pendulum's frequency at the settled standing CoM height, and the right foot's collision box relative to the
        foot site (its centre ahead of the site; the strike point 3 cm behind the toe edge, at the box centre's
        height). Rigid geometry: the same for every robot and every kick."""
        m, d = self.m, self._kin
        d.qpos[:] = self.d.qpos
        mujoco.mj_kinematics(m, d)
        sid = m.site("A1:right_foot").id
        fb = m.body("A1:right_foot_link").id
        box = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == fb and m.geom_contype[g])
        Rs = d.site_xmat[sid].reshape(3, 3)
        rel = Rs.T @ (d.geom_xpos[box] - d.site_xpos[sid])
        front = rel[0] + m.geom_size[box][0]
        return dict(omega=math.sqrt(9.81 / max(self._settled["com_z"], 0.3)), foot_strike_forward=float(rel[0]),
                    strike_in_site=[float(front - 0.03), 0.0, float(rel[2])])

    def place(self, name, x, y, yaw, world=True):
        """Put a robot upright in the settled standing state at (x, y, yaw) (world frame)."""
        r, s, d = self.rob[name], self._settled, self.d
        js = name in self.joint                        # the joint level: Booster's default stance, upright
        d.qpos[r.rq:r.rq + 3] = [x, y, self._jstance["z"] if js else s["z"]]
        d.qpos[r.rq + 3:r.rq + 7] = _yaw_quat(yaw) if js else _quat_mul(_yaw_quat(yaw), s["tilt"])
        d.qpos[r.jq] = self._jstance["joints"] if js else s["joints"]
        d.qvel[r.rv:r.rv + 6] = 0.0
        d.qvel[r.jv] = 0.0
        self.pol.set(r.idx, (s["pol"][0], 0.0, 0.0))
        self.cmd_lim[name].reset()
        self.prog[name] = dict(type="stand")
        if name in self.joint:                         # the joint level: rows from the stance, held PLACE_HOLD_S
            self.jrow[name] = self._jstance["joints"].copy()
            self.jplan[name] = None
            self.held[name] = self.k + int(round(PLACE_HOLD_S / CONTROL_DT))
            self.held_pose[name] = d.qpos[r.rq:r.rq + 7].copy()

    def place_ball(self, x, y):
        d = self.d
        d.qpos[self._bq:self._bq + 7] = [x, y, BALL_R, 1, 0, 0, 0]
        d.qvel[self._bv:self._bv + 6] = 0.0

    def free_spot(self, name, x, y, ignore=(), r_robot=0.65, r_ball=0.45, inside=True):
        """The first spot at or near (x, y) clear of the other robots and the ball (a deterministic spiral)."""
        d = self.d
        others = [self.rob[o].xy(d) for o in ROBOTS if o != name and o not in ignore and not self.on_bench(o)]
        ball = self.ball_xy()
        sgn = 1.0 if name[0] == "A" else -1.0              # the spiral in the robot's team frame (mirror symmetry)
        for ring in range(0, 12):
            n = 1 if ring == 0 else 8 * ring
            for j in range(n):
                a = 2 * np.pi * j / n
                p = np.array([x, y]) + sgn * 0.25 * ring * np.array([np.cos(a), np.sin(a)])
                if inside and (abs(p[0]) > HALF_L - 0.3 or abs(p[1]) > HALF_W - 0.3):
                    continue
                if all(np.hypot(*(p - o)) >= r_robot for o in others) and np.hypot(*(p - ball)) >= r_ball:
                    return p
        return np.array([x, y])

    # ------------------------------------------------------------------ reset / restarts
    def reset(self):
        self.k = 0
        self.prog = {r: dict(type="stand") for r in ROBOTS}
        self.acts = []                                   # (k, robot, command): the replay's input
        self.score = {"A": 0, "B": 0}
        self.period = 1                                  # 1, 2, "pso"
        self.period_k = 0
        self.state = "ready"                             # ready | set | kickoff | play | pk | pso_kick (HSL Law 7.1:
        # ready / set before every kick-off, dropped ball and penalty kick; kickoff = playing until the ball is in play)
        self.ready = dict(kind="kickoff", k0=0, clock=False, dur=READY_S)   # the ready / set phase under way
        self.pk = None                                   # a penalty kick under way (HSL Law 14.1)
        self.inplace = {r: None for r in ROBOTS}         # in-place penalties (HSL Law 12.1): until step
        self.released_k = {r: -10 ** 9 for r in ROBOTS}  # step a robot's removal penalty ended
        self.stopped = None                              # a stoppage awaiting the reviews: dict(kind=...)
        self.done = False
        self.winner = None
        self.end_reason = None
        self.events = []                                 # referee events (goal, penalty, fall, stoppage, ...)
        self.stops = []                                  # the stoppages (each followed by a review)
        self.goals = []
        self.kickoff_team = self.first_kickoff
        self.kickoff_index = 0
        self.ko = None                                   # kick-off conditions until the ball is in play / touched
        self.fallen = {r: None for r in ROBOTS}          # step it fell
        self.penalty = {r: None for r in ROBOTS}         # dict(until=k, why=...)
        self.team_offenses = {"A": 0, "B": 0}
        self.hold = {r: 0 for r in ROBOTS}
        self.crowd = {t: 0 for t in TEAMS}               # steps a team had too many robots in its own area
        self.area_entry = {r: None for r in ROBOTS}      # step a robot entered its own (goal) area (5 v 5)
        self.in_goal_k = {r: 0 for r in ROBOTS}          # steps a robot has been against a goal (posts, net)
        self.goal_contact_k = {r: -10 ** 9 for r in ROBOTS}   # its last contact with the posts or the net
        self.fk = None                                   # a free kick under way (5 v 5: kick-in, goal kick, corner)
        self.restarts = {t: dict(kick_in=0, goal_kick=0, corner_kick=0, direct_free_kick=0, penalty_kick=0)
                         for t in TEAMS}
        self.contact_opp = {}                            # (r, o) -> dict(k_first, k_last, approach sums)
        self.ball_contact = {r: -10 ** 9 for r in ROBOTS}
        self.last_touch = None
        self.stuck_anchor = None
        self.stuck_k = 0                                 # steps the ball has been still with a robot in proximity
        self.stuck_away_k = 0                            # steps of it with nobody in proximity (LOCAL_STUCK_GAP_S)
        self.still_anchor, self.still_k = None, 0        # the ball still in play, whoever is near (STILL_STUCK_S)
        self.global_k = 0
        self.lost_s, self.added_s = 0.0, 0.0             # the period's time lost to global game stuck, the added time
        self.clear_k = {r: None for r in ROBOTS}         # step since the ball is stuck between a robot's legs
        self.tangle = {}                                 # (A robot, B robot) -> locked together since (Law 12.8)
        self.extension_k = 0
        self.stats = {r: dict(goals=0, own_goals=0, shootout_goals=0, touches=0, passes_completed=0, kicks=0, kick_falls=0, kicks_cancelled=0, kicks_timed=0, kicks_retimed=0, kicks_late=0, falls=0, pushed_over=0,
                              penalties=0, offenses=[], distance_m=0.0) for r in ROBOTS}
        self.pso = None
        self.hist = deque(maxlen=40)
        self.review_hist = None
        mujoco.mj_resetData(self.m, self.d)
        self.motors.cool_down()                          # a new match: cold motors (heat stays across placements)
        self.place_ball(0, 0)
        self._initial_positions()                        # HSL Law 7.1 initial: the robots at their starting positions;
        self.ko = None                                   # the match starts with ready (the clock stopped), set, playing
        mujoco.mj_forward(self.m, self.d)
        for c in self.coaches.values():
            c.reset()
        self._prev_xy = {r: self.rob[r].xy(self.d) for r in ROBOTS}
        self.snap()

    def _jitter(self, salt, scale):
        rng = np.random.default_rng([self.seed, self.kickoff_index, salt])
        return rng.uniform(-scale, scale, 2)

    # kick-off formations (team frame; robot 1 first): the kicking team's and the other's
    KICKOFF_SPOTS = {                                    # soccer-rc-1: the M-Field (centre circle radius 1.5 m)
        2: ([(-KICKOFF_SPOT[0], KICKOFF_SPOT[1]), (-3.5, -1.5)], [(-2.1, 0.5), (-4.5, -0.8)]),
        3: ([(-HALF_L + 0.45, 0.0), (-KICKOFF_SPOT[0], KICKOFF_SPOT[1]), (-3.2, -1.6)],
            [(-HALF_L + 0.45, 0.0), (-2.1, 0.5), (-3.6, -1.6)]),
        5: ([(-HALF_L + 0.6, 0.0), (-KICKOFF_SPOT[0], KICKOFF_SPOT[1]), (-2.4, 2.5), (-2.4, -2.3), (-4.3, -0.9)],
            [(-HALF_L + 0.6, 0.0), (-2.1, 0.5), (-3.0, 2.6), (-3.0, -2.4), (-4.6, 0.9)]),
    }
    KICKER = 0 if N == 2 else 1                          # index of the kick-off taker in the kicking formation

    def _initial_positions(self):
        """HSL Law 7.1 initial (each period's start): the robot handlers put the robots on the own half's touchline
        (team frame y = -HALF_W, on the line), facing the field, robot 1 nearest the own goal; seeded 0.1 m jitter."""
        for t in TEAMS:
            for j, name in enumerate(TEAM_ROBOTS[t]):
                x = -(HALF_L - 1.2) + (HALF_L - 2.0) * j / max(1, N - 1)
                dx, _ = self._jitter(40 + 2 * j + (t == "B"), 0.1)
                p = from_team(t, (x + dx, -HALF_W))
                self.place(name, p[0], p[1], float(_wrap(np.pi / 2 + (0 if t == "A" else np.pi))))
        self.fallen = {r: None for r in ROBOTS}
        self.hold = {r: 0 for r in ROBOTS}
        self.contact_opp = {}
        self.fk = None

    def _kickoff_positions(self, dropped=False):
        """Kick-off (HSL Law 8.1) or dropped ball (Law 8.2) formation, in each team's frame; seeded jitter."""
        self.place_ball(0, 0)
        for t in TEAMS:
            kicking = (t == self.kickoff_team) and not dropped
            spots = [(x, y, 0.0) for x, y in self.KICKOFF_SPOTS[N][0 if kicking else 1]]
            for j, (name, (x, y, yaw)) in enumerate(zip(TEAM_ROBOTS[t], spots)):
                if kicking and j == self.KICKER:
                    dx, dy = self._jitter(1, 0.05)
                elif GOALKEEPER and j == GOALKEEPER - 1:
                    dx, dy = 0.0, float(self._jitter(10 + 2 * j + (t == "B"), 0.1)[1])
                else:
                    dx, dy = self._jitter(10 + 2 * j + (t == "B"), 0.3)
                p = from_team(t, (x + dx, y + dy))
                self.place(name, p[0], p[1], float(_wrap(yaw + (0 if t == "A" else np.pi))))
        self.fallen = {r: None for r in ROBOTS}
        self.hold = {r: 0 for r in ROBOTS}
        self.contact_opp = {}
        self.fk = None

    def _restart(self, kind):
        """The next phase after a stoppage (kind kickoff | dropped | half): the ready state starts when play resumes
        after the reviews (HSL Law 7.1). The robots stay where they are and walk to their positions themselves; at a
        period's start (half) the handlers put them at their starting positions first and the clock stands still
        (Law 7.5). After a goal the ball stays in the net until the set state (the referee then puts it on the centre
        mark): the delayed reset. A dropped ball and a period's start: the ball on the centre mark now."""
        self.kickoff_index += 1
        self.stuck_anchor, self.stuck_k, self.global_k = None, 0, 0
        self.still_anchor = None
        self.clear_k, self.tangle = {r: None for r in ROBOTS}, {}
        for r in ROBOTS:
            if self.penalty[r] and not self.penalty[r].get("pso"):
                continue                                       # a removal penalty is served off the pitch
            self.penalty[r] = None
        if kind == "half":
            self._initial_positions()
            for r in ROBOTS:
                self.inplace[r] = None
        if kind in ("half", "dropped"):
            self.place_ball(0, 0)
        self.state = "ready"
        self.ready = dict(kind="dropped" if kind == "dropped" else "kickoff", k0=self.k, clock=kind != "half",
                          dur=READY_S)
        self.ko = self.fk = self.pk = None
        mujoco.mj_forward(self.m, self.d)
        for c in self.coaches.values():
            c.reset()

    # ------------------------------------------------------------------ penalties
    def bench_xy(self, name):
        """HSL Law 12.2: a removed robot serves its penalty on the touchline at the height of the own penalty mark,
        fully outside the field, facing the opposite touchline (team frame y < -HALF_W: the team's own side); one
        spot per robot number, 0.8 m apart towards the halfway line (still in the own half)."""
        return from_team(name[0], (-(HALF_L - PEN_MARK) + 0.8 * (int(name[1:]) - 1), -(HALF_W + 0.35)))

    def on_bench(self, name):
        return self.penalty[name] is not None

    def _to_bench(self, name):
        x, y = self.bench_xy(name)
        self.place(name, x, y, float(np.arctan2(-y, 0.0)))
        self.inplace[name] = None
        self.fallen[name] = None
        self.hold[name] = 0

    def _penalize(self, name, why, counts=True, pso=False):
        if self.penalty[name] is not None:
            return
        t = name[0]
        dur = PENALTY_S + PENALTY_INC_S * self.team_offenses[t]
        if counts:
            self.team_offenses[t] += 1
        self.penalty[name] = dict(until=self.k + int(round(dur / CONTROL_DT)), why=why, pso=pso)
        self.stats[name]["penalties"] += 1
        self.stats[name]["offenses"].append(why)
        self._to_bench(name)
        self.event("penalty", robot=name, why=why, seconds=dur)

    def _release(self, name):
        """The penalty is over: the robot re-enters the field by itself from where it stands (HSL Law 12.2)."""
        self.penalty[name] = None
        self.released_k[name] = self.k
        self.event("penalty_over", robot=name)

    def _penalize_in_place(self, name, why):
        """HSL Law 12.1: the robot stops where it is and may not move (except getting up) for INPLACE_S; it does not
        count towards the team's penalty increments."""
        if self.penalty[name] is not None or self.inplace[name] is not None:
            return
        self.inplace[name] = self.k + int(round(INPLACE_S / CONTROL_DT))
        if self.kicking(name):
            self._abort_kick(name)
        self.prog[name] = dict(type="stand")
        self.stats[name]["penalties"] += 1
        self.stats[name]["offenses"].append(why)
        self.event("penalty", robot=name, why=why, seconds=INPLACE_S, in_place=True)

    # ------------------------------------------------------------------ ready / set (HSL Law 7.1, 8.1, 8.2, 14.1)
    def _ready_step(self):
        rd, k = self.ready, self.k
        if self.state == "ready":
            if (k - rd["k0"]) * CONTROL_DT >= rd["dur"] - 1e-9:
                self._enter_set()
            return
        el = (k - rd["set_k0"]) * CONTROL_DT
        if el >= SET_SETTLE_S - 1e-9 and rd.get("ref") is None:
            rd["ref"] = {r: self.rob[r].xy(self.d) for r in ROBOTS}
        if rd.get("ref") is not None:                    # motion in set (HSL Law 12.5): an in-place penalty
            for r in ROBOTS:
                if self.on_bench(r) or self.inplace[r] is not None or self.fallen[r] is not None:
                    continue
                if np.hypot(*(self.rob[r].xy(self.d) - rd["ref"][r])) > SET_MOVE_M or self.kicking(r):
                    self._penalize_in_place(r, "motion in set")
        if el >= SET_S - 1e-9:
            self._start_play()

    def _enter_set(self):
        rd = self.ready
        self.state = "set"
        rd.update(set_k0=self.k, ref=None)
        kind = rd["kind"]
        if kind == "penalty_kick":
            dfd = OTHER[rd["team"]]
            spot = from_team(dfd, (-(HALF_L - PEN_MARK), 0.0))
            kp = rd.get("keeper")
            if kp and not self.on_bench(kp):             # Law 14.1: the referee puts a keeper off its line on it
                p = to_team(dfd, self.rob[kp].xy(self.d))
                if p[0] > -(HALF_L - KEEPER_LINE_M) or abs(p[1]) > GOAL_W / 2 - 0.2:
                    q = from_team(dfd, (-(HALF_L - 0.15), float(np.clip(p[1], -GOAL_W / 2 + 0.3, GOAL_W / 2 - 0.3))))
                    self.place(kp, float(q[0]), float(q[1]), self.rob[kp].yaw(self.d))
                    self.fallen[kp] = None
                    self.event("keeper_placed", robot=kp)
            self.place_ball(float(spot[0]), float(spot[1]))
        else:
            self.place_ball(0.0, 0.0)
        mujoco.mj_forward(self.m, self.d)
        for r, why in self._illegal_positions():
            self._penalize(r, why, counts=False)
        self.event("set", kind=kind)

    def _illegal_positions(self):
        """(robot, why) of the robots illegally positioned at the set state (HSL Law 12.5 Illegal Positioning, Law
        8.1 kick-off, 8.2 dropped ball, 14.1 penalty kick). A robot counts as in a region if its trunk is within
        0.15 m of it (its feet). Robots back from a removal penalty within REENTRY_GRACE_S are not penalized for
        being off the field."""
        rd, d = self.ready, self.d
        kind, out = rd["kind"], []
        tol = 0.15
        on = [r for r in ROBOTS if not self.on_bench(r)]
        for r in on:
            xy = self.rob[r].xy(d)
            if (abs(xy[0]) > HALF_L + tol or abs(xy[1]) > HALF_W + tol) and \
                    (self.k - self.released_k[r]) * CONTROL_DT > REENTRY_GRACE_S:
                out.append((r, "illegal position (outside the field at set)"))
        bad = {r for r, _ in out}
        if kind in ("kickoff", "dropped"):
            kt = self.kickoff_team if kind == "kickoff" else None
            over = []
            for r in on:
                if r in bad:
                    continue
                p = to_team(r[0], self.rob[r].xy(d))
                own_half = p[0] <= tol
                circle = float(np.hypot(*p)) < CENTER_R + tol
                if r[0] == kt:
                    if not own_half and not circle:
                        out.append((r, "illegal position at kick-off (not in the own half)"))
                    elif not own_half:
                        over.append(r)
                elif not own_half or float(np.hypot(*p)) < CENTER_R - tol:
                    out.append((r, "illegal position at kick-off" if kind == "kickoff" else
                                "illegal position at a dropped ball"))
            over.sort(key=lambda r: (float(np.hypot(*self.rob[r].xy(d))), r))
            for r in over[1:]:                           # at most one kicking robot outside its own half
                out.append((r, "illegal position at kick-off (a second robot in the centre circle)"))
            rd["kicker"] = over[0] if over else None
        else:                                            # penalty kick
            team, dfd = rd["team"], OTHER[rd["team"]]
            mark = np.array([HALF_L - PEN_MARK, 0.0])    # the kicking team's frame
            inside = []
            for r in on:
                if r in bad or r == rd.get("keeper"):
                    continue
                p = to_team(team, self.rob[r].xy(d))
                in_area = p[0] > PEN_AREA_X - tol and abs(p[1]) < PEN_AREA_Y + tol
                near = float(np.hypot(*(p - mark))) < CENTER_R - tol
                ahead = p[0] > mark[0] + tol                 # between the mark and the goal
                if r[0] == team and in_area:
                    inside.append(r)
                elif in_area or near or ahead:
                    out.append((r, "illegal position at a penalty kick"))
            inside.sort(key=lambda r: (float(np.hypot(*(to_team(team, self.rob[r].xy(d)) - mark))), r))
            for j, r in enumerate(inside):
                p = to_team(team, self.rob[r].xy(d))
                if j > 0 or p[0] > mark[0] - 0.2 or float(np.hypot(*(p - mark))) < 0.25:
                    out.append((r, "illegal position at a penalty kick"))
        return out

    def _start_play(self):
        rd, k = self.ready, self.k
        kind = rd["kind"]
        self.event("playing", kind=kind)
        self.stuck_anchor, self.stuck_k, self.global_k = None, 0, 0
        self.still_anchor = None
        self.clear_k, self.tangle = {r: None for r in ROBOTS}, {}
        if kind == "kickoff":
            self.state = "kickoff"
            self.ko = dict(team=self.kickoff_team, k0=k, in_play=False, touched_outside=False, touchers=[],
                           kicker=rd.get("kicker"))
        elif kind == "dropped":
            self.state = "play"                          # the ball is in play at once (Law 8.2)
            self.ko = None
        else:
            team = rd["team"]
            self.state = "play"
            self.pk = dict(team=team, keeper=rd.get("keeper"), k0=k, touched=None, striker=None, second_touch=False,
                           still=0, spot=from_team(OTHER[team], (-(HALF_L - PEN_MARK), 0.0)))
        self.ready = None
        self.ball_contact = {r: -10 ** 9 for r in ROBOTS}

    # ------------------------------------------------------------------ fouls near the ball (HSL Law 12, 13, 14.1)
    def _push_foul(self, off, why):
        """Pushing: the standard removal penalty; within the free kick avoidance radius of the ball in open play also
        a direct free kick for the other team where the ball is (a penalty kick if the offender was in its own
        penalty area)."""
        xy = self.rob[off].xy(self.d)
        near = float(np.hypot(*(xy - self.ball_xy()))) < CENTER_R
        self._penalize(off, why)
        if not near or self.state != "play" or self.fk is not None or self.pk is not None:
            return
        team = OTHER[off[0]]
        if in_own_area(to_team(off[0], xy)):
            return self._award_pk(team, off)
        b = self.ball_xy()
        self._free_kick(team, "direct_free_kick", (float(b[0]), float(b[1])))

    def _award_pk(self, team, off):
        """HSL Law 14.1: a penalty kick for `team`: ready for 30 s, set, then the kick."""
        dfd = OTHER[team]
        gk = TEAM_ROBOTS[dfd][GOALKEEPER - 1] if GOALKEEPER else None
        if gk is None or self.on_bench(gk):
            cand = [r for r in TEAM_ROBOTS[dfd] if not self.on_bench(r)]
            gk = min(cand, key=lambda r: (float(np.hypot(*(to_team(dfd, self.rob[r].xy(self.d)) -
                                                            np.array([-HALF_L, 0.0])))), r)) if cand else None
        self.restarts[team]["penalty_kick"] += 1
        self.event("penalty_kick", team=team, offender=off, keeper=gk)
        self.state = "ready"
        self.ready = dict(kind="penalty_kick", team=team, keeper=gk, k0=self.k, clock=True, dur=PK_READY_S)
        self.ko = self.fk = None

    def _pk_step(self, bxy):
        """A penalty kick in play (HSL Law 14.1). Returns True when it ended this step with a restart (a goal)."""
        pk, d = self.pk, self.d
        team, dfd = pk["team"], OTHER[pk["team"]]
        el = (self.k - pk["k0"]) * CONTROL_DT
        if not pk["touched"]:
            kp = pk["keeper"]
            if kp and not self.on_bench(kp):
                p = to_team(dfd, self.rob[kp].xy(d))
                if p[0] > -(HALF_L - KEEPER_LINE_M) or self.fallen[kp] is not None:
                    self.event("pk_keeper_off_line", robot=kp)
                    self.pk = None
                    self._goal(team)                     # Law 14.1: the keeper left its line or dived: a goal
                    return True
            mark = np.array([HALF_L - PEN_MARK, 0.0])
            for r in ROBOTS:                             # the positioning rules hold until the striker touches
                if self.on_bench(r) or r == kp:
                    continue
                p = to_team(team, self.rob[r].xy(d))
                if r[0] != team and ((p[0] > PEN_AREA_X + 0.15 and abs(p[1]) < PEN_AREA_Y - 0.15) or
                                     float(np.hypot(*(p - mark))) < CENTER_R - 0.3):
                    self._penalize(r, "illegal position at a penalty kick", counts=False)
            if el >= PK_TIME_S:
                return self._pk_over("no kick in time")
            return False
        if float(np.hypot(*self.ball_v())) < 0.05:
            pk["still"] += 1
        else:
            pk["still"] = 0
        if pk["second_touch"]:
            return self._pk_over("the striker touched the ball twice")
        if pk["still"] * CONTROL_DT >= 0.5:
            return self._pk_over("the ball stopped")
        if el >= PK_TIME_S:
            return self._pk_over("time")
        return False

    def _pk_over(self, why):
        self.event("pk_over", team=self.pk["team"], why=why)
        self.pk = None
        return False

    def _covers_ball(self, r, bxy):
        """HSL Law 12.5 ball holding: the robot's convex hull (its collision geometry seen from above) covers more
        than half of the ball, i.e. the ball's centre lies inside it."""
        d, m = self.d, self.m
        pts = []
        for g in self.rob[r].gsorted:
            c = d.geom_xpos[g]
            R = d.geom_xmat[g].reshape(3, 3)
            sz = m.geom_size[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        for sz_ in (-1, 1):
                            pts.append((c + R @ (np.array([sx, sy, sz_]) * sz))[:2])
            else:
                rr = float(sz[0])
                for v in ((rr, 0), (-rr, 0), (0, rr), (0, -rr)):
                    pts.append(c[:2] + np.array(v))
                if m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                    for sgn in (-1, 1):
                        pts.append((c + sgn * R[:, 2] * sz[1])[:2])
        return _in_hull(np.array(pts), np.asarray(bxy, float))


    # ------------------------------------------------------------------ commands
    def command(self, name, cmd):
        """A robot's new command, taking effect at this control step (replaces the one under way)."""
        if self.stopped or self.done:
            raise RuntimeError("the world is stopped")
        self.acts.append((self.k, name, cmd))
        self._set_prog(name, cmd)

    def _set_prog(self, name, cmd):
        t = cmd["type"]
        if t in ("joints", "traj"):                    # the joint level: a row for the next step, or a plan
            if name not in self.joint:
                raise ValueError(f"{name} is not under joint control")
            if t == "joints":
                rows, k0 = np.asarray(cmd["q"], float).reshape(1, 12), self.k
            else:
                rows = np.asarray(cmd["q"], float).reshape(-1, 12)[:TRAJ_MAX]
                k0 = max(int(cmd.get("k0", self.k)), self.k)
            self.jplan[name] = (k0, rows)
            return
        if name in self.joint:
            raise ValueError(f"{name} is under joint control: joints or traj only")
        if t == "walk":
            self.prog[name] = dict(type="walk", v=[float(x) for x in cmd["v"]])
        elif t == "stand":
            self.prog[name] = dict(type="stand")
        elif t == "kick" and cmd.get("style", "swing") == "push":
            p = float(np.clip(cmd.get("power", 1.0), 0.0, 1.0))
            v = 0.6 + 0.4 * p
            n0 = int(round(KICK["stand_s"] / CONTROL_DT))
            n1 = int(round(KICK["run_m"] / v / CONTROL_DT))
            n2 = int(round(KICK["after_s"] / CONTROL_DT))
            self.prog[name] = dict(type="kick", style="push", power=p, v=v, k0=self.k, n0=n0, n1=n1, n2=n2,
                                   yaw0=None, k_end=None)
            self.stats[name]["kicks"] += 1
        elif t == "kick" and cmd.get("style") == "step":
            # the in-walk kick (step_kick.py): walk on with v (the command's, else the current walk's, else STEP
            # v_default) until the kicking foot's swing can reach the ball, then that swing kicks it
            p = float(np.clip(cmd.get("power", 1.0), 0.0, 1.0))
            foot = "left" if cmd.get("foot") == "left" else "right"
            lo, hi = (-STEP["aim_max"], STEP["aim_in_max"]) if foot == "right" else (-STEP["aim_in_max"], STEP["aim_max"])
            aim = float(np.clip(cmd.get("aim", 0.0), lo, hi))
            cur = self.prog[name]
            if cmd.get("v") is not None:
                v = [float(np.clip(x, -CMD_LIMITS[c], CMD_LIMITS[c])) for x, c in zip(cmd["v"], ("vx", "vy", "wz"))]
            elif cur.get("type") == "walk":
                v = list(cur["v"])
            else:
                v = list(STEP["v_default"])
            speed = kick_speed(cmd)
            # the execution scatter (soccer-rc-8, a body limit): the kick's internal direction is the commanded aim plus
            # a Gaussian error of KICK_AIM_SD, drawn from the match seed, the robot and its kick count (deterministic)
            err = float(np.random.default_rng([self.seed, ROBOTS.index(name), self.stats[name]["kicks"]]).normal(
                0.0, KICK_AIM_SD)) if KICK_AIM_SD > 0 else 0.0
            if KICK_RL:                         # the learned in-walk kick (rl_kick.py; soccer-rc-7 default)
                import rl_kick as RLK
                aim = float(np.clip(cmd.get("aim", 0.0), -STEP["aim_max"], STEP["aim_max"])) \
                    if cmd.get("foot") is None else aim
                kk = RLK.RLKick(self.m, self.rob[name], self.pol, self._foot_geoms(name), p, aim_rel=aim + err,
                                foot=cmd.get("foot"), version=KICK_RL, speed=speed)
            else:
                kk = STK.StepKick(self.m, self._kin, self.rob[name], self.kick_geom, p, aim_rel=aim + err, foot=foot,
                                  params=KICK_PROTO or None, vel_limits=T1["limits"]["leg"]["speed_rad_s"])
            self.prog[name] = dict(type="kick", style="step", power=p, aim=aim, foot=foot, k0=self.k, kicker=kk, v=v,
                                   speed=speed)
            self.stats[name]["kicks"] += 1
        elif t == "kick":
            p = float(np.clip(cmd.get("power", 1.0), 0.0, 1.0))
            foot = "left" if cmd.get("foot") == "left" else "right"
            lo, hi = (-SWING["aim_max"], SWING["aim_in_max"]) if foot == "right" else \
                (-SWING["aim_in_max"], SWING["aim_max"])
            aim = float(np.clip(cmd.get("aim", 0.0), lo, hi))
            at = cmd.get("at")
            if at is not None:                  # the timed kick: the ball's centre at (x, y) (team frame) t s from now
                tt = float(np.clip(at[0], 0.0, SWING["at_t_max"]))
                xy = from_team(name[0], (float(at[1]), float(at[2])))
                cur = self.prog[name]
                kk = cur.get("kicker") if cur.get("type") == "kick" and cur.get("style") == "swing" else None
                if cur.get("at") is not None and cur.get("foot") == foot and abs(cur.get("aim", 0.0) - aim) < 1e-9 \
                        and cur.get("recover_k") is None:
                    # the same timed kick, refined before its swing: new time and point, no new preparation
                    tgt = self._timed_target(name, xy, aim) if kk is not None else None
                    if kk is None or kk.retime(tt, tgt):
                        cur.update(at=[tt, float(xy[0]), float(xy[1])], k_at=self.k, power=p)
                        if kk is not None:
                            kk.speed = SWING["speed_min"] + (SWING["speed_max"] - SWING["speed_min"]) * p
                        self.stats[name]["kicks_retimed"] += 1
                        return
                self.prog[name] = dict(type="kick", style="swing", power=p, aim=aim, foot=foot, k0=self.k,
                                       kicker=None, ready=0, at=[tt, float(xy[0]), float(xy[1])], k_at=self.k)
                self.stats[name]["kicks"] += 1
                self.stats[name]["kicks_timed"] += 1
                return
            self.prog[name] = dict(type="kick", style="swing", power=p, aim=aim, foot=foot, k0=self.k, kicker=None,
                                   ready=0)
            self.stats[name]["kicks"] += 1
        else:
            raise ValueError(t)

    def _swing_ready(self, name):
        """A swing kick starts once the walking controller has stopped the robot (the rate-limited walking command is
        zero and the trunk moves slower than SWING ready_v) and the ball rolls slower than SWING ball_still_v. If that
        does not happen within SWING ready_max_s, the kick starts anyway (cancel_late False) or is called off: the
        robot stands (cancel_late True; stats kicks_cancelled)."""
        p, r = self.prog[name], self.rob[name]
        wz = float(self.d.qvel[r.rv + 5])
        still = not np.any(self.cmd_lim[name].cmd) and float(np.hypot(*r.vel(self.d))) < SWING["ready_v"] \
            and abs(wz) < SWING["ready_w"] and (p.get("at") is not None or            # timed: no wait for the ball
                                                float(np.hypot(*self.ball_v())) < SWING["ball_still_v"])
        if still:
            self._start_swing(name)
        elif p["ready"] * CONTROL_DT >= SWING["ready_max_s"]:
            if SWING["cancel_late"]:
                self.stats[name]["kicks_cancelled"] += 1
                moving = float(np.hypot(*self.ball_v())) >= SWING["ball_still_v"]
                self.event("kick_cancelled", robot=name, why="the ball was still rolling" if moving else
                           "the robot did not stop in time")
                self.prog[name] = dict(type="stand")
            else:
                self._start_swing(name)
        else:
            p["ready"] += 1

    def _start_swing(self, name):
        """The swing at the ball as it lies now (the robot's own close-range view of the ball: a kick's motion is
        planned from where the ball is when it starts; the player never sees these coordinates)."""
        p, r, d = self.prog[name], self.rob[name], self.d
        yaw = SK.yaw_of_mat(d.xmat[self.m.body(name + ":Trunk").id].reshape(3, 3)) + p["aim"]
        u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        speed = SWING["speed_min"] + (SWING["speed_max"] - SWING["speed_min"]) * p["power"]
        if p.get("at") is not None:            # timed: the player's point and time; the ball is not read
            tgt = self._timed_target(name, p["at"][1:], p["aim"])
            t_strike = p["at"][0] - (self.k - p["k_at"]) * CONTROL_DT
            p["kicker"] = SK.SwingKick(self.m, d, self._kin, r, self.kick_geom, self.pol.default, speed, target=tgt,
                                       direction=u[:2], end_q=self._stand_targets, foot=p.get("foot", "right"),
                                       t_strike=t_strike)
            return
        tgt = self.ball_pos() + np.array([0.0, 0.0, SWING["z_off"]]) - u * (BALL_R + SWING["gap"])
        p["kicker"] = SK.SwingKick(self.m, d, self._kin, r, self.kick_geom, self.pol.default, speed, target=tgt,
                                   direction=u[:2], end_q=self._stand_targets, foot=p.get("foot", "right"))

    def _timed_target(self, name, xy, aim):
        """The timed kick's strike point (world): the given ball centre (world xy, the ball's centre height), BALL_R +
        SWING gap back along the kick's direction (the robot's heading now turned by aim)."""
        yaw = self.rob[name].yaw(self.d) + aim
        u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        return np.array([float(xy[0]), float(xy[1]), BALL_R + SWING["z_off"]]) - u * (BALL_R + SWING["gap"])

    def _cmd_now(self, name):
        """The walking command of this control step from the robot's program (before the command rate limit)."""
        if self.fallen[name] is not None or self.penalty[name] is not None or name in self.joint:
            return (0.0, 0.0, 0.0)
        p = self.prog[name]
        if p["type"] == "walk":
            return p["v"]
        if p["type"] == "kick" and p["style"] == "step":     # the in-walk kick: the policy walks on (and balances the
            kk = p["kicker"]
            if p.get("recover_k") is not None:               # kick), then steps to a stop
                if getattr(kk, "learned", False):            # (the learned kick's residual through those steps)
                    return kk.recover_cmd(self.d, self.ball_pos(), self.ball_v())
                return (0.0, 0.0, 0.0)
            if getattr(kk, "learned", False):                # the learned kick gives the walking command
                return kk.approach_cmd(self.d, self.ball_pos(), p["v"], self.ball_v())
            if kk.P.get("track") and kk.phase_name == "approach":   # prototype: the kick steers its approach
                return kk.approach_cmd(self.d, self.ball_pos(), p["v"])
            return p["v"]
        if p["type"] == "stand" or p["style"] == "swing":
            return (0.0, 0.0, 0.0)              # a swing kick: the legs are the kick's (the policy stands by)
        # the push: stand, run straight holding the heading until a foot is through the ball (at most run_max_factor x
        # the nominal run), stand
        i = self.k - p["k0"]
        r, d = self.rob[name], self.d
        if i < p["n0"]:
            return (0.0, 0.0, 0.0)
        if i == p["n0"]:
            self.pol.gait[r.idx] = 0.0
            p["yaw0"] = r.yaw(d)
            p["u"] = np.array([math.cos(p["yaw0"]), math.sin(p["yaw0"])])
            p["p0"] = r.xy(d)
            p["reach"] = float((self.ball_xy() - p["p0"]) @ p["u"]) + KICK["through_m"]
        if p["k_end"] is None:
            fwd = max(float((d.site_xpos[sid][:2] - p["p0"]) @ p["u"]) for sid in r.feet)
            if fwd < p["reach"] and i < p["n0"] + math.ceil(KICK["run_max_factor"] * p["n1"]):
                e = _wrap(p["yaw0"] - r.yaw(d))
                return (p["v"], 0.0, float(np.clip(2.0 * e, -0.5, 0.5)))
            p["k_end"] = i
        if i >= p["k_end"] + p["n2"]:
            self.prog[name] = dict(type="stand")
        return (0.0, 0.0, 0.0)

    def kicking(self, name):
        p = self.prog[name]
        return p["type"] == "kick"

    def _handback(self, name):
        """The swing kick is over (and the robot stands still: SwingKick's stability check): the walking policy takes
        the legs again, its memory reset to the standing state."""
        r = self.rob[name]
        self.pol.set(r.idx, (self._settled["pol"][0], 0.0, 0.0))
        self.cmd_lim[name].reset()
        n = int(round(SWING["recover_s"] / CONTROL_DT))
        if n > 0:                                      # the kick's last part: the policy steps in place a moment
            self.prog[name]["recover_k"] = self.k + n
        else:
            self.prog[name] = dict(type="stand")

    def _step_over(self, name):
        """the in-walk kick is over: the policy takes the kicking leg again in its late swing (it puts the foot down)
        and stops; or the ball never came in reach (called off)"""
        p = self.prog[name]
        kk = p["kicker"]
        if kk.cancelled:
            self.stats[name]["kicks_cancelled"] += 1
            self.event("kick_cancelled", robot=name, why=kk.why)
            if not getattr(kk, "recover_on_cancel", False):
                self.prog[name] = dict(type="stand")
                return
        g = kk.gait_release()
        if g is not None:                               # (the learned kick keeps the policy's own clock)
            self.pol.gait[self.rob[name].idx] = g
        p["recover_k"] = self.k + int(round(STEP["recover_s"] / CONTROL_DT))

    def _foot_geoms(self, name):
        """the robot's two foot collision geoms (left, right): the learned kick's strike check"""
        m, p = self.m, name + ":"
        out = []
        for side in ("left", "right"):
            b = m.body(p + side + "_foot_link").id
            out.append(next(g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]))
        return tuple(out)

    def _abort_kick(self, name):
        """A robot that falls during a kick: the kick ends (the robot lies still until it is stood up)."""
        p = self.prog[name]
        if p["type"] == "kick":
            if p["style"] == "swing":
                self.stats[name]["kick_falls"] += 1
            self.prog[name] = dict(type="stand")

    # ------------------------------------------------------------------ physics
    def _rolling_resistance(self):
        d, b = self.d, self._bb
        d.xfrc_applied[b, :] = 0.0
        if d.xipos[b][2] > BALL_R + 0.02:
            return
        v = d.cvel[b][3:5]
        sp = float(np.hypot(v[0], v[1]))
        if sp > 1e-6:
            d.xfrc_applied[b, :2] = -self._rr_force * min(1.0, sp / 0.05) * v / sp

    def _physics_tick(self, cmds):
        """One control step: the walking commands through the command rate limit, the policy for all robots, then
        SUB physics steps; each robot's legs run PD toward the policy's targets (a kicking robot: the swing kick's
        targets, gains and feed-forward, every 5 physics steps), the torques within the real motors' torque-speed
        envelope and torque limits (bodies/servo.py Actuators)."""
        m, d, pol = self.m, self.d, self.pol
        rs = list(self.rob.values())
        for r in rs:                                   # swing kicks: start when ready; when over, the policy takes
            p = self.prog[r.name]                      # the legs again
            if p["type"] == "kick" and p["style"] == "swing" and self.fallen[r.name] is None:
                if p["kicker"] is None:
                    self._swing_ready(r.name)
                elif p.get("recover_k") is not None:
                    if self.k >= p["recover_k"]:
                        self.prog[r.name] = dict(type="stand")
                elif p["kicker"].done:
                    self._handback(r.name)
            elif p["type"] == "kick" and p["style"] == "step" and self.fallen[r.name] is None and p["kicker"].done:
                if p.get("recover_k") is None:
                    self._step_over(r.name)
                elif self.k >= p["recover_k"]:
                    self.prog[r.name] = dict(type="stand")
        cmds = np.array([self.cmd_lim[r.name](c).copy() for r, c in zip(rs, np.asarray(cmds, float))])
        dq = [d.qpos[r.jq].astype(np.float32) for r in rs]
        dv = [d.qvel[r.jv].astype(np.float32) for r in rs]
        qs = [d.sensordata[r.s_quat:r.s_quat + 4][[1, 2, 3, 0]].astype(np.float32) for r in rs]
        gs = [d.sensordata[r.s_gyro:r.s_gyro + 3].astype(np.float32) for r in rs]
        gait_on = [self.prog[r.name].get("recover_k") is not None or self.prog[r.name].get("style") == "step"
                   for r in rs]                  # recovery steps after a kick; the in-walk kick steps
        pol.infer(cmds, dq, dv, qs, gs, gait_on)
        tg = pol.targets().astype(np.float64)
        kp = np.tile(pol.kp.astype(np.float64), (len(rs), 1))
        kd = np.tile(pol.kd.astype(np.float64), (len(rs), 1))
        ff = np.zeros_like(tg)
        kick = {}
        for i, r in enumerate(rs):
            p = self.prog[r.name]
            if p["type"] == "kick" and p["style"] == "swing" and p["kicker"] is not None \
                    and p.get("recover_k") is None and self.fallen[r.name] is None and self.penalty[r.name] is None:
                kick[i] = p["kicker"]
        step = {}
        for i, r in enumerate(rs):
            p = self.prog[r.name]
            if p["type"] == "kick" and p["style"] == "step" and (not p["kicker"].done or getattr(p["kicker"], "recovering", False)) \
                    and self.fallen[r.name] is None and self.penalty[r.name] is None:
                step[i] = p["kicker"]
        held = []
        for i, r in enumerate(rs):                     # the joint level: this step's limited row
            if r.name not in self.jrow:                 # not under joint control (or before the first placement)
                continue
            n = r.name
            if self.on_bench(n):
                tg[i] = self._jstance["joints"]          # benched: held standing
                held.append(r)
                continue
            if self.fallen[n] is not None:               # fallen: the motors go limp (damping only) until stood up
                tg[i] = d.qpos[r.jq]
                continue
            plan, row = self.jplan.get(n), self.jrow[n]
            if plan is not None:
                k0, rows = plan
                j = min(self.k - k0, len(rows) - 1)
                if j >= 0:
                    t = np.where(np.isfinite(rows[j]), rows[j], row)
                    t = np.clip(t, row - ROW_STEP, row + ROW_STEP)
                    row = np.clip(t, self._jlo[n], self._jhi[n])
                if self.k - k0 >= len(rows) - 1:
                    self.jplan[n] = None                 # used up: the last row stays
            self.jrow[n] = row
            tg[i] = row
            if self.held.get(n) is not None and self.k < self.held[n]:
                held.append(r)
        tg_pol = tg.copy()
        touched = set()
        for s in range(SUB):
            self._rolling_resistance()
            for i, kk in kick.items():
                if s % 5 == 0 and not kk.done:        # the kick's 10 ms tick
                    tg[i] = kk.step(d)
                    kp[i], kd[i], ff[i] = kk.kp, kk.kd, kk.ff
            for i, kk in step.items():                 # the in-walk kick: the kicking leg's targets while it swings
                if s % 5 == 0 and (not kk.done or getattr(kk, "recovering", False)):
                    out = kk.step(d, float(pol.gait[i]), self.ball_pos(), tg_pol[i])
                    if out is not None:
                        tg[i] = out
                        c = kk.legcols[kk.foot]
                        kp[i, c], kd[i, c] = kk.kp[c], kk.kd[c]
                    else:
                        tg[i] = tg_pol[i]
                        kp[i], kd[i] = pol.kp, pol.kd
            q, v = d.qpos[self._jq], d.qvel[self._jv]
            tau = kp * (tg - q) - kd * v + ff
            self.motors.write(d, tau.reshape(-1))      # every actuator of the scene is a leg motor (4 x 12)
            mujoco.mj_step(m, d)
            for r in held:                             # the referee's hand on a held trunk
                d.qpos[r.rq:r.rq + 7] = self.held_pose[r.name]
                d.qvel[r.rv:r.rv + 6] = 0.0
            pol.advance_gait()
            for i, kk in step.items():                 # the policy's gait clock waits while the kicking foot swings
                h = kk.gait_hold()
                if h is not None:
                    pol.gait[i] = h
            for c in range(d.ncon):
                con = d.contact[c]
                g1, g2 = int(con.geom1), int(con.geom2)
                touched.add((g1, g2))
        return touched

    # ------------------------------------------------------------------ queries
    def ball_xy(self):
        return self.d.geom_xpos[self._bg][:2].copy()

    def ball_pos(self):
        return self.d.geom_xpos[self._bg].copy()

    def ball_v(self):
        return self.d.qvel[self._bv:self._bv + 2].copy()

    def t(self):
        return self.k * CONTROL_DT

    def clock(self):
        return self.period_k * CONTROL_DT

    def event(self, ev, **kw):
        self.events.append({**dict(ev=ev, k=self.k, t=round(self.t(), 3), period=self.period), **kw})

    # ------------------------------------------------------------------ one control step
    def advance(self):
        if self.stopped or self.done:
            raise RuntimeError("the world is stopped")
        for t, c in self.coaches.items():
            got = c.decide(self)
            link = getattr(c, "link", None)       # core 0.4.7 (core/parity.py): the seat's act timing (e = k + D + L)
            if link is None:
                pairs = got.items()
            else:
                cmds = [(name, cmd) for name, cmd in got.items() if cmd is not None]
                if cmds:
                    f = getattr(c, "info_steps", None)
                    link.submit(self.k, cmds, f(self.k) if f is not None else {"truth": self.k})
                pairs = link.due(self.k)
            for name, cmd in pairs:
                if cmd is not None:
                    self._set_prog(name, cmd)
        for r in ROBOTS:                        # in-place penalties: the robot stands (HSL Law 12.1)
            if self.inplace[r] is not None and self.prog[r]["type"] != "stand" and not self.kicking(r):
                self.prog[r] = dict(type="stand")
        cmds = np.array([self._cmd_now(r) for r in ROBOTS], float)
        pairs = self._physics_tick(cmds)
        for r in ROBOTS:                        # timed kicks: the swing has begun; tell the team when it is late
            p = self.prog[r]
            kk = p.get("kicker") if p["type"] == "kick" else None
            if kk is not None and p.get("at") is not None and kk.late is not None and not p.get("late_told"):
                p["late_told"] = True
                if kk.late > 0.02:
                    self.stats[r]["kicks_late"] += 1
                    self.event("kick_late", robot=r, late_s=round(kk.late, 2))
        self.k += 1
        if not (self.state in ("ready", "set") and not self.ready["clock"]):
            self.period_k += 1                  # the clock stands still in a period's first ready and set (Law 7.5)
        for n in self.joint:                    # the joint level: the referee lets go of a held robot
            if self.held.get(n) == self.k and not self.on_bench(n):
                self.event("released", robot=n)
        self._referee(pairs)
        self.snap()

    def snap(self):
        self.hist.append(dict(k=self.k, qpos=self.d.qpos.copy(), t=round(self.t(), 3), clock=round(self.clock(), 2),
                              period=self.period, score=dict(self.score)))

    # ------------------------------------------------------------------ the referee
    def _referee(self, pairs):
        d = self.d
        k = self.k
        # contacts of this step
        ball_by = set()
        opp = set()
        keeper_touch = post_touch = False
        for g1, g2 in pairs:
            r1, r2 = self._geom_robot.get(g1), self._geom_robot.get(g2)
            if self._bg in (g1, g2):
                o = g2 if g1 == self._bg else g1
                if o in self._geom_robot:
                    ball_by.add(self._geom_robot[o])
                elif o in self._post:
                    post_touch = True
            elif r1 and r2 and r1[0] != r2[0]:
                opp.add(tuple(sorted((r1, r2))))
            elif (r1 or r2) and (g1 in self._goal_geoms or g2 in self._goal_geoms):
                self.goal_contact_k[r1 or r2] = k
        for r in self.rob:                                  # distance walked
            xy = self.rob[r].xy(d)
            if not self.on_bench(r):
                self.stats[r]["distance_m"] += float(np.hypot(*(xy - self._prev_xy[r])))
            self._prev_xy[r] = xy
        bxy = self.ball_xy()
        # touches, passes
        retake = None
        # robots touching the ball in the same step: the one nearest the ball last (it is the last touch: kick-ins,
        # goal kicks, corners); sorted by name only on an exact tie (soccer-rc-1: by name alone, team B was always
        # the last touch of a simultaneous touch, which gave team A the out-of-play restarts of scrums)
        for r in sorted(ball_by, key=lambda r: (-float(np.hypot(*(self.rob[r].xy(d) - bxy))), r)):
            if k - self.ball_contact[r] > 10:
                self.stats[r]["touches"] += 1
                lt = self.last_touch
                if lt is not None and lt != r and lt[0] == r[0]:
                    self.stats[lt]["passes_completed"] += 1
                    self.event("pass", robot=lt, to=r)
                self.last_touch = r
                if self.fk:
                    if self.fk["kicker"] is None:
                        self.fk["kicker"] = r
                    elif r != self.fk["kicker"]:
                        self.fk["other"] = True
                if self.ko and r[0] == self.ko["team"] and np.hypot(*bxy) > CENTER_R:
                    self.ko["touched_outside"] = True
                if self.ko and r not in self.ko["touchers"]:
                    self.ko["touchers"].append(r)
                if self.ko and not self.ko["in_play"] and self.ko.get("kicker") and r != self.ko["kicker"]:
                    retake = r                                   # HSL Law 8.1: the designated kicker must kick off
                if self.pk and not self.pk["touched"] and r[0] == self.pk["team"]:
                    self.pk.update(touched=k, striker=r)
                elif self.pk and r == self.pk["striker"] and k - self.ball_contact[r] > 10 and \
                        np.hypot(*(bxy - self.pk["spot"])) > 0.3:
                    self.pk["second_touch"] = True
                if self.pso and r == self.pso["cur"]["keeper"] and self.pso["cur"].get("touched"):
                    self.pso["cur"]["saved"] = True
                if self.pso and r == self.pso["cur"]["striker"]:
                    cur = self.pso["cur"]
                    if not cur.get("touched"):
                        cur["touched"] = k
                    elif np.hypot(*(bxy - cur["spot"])) > 0.3 and k - self.ball_contact[r] > 10:
                        cur["second_touch"] = True
            self.ball_contact[r] = k
        if post_touch and self.pso and self.pso["cur"].get("touched"):
            self.pso["cur"]["post"] = True
        if retake is not None:
            self.event("kickoff_retaken", robot=retake, why="not the designated kicker")
            self.ko = None
            self.state = "set"
            self.ready = dict(kind="kickoff", k0=k, set_k0=k, clock=True, dur=0.0, ref=None)
            self.place_ball(0, 0)
            mujoco.mj_forward(self.m, d)
            return
        # robot-robot contact between opponents (pushing)
        gap = int(round(PUSH_GAP_S / CONTROL_DT))
        for (a, b) in sorted(opp):                                   # sorted: str hashing varies per process
            xa, xb = self.rob[a].xy(d), self.rob[b].xy(d)
            c = self.contact_opp.setdefault((a, b), dict(k0=k, k=k, va=0.0, vb=0.0, n=0, pa=xa, pb=xb))
            if k - c["k"] > gap:                                      # a new contact
                c.update(k0=k, va=0.0, vb=0.0, n=0, pa=xa, pb=xb)
            u = xb - xa
            u /= max(np.hypot(*u), 1e-6)
            c["k"] = k
            c["va"] += float(np.dot(self.rob[a].vel(d), u))          # a moving towards b
            c["vb"] += float(np.dot(self.rob[b].vel(d), -u))         # b moving towards a
            c["n"] += 1
            if self.state == "pso_kick":
                continue
            va, vb = c["va"] / c["n"], c["vb"] / c["n"]
            moved_b, moved_a = float(np.dot(xb - c["pb"], u)), float(np.dot(xa - c["pa"], -u))
            if moved_b > PUSH_DISPLACE_M and va > vb + PUSH_MIN_V and not self._kick_exempt(a):
                self._push_foul(a, f"pushing ({b} pushed back)")
                c.update(k0=k, va=0.0, vb=0.0, n=0, pa=xa, pb=xb)
            elif moved_a > PUSH_DISPLACE_M and vb > va + PUSH_MIN_V and not self._kick_exempt(b):
                self._push_foul(b, f"pushing ({a} pushed back)")
                c.update(k0=k, va=0.0, vb=0.0, n=0, pa=xa, pb=xb)
            elif (k - c["k0"]) * CONTROL_DT > PUSH_LONG_S:
                if max(va, vb) > 0.05:
                    self._push_foul(a if va >= vb else b, "pushing (contact over 5 s)")
                c.update(k0=k, va=0.0, vb=0.0, n=0, pa=xa, pb=xb)
        # penalties served (the timers stand still in the set state, HSL Law 12.2)
        for r in ROBOTS:
            p = self.penalty[r]
            if p and not p.get("pso") and self.state == "set":
                p["until"] += 1
            if p and not p.get("pso") and k >= p["until"]:
                self._release(r)
            if self.inplace[r] is not None and k >= self.inplace[r]:
                self.inplace[r] = None
                self.event("penalty_over", robot=r, in_place=True)
        # falls and get-ups
        for r in ROBOTS:
            if self.on_bench(r):
                continue
            rb = self.rob[r]
            if self.fallen[r] is None and rb.height(d) < FALL_Z:
                self.fallen[r] = k
                self._abort_kick(r)
                self.stats[r]["falls"] += 1
                self.event("fall", robot=r)
                self._judge_push(r)
            elif self.fallen[r] is not None and (k - self.fallen[r]) * CONTROL_DT >= GETUP_S and not self.on_bench(r):
                x, y = rb.xy(d)
                p = self.free_spot(r, x, y, r_ball=0.4)
                self.place(r, p[0], p[1], rb.yaw(d))
                self.fallen[r] = None
                self.event("get_up", robot=r)
        # leaving the field (HSL Law 12.5): off the carpet, or against the goalposts or the net for more than 5 s
        # (contact gaps up to 0.5 s count as one)
        if self.state != "pso_kick":
            for r in ROBOTS:
                if self.on_bench(r):
                    self.in_goal_k[r] = 0
                    continue
                xy = self.rob[r].xy(d)
                if off_carpet(xy):
                    self._penalize(r, "leaving the field")
                elif k - self.goal_contact_k[r] <= 25:
                    self.in_goal_k[r] += 1
                    if self.in_goal_k[r] * CONTROL_DT > GOAL_STUCK_S:
                        self._penalize(r, "leaving the field (against the goal more than 5 s)")
                        self.in_goal_k[r] = 0
                else:
                    self.in_goal_k[r] = 0
        mujoco.mj_forward(self.m, d)
        bxy = self.ball_xy()
        if self.state == "pso_kick":
            self._pso_step(bxy)
            return
        if self.state in ("ready", "set"):                   # HSL Law 7.1: no play; positions, motion in set
            self._ready_step()
            if self.ready is not None and self.ready["clock"] and self.state in ("ready", "set"):
                self._period_end()
            return
        if self.pk is not None and self._pk_step(bxy):
            return
        # kick-off: ball in play, illegal positions
        if self.ko and not self.ko["in_play"]:
            if np.hypot(*bxy) > 0.15 or (k - self.ko["k0"]) * CONTROL_DT >= KICKOFF_FREE_S:
                self.ko["in_play"] = True
                self.state = "play"
                self.event("ball_free")
            else:
                kt = self.ko["team"]
                for r in ROBOTS:
                    if self.on_bench(r):
                        continue
                    p = to_team(r[0], self.rob[r].xy(d))
                    in_circle = np.hypot(*p) < CENTER_R
                    kicker_ok = r[0] == kt and in_circle
                    if (p[0] > 0.05 and not kicker_ok) or (r[0] != kt and in_circle):
                        self._penalize(r, "illegal position at kick-off", counts=False)
        # ball holding
        for r in ROBOTS:
            if self.on_bench(r) or self.fallen[r] is not None:
                self.hold[r] = max(0, self.hold[r] - 1)
                continue
            if np.hypot(*(bxy - self.rob[r].xy(d))) < 0.35 and self._covers_ball(r, bxy):
                self.hold[r] += 1
                lim = HOLD_KEEPER_S if (GOALKEEPER and int(r[1:]) == GOALKEEPER       # Law 12.5.7: "at least one
                                        and in_own_area(to_team(r[0], self.rob[r].xy(d)), FOOT_TOL_M)) else HOLD_S
                if self.hold[r] * CONTROL_DT > lim:
                    self._penalize(r, "ball holding")
                    self.hold[r] = 0
            else:
                self.hold[r] = max(0, self.hold[r] - 1)
        # illegal defence: 2 v 2 at most one robot of a team in its own penalty area (a team cannot park both in its
        # goal); 5 v 5 at most three in its own goal area (HSL Law 12 illegal positioning)
        for t in TEAMS:
            area = in_own_area if N == 2 else in_own_goal_area
            inside = []
            for r in TEAM_ROBOTS[t]:
                if not self.on_bench(r) and area(to_team(t, self.rob[r].xy(d))):
                    inside.append(r)
                    if self.area_entry[r] is None:
                        self.area_entry[r] = k
                else:
                    self.area_entry[r] = None
            self.crowd[t] = self.crowd[t] + 1 if len(inside) > MAX_IN_AREA else 0
            if self.crowd[t] * CONTROL_DT > CROWD_S:
                if N == 2:
                    off = max(inside, key=lambda r: (np.hypot(*(self.rob[r].xy(d) - bxy)), r))
                    why = "illegal defence (two robots in the own penalty area)"
                else:                                   # the robot that entered last
                    off = max(inside, key=lambda r: (self.area_entry[r], r))
                    why = "illegal defence (more than three robots in the own goal area)"
                self._penalize(off, why, counts=False)
                self.crowd[t] = 0
        if self.fk is not None:
            self._free_kick_step(bxy)
        # goals
        bp = self.ball_pos()
        for s, scorer in ((1, "A"), (-1, "B")):
            if s * bp[0] > HALF_L + BALL_R and abs(bp[1]) < GOAL_W / 2 and bp[2] < GOAL_H:
                return self._goal(scorer)
        if BOARDS:
            if abs(bp[0]) > HALF_L + 0.4 or abs(bp[1]) > HALF_W + 0.4 or bp[2] < -0.5:
                return self._stop("ball_out", "dropped")
        elif abs(bp[1]) > HALF_W + BALL_R or abs(bp[0]) > HALF_L + BALL_R:
            self._ball_out(bp)
            bxy = self.ball_xy()
        bxy = self._clear_ball(bxy)
        bxy = self._untangle(bxy)
        # game stuck (HSL Law 8.3; distances from the robots' edges, the autoreferee's check_game_stuck)
        edge = {r: float(np.hypot(*(self.rob[r].xy(d) - bxy))) - ROBOT_R for r in ROBOTS if not self.on_bench(r)}
        near = [r for r, e in edge.items() if e <= LOCAL_STUCK_NEAR_M]
        if self.stuck_anchor is None or np.hypot(*(bxy - self.stuck_anchor)) > LOCAL_STUCK_M or \
                (self.fk is not None and not self.fk["in_play"]):         # no game stuck before a free kick is taken
            self.stuck_anchor, self.stuck_k, self.stuck_away_k = bxy, 0, 0
        else:                                             # 10 s of a still ball while robots are in proximity
            self.stuck_away_k = 0 if near else self.stuck_away_k + 1
            if self.stuck_away_k * CONTROL_DT > LOCAL_STUCK_GAP_S:
                self.stuck_k = 0                          # nobody near it: the 10 s start again
            elif near:
                self.stuck_k += 1
        if BOARDS and self.state == "play" and self.stuck_k * CONTROL_DT > BOARD_STUCK_S and self._at_board(bxy):
            self._replace_ball(bxy)                       # instead of kick-ins, goal kicks and corners
            bxy = self.ball_xy()
            self.stuck_anchor, self.stuck_k = bxy, 0
        if self.stuck_k * CONTROL_DT > LOCAL_STUCK_S and near and self.state == "play":
            nearest = min(near, key=lambda r: (edge[r], r))
            self._penalize(nearest, "local game stuck", counts=False)
            self.stuck_anchor, self.stuck_k = bxy, 0
        self.global_k = 0 if any(e <= GLOBAL_STUCK_NEAR_M for e in edge.values()) else self.global_k + 1
        if self.global_k * CONTROL_DT > GLOBAL_STUCK_S:
            self._allow_time(self.global_k * CONTROL_DT + READY_S + SET_S)
            return self._stop("global_game_stuck", "dropped")
        if self.still_anchor is None or np.hypot(*(bxy - self.still_anchor)) > LOCAL_STUCK_M or \
                self.state != "play" or (self.fk is not None and not self.fk["in_play"]):
            self.still_anchor, self.still_k = bxy, 0
        else:
            self.still_k += 1
        if self.still_k * CONTROL_DT > STILL_STUCK_S:  # nobody plays a still ball (STILL_STUCK_S): dropped ball
            self._allow_time(self.still_k * CONTROL_DT + READY_S + SET_S)     # Law 7.6 as for any global game stuck
            return self._stop("global_game_stuck", "dropped", why="ball still")
        self._period_end()

    def _clear_ball(self, bxy):
        """Clear Ball (HSL Law 12.5; the autoreferee's clear_ball): a ball stuck between a robot's legs (touching it,
        its centre within ROBOT_R of the trunk) for CLEAR_BALL_S is placed CLEAR_BALL_M in front of the robot's edge
        along its heading (on the field); no penalty. At most one robot's per step (by name). Returns the ball's xy."""
        d, k = self.d, self.k
        deb = int(round(TOUCH_DEBOUNCE_S / CONTROL_DT))
        play = self.state in ("play", "kickoff")
        for r in ROBOTS:
            xy = self.rob[r].xy(d)
            if not play or self.on_bench(r) or k - self.ball_contact[r] > deb or np.hypot(*(bxy - xy)) >= ROBOT_R:
                self.clear_k[r] = None
                continue
            if self.clear_k[r] is None:
                self.clear_k[r] = k
            if (k - self.clear_k[r]) * CONTROL_DT >= CLEAR_BALL_S - 1e-9:
                self.clear_k[r] = None
                yaw = self.rob[r].yaw(d)
                dist = ROBOT_R + BALL_R + CLEAR_BALL_M
                x = float(np.clip(xy[0] + dist * math.cos(yaw), -(HALF_L - BALL_R), HALF_L - BALL_R))
                y = float(np.clip(xy[1] + dist * math.sin(yaw), -(HALF_W - BALL_R), HALF_W - BALL_R))
                self.place_ball(x, y)
                mujoco.mj_forward(self.m, d)
                self.event("clear_ball", robot=r)
                return self.ball_xy()
        return bxy

    def _untangle(self, bxy):
        """Untangling (HSL Law 12.8): two opponents locked together (in contact with each other within PUSH_GAP_S, or
        both touching the ball within TOUCH_DEBOUNCE_S) for UNTANGLE_S while neither trunk nor the ball moves more
        than UNTANGLE_MOVE_M are separated without a penalty: each straight away from the ball until its edge is
        UNTANGLE_BALL_M from it (the two at least 2 ROBOT_R + 0.2 m apart; clear of the other robots), heading kept.
        Returns the ball's xy."""
        d, k = self.d, self.k
        deb, gap = int(round(TOUCH_DEBOUNCE_S / CONTROL_DT)), int(round(PUSH_GAP_S / CONTROL_DT))
        if self.state not in ("play", "kickoff"):
            self.tangle = {}
            return bxy
        for a in TEAM_ROBOTS["A"]:
            for b in TEAM_ROBOTS["B"]:
                key = (a, b)
                if any(self.on_bench(r) or self.fallen[r] is not None for r in key):
                    self.tangle.pop(key, None)
                    continue
                c = self.contact_opp.get(key)
                touching = c is not None and k - c["k"] <= gap
                wedged = k - self.ball_contact[a] <= deb and k - self.ball_contact[b] <= deb
                if not (touching or wedged):
                    self.tangle.pop(key, None)
                    continue
                xa, xb = self.rob[a].xy(d), self.rob[b].xy(d)
                t = self.tangle.get(key)
                if t is None or max(np.hypot(*(xa - t["pa"])), np.hypot(*(xb - t["pb"])),
                                    np.hypot(*(bxy - t["ball"]))) > UNTANGLE_MOVE_M:
                    self.tangle[key] = dict(k0=k, pa=xa, pb=xb, ball=bxy.copy())
                    continue
                if (k - t["k0"]) * CONTROL_DT < UNTANGLE_S - 1e-9:
                    continue
                self._separate(a, b, bxy)
                return self.ball_xy()
        return bxy

    def _separate(self, a, b, bxy):
        d = self.d
        far = ROBOT_R + UNTANGLE_BALL_M
        pos = {}
        for r, o in ((a, b), (b, a)):
            xy = self.rob[r].xy(d)
            u = xy - bxy
            n = float(np.hypot(*u))
            if n < 1e-3:                                 # on the ball: away from the other robot
                u = xy - self.rob[o].xy(d)
                n = max(float(np.hypot(*u)), 1e-6)
            pos[r] = bxy + max(n, far) * u / n
        sep = 2 * ROBOT_R + 0.2
        v = pos[b] - pos[a]
        n = float(np.hypot(*v))
        if n < sep:                                      # both on one side of the ball: apart, symmetrically
            v = v / n if n > 1e-6 else np.array([-(pos[a] - bxy)[1], (pos[a] - bxy)[0]]) / far
            pos[a], pos[b] = pos[a] - 0.5 * (sep - n) * v, pos[b] + 0.5 * (sep - n) * v
        for r in (a, b):
            p = self.free_spot(r, pos[r][0], pos[r][1], ignore=(a, b), r_ball=far)
            self.place(r, float(p[0]), float(p[1]), self.rob[r].yaw(d))
        self.contact_opp.pop((a, b), None)
        self.tangle.pop((a, b), None)
        mujoco.mj_forward(self.m, d)
        self.event("untangled", robots=[a, b])

    def _allow_time(self, lost_s):
        """HSL Law 7.6 Allowance for time lost (ALLOWANCE_ROUND_S): the period runs on by its time lost rounded up to
        whole minutes, at most ALLOWANCE_MAX_S; told at once (event time_added, referee added_s)."""
        self.lost_s += float(lost_s)
        added = min(ALLOWANCE_MAX_S, ALLOWANCE_ROUND_S * math.ceil(round(self.lost_s / ALLOWANCE_ROUND_S, 6)))
        if added != self.added_s:
            self.added_s = added
            self.event("time_added", added_s=added, lost_s=round(self.lost_s, 2), why="global game stuck")

    def _period_end(self):
        """The period's end: HALF_S plus the added time (Law 7.6, _allow_time); ball stop rule: up to BALL_STOP_EXT_S
        while the ball rolls in play."""
        if self.clock() < HALF_S + self.added_s:
            return
        if self.state not in ("ready", "set") and float(np.hypot(*self.ball_v())) > 0.2 and \
                self.extension_k * CONTROL_DT < BALL_STOP_EXT_S:
            self.extension_k += 1
            return
        self.extension_k = 0
        for r in ROBOTS:
            self.penalty[r] = None                          # removal and in-place penalties end with the half
            self.inplace[r] = None                          # (HSL Law 12.1, 12.2)
        self.pk = self.fk = self.ko = None
        self.lost_s, self.added_s = 0.0, 0.0                # the allowance is per period (Law 7.6)
        if self.period == 1:
            self.kickoff_team = OTHER[self.first_kickoff]
            self._stop("half_time", "half")
            self.period, self.period_k = 2, 0
            return
        if self.score["A"] != self.score["B"]:
            return self._finish("full_time", "regulation")
        self._stop("full_time", "pso")
        self.period, self.period_k = "pso", 0

    # ------------------------------------------------------------------ out of play and free kicks (5 v 5; HSL Laws 9, 13, 15-17)
    def _ball_out(self, bp):
        """The whole ball left the field (not a goal): kick-in, goal kick or corner kick, by the last touch."""
        lt = self.last_touch[0] if self.last_touch else None
        if abs(bp[1]) > HALF_W + BALL_R:                         # over a touchline: kick-in (indirect)
            team = OTHER[lt] if lt else ("A" if bp[0] < 0 else "B")
            spot = (float(np.clip(bp[0], -HALF_L + 0.3, HALF_L - 0.3)), float(np.sign(bp[1]) * HALF_W))
            return self._free_kick(team, "kick_in", spot)
        s = 1.0 if bp[0] > 0 else -1.0
        defending = "B" if s > 0 else "A"
        sy = 1.0 if bp[1] >= 0 else -1.0
        if lt == defending:                                     # corner kick for the attackers
            return self._free_kick(OTHER[defending], "corner_kick", (s * HALF_L, sy * HALF_W))
        return self._free_kick(defending, "goal_kick", (s * (HALF_L - GOAL_AREA[0]), sy * GOAL_AREA[1] / 2))

    def _clear_spot(self, name, xy, spot, radius, avoid_area=None):
        """Where the referee moves an opponent at a free kick: the nearest point on a ring around the ball outside the
        avoidance radius (and outside the kicking team's penalty area at a goal kick), on the field, clear of robots."""
        d = self.d
        others = [self.rob[o].xy(d) for o in ROBOTS if o != name and not self.on_bench(o)]
        best = None
        sgn = 1.0 if name[0] == "A" else -1.0              # candidates in the robot's team frame (mirror symmetry)
        for rr in (radius + 0.45, radius + 0.9, radius + 1.4, radius + 2.0):
            for j in range(36):
                a = 2 * np.pi * j / 36
                p = np.asarray(spot) + sgn * rr * np.array([np.cos(a), np.sin(a)])
                if abs(p[0]) > HALF_L - 0.3 or abs(p[1]) > HALF_W - 0.3:
                    continue
                if avoid_area and in_own_area(to_team(avoid_area, p), 0.45):
                    continue
                if any(np.hypot(*(p - o)) < 0.65 for o in others):
                    continue
                c = (float(np.hypot(*(p - xy))), j)
                if best is None or c < best[0]:
                    best = (c, p)
            if best is not None:
                return best[1]
        return np.asarray(xy)

    def _fk_violator(self, r, team, kind, spot, margin):
        """An opponent of the free kick's team inside its avoidance region (the centre circle radius around the ball;
        at a goal kick also the kicking team's penalty area); a robot on its own goal line between the posts is exempt,
        any of them (HSL Law 13.3.2 "unless they are on their own goal line between the goalposts"; world soccer-rc-4:
        up to soccer-rc-3 only the goalkeeper)."""
        xy = self.rob[r].xy(self.d)
        p = to_team(r[0], xy)
        if p[0] < -(HALF_L - 0.5) and abs(p[1]) < GOAL_W / 2:
            return False
        if np.hypot(*(xy - np.asarray(spot))) < CENTER_R - margin:
            return True
        return kind == "goal_kick" and in_own_area(to_team(team, xy), -margin)

    def _free_kick(self, team, kind, spot):
        """Award a free kick: the referee places the ball and play goes on at once (no stoppage, no review); the
        opponents must leave the avoidance region themselves (HSL Law 13.3): FK_LEAVE_S to get out, then an
        opponent clearly inside it is penalized for illegal positioning."""
        spot = self._clear_ball_spot(spot)
        self.place_ball(*spot)
        self.last_touch = None
        self.pk = None
        self.stuck_anchor, self.stuck_k, self.global_k = np.asarray(spot, float), 0, 0
        self.still_anchor = None
        self.fk = dict(team=team, kind=kind, k0=self.k, spot=np.asarray(spot, float), in_play=False, kicker=None,
                       other=False, indirect=kind == "kick_in")
        self.restarts[team][kind] += 1
        mujoco.mj_forward(self.m, self.d)
        self.event("free_kick", team=team, kind=kind)

    def _clear_ball_spot(self, spot):
        """The referee does not put the ball into a robot: the nearest point clear of every robot by 0.4 m, from the
        spot towards the centre of the field in 5 cm steps (at most 1 m)."""
        sp = np.asarray(spot, float)
        robots = [self.rob[r].xy(self.d) for r in ROBOTS if not self.on_bench(r)]
        u = -sp / max(float(np.hypot(*sp)), 1e-6)
        for i in range(21):
            q = sp + 0.05 * i * u
            if all(float(np.hypot(*(q - o))) >= 0.4 for o in robots):
                return (float(q[0]), float(q[1]))
        return (float(sp[0]), float(sp[1]))

    def _free_kick_step(self, bxy):
        fk = self.fk
        if not fk["in_play"]:
            if np.hypot(*(bxy - fk["spot"])) > 0.15 or (self.k - fk["k0"]) * CONTROL_DT >= FREE_KICK_S:
                fk["in_play"] = True
                self.event("ball_free", kind=fk["kind"])
            else:
                for r in TEAM_ROBOTS[OTHER[fk["team"]]]:
                    if (self.k - fk["k0"]) * CONTROL_DT < FK_LEAVE_S:
                        break
                    if not self.on_bench(r) and self._fk_violator(r, fk["team"], fk["kind"], fk["spot"], FK_GRACE_M):
                        self._penalize(r, "illegal position at a free kick", counts=False)
        elif fk["other"] or (fk["kicker"] is None and (self.k - fk["k0"]) * CONTROL_DT >= FREE_KICK_S + 2.0):
            self.fk = None                                       # the free kick is over (indirect rule satisfied)

    @staticmethod
    def _at_board(b):
        return abs(b[1]) > HALF_W - BOARD_ZONE_M or (abs(b[0]) > HALF_L - BOARD_ZONE_M and abs(b[1]) > GOAL_W / 2)

    def _replace_ball(self, b):
        """The ball rests against a board (no robot moved it 0.3 m in 3 s): the referee moves it 1 m straight inwards
        (at a corner diagonally), further in if a robot stands there; play goes on."""
        inward = np.array([-np.sign(b[0]) if abs(b[0]) > HALF_L - BOARD_ZONE_M else 0.0,
                           -np.sign(b[1]) if abs(b[1]) > HALF_W - BOARD_ZONE_M else 0.0])
        inward /= max(np.hypot(*inward), 1e-9)
        robots = [self.rob[r].xy(self.d) for r in ROBOTS if not self.on_bench(r)]
        p = b + BOARD_MOVE_M * inward
        for dist in (1.0, 1.3, 1.6, 2.0, 2.5):
            q = b + dist * inward
            if all(np.hypot(*(q - o)) >= 0.45 for o in robots):
                p = q
                break
        self.place_ball(float(p[0]), float(p[1]))
        self.last_touch = None
        mujoco.mj_forward(self.m, self.d)
        self.event("ball_replaced", why="the ball rested against a board")

    def _kick_exempt(self, o):
        """HSL Law 12: a robot kicking the ball close to it is not pushing."""
        return self.kicking(o) and np.hypot(*(self.ball_xy() - self.rob[o].xy(self.d))) < 1.3

    def _judge_push(self, r):
        """HSL Law 12 pushing: an opponent that pushed the fallen robot over (contact in the last 0.5 s, moving
        towards it faster than it moved towards the opponent) gets a removal penalty."""
        d, k = self.d, self.k
        best = None
        for (a, b), c in self.contact_opp.items():
            if r not in (a, b) or (k - c["k"]) * CONTROL_DT > PUSH_WINDOW_S or c["n"] == 0:
                continue
            o = b if a == r else a
            v_o = (c["vb"] if a == r else c["va"]) / c["n"]
            v_r = (c["va"] if a == r else c["vb"]) / c["n"]
            if v_o > PUSH_MIN_V and v_o - v_r > PUSH_MIN_V and (best is None or v_o - v_r > best[1]):
                best = (o, v_o - v_r)
        if best and self.state != "pso_kick" and self.fallen[best[0]] is None:
            o = best[0]
            if self._kick_exempt(o):
                return                                     # a kicking robot near the ball is not pushing
            self.stats[r]["pushed_over"] += 1
            self._penalize(o, f"pushing ({r} fell)")

    def _goal(self, scorer):
        lt = self.last_touch
        fk = self.fk
        if fk and fk["kicker"] is not None and not fk["other"] and fk["kicker"][0] == fk["team"]:
            s = 1.0 if scorer == "A" else -1.0                 # the goal at x = s * HALF_L
            sy = 1.0 if self.ball_xy()[1] >= 0 else -1.0
            if scorer != fk["team"]:                             # straight into its own goal: corner kick (HSL Law 13)
                self.event("no_goal", team=scorer, why="a free kick went straight into the kicking team's own goal")
                return self._free_kick(scorer, "corner_kick", (s * HALF_L, sy * HALF_W))
            if fk["indirect"]:                                   # a kick-in scores only after another touch
                self.event("no_goal", team=scorer, why="a kick-in went into the goal without another touch")
                return self._free_kick(OTHER[scorer], "goal_kick", (s * (HALF_L - GOAL_AREA[0]), sy * GOAL_AREA[1] / 2))
        if self.ko and scorer == self.ko["team"] and not self._kickoff_goal_ok():
            self.event("no_goal", team=scorer, why="kick-off team scored without touching the ball outside the centre "
                       "circle" if self._kicking_on() < 3 else "kick-off team scored before two robots touched the ball")
            self.kickoff_team = OTHER[scorer]
            return self._stop("no_goal", "kickoff", team=scorer)
        self.score[scorer] += 1
        who = None
        if lt is not None:
            who = lt
            if lt[0] == scorer:
                self.stats[lt]["goals"] += 1
            else:
                self.stats[lt]["own_goals"] += 1
        g = dict(team=scorer, robot=who, own_goal=bool(who and who[0] != scorer), k=self.k, period=self.period,
                 clock=round(self.clock(), 2), score=dict(self.score))
        self.goals.append(g)
        self.event("goal", **g)
        if abs(self.score["A"] - self.score["B"]) >= MERCY_DIFF:
            return self._finish("goal", "mercy")
        self.kickoff_team = OTHER[scorer]
        return self._stop("goal", "kickoff", team=scorer, robot=who)

    def _kicking_on(self):
        return sum(1 for r in TEAM_ROBOTS[self.ko["team"]] if not self.on_bench(r))

    def _kickoff_goal_ok(self):
        """HSL Law 8.1: with three or more robots on the field the kick-off team scores only after two different
        robots touched the ball; with two or fewer, after its kick-off robot touched it outside the centre circle."""
        if self._kicking_on() >= 3:
            return len(self.ko["touchers"]) >= 2
        return self.ko["touched_outside"]

    def _stop(self, kind, restart, **info):
        self.review_hist = list(self.hist)
        st = dict(kind=kind, k=self.k, t=round(self.t(), 3), period=self.period, score=dict(self.score), **info)
        self.stops.append(st)
        self.event("stoppage", **st)
        self.last_touch = None
        if restart == "pso":
            self._pso_setup()
        else:
            self._restart(restart)
        self.stopped = st

    def _finish(self, kind, how, winner=None):
        self.review_hist = list(self.hist)
        if winner is None:
            winner = "A" if self.score["A"] > self.score["B"] else "B"
        self.done, self.winner, self.end_reason = True, winner, how
        st = dict(kind=kind, k=self.k, t=round(self.t(), 3), period=self.period, score=dict(self.score), final=True)
        self.stops.append(st)
        self.event("end", winner=winner, how=how, score=dict(self.score))

    def resume(self):
        self.stopped = None

    # ------------------------------------------------------------------ penalty shoot-out (HSL Law 14)
    def _pso_setup(self):
        if self.pso is None:                             # HSL Law 14.2: every kick at the same goal (by seed)
            g = 1.0 if np.random.default_rng([self.seed, 778]).random() < 0.5 else -1.0
            self.pso = dict(kicks=[], first=self.first_kickoff, goal_x=g * HALF_L)
        n = len(self.pso["kicks"])
        team = self.pso["first"] if n % 2 == 0 else OTHER[self.pso["first"]]
        j = n // 2
        if N == 2:                                       # strikers 1, 2, 1, ...; keeper the robot with that number
            striker = TEAM_ROBOTS[team][j % 2]
            keeper = TEAM_ROBOTS[OTHER[team]][j % 2]
        else:                                            # strikers the field players 2, 3, 4, 5, 2, ...; the goalkeeper
            field = [r for r in TEAM_ROBOTS[team] if int(r[1:]) != GOALKEEPER]
            striker = field[j % len(field)]
            keeper = TEAM_ROBOTS[OTHER[team]][GOALKEEPER - 1]
        g = 1.0 if self.pso["goal_x"] > 0 else -1.0     # world x sign of the shoot-out goal
        spot = (g * (HALF_L - PEN_MARK), 0.0)
        self.place_ball(*spot)
        for r in ROBOTS:
            self.penalty[r] = None
            self.inplace[r] = None
            self.fallen[r] = None
        dy = self._jitter(30, 0.1)[0]
        # the striker on the edge of the penalty area facing the ball and the goal, the keeper on the goal line
        self.place(striker, g * (HALF_L - PEN_AREA[0] - 0.05), g * (0.15 + dy), 0.0 if g > 0 else np.pi)
        self.place(keeper, g * (HALF_L - 0.15), 0.0, np.pi if g > 0 else 0.0)
        for r in ROBOTS:
            if r not in (striker, keeper):
                self.penalty[r] = dict(until=10 ** 12, why="not in this penalty kick", pso=True)
                self._to_bench(r)
        self.pso["cur"] = dict(n=n, team=team, striker=striker, keeper=keeper, k0=self.k, spot=np.array(spot),
                               touched=None, saved=False, post=False, second_touch=False, still=0)
        self.state = "pso_kick"
        self.ko = None
        self.fk = None
        mujoco.mj_forward(self.m, self.d)
        self.event("pso_kick_setup", n=n + 1, team=team, striker=striker, keeper=keeper)

    def _pso_step(self, bxy):
        cur, d = self.pso["cur"], self.d
        bp = self.ball_pos()
        team = cur["team"]
        s = 1 if self.pso["goal_x"] > 0 else -1
        res = None
        if s * bp[0] > HALF_L + BALL_R and abs(bp[1]) < GOAL_W / 2 and bp[2] < GOAL_H:
            res = "goal"
        elif not cur["touched"]:
            kx = s * self.rob[cur["keeper"]].xy(d)[0]
            if kx < HALF_L - KEEPER_LINE_M or self.fallen[cur["keeper"]] is not None:
                res = "goal"                              # the keeper left its goal line (or fell) before the kick
                cur["keeper_off_line"] = True
            elif (self.k - cur["k0"]) * CONTROL_DT >= PSO_TIME_S:
                res = "no_kick"
        else:
            if float(np.hypot(*self.ball_v())) < 0.05:
                cur["still"] += 1
            else:
                cur["still"] = 0
            end = cur["second_touch"] or cur["still"] * CONTROL_DT >= 0.5 or \
                (self.k - cur["k0"]) * CONTROL_DT >= PSO_TIME_S + 10.0
            if end:
                if cur["saved"]:
                    res = "saved"
                elif cur["post"]:
                    res = "post"
                elif s * bp[0] > HALF_L - 0.3:
                    res = "wide"
                else:
                    res = "other"
        if res is None:
            return
        kick = dict(n=cur["n"] + 1, team=team, striker=cur["striker"], keeper=cur["keeper"], result=res,
                    category=PSO_CATEGORIES.index(res), k=self.k)
        if res == "goal":
            self.stats[cur["striker"]]["shootout_goals"] += 1
        self.pso["kicks"].append(kick)
        self.event("pso_kick", **kick)
        w = self._pso_winner()
        if w:
            self.review_hist = list(self.hist)
            return self._finish("pso_kick", w[1], winner=w[0])
        self.review_hist = list(self.hist)
        st = dict(kind="pso_kick", k=self.k, t=round(self.t(), 3), period="pso", score=dict(self.score), kick=kick)
        self.stops.append(st)
        self.event("stoppage", **st)
        self._pso_setup()
        self.stopped = st

    def pso_score(self):
        if not self.pso:
            return None
        return {t: sum(1 for x in self.pso["kicks"] if x["team"] == t and x["result"] == "goal") for t in TEAMS}

    def _pso_winner(self):
        kicks = self.pso["kicks"]
        first, second = self.pso["first"], OTHER[self.pso["first"]]
        reg = kicks[:2 * PSO_KICKS]
        g = {t: sum(1 for x in reg if x["team"] == t and x["result"] == "goal") for t in TEAMS}
        taken = {t: sum(1 for x in reg if x["team"] == t) for t in TEAMS}
        if len(kicks) <= 2 * PSO_KICKS:
            for t in TEAMS:
                o = OTHER[t]
                if g[t] > g[o] + (PSO_KICKS - taken[o]):
                    return (t, "pso")
            return None
        sd = kicks[2 * PSO_KICKS:]
        if len(sd) % 2:
            return None
        a, b = sd[-2], sd[-1]
        if a["category"] != b["category"]:
            return (a["team"] if a["category"] < b["category"] else b["team"], "pso_sudden_death")
        if len(sd) // 2 >= PSO_SD_ROUNDS:
            coin = first if np.random.default_rng([self.seed, 777]).random() < 0.5 else second
            return (coin, "pso_coin_toss")
        return None

    # ------------------------------------------------------------------ evidence
    def state_sha(self):
        h = hashlib.sha256()
        for a in (self.d.qpos, self.d.qvel, np.array([self.d.time, self.k, self.score["A"], self.score["B"]])):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        return h.hexdigest()

    def acts_sha(self):
        return hashlib.sha256(json.dumps(self.acts, sort_keys=True, default=jdefault).encode()).hexdigest()

    def summary(self):
        return dict(score=dict(self.score), winner=self.winner, end_reason=self.end_reason, steps=self.k,
                    goals=self.goals, stops=self.stops, pso=None if not self.pso else dict(
                        kicks=self.pso["kicks"], first=self.pso["first"], score=self.pso_score()),
                    stats=self.stats, team_offenses=self.team_offenses, team_size=N, restarts=self.restarts)

    # ------------------------------------------------------------------ what a robot knows about itself
    def self_state(self, name, team_frame=True):
        d, r = self.d, self.rob[name]
        t = name[0]
        xy, v = r.xy(d), r.vel(d)
        yaw = r.yaw(d)
        q = d.sensordata[r.s_quat:r.s_quat + 4]
        w, x, y, z = q
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        p = self.prog[name]
        if p["type"] == "kick" and p["style"] == "swing":
            kk = p["kicker"]
            rec = p.get("recover_k")
            cmd = dict(type="kick", style="swing", power=p["power"], aim=p["aim"], foot=p.get("foot", "right"),
                       phase="ready" if kk is None else "recover" if rec is not None else kk.phase(),
                       ends_in_s=round(SWING_NOMINAL_S if kk is None else max(0, rec - self.k) * CONTROL_DT
                                       if rec is not None else kk.remaining_s() + SWING["recover_s"], 2))
            if p.get("at") is not None:          # the timed kick: its point (team frame) and time
                xy = to_team(t, np.array(p["at"][1:]))
                left = p["at"][0] - (self.k - p["k_at"]) * CONTROL_DT
                cmd["at"] = [round(max(left, 0.0), 2), round(float(xy[0]), 3), round(float(xy[1]), 3)]
                cmd["late_s"] = None if kk is None else kk.late
        elif p["type"] == "kick" and p.get("style") == "step":   # the in-walk kick (soccer-2v2-8)
            kk = p.get("kicker")
            cmd = dict(type="kick", style="step", power=p["power"], aim=p.get("aim", 0.0), foot=p.get("foot", "right"),
                       v=[round(float(x), 3) for x in (p.get("v") or STEP["v_default"])],
                       phase="recover" if p.get("recover_k") is not None else ("ready" if kk is None else kk.phase()))
        elif p["type"] == "kick":
            i = self.k - p["k0"]
            if i < p["n0"]:
                ph, left = "stand", p["n0"] - i + p["n1"] + p["n2"]
            elif p["k_end"] is None:
                ph, left = "run", max(0, p["n0"] + p["n1"] - i) + p["n2"]
            else:
                ph, left = "after", p["k_end"] + p["n2"] - i
            cmd = dict(type="kick", style="push", power=p["power"], phase=ph, ends_in_s=round(left * CONTROL_DT, 2))
        else:
            cmd = dict(p) if p["type"] == "walk" else dict(type="stand")
        cmd["walk_now"] = [round(float(x), 3) for x in self.cmd_lim[name].cmd]    # after the command rate limit
        pen = self.penalty[name]
        return dict(robot=name, pose=dict(x=round(float(to_team(t, xy)[0]), 3), y=round(float(to_team(t, xy)[1]), 3),
                                          yaw=round(yaw_to_team(t, yaw), 4)),
                    velocity=dict(vx=round(float(to_team(t, v)[0]), 3), vy=round(float(to_team(t, v)[1]), 3)),
                    imu=dict(roll=round(roll, 4), pitch=round(pitch, 4), yaw=round(yaw_to_team(t, yaw), 4)),
                    trunk_height=round(r.height(d), 3), fallen=self.fallen[name] is not None,
                    penalized=self._pen_info(name),
                    command=cmd, joint_pos=[round(float(x), 4) for x in d.qpos[r.jq]])

    def referee(self, team):
        """What the game controller tells a team (its own frame)."""
        o = OTHER[team]
        out = dict(score=dict(us=self.score[team], them=self.score[o]), period=self.period,
                   clock_s=round(self.clock(), 2), half_s=HALF_S, added_s=self.added_s, state=self.state,
                   kickoff=None if not self.ko else dict(ours=self.ko["team"] == team, ball_in_play=self.ko["in_play"]),
                   free_kick=None if not self.fk else dict(ours=self.fk["team"] == team, kind=self.fk["kind"],
                                                           ball_in_play=self.fk["in_play"]),
                   penalties={("us" if r[0] == team else "them") + r[1:]: self._pen_info(r) for r in ROBOTS},
                   done=self.done, game_controller=self.gc(team),
                   goalkeeper=None if not GOALKEEPER else str(GOALKEEPER),
                   penalty_kick=None if not (self.pk or (self.ready and self.ready["kind"] == "penalty_kick")) else
                   dict(ours=(self.pk or self.ready)["team"] == team,
                        keeper=(lambda kp: None if kp is None else ("us" if kp[0] == team else "them") + kp[1:])(
                            (self.pk or self.ready).get("keeper")),
                        striker_touched=bool(self.pk and self.pk["touched"])))
        if self.pso:
            cur = self.pso.get("cur") or {}
            out["shootout"] = dict(score=dict(us=self.pso_score()[team], them=self.pso_score()[o]),
                                   kicks=[dict(n=k["n"], by="us" if k["team"] == team else "them",
                                               striker=("us" if k["striker"][0] == team else "them") + k["striker"][1:],
                                               result=k["result"]) for k in self.pso["kicks"]],
                                   goal_x=round(float(to_team(team, (self.pso["goal_x"], 0.0))[0]), 3),
                                   current=None if self.done or not cur else dict(
                                       n=cur["n"] + 1, we_shoot=cur["team"] == team,
                                       striker=("us" if cur["striker"][0] == team else "them") + cur["striker"][1:],
                                       keeper=("us" if cur["keeper"][0] == team else "them") + cur["keeper"][1:]))
        return out

    def _pen_info(self, r):
        p = self.penalty[r]
        if p:
            return dict(why=p["why"], remaining_s=None if p.get("pso") else
                        round(max(0, p["until"] - self.k) * CONTROL_DT, 2), in_place=False)
        if self.inplace[r] is not None:
            return dict(why="motion in set", remaining_s=round(max(0, self.inplace[r] - self.k) * CONTROL_DT, 2),
                        in_place=True)
        return None

    SET_PLAY = {"kick_in": "throw_in", "goal_kick": "goal_kick", "corner_kick": "corner_kick",
                "direct_free_kick": "direct_free_kick"}

    def gc(self, team):
        """The GameController's view for a team (HSL Law 7.1; the official GameController's RoboCupGameControlData:
        state, setPlay, kickingTeam, secondary time), names in lower case."""
        dt = CONTROL_DT
        st, sp, kt, secs = "playing", "none", None, None
        if self.done:
            st = "finished"
        elif self.stopped and self.stopped["kind"] in ("half_time", "full_time"):
            st = "finished"
        elif self.state in ("ready", "set"):
            rd = self.ready
            st = self.state
            if rd["kind"] == "kickoff":
                kt = self.kickoff_team
            elif rd["kind"] == "penalty_kick":
                kt, sp = rd["team"], "penalty_kick"
            secs = rd["dur"] - (self.k - rd["k0"]) * dt if st == "ready" else SET_S - (self.k - rd["set_k0"]) * dt
        elif self.pk is not None:
            kt, sp, secs = self.pk["team"], "penalty_kick", PK_TIME_S - (self.k - self.pk["k0"]) * dt
        elif self.fk is not None and not self.fk["in_play"]:
            kt, sp = self.fk["team"], self.SET_PLAY[self.fk["kind"]]
            secs = FREE_KICK_S - (self.k - self.fk["k0"]) * dt
        elif self.ko is not None and not self.ko["in_play"]:
            kt, secs = self.ko["team"], KICKOFF_FREE_S - (self.k - self.ko["k0"]) * dt
        return dict(state=st, set_play=sp, kicking_team=None if kt is None else ("us" if kt == team else "them"),
                    secs_remaining=None if secs is None else round(max(0.0, secs), 2),
                    phase="penalty_shoot_out" if self.period == "pso" else "normal", first_half=self.period == 1,
                    stopped=bool(self.stopped),
                    kick_off_kicker=None if not (self.ko and self.ko.get("kicker")) else
                    ("us" if self.ko["kicker"][0] == team else "them") + self.ko["kicker"][1:])

    def joint_state(self, name, team_frame=True):
        """The joint level's proprioception of one robot (what the real T1's encoders and IMU give, plus D14's exact
        pose): joint velocities, the trunk's attitude (team frame), gyro and accelerometer (trunk frame), the trunk's
        3-D velocity (team frame), the row in effect, the referee's hold."""
        d, r = self.d, self.rob[name]
        t = name[0]
        q = d.qpos[r.rq + 3:r.rq + 7].copy()
        if t == "B" and team_frame:                     # turn the attitude by 180 degrees about z
            q = _quat_mul(np.array([0.0, 0.0, 0.0, 1.0]), q)
        v = d.qvel[r.rv:r.rv + 3].copy()
        vxy = to_team(t, v[:2]) if team_frame else v[:2]
        plan = self.jplan.get(name)
        return dict(joint_vel=[round(float(x), 4) for x in d.qvel[r.jv]],
                    trunk_quat=[round(float(x), 6) for x in q],
                    gyro=[round(float(x), 5) for x in d.sensordata[r.s_gyro:r.s_gyro + 3]],
                    accelerometer=[round(float(x), 4) for x in d.sensordata[r.s_acc:r.s_acc + 3]],
                    trunk_pos_z=round(float(d.qpos[r.rq + 2]), 4),
                    trunk_vel=[round(float(vxy[0]), 4), round(float(vxy[1]), 4), round(float(v[2]), 4)],
                    row=[round(float(x), 5) for x in self.jrow.get(name, np.zeros(12))],
                    plan_rows_left=0 if plan is None else max(0, len(plan[1]) - (self.k - plan[0])),
                    held_s=round(max(0, (self.held.get(name) or 0) - self.k) * CONTROL_DT, 2), step=self.k,
                    motor_heat=[round(float(x), 3) for x in self.motors.h[12 * r.idx:12 * r.idx + 12]])

    def truth_full(self, team):
        """Pilot only (RCB_SOCCER_FULLSTATE): the ball and every robot in the team's frame."""
        tr = self.truth(team)
        bz = float(self.ball_pos()[2])
        return dict(ball=[round(float(tr["ball"][0]), 4), round(float(tr["ball"][1]), 4), round(bz, 4)],
                    ball_v=[round(float(x), 4) for x in tr["ball_v"]],
                    robots={("us" if n[0] == team else "them") + n[1:]: dict(x=round(float(o["xy"][0]), 4),
                                                                           y=round(float(o["xy"][1]), 4),
                                                                           yaw=round(float(o["yaw"]), 4),
                                                                           fallen=o["fallen"], bench=o["bench"])
                            for n, o in tr["robots"].items()})

    # ------------------------------------------------------------------ privileged state (scripted team, oracle)
    def truth(self, team):
        d = self.d
        out = dict(ball=to_team(team, self.ball_xy()), ball_v=to_team(team, self.ball_v()), k=self.k, robots={})
        for r in ROBOTS:
            rb = self.rob[r]
            out["robots"][r] = dict(xy=to_team(team, rb.xy(d)), yaw=yaw_to_team(team, rb.yaw(d)),
                                    fallen=self.fallen[r] is not None, bench=self.on_bench(r),
                                    kicking=self.kicking(r))
        return out


# ---------------------------------------------------------------------------------------------- the scripted levels
# The scripted coach (the official fixed opponent L1-L3 and the truth reference) is coach.py (private_official, split
# 2026-10-21); the world only knows which levels exist (plugin.py validates RCB_LEVEL against them).
SCRIPTED_LEVELS = (1, 2, 3)
