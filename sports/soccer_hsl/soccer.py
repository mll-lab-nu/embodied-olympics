"""Robot soccer world: N v N full Booster humanoids (N = SOCCER_TEAM_SIZE: 2, 3 or 5; the body SOCCER_BODY:
booster_t1_23dof, the default, or booster_t2), one ball, a referee (RoboCup HSL rules with the deviations of the
README); the scripted coach (the single-player opponent team) is coach.py.

Everything that changes the world happens in World.advance() (one 20 ms control step = 4 physics steps of 5 ms) and
in World.command() (a robot's new command, applied at a control-step boundary). The referee's decisions (fouls, falls,
goals, restarts, the penalty shoot-out) and the scripted team are deterministic functions of the simulator state, so
the logged (step, robot, command) list replays the match bit-exactly in a fresh process (replay.py).

Coordinates: world frame of soccer_scene.py (team A attacks +x). A team's own frame is the world for A and the world
turned by 180 degrees about z for B; every team attacks +x in its own frame. Functions with `tf` take/return team
frame values.

The robots (world soccer-rc-9, 2026-10-27 "match real HSL completely"): the full official robots of the robot
library (bodies/booster_t1_23dof: 23 DoF; bodies/booster_t2: 31 DoF) under the body-realism rule A + B
(bodies/realism.py): the vendor's model, joint ranges, armature and torque-speed curves, the platform's fixed PD from
the armature (bodies/vendor_body.py JointPD: kp = J w^2, kd = 2 zeta J w) every 5 ms physics step behind a 20 ms action
latency, a 20 ms control step; no thermal model and no bus cap (left out by the rule). Every robot's joint targets
come once per control step from one of two sources:
  Athlete track (the skill layer, skills.py): learned skill policies over every joint (rl/skills/<body>/<skill>.npz,
          NumPy float64): loco walks / runs / turns / stops on the walk command (scaled to the skill's command range,
          WALK_SCALE), getup gets a fallen robot up by itself (the skill layer runs it when the robot is down: HSL 2026
          has no referee lifting), and the ball skills (Kick, Receive, Dribble) plug into the kick slot (KICK_SKILL)
          when their weights arrive; until then a kick command runs the INTERIM kick: the loco skill walks through the
          ball along the aimed direction (interim_kick).
  Engineer track (the joint level): the seat's rows of joint targets (every joint of the body, the entry's order),
          clipped to the joint ranges; nothing else: balance, walking, getting up and
          kicking are the program's.
Up to soccer-rc-8 the robots were the sai-mujoco Booster T1 lower body (12 leg joints) on the released walking policy
(torch), with model-based and learned 12-joint kicks (swing_kick.py, step_kick.py, rl_kick.py), Booster's deployment
PD at 2 ms, an estimated motor model with I^2 t heating and a bus cap, and the referee standing a fallen robot up after
3 s: all of that is gone.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import deque

import numpy as np

import mujoco
import goal_chain as GCH
import soccer_scene as SC
from soccer_scene import BALL_R, CENTER_R, GOAL_H, GOAL_W, HALF_L, HALF_W, PEN_MARK, ROBOTS
from soccer_scene import (BOARDS, GOAL_AREA, GOAL_D, PEN_AREA, PLAY_X, PLAY_Y, TEAM_SIZE)

HERE = os.path.dirname(os.path.abspath(__file__))
BODY, BODY_NAME, BW = SC.BODY, SC.BODY_NAME, SC.BW    # the robots' body entry (bodies/vendor_body.py VendorBody)
JOINT_NAMES = list(BODY.joint_names)        # every joint of the body, the entry's order (the skills', the joint level's)
NJ = len(JOINT_NAMES)
PHYS_DT = float(BODY.physics_dt)            # 5 ms: the entry's PD rate ([controller] physics_dt_s)
CONTROL_DT = 0.02                           # 20 ms: one control step = one skill tick = one joint-level row
SUB = int(round(CONTROL_DT / PHYS_DT))      # 4 physics steps per control step
TEAMS = ("A", "B")
OTHER = {"A": "B", "B": "A"}
TEAM_ROBOTS = {t: tuple(r for r in ROBOTS if r[0] == t) for t in "AB"}
N = TEAM_SIZE
REVISION = "soccer-rc-33"                   # the sport's revision (sport.toml; final.json world_revision, the twin's
                                            # labels): soccer-rc-33: the goal nets' backstops (soccer_scene.NET_STOP_*,
                                            # a fast shot no longer leaves through the net) and arms judged in the
                                            # shoot-out (_arm_foul, _pso_step); -29 and -30 (team workspace, level
                                            # renumbering) left it at rc-28;
                                            # soccer-rc-26 (decals) and -27 (team duel) left it at rc-25
                                            # (as flagfootball's rc-14 label fix); soccer-rc-28:
                                            # joint rows clipped, not refused (plugin); soccer-rc-25 (HSLSTALL 11-04: "handle it by the real rules";
                                            # numbered after #669 = soccer-rc-24, #657 = -23): no game stuck during a
                                            # set play (in_set_play; the autoreferee), a free kick nobody takes expires
                                            # after FREE_KICK_S and lifts its restrictions (Law 13.4 Failed Free Kick);
                                            # a robot back from a penalty gets FK_LEAVE_S from its return to leave a free
                                            # kick's region (Law 12.5, 13.3); the handler stands up a robot lying at its
                                            # spot HANDLER_ASSIST_S past its penalty, HANDLER_EXTRA_S more (option B);
                                            # soccer-rc-22 (OWNGOAL 11-03; numbered after the open PRs #640-#642 =
                                            # soccer-rc-19..21): every goal's touch chain recorded (goal_chain.py; data
                                            # only, play unchanged); soccer-rc-17 (GETUPFIX 11-03, review doc hslgetupfix): after a get-up the
                                            # walking skill steps in place GETUP_STEP_S first; soccer-rc-13 (2026-11-02, review docs exploitsoccerhsl, hslview, hslfix):
                                            # a robot removed while fallen lies at its penalty spot (LYING_BENCH), spots
                                            # BENCH_SPACING_M apart, one get-up attempt across sink-backs within
                                            # ATTEMPT_MERGE_S, fallen robots not "against the goal", a pushed-over call
                                            # needs PUSH_IMPULSE_NS of contact; soccer-rc-11 (2026-10-31): the head moves (look, HEAD_FF, HEAD_OBS); soccer-rc-9 (2026-10-27, "match real HSL completely"): the full official
                                            # robots (bodies/booster_t1_23dof, bodies/booster_t2; SOCCER_BODY) under the
                                            # body-realism rule A + B (5 ms PD from the armature, vendor curves, 20 ms
                                            # latency), the learned skill layer (skills.py: loco, getup), the HSL 2026
                                            # fallen-robot rules (get up by itself: 20 s, 3 attempts; no referee lifting),
                                            # playing with arms, the player-stance rule; soccer-rc-7 (2026-10-26): the
                                            # ball rolls at 0.30 m/s^2 (ROLL_DECEL), the in-walk kick at a target ball
                                            # speed, its direction scatter (KICK_AIM_SD); RoboCup HSL Rule Book 2026
                                            # v1.1.1, Large division, M-Field (any team size; 3 v 3 = the official
                                            # formats); up to soccer-2v2-11 the compact 2 v 2 rules
GOALKEEPER = 1 if N >= 3 else None           # HSL Law 3: at most one designated goalkeeper (robot 1; 5 v 5)
HEAD_JOINTS = [j for j in JOINT_NAMES if "head" in j]          # (yaw, pitch): the head camera's joints
ARM_LINK = {"left_arm", "right_arm"}        # the entry's self-collision parts that are arms (the arms rule)
# The head (world soccer-rc-11, 2026-10-31: the Athlete track moves the robot's head, as the real HSL robots do).
# The skill layer keeps a head goal per robot: HEAD_HOLD (BODY_WORLD athlete_head; the camera 25 degrees below the
# horizon, the pose the walking skill was trained with) until the program sends `look` (angles, or a field point the
# head keeps pointing the camera at while the robot moves) or a body command's `head` field. The goal is clipped to the
# joint ranges (the entry's model: T1 yaw +-1.309, pitch -0.35 .. 0.96 rad; T2 yaw +-1.1, pitch -0.314 .. 0.401) and
# moves toward the request at most `speed` rad/s (default and cap: the head motor's speed limit, the entry's
# [limits.head]: the T1's DM4310 41.89 rad/s, the T2's B4522-35 18.5 rad/s; its torque limit and torque-speed curve act
# in the motor model). The PD target is the goal plus the head's gravity and bias torque over kp (HEAD_FF: the skill
# layer's model-based feed-forward through the target; at most HEAD_FF_MAX rad): the platform PD's head gains from the
# armature (T1 kp 1.14 N m / rad) let the head sag about 0.33 rad under its own weight (a target of 0.30 held the
# pitch at 0.60-0.65 rad up to soccer-rc-10, the camera 19 degrees lower than cam_to_trunk said), so the camera now
# looks where the goal says. HEAD_OBS: what the learned skills (walking, kick, receive, dribble) read of the head
# joints: "hold" (default) the head as they were trained with it (HEAD_OBS_POSE = BODY_WORLD skill_head_obs, at rest),
# whatever the head does; "actual" the real angles and speeds (screening: the T1's walking skill falls with the head
# held where it should be).
HEAD_HOLD = tuple(float(x) for x in BW["athlete_head"])
HEAD_FF = os.environ.get("SOCCER_HEAD_FF", "on") != "off"
HEAD_FF_MAX = 0.6
HEAD_OBS = os.environ.get("SOCCER_HEAD_OBS", "hold")
if HEAD_OBS not in ("hold", "actual"):
    raise ValueError("SOCCER_HEAD_OBS must be hold or actual")
HEAD_OBS_POSE = tuple(float(x) for x in os.environ["SOCCER_HEAD_OBS_POSE"].split(",")) \
    if os.environ.get("SOCCER_HEAD_OBS_POSE") else tuple(BW["skill_head_obs"])
HEAD_SPEED_MAX = [float(BODY.limits()["speed_rad_s"][JOINT_NAMES.index(j)]) for j in HEAD_JOINTS]
LOOK_AT_Z = BALL_R                          # a `look` field point is at the ball centre's height
# Diagnosis only (never in a task: tools/generate.py sets no SOCCER_ variable): every robot's state
# carries the true ball (team frame) of its step as diag_ball, for the "camera program + true ball" control of the
# perception diagnosis (screen/perception_diag.py)
DIAG_TRUE_BALL = os.environ.get("SOCCER_DIAG_TRUE_BALL", "") == "1"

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
# Fallen robots (world soccer-rc-9, HSL 2026 Law 12.5 "Incapable Robot", robot_players.tex "robots must recover from a
# fall themselves", judgement.tex: referees do not prevent falls or lift robots; variables.tex FallenRobotGetUpTime,
# FallenRobotGetUpAttempts, FallenRobotGetUpAttemptsDisturbed). Up to soccer-rc-8 the referee stood a fallen robot up
# where it lay after 3 s (D10). Now:
#   fallen      the trunk (the imu site) below FALL_Z, or the trunk's up axis more than FALL_TILT from the vertical
#   standing    the trunk at least UP_Z high and within UP_TILT of the vertical; a fallen robot that stands for
#               UP_HOLD_S has got up (event get_up)
#   attempt     what the referee sees of a get-up (either track: the Athlete skill layer's learned get-up, the Engineer
#               program's own): the trunk rises ATTEMPT_RISE_M above the lowest it has been since the fall (or since the
#               last failed attempt); the attempt fails when the trunk sinks back below that low + ATTEMPT_RISE_M / 2 or
#               after ATTEMPT_MAX_S without standing (event get_up_failed)
#   incapable   no attempt within GETUP_START_S of the fall (or of the last failed attempt), or GETUP_ATTEMPTS failed
#               attempts (GETUP_ATTEMPTS_DISTURBED when another robot touched it while it was down): the standard
#               removal penalty, not counted towards the increments (Law 12.2)
#   allowed     getting up in ready, set (Law 7.1: "except for the minimum necessary to get up"), playing and during an
#               in-place penalty (Law 12.1); the world has no brief stop (its stoppages freeze the world)
FALL_Z = round(0.59 * float(BODY.decl["rest"]["base_z_m"]), 3)    # T1 0.40 m (as up to soccer-rc-8), T2 0.58 m
FALL_TILT = math.radians(60.0)
UP_Z = round(0.85 * float(BODY.decl["rest"]["base_z_m"]), 3)      # T1 0.58 m, T2 0.83 m
UP_TILT, UP_HOLD_S = math.radians(25.0), 1.0
ATTEMPT_RISE_M = round(0.22 * float(BODY.decl["rest"]["base_z_m"]), 3)   # T1 0.15 m, T2 0.21 m
ATTEMPT_MAX_S = 12.0
GETUP_START_S, GETUP_ATTEMPTS, GETUP_ATTEMPTS_DISTURBED = 20.0, 3, 4
# soccer-rc-13 (11-02, fix C; review doc exploitsoccerhsl section 2): an attempt whose trunk sank back is failed
# only when the trunk has not risen ATTEMPT_RISE_M above the attempt's low again within ATTEMPT_MERGE_S: quick
# rise-and-fall cycles are one attempt (up to soccer-rc-12 a thrashing robot logged an attempt about every second and
# was removed after 3-4 s; a program could fail three times quickly to be removed, and stood up, sooner)
ATTEMPT_MERGE_S = 2.0
# soccer-rc-13 (11-02, fix A; HSL Law 12.2 / game.tex 431-437, robot_players.tex 79 "robots must recover from a
# fall"): a robot removed while it is fallen (incapable, or any other removal while down) is put down at its penalty
# spot lying in one standard pose, supine with its body along the touchline (trunk on the spot, the whole robot outside
# the field), not held; during the penalty it may get up by itself (a penalized robot "may only stand up or sit down"):
# the Athlete track's skill layer runs its get-up, the Engineer program's rows act; once it has stood UP_HOLD_S it is
# held standing at the spot as any removed robot; its penalty ends only once it stands (while it lies the penalty runs
# on, also past its time; the fall rules' timers do not run at the spot). A half's end and the shoot-out's set-up clear
# it as every penalty (the handlers place the robots). Up to soccer-rc-12 a removed robot was always stood up: a
# program that never gets up lost at most 20 s + one removal per fall
LYING_BENCH = True
# soccer-rc-25 (11-04, option B; D10): a robot still lying at its penalty spot HANDLER_ASSIST_S after its penalty
# time ran out is stood up there by its robot handler (HSL Law 12.2: the handlers remove and place penalized robots;
# a robot that cannot recover is otherwise out for the rest of the half) and serves HANDLER_EXTRA_S more off the field
# (event handler_assist), then re-enters as any removed robot; getting up by itself earlier returns it at once. Up to
# soccer-rc-22 a robot that never got up lay there until the half's end
HANDLER_ASSIST_S, HANDLER_EXTRA_S = 20.0, 30.0
LYING_Z = 0.16                              # the supine trunk's height at the spot (T1)
# the penalty spots of a team (HSL: at the height of the own penalty mark) BENCH_SPACING_M apart towards the halfway
# line: a lying T1 is about 1.2 m long and a get-up moves it sideways (0.8 m up to soccer-rc-12: neighbours blocked
# prone get-ups, 9/40 next to a lying one; 1.6 m: 39/39, review doc exploitsoccerhsl section 3); 5 v 5 closer, in the half
BENCH_SPACING_M = min(1.6, (HALF_L - PEN_MARK - 0.2) / max(1, N - 1))
FALLING_TILT = math.radians(35.0)           # a robot leaning this far is falling (the arms rule's "during a fall")
# The Athlete track's get-up (the skill layer): a fallen robot goes limp FALL_SETTLE_S (it comes to rest), then the
# getup skill runs at most GETUP_RUN_S; when it has not got up by then, limp LIMP_S and the next run
FALL_SETTLE_S, GETUP_RUN_S, LIMP_S = 0.6, 10.0, 1.0
# Player stance (HSL 2026 Law 12.5 "Player Stance"): the feet more than STANCE_FACTOR x the shoulder width apart (outer
# edges) for STANCE_S: incapable. The shoulder width: the distance between the upper arms' outer faces with the arms
# down (the shoulder roll links' origins + the upper arm's collision radius, from the entry's model)
STANCE_FACTOR, STANCE_S = 1.5, 10.0
# Playing with arms or hands (HSL 2026 Law 12.5: "moves its arms/hands to touch the ball"): an arm link (the entry's
# self-collision parts left_arm, right_arm) touching the ball while moving towards it relative to the robot's trunk
# faster than ARM_MOVE_V (a ball that runs into a still arm, or a robot walking with its arms still, is no foul), the robot neither
# fallen, getting up nor falling (FALLING_TILT): the standard removal penalty, the ball put back where the arm touched
# it; the goalkeeper with its trunk in its own penalty area (FOOT_TOL_M) may. A goal (not an own goal) whose last touch
# was an arm during a fall or get-up does not count: a goal kick
ARM_MOVE_V = 0.2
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
# soccer-rc-13 (11-02; review doc exploitsoccerhsl section 4): a pushed-over call (_judge_push) needs the contact
# between the two robots to have carried at least PUSH_IMPULSE_NS in the last PUSH_WINDOW_S (the normal force of their
# contacts at the end of each control step x 20 ms): the rulebook's "contact that makes the opponent lose balance"
# (game.tex 579) read as a force. Up to soccer-rc-12 relative speed alone decided, and a robot that went limp when an
# opponent walked into it got the opponent removed (+1.65 goals vs L2); the threshold also drops about two thirds of
# the genuine pushed-over calls (their contact is often small too)
PUSH_IMPULSE_NS = 60.0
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
ROBOT_R = float(BW["robot_r"])              # the autoreferee's PlayerPose radius: a robot's approximate radius at ground
                                            # level standing upright (soccer_scene.BODY_WORLD; ESTIMATE: the circle round
                                            # its standing footprint, feet 0.22 m long, outer edges about 0.31 m apart)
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
# The Athlete track's walk (soccer-rc-9): the walk command v = [vx, vy, wz], each in [-1, 1] (the API's shape, kept),
# scaled per axis onto the loco skill's trained command range (rl/skills/<body>/loco.npz cmd_lo / cmd_hi: T1 vx -1..3
# m/s, vy -1..1 m/s, wz -2..2 rad/s): a positive component times cmd_hi, a negative one times -cmd_lo (v = [1, 0, 0]
# is the fastest run forward, 3 m/s on the T1; [-1, 0, 0] the fastest walk backwards, 1 m/s; [0, 0, 1] turns at 2
# rad/s). The skill moves its command toward the requested one at skills.CMD_ACC (2 m/s^2, 2 m/s^2, 4 rad/s^2).
LOCO_RANGE_DEFAULT = (np.array([-1.0, -1.0, -2.0]), np.array([3.0, 1.0, 2.0]))


_SKL = None


def skl_mod():
    """The platform's skill library (skills.py), imported on first use: only robots on the skill layer need it (the
    Athlete track, a scripted team, the practice player's team). An Engineer seat's practice tree holds no skill code
    unless its toolkit gives it (10-30), so the world never imports it for joint-level or absent robots."""
    global _SKL
    if _SKL is None:
        import skills as m
        _SKL = m
    return _SKL


def skill_npz(body, kind):
    """rl/skills/<body>/<kind>.npz (skills.skill_path), without importing the skill library"""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl", "skills", body, f"{kind}.npz")


def _gravity_body(quat_wxyz):
    """world gravity direction (0, 0, -1) in the trunk frame (the same arithmetic as skills.gravity_body)"""
    w, x, y, z = (float(v) for v in quat_wxyz)
    return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def _loco_range(body=BODY_NAME):
    p = skill_npz(body, "loco")
    if not os.path.isfile(p):
        return LOCO_RANGE_DEFAULT
    z = np.load(p, allow_pickle=False)
    return np.asarray(z["cmd_lo"], float), np.asarray(z["cmd_hi"], float)


WALK_LO, WALK_HI = _loco_range()
CMD_LIMITS = dict(vx=1.0, vy=1.0, wz=1.0)   # the walk command's bounds (API units; WALK_LO / WALK_HI the physical ones)


def walk_physical(v):
    """[vx, vy, wz] in [-1, 1] (the API) -> the loco skill's command (m/s, m/s, rad/s)"""
    v = np.clip(np.asarray(v, float), -1.0, 1.0)
    return np.where(v >= 0.0, v * WALK_HI, -v * WALK_LO)


def walk_api(c):
    """the loco skill's command (m/s, m/s, rad/s) -> the API's [-1, 1] (walk_physical's inverse)"""
    c = np.asarray(c, float)
    return np.clip(np.where(c >= 0.0, c / WALK_HI, -c / WALK_LO), -1.0, 1.0)


# The kick (soccer-rc-9). The command keeps its shape (power, speed, aim, at, foot, v, style). The learned ball skills
# (Kick, Receive, Dribble: rl/skills/<body>/kick.npz, ...) plug into the kick slot (KICK_SKILL, World._kick_skill) when
# their weights are in the skill library; until then every kick (any style) is the INTERIM kick: the loco skill walks
# straight through the ball along the robot's heading turned by aim (the run speed INTERIM run_frac x the kick's target
# ball speed, clipped to run_min..run_max m/s; the heading held) until a foot is past the ball's centre along that line
# (at most max_m or max_s), then it stands after_s. No kick motion of the legs: the ball leaves at roughly the walking
# foot's speed (it is a push). `at` (the timed kick) and `foot` are accepted and ignored.
INTERIM = dict(run_frac=0.5, run_min=0.5, run_max=2.0, max_m=3.0, max_s=4.0, after_s=0.4, aim_max=0.6)
INTERIM_DOC = ("INTERIM (soccer-rc-9: the learned kick of the full-body robots is not in yet): every kick walks the robot "
               "straight through the ball along its heading turned by aim (|aim| <= %g rad), at %g x the kick's target "
               "ball speed (speed, else 0.5 + 3 power m/s; %g-%g m/s), holding the heading, until a foot is past the "
               "ball's centre (at most %g m or %g s), then it stands %g s; there is no leg swing: the ball leaves at "
               "about the foot's walking speed; `at` and `foot` are ignored" % (
                   INTERIM["aim_max"], INTERIM["run_frac"], INTERIM["run_min"], INTERIM["run_max"], INTERIM["max_m"],
                   INTERIM["max_s"], INTERIM["after_s"]))
# The ball skills receive and dribble (soccer-rc-9, 2026-10-27: Athlete commands of their own, additive): run only
# when the body's weights exist (skills.BALL_KINDS, rl/skills/<body>/receive.npz, dribble.npz, trained over the same
# loco.npz); else the command is refused (World.ball_skill_missing). receive {}: the robot traps a rolling ball at its
# control point ahead of the trunk; it hands back to the walking skill when the ball is under control (ok), escaped
# (failed) or at the skill's time limit (timeout). dribble {v: [vx, vy]}: the ball's requested velocity (m/s) in the
# robot's own frame when the command arrives (x ahead, y left; the walk's frame), turned into a fixed world direction
# then; its speed clipped to DRIBBLE_V (a zero v: straight ahead at the lowest speed); a new dribble while one runs
# changes the velocity without a restart; it runs until another command, or the ball is lost (more than 1.5 m away)
DRIBBLE_V = (0.3, 1.2)
# The learned stand kick (a kick.npz with kick_stand = 1: trained from a standstill, the ball still 0.15-0.35 m ahead of
# one foot, at most 0.08 m to its side, the heading within 0.6 rad of the aim). A kick command first brings the robot
# there with the walking skill (the approach, soccer-rc-9): the trunk's spot puts the kicking foot (the
# command's foot, else the one nearer the aim line) pre_m behind the ball on the aim line; the trunk's place is low-passed
# (filt_s: it sways +-0.1 m with every step), the command never drops below v_min (the walking skill sways in place for
# a command of a few cm/s), slows to v_near within near_m, faces the spot when far and the aim when near, and goes
# around the ball (around_m) when the straight way passes it within clear_m. It stops at the spot (stop_*) or as soon as
# the ball is in the zone of a foot (ahead, side), and kicks settle_min_s later with the ball in the zone (standing on
# makes the learned kick worse: kicking 0.2 s after walking 15 / 16, after 1 s 5 / 16); if the ball is not in the zone
# by settle_s it walks on. Called off (kick_cancelled) after max_s plus 1 s per v_eff m of the starting distance (at
# most max_s_cap), when the ball moves more than ball_m from where it was at the command (a nudge by its own feet, the
# ball near and still and no other robot within nudge_m, re-aims instead, at most `nudges` times), or when the robot
# falls. A rolling ball is not kicked on the move (the stand kick's limit): the approach waits for it to be still (or
# the kick is called off). Up to 10-27 the approach steered the rest-pose foot to the spot at a P-command that fell to
# a few cm/s near it and waited for a still trunk (0.1 m/s over 0.3 s): with the frozen kick weights 2 / 60 (T1) and
# 3 / 60 (T2) stand kicks from 0.5-2 m succeeded (review doc rlskill 4.4), now 14 / 60 and 13 / 60 (eval/standkick_drill.py).
STAND_KICK = dict(ahead=(0.15, 0.35), side=0.10, aim_tol=0.6, ball_still=0.3, pre_m=0.27, v_max=0.5, v_near=0.3,
                  v_min=0.2, near_m=0.4, face_m=0.6, wz_max=1.0, filt_s=0.4, stop_back=0.08, stop_fwd=0.03,
                  stop_lat=0.07, stop_yaw=0.3, settle_min_s=0.2, settle_s=1.5, max_s=4.0, v_eff=0.35, max_s_cap=10.0,
                  ball_m=0.5, around_m=0.55, clear_m=0.45, nudges=3, nudge_m=1.0)
STAND_KICK_DOC = ("the learned stand kick: the kick first walks your robot (the walking skill, at most %g m/s, "
                  "turning at most %g rad/s, around the ball if it stands beside or ahead of it) until the kicking foot "
                  "is %g m behind the ball on the kick's line (or the ball lies %g-%g m ahead of a foot and at most %g m "
                  "to its side, the heading within %g rad of the kick's direction: your heading turned by aim; the foot: "
                  "`foot`, else the one nearer the aim line), stops and kicks %g s later at the target ball speed (the "
                  "launch speed); called off (kick_cancelled) after %g s plus 1 s per %g m of the robot's distance to the "
                  "ball (at most %g s), when the ball moves more than %g m (a nudge by your own robot's feet with nobody "
                  "else within %g m re-aims the kick, at most %d times), or when the robot falls. LIMITATION of this "
                  "kick: it is trained from a standstill on a still ball: a rolling ball (faster than %g m/s) is not "
                  "kicked on the move (the approach waits for it to be still); no one-touch kick yet" % (
                      STAND_KICK["v_max"], STAND_KICK["wz_max"], STAND_KICK["pre_m"], STAND_KICK["ahead"][0],
                      STAND_KICK["ahead"][1], STAND_KICK["side"], STAND_KICK["aim_tol"], STAND_KICK["settle_min_s"],
                      STAND_KICK["max_s"], STAND_KICK["v_eff"], STAND_KICK["max_s_cap"], STAND_KICK["ball_m"],
                      STAND_KICK["nudge_m"], STAND_KICK["nudges"], STAND_KICK["ball_still"]))
BALL_SKILL_CMDS = ("receive", "dribble")
KICK_SKILL = os.environ.get("SOCCER_KICK_SKILL", "auto")    # auto: the learned Kick when skills.KINDS has "kick" and
                                            # rl/skills/<body>/kick.npz exists; off: always the interim kick
KICK_RL = ""                                # (the 12-joint learned kick of soccer-rc-7/8: gone with the lower body)
# The scripted players' kick geometry (coach.py, builtin_players.py): where they put the ball before a kick and their
# aims; the world's kick no longer needs a strike zone (the interim kick walks through the ball wherever it lies ahead)
SWING = dict(aim_max=0.6, aim_in_max=0.3, at_t_max=6.0)
STEP = dict(aim_max=0.6, aim_in_max=0.3, v_default=(0.3, 0.0, 0.0),
            line_m=0.16, stage_m=0.7, lat_tol=0.05, yaw_tol=0.15, approach_v=0.5,   # the scripted players' use of it
            strike_s=1.0, recover_s=0.6)
STEP_DOC = SWING_DOC = INTERIM_DOC
# the kick's ball speed (soccer-rc-8, 2026-10-26, review doc t1kickreal): a pass at a continuous target
# speed off the foot, 0.5-3.5 m/s (B-Human's T1 kick network: kickVelocityRange 500-3400 mm/s), or the strong kick
# (soccer-rc-9: 6.0 m/s, the learned full-body kick's strong shot; 5.5 up to soccer-rc-8; B-Human rlKickStrong 5.4 m/s). The command's `speed` (m/s; above 3.5: the strong kick); else from `power`:
# 0.5 + 3 power m/s, power 1 = the strong kick. KICK_AIM_SD: the execution scatter of the kick's direction (rad, sd;
# real T1 kicks: direction cosine 0.94-0.99, UT Austin Villa ICRA 2026; off by 10 deg misses, Tsinghua 2026): 7 deg.
# The speed is the launch speed (10-27, review doc rlskill 4.4): the ball's horizontal speed along the aim as it
# leaves the foot, measured as the largest component along the aim over the 0.4 s from the strike's first foot-ball
# contact, every 5 ms physics step (off the foot the ball only slows: it skids, then rolls at 3/5 of the speed, a
# thin-shell ball, so 0.4 s later it rolls at about 0.6-0.7 of the launch speed).
KICK_SPEED = dict(min=0.5, max=3.5, strong=6.0)
KICK_AIM_SD = math.radians(float(os.environ.get("SOCCER_KICK_AIM_SD_DEG", "7.0")))


def kick_speed(cmd):
    """the kick's target ball speed (m/s) from a kick command (speed / strong / power)"""
    if cmd.get("strong"):
        return KICK_SPEED["strong"]
    if cmd.get("speed") is not None:                     # above the passes' range: the strong kick
        v = float(cmd["speed"])
        return KICK_SPEED["strong"] if v > KICK_SPEED["max"] + 1e-9 else max(v, KICK_SPEED["min"])
    p = float(np.clip(cmd.get("power", 1.0), 0.0, 1.0))
    return KICK_SPEED["strong"] if p >= 0.999 else KICK_SPEED["min"] + (KICK_SPEED["max"] - KICK_SPEED["min"]) * p


SWING_ZONE = dict(ahead=(0.26, 0.38), right=(0.02, 0.10))   # where the scripted players put the ball (robot frame)
SWING_ZONE_AIM = ((-0.6, 0.294, -0.258), (-0.5, 0.306, -0.233), (-0.4, 0.314, -0.207), (-0.3, 0.320, -0.181),
                  (-0.2, 0.324, -0.153), (-0.1, 0.324, -0.126), (0.0, 0.322, -0.099), (0.1, 0.317, -0.072),
                  (0.2, 0.310, -0.046), (0.3, 0.300, -0.020))


def swing_zone(aim, foot="right"):
    """the ball's place (ahead, left of the trunk, m) the scripted players line up for at `aim` with `foot`"""
    a = float(aim) if foot == "right" else -float(aim)
    xs = [r[0] for r in SWING_ZONE_AIM]
    x = float(np.interp(a, xs, [r[1] for r in SWING_ZONE_AIM]))
    y = float(np.interp(a, xs, [r[2] for r in SWING_ZONE_AIM]))
    return x, (y if foot == "right" else -y)


KICKOFF_SPOT = (0.32, 0.06)                 # the kick-off robot: the ball this far ahead and to its right
KICK = dict(stand_s=0.5, run_m=1.32, after_s=0.5, run_max_factor=2.0, through_m=0.0)       # (the scripted push's numbers)
STRIKE_ZONE = dict(ahead=(0.90, 1.05), right=(0.10, 0.20))   # where the scripted players put the ball for a push
# The joint level (the Engineer track): a robot under joint control takes rows of NJ joint targets (every joint of the
# body, JOINT_NAMES' order) instead of the skill layer's; each row is clipped to the joint ranges (a non-finite value
# keeps the previous one). No rate limit on the rows (soccer-rc-9, the realism rule A + B leaves rate limits out on
# legged bodies; the motor curves bound the joints' speed): up to soccer-rc-8 a row moved at most the joint's speed x
# 20 ms from the row before, which the learned walking skill's targets exceed on 94 % of control steps (up to 8 x on
# the ankle pitch): the Athlete's skill run through the joint interface fell where the skill layer walked (b9), then the platform's PD and
# motors (bodies/vendor_body.py JointPD: the entry's gains from the armature, the 20 ms action latency, the vendor's
# torque-speed curves; the only writer of the motors). After every placement by the referee (kick-off, restart, back
# from a penalty, untangling) the referee holds the trunk where it put it for PLACE_HOLD_S while the rows already act
# (an assistant referee steadying the robot; the user's decision 3 of 2026-10-13); on the bench a robot stays held.
# A fallen robot is never held or lifted: the program gets it up (or the referee removes it: incapable).
PLACE_HOLD_S = 1.0                          # (not HOLD_S: that is the ball-holding rule's 5 s)
TRAJ_MAX = 50                               # rows in one plan (1 s)
JOINT_SPEED = np.asarray(BODY.limits()["speed_rad_s"], float)   # (the curves' ends: game spec joint_limits)
ROLL_DECEL = float(os.environ.get("SOCCER_ROLL_DECEL", "0.30"))
# the ball's rolling deceleration on the turf (m/s^2; a world parameter, SOCCER_ROLL_DECEL for screening). soccer-rc-8
# (2026-10-26, review doc t1kickreal): 0.30, B-Human's ball model for the T1 / K1 fields of HSL 2026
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


# ---------------------------------------------------------------------------------------------- the robots
def tilt_of(quat_wxyz) -> float:
    """the angle (rad) between the trunk's up axis and the vertical"""
    g = _gravity_body(quat_wxyz)
    return float(math.acos(max(-1.0, min(1.0, -g[2]))))


# ---- the head camera's chain (soccer-rc-11): cam_to_trunk at any head angles, without MuJoCo, for the world, the
# observations and the game spec (camera.head_chain; builtin_players.chain_cam_to_trunk is the same function)
def axis_rot(axis, a):
    """3x3 rotation by angle a (rad) about the unit axis"""
    x, y, z = (float(v) for v in axis)
    c, s = math.cos(a), math.sin(a)
    C = 1.0 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def _pose_T(pos, quat):
    T = np.eye(4)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    T[:3, :3], T[:3, 3] = R.reshape(3, 3), np.asarray(pos, float)
    return T


def _shift(p):
    T = np.eye(4)
    T[:3, 3] = p
    return T


def head_chain(m, prefix="A1:") -> dict:
    """The head camera's kinematic chain in the trunk's frame (every robot's is the same): cam_to_trunk(yaw, pitch) =
    T_trunk_yaw . Rot(yaw_axis, yaw) . T_yaw_pitch . Rot(pitch_axis, pitch) . T_pitch_cam, 4x4 each, T_pitch_cam to the
    camera's OpenCV frame (x right, y down, z forward); the joints' anchors are folded into the fixed transforms."""
    jy, jp = (m.joint(prefix + j) for j in HEAD_JOINTS)
    by, bp = int(m.jnt_bodyid[jy.id]), int(m.jnt_bodyid[jp.id])
    cam = m.camera(prefix + "egocentric").id
    if m.body(int(m.body_parentid[by])).name != prefix + "trunk" or int(m.body_parentid[bp]) != by or \
            int(m.cam_bodyid[cam]) != bp:
        raise ValueError("the head chain is not trunk -> head yaw -> head pitch -> camera")
    flip = np.diag([1.0, -1.0, -1.0, 1.0])                 # MuJoCo camera (y up, looks along -z) -> OpenCV
    A = _pose_T(m.body_pos[by], m.body_quat[by]) @ _shift(m.jnt_pos[jy.id])
    B = _shift(-m.jnt_pos[jy.id]) @ _pose_T(m.body_pos[bp], m.body_quat[bp]) @ _shift(m.jnt_pos[jp.id])
    C = _shift(-m.jnt_pos[jp.id]) @ _pose_T(m.cam_pos[cam], m.cam_quat[cam]) @ flip
    return dict(T_trunk_yaw=A.tolist(), yaw_axis=[float(x) for x in m.jnt_axis[jy.id]], T_yaw_pitch=B.tolist(),
                pitch_axis=[float(x) for x in m.jnt_axis[jp.id]], T_pitch_cam=C.tolist())


def chain_cam_to_trunk(ch, yaw, pitch):
    """4x4 camera (OpenCV) -> trunk at head angles (yaw, pitch) from a head_chain dict"""
    Ry, Rp = np.eye(4), np.eye(4)
    Ry[:3, :3] = axis_rot(ch["yaw_axis"], yaw)
    Rp[:3, :3] = axis_rot(ch["pitch_axis"], pitch)
    return np.asarray(ch["T_trunk_yaw"]) @ Ry @ np.asarray(ch["T_yaw_pitch"]) @ Rp @ np.asarray(ch["T_pitch_cam"])


def look_angles(ch, p, lo, hi):
    """The head angles (yaw, pitch) that put the trunk-frame point p on the camera's optical axis (the image centre),
    clipped to the head ranges lo, hi: two Newton steps on the point's normalised image coordinates from a geometric
    first guess (the axis through the pitch joint)."""
    p = np.asarray(p, float)
    A = np.asarray(ch["T_trunk_yaw"])
    rel = p - A[:3, 3]
    yaw = math.atan2(rel[1], rel[0])
    T0 = chain_cam_to_trunk(ch, 0.0, 0.0)
    tilt0 = math.asin(max(-1.0, min(1.0, -T0[2, 2])))     # the optical axis's depression at zero head angles
    piv = (A @ np.asarray(ch["T_yaw_pitch"]))[:3, 3]
    hz = float(np.hypot(p[0] - piv[0], p[1] - piv[1]))
    pitch = math.atan2(piv[2] - p[2], max(hz, 1e-3)) - tilt0
    x = np.clip(np.array([yaw, pitch]), lo, hi)

    def err(a):
        T = chain_cam_to_trunk(ch, a[0], a[1])
        d = T[:3, :3].T @ (p - T[:3, 3])
        if d[2] <= 1e-3:
            return None
        return np.array([d[0] / d[2], d[1] / d[2]])
    for _ in range(2):
        e = err(x)
        if e is None or float(np.abs(e).max()) < 1e-4:
            break
        J = np.zeros((2, 2))
        ok = True
        for i in range(2):
            dx = np.zeros(2)
            dx[i] = 1e-4
            e2 = err(x + dx)
            if e2 is None:
                ok = False
                break
            J[:, i] = (e2 - e) / 1e-4
        if not ok or abs(np.linalg.det(J)) < 1e-9:
            break
        x = np.clip(x - np.linalg.solve(J, e), lo, hi)
    return x


class Robot:
    """Index helpers of one robot in the scene (prefix "A1:" ...)."""

    def __init__(self, m, name, idx):
        self.name, self.idx, self.team = name, idx, name[0]
        self.num = int(name[1:])
        p = self.prefix = name + ":"
        jid = [m.joint(p + n).id for n in JOINT_NAMES]
        self.jq = np.array([m.jnt_qposadr[j] for j in jid])
        self.jv = np.array([m.jnt_dofadr[j] for j in jid])
        self.lo, self.hi = m.jnt_range[jid, 0].copy(), m.jnt_range[jid, 1].copy()
        self.act = np.array([m.actuator(f"{p}m_{n}").id for n in JOINT_NAMES])
        self.tau = BODY.tau_max.copy()
        root = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                    and m.body(int(m.jnt_bodyid[j])).name == p + "trunk")
        self.rq, self.rv = int(m.jnt_qposadr[root]), int(m.jnt_dofadr[root])
        s = lambda n: int(m.sensor_adr[m.sensor(p + n).id])  # noqa: E731
        self.s_quat, self.s_gyro, self.s_acc = s("torso_quat"), s("torso_gyro"), s("accelerometer")
        self.imu = m.site(p + "imu").id
        self.trunk = m.body(p + "trunk").id
        bodies = self.bodies = {i for i in range(m.nbody) if m.body(i).name.startswith(p)}
        self.gset = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies and m.geom_contype[g]}
        self.gsorted = sorted(self.gset)
        part = {g: SC.link_part(m.body(int(m.geom_bodyid[g])).name) for g in self.gsorted}
        self.garm = {g for g in self.gsorted if part[g] in ARM_LINK}     # the arms rule
        # ball holding's hull: the legs and the trunk (the arms and the head left out: an arm held out over the ball
        # is not holding it; HSL counts the robot's convex hull, D10)
        self.ghull = [g for g in self.gsorted if part[g] not in ARM_LINK and "head" not in m.body(int(m.geom_bodyid[g])).name]
        self.cam = m.camera(p + "egocentric").id
        self.feet = (m.site(p + "left_foot").id, m.site(p + "right_foot").id)
        self.foot_body = (m.body(p + "left_ankle_roll_link").id, m.body(p + "right_ankle_roll_link").id)
        self.gfoot = [g for g in self.gsorted if int(m.geom_bodyid[g]) in self.foot_body]   # the ball skills read them
        self.head = [JOINT_NAMES.index(j) for j in HEAD_JOINTS]

    def xy(self, d):
        return d.qpos[self.rq:self.rq + 2].copy()

    def quat(self, d):
        return d.qpos[self.rq + 3:self.rq + 7].copy()

    def yaw(self, d):
        return yaw_of(d.qpos[self.rq + 3:self.rq + 7])

    def vel(self, d):
        return d.qvel[self.rv:self.rv + 2].copy()

    def height(self, d):
        return float(d.site_xpos[self.imu][2])

    def tilt(self, d):
        return tilt_of(d.qpos[self.rq + 3:self.rq + 7])

    def q(self, d):
        return d.qpos[self.jq].copy()

    def qd(self, d):
        return d.qvel[self.jv].copy()

    def w_body(self, d):
        """the trunk's angular velocity in the trunk frame (the free joint's qvel[3:6]; what the skills read)"""
        return d.qvel[self.rv + 3:self.rv + 6].copy()


class StandSkill:
    """The fallback when a body has no loco weights yet (rl/skills/<body>/loco.npz missing): the rest pose's targets
    (no balance controller: a robot on fixed targets may fall). Same interface as skills.Loco."""

    name = "stand"

    def __init__(self, default):
        self.default = np.asarray(default, float)
        self.cmd = np.zeros(3)

    def reset(self):
        self.cmd = np.zeros(3)

    def step(self, quat, w_b, q, qd, want=None):
        return self.default.copy()


def load_skills(body=BODY_NAME, lo=None, hi=None):
    """{name: skill} of one robot from the skill library (skills.py, rl/skills/<body>/): loco (else StandSkill), getup
    (else none: a fallen Athlete robot then lies still and the referee removes it after GETUP_START_S), and the ball
    skills (kick for the kick slot; receive and dribble for their commands) when their weights exist,
    were trained over this loco (skills.BallSkill's sha256 check) and KICK_SKILL is not off."""
    SKL = skl_mod()
    names = [k for k in SKL.KINDS if os.path.isfile(SKL.skill_path(body, k))]
    out = dict(SKL.load(body, JOINT_NAMES, lo, hi, tuple(names)))
    if "loco" not in out:
        out["loco"] = StandSkill(_rest_joints())
    else:
        for k in getattr(SKL, "BALL_KINDS", {}):
            if k == "kick" and KICK_SKILL == "off":
                continue
            if os.path.isfile(SKL.skill_path(body, k)):
                try:
                    out[k] = SKL.BALL_KINDS[k](SKL.skill_path(body, k), JOINT_NAMES, lo, hi, out["loco"])
                except ValueError as e:                 # trained over another loco: not this world's
                    SKILL_NOTES.append(f"{body} {k}: {e}")
    return out


# The scripted teams' gait (soccer-rc-9): the official levels L1-L3 (SCRIPTED_LEVELS; not the truth
# reference and the screening levels; since soccer-rc-14 also the strong practice player's team in the practice world) walk on nat_gait.NatGait (rl/scripted/<body>/loco_nat.npz,
# the natural gait) under nat_gait.NatSwitch (public since soccer-rc-14, imported only
# for those teams): their ball skills (the kick) stay on the body's learned Loco, which takes the joints for the kick
# itself and for NAT_GETUP_V1_S after a get-up (stepping in place its first GETUP_STEP_S, soccer-rc-17). The head: L1-L3 "own" (the nat gait's own head, its rest pose; their
# camera model CamView needs only the trunk's pose); "camera" (the Athlete head hold) stays available for a team whose
# camera geometry assumes it. A body without loco_nat.npz (the T2) keeps Loco. SOCCER_SCRIPTED_GAIT=v1: the scripted teams on Loco as
# before (screening). Stand kick from the nat gait's stance (60 walk-up kicks): 48 / 60, launch median 1.84 m/s;
# on Loco 14 / 60, 0.26 m/s.
SCRIPTED_GAIT = os.environ.get("SOCCER_SCRIPTED_GAIT", "nat")
NAT_GETUP_V1_S = 2.0
# soccer-rc-17 (GETUPFIX 11-03, review doc hslgetupfix): the learned get-up ends standing in a crouch with the waist
# and hip yaws near their limits (waist -1.0 rad, hips +-1.0 rad) and the trunk about 22 deg forward; standing still
# from there (a still command, the gait clock off) Loco snaps the yaw joints back and topples within about 0.5 s (single-robot
# probe: 52/52 on the nat team's bridge, 59/60 on the plain skill layer; 223 such falls in 20 tactic matches). After a get-up the
# walking skill (Loco: the skill layer's, or the nat team's bridge) therefore first steps in place for GETUP_STEP_S (its
# command held at zero, its gait clock running): the steps untwist the stance (re-falls within 2 s: 1/316 nat, 10/335 plain
# Loco). 0 = as up to soccer-rc-16.
GETUP_STEP_S = 1.0


SKILL_NOTES = []                            # ball skills left out (their weights do not match the loco weights)


def is_stand_kick(kk) -> bool:
    """a learned Kick trained from a standstill (its npz: kick_stand = 1): the world walks the robot to it first"""
    z = getattr(getattr(kk, "net", None), "z", None)
    return bool(z is not None and "kick_stand" in z.files and int(z["kick_stand"]))


def _rest_joints():
    R = (BODY.decl["rest"].get("joints") or {})
    return np.array([float(R.get(j, 0.0)) for j in JOINT_NAMES])


# ---------------------------------------------------------------------------------------------- the world
ABSENT_XY = (0.0, -5000.0)    # where an absent robot is kept (World absent): out of the world, beyond the far planes


class World:
    def __init__(self, level=LEVEL, seed=SEED, first_kickoff=FIRST_KICKOFF, scripted=None, joint=(), absent=(),
                 nat_gait=None, remote=()):
        """scripted: {team: Coach level} for teams the world itself plays (the single-player opponent); joint: the
        robots under joint control (the Engineer track; the others are on the skill layer); absent: teams (or robots)
        that are off the field for the whole world (the practice opponent none: core/practice.py) - out of the world
        (ABSENT_XY, 5 km away: beyond every camera's far plane), invisible, without contacts, held still, on no
        referee count and in no state; nat_gait: {team: head} teams that walk on the scripted teams' gait
        (SCRIPTED_GAIT; None: the teams of the official levels SCRIPTED_LEVELS, head "own"; the truth reference and the
        screening levels keep Loco); remote (core 0.5.6): scripted teams whose coach decides in a
        platform seat's process (plugin.py platform_seats, coach.CoachProgram) from coach.snapshot(): the world builds
        their coach as before (its level's gait and joint flags) but never asks it (World.advance), and counts the
        coach resets (coach_resets) for the snapshot."""
        self.remote = tuple(remote)
        self.coach_resets = 0
        self.m = SC.build_model()
        self.d = mujoco.MjData(self.m)
        m, d = self.m, self.d
        self.absent = {r for r in ROBOTS if r in set(absent) or r[0] in set(absent)}
        self.seed, self.first_kickoff = int(seed), first_kickoff
        self.rob = {r: Robot(m, r, i) for i, r in enumerate(ROBOTS)}
        self.joint = tuple(r for r in ROBOTS if r in set(joint) or r[0] in set(joint))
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
        self._geom_arm = set().union(*(r.garm for r in self.rob.values()))
        for r in self.absent:                            # off the field: no contact with anything, never drawn
            rb = self.rob[r]
            for g in range(m.ngeom):
                if int(m.geom_bodyid[g]) in rb.bodies:
                    m.geom_contype[g] = m.geom_conaffinity[g] = 0
                    m.geom_rgba[g][3] = 0.0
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
        # each robot's output stage: the platform's PD (the entry's gains from the armature, the 20 ms action latency,
        # the vendor's torque-speed curves; bodies/vendor_body.py JointPD, the only writer of its motors)
        self.pd = {r: BODY.pd(m, r + ":", PHYS_DT) for r in ROBOTS}
        self.rest_q = _rest_joints()                   # the entry's rest pose ([rest] joints) and stand height
        self.base_z = float(BODY.decl["rest"]["base_z_m"])
        # the skill layer (the Athlete track): each robot's own skill instances (their last action and gait clock)
        # (only robots on the skill layer load skills: a joint-level robot runs its program's rows, an absent one
        # nothing; neither imports the skill library)
        self.skl = {r: load_skills(BODY_NAME, rb.lo, rb.hi) if r not in self.joint and r not in self.absent else {}
                    for r, rb in self.rob.items()}
        if nat_gait is None:                            # the scripted teams' gait (SCRIPTED_GAIT)
            nat_gait = {t: "own" for t, lv in self.scripted.items()
                        if SCRIPTED_GAIT == "nat" and lv in SCRIPTED_LEVELS and not getattr(self.coaches[t], "joint", False)}
        for t, head in nat_gait.items():
            if self.use_nat_gait(t, head) and hasattr(self.coaches.get(t), "nat_caps"):
                self.coaches[t].nat_caps()              # coach.NAT_CAPS: the level's caps on the nat gait
        self.sk = {r: dict(mode="loco", k0=0, runs=0) for r in ROBOTS}
        self.tgt = {r: self.rest_q.copy() for r in ROBOTS}  # this control step's joint targets
        self._kin = mujoco.MjData(m)                    # kinematics for the cameras and queries (never the world's data)
        self.head_chain = head_chain(m)                 # soccer-rc-11: the head camera's chain (every robot's)
        hd = self.rob["A1"].head
        self.head_lo = self.rob["A1"].lo[hd].copy()     # the head joints' ranges (the entry's model)
        self.head_hi = self.rob["A1"].hi[hd].copy()
        self.head_kp = np.asarray(BODY.kp, float)[hd].copy()
        self._jlo = {r: self.rob[r].lo.copy() for r in ROBOTS}
        self._jhi = {r: self.rob[r].hi.copy() for r in ROBOTS}
        self.jrow, self.jplan, self.held, self.held_pose = {}, {}, {}, {}
        self._jstance = dict(z=self.base_z, joints=self.rest_q.copy())   # the placed stance (both tracks)
        self.prog = {r: dict(type="stand") for r in ROBOTS}
        self.shoulder_w, self.foot_w = self._body_widths()
        self.foot_off = self._foot_offsets()
        self.k = 0
        self.reset()
        self.coach_resets = 0                           # (core 0.5.6) a remote coach starts as the reset one

    def use_nat_gait(self, team, head="own"):
        """Team `team` walks on the scripted teams' gait (skills.NatSwitch; SCRIPTED_GAIT's comment) when its body
        has one; True if it does. head "own@<variant>" (PPTRAIN-HSL2): the practice-world gait variant
        rl/scripted/<body>/loco_nat_<variant>.npz (a practice player's own trained gait; never an official level's)."""
        import nat_gait as NG                           # private (sport.toml [package]): imported only here
        head, _, variant = str(head).partition("@")
        path = NG.nat_path(BODY_NAME, variant or None)
        if not os.path.isfile(path):
            return False
        for r in ROBOTS:
            if r[0] == team and isinstance(self.skl[r].get("loco"), skl_mod().Loco):
                rb = self.rob[r]
                self.skl[r]["loco"] = NG.NatSwitch(NG.NatGait(path, JOINT_NAMES, rb.lo, rb.hi), self.skl[r]["loco"], head)
        return True

    # ------------------------------------------------------------------ placement
    def _body_widths(self):
        """The player-stance rule's widths (m), from the model at the rest pose: the shoulder width (the shoulder roll
        links' origins apart + the upper arm's collision radius on each side) and a foot's width (its sole box)."""
        m, d, r = self.m, self._kin, self.rob["A1"]
        d.qpos[:] = m.qpos0
        d.qpos[r.rq:r.rq + 7] = [0, 0, self.base_z, 1, 0, 0, 0]
        d.qpos[r.jq] = self.rest_q
        mujoco.mj_kinematics(m, d)
        sh = [m.body(f"A1:{s}_shoulder_roll_link").id for s in ("left", "right")]
        rad = 0.0
        for g in r.garm:
            if int(m.geom_type[g]) in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
                rad = max(rad, float(m.geom_size[g][0]))
        shoulder = abs(float(d.xpos[sh[0]][1] - d.xpos[sh[1]][1])) + 2 * rad
        fb = r.foot_body[0]
        box = next(g for g in r.gsorted if int(m.geom_bodyid[g]) == fb and int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_BOX))
        return shoulder, 2 * float(m.geom_size[box][1])

    def _foot_offsets(self):
        """each foot site's place (ahead, left) in the trunk frame at the rest pose (the stand kick's approach)"""
        m, d, r = self.m, self._kin, self.rob["A1"]
        d.qpos[:] = m.qpos0
        d.qpos[r.rq:r.rq + 7] = [0, 0, self.base_z, 1, 0, 0, 0]
        d.qpos[r.jq] = self.rest_q
        mujoco.mj_kinematics(m, d)
        return [np.array(d.site_xpos[sid][:2], float) for sid in r.feet]

    def place(self, name, x, y, yaw, world=True):
        """Put a robot upright at the entry's rest pose and stand height at (x, y, yaw) (world frame): its PD, its
        skills and its command start afresh. An absent robot goes to its spot out of the world instead."""
        if name in self.absent:
            x, y, yaw = ABSENT_XY[0] + 2.0 * self.rob[name].idx, ABSENT_XY[1], 0.0
        r, d = self.rob[name], self.d
        d.qpos[r.rq:r.rq + 3] = [x, y, self.base_z]
        d.qpos[r.rq + 3:r.rq + 7] = _yaw_quat(yaw)
        d.qpos[r.jq] = self.rest_q
        d.qvel[r.rv:r.rv + 6] = 0.0
        d.qvel[r.jv] = 0.0
        self.pd[name].reset(self.rest_q)
        for sk in self.skl[name].values():
            sk.reset()
        self.sk[name] = dict(mode="loco", k0=self.k, runs=0)
        self.tgt[name] = self.rest_q.copy()
        self.prog[name] = dict(type="stand")
        self.fallen[name] = None                       # placed upright: no fall under way
        self.fall[name] = None
        self.stance_k[name] = 0
        self.lying.pop(name, None)                     # (placed upright: no longer lying at its penalty spot)
        self.held_pose[name] = d.qpos[r.rq:r.rq + 7].copy()
        if name in self.joint:                         # the joint level: rows from the stance, held PLACE_HOLD_S
            self.jrow[name] = self.rest_q.copy()
            self.jplan[name] = None
            self.held[name] = self.k + int(round(PLACE_HOLD_S / CONTROL_DT))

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
        self.draws = False      # the fixture allows a draw (plugin: MatchConfig.draws): a level full time ends it
        self.end_reason = None
        self.events = []                                 # referee events (goal, penalty, fall, stoppage, ...)
        self.stops = []                                  # the stoppages (each followed by a review)
        self.goals = []
        self.kickoff_team = self.first_kickoff
        self.kickoff_index = 0
        self.ko = None                                   # kick-off conditions until the ball is in play / touched
        self.fallen = {r: None for r in ROBOTS}          # step it fell
        self.fall = {r: None for r in ROBOTS}            # the fallen robot's get-up record (HSL 2026 incapable robot)
        self.stance_k = {r: 0 for r in ROBOTS}           # steps a robot has stood wider than the stance rule allows
        self.arm_fall_touch = None                       # the last touch was an arm during a fall / get-up: (robot, k)
        self.penalty = {r: None for r in ROBOTS}         # dict(until=k, why=...)
        self.lying = {}                                  # robot -> dict(k0, up_k): lying at its penalty spot (LYING_BENCH)
        self.push_imp = {}                               # (a, b) opponents -> deque of contact impulses (N s) per step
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
        # every goal's touch chain (goal_chain.py, OWNGOAL 11-03): data for the goal attribution, read only
        self.goal_chains = GCH.GoalChains(dict(
            g=9.81, r=BALL_R, k=2.0 / 3.0 if getattr(SC, "BALL_SHELL", False) else 0.4, mu_slide=1.0,
            roll_decel=ROLL_DECEL, restitution=0.64, air_eps=0.02, line_x=HALF_L + BALL_R, half_w=GOAL_W / 2,
            h=GOAL_H, touch_y=HALF_W + BALL_R))
        self._gc_goals, self._gc_contact = 0, dict(self.ball_contact)
        self.stuck_anchor = None
        self.stuck_k = 0                                 # steps the ball has been still with a robot in proximity
        self.stuck_away_k = 0                            # steps of it with nobody in proximity (LOCAL_STUCK_GAP_S)
        self.still_anchor, self.still_k = None, 0        # the ball still in play, whoever is near (STILL_STUCK_S)
        self.global_k = 0
        self.lost_s, self.added_s = 0.0, 0.0             # the period's time lost to global game stuck, the added time
        self.clear_k = {r: None for r in ROBOTS}         # step since the ball is stuck between a robot's legs
        self.tangle = {}                                 # (A robot, B robot) -> locked together since (Law 12.8)
        self.extension_k = 0
        self.stats = {r: dict(goals=0, own_goals=0, shootout_goals=0, touches=0, passes_completed=0, kicks=0, kick_falls=0,
                              kicks_cancelled=0, kicks_timed=0, kicks_retimed=0, kicks_late=0, falls=0, pushed_over=0,
                              get_ups=0, get_up_attempts=0, get_up_failed=0, incapable=0, arm_touches=0,
                              receives=0, receives_ok=0, receives_failed=0, receives_timeout=0, dribbles=0,
                              dribble_s=0.0, dribble_losses=0, kick_t_approach=[], kick_t_release=[],
                              kick_t_command=[],
                              penalties=0, offenses=[], distance_m=0.0) for r in ROBOTS}
        self.pso = None
        self.hist = deque(maxlen=40)
        self.look = {r: None for r in ROBOTS}            # soccer-rc-11: each robot's head request (None: HEAD_HOLD)
        self.head_goal = {r: np.array(HEAD_HOLD, float) for r in ROBOTS}   # the head goal now (after the slew)
        self.review_hist = None
        mujoco.mj_resetData(self.m, self.d)
        self.place_ball(0, 0)
        self._initial_positions()                        # HSL Law 7.1 initial: the robots at their starting positions;
        self.ko = None                                   # the match starts with ready (the clock stopped), set, playing
        mujoco.mj_forward(self.m, self.d)
        for c in self.coaches.values():
            c.reset()
        self.coach_resets += 1                          # (core 0.5.6) a remote coach resets here too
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
        self.fall = {r: None for r in ROBOTS}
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
        self.fall = {r: None for r in ROBOTS}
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
        self.coach_resets += 1                          # (core 0.5.6) a remote coach resets here too

    # ------------------------------------------------------------------ penalties
    def bench_xy(self, name):
        """HSL Law 12.2: a removed robot serves its penalty on the touchline at the height of the own penalty mark,
        fully outside the field, facing the opposite touchline (team frame y < -HALF_W: the team's own side); one
        spot per robot number, BENCH_SPACING_M apart towards the halfway line (still in the own half; 0.8 m up to
        soccer-rc-12)."""
        return from_team(name[0], (-(HALF_L - PEN_MARK) + BENCH_SPACING_M * (int(name[1:]) - 1), -(HALF_W + 0.35)))

    def on_bench(self, name):
        return name in self.absent or self.penalty[name] is not None

    def _to_bench(self, name):
        x, y = self.bench_xy(name)
        self.place(name, x, y, float(np.arctan2(-y, 0.0)))
        self.inplace[name] = None
        self.fallen[name] = None
        self.fall[name] = None
        self.stance_k[name] = 0
        self.hold[name] = 0

    def _penalize(self, name, why, counts=True, pso=False):
        if self.penalty[name] is not None:
            return
        down = LYING_BENCH and self.fallen[name] is not None and not pso and self.state != "pso_kick" and \
            name not in self.absent
        t = name[0]
        dur = PENALTY_S + PENALTY_INC_S * self.team_offenses[t]
        if counts:
            self.team_offenses[t] += 1
        self.penalty[name] = dict(until=self.k + int(round(dur / CONTROL_DT)), why=why, pso=pso)
        self.stats[name]["penalties"] += 1
        self.stats[name]["offenses"].append(why)
        self._to_bench(name)
        self.event("penalty", robot=name, why=why, seconds=dur)
        if down:
            self._lay_at_bench(name)

    def _lay_at_bench(self, name):
        """soccer-rc-13 (LYING_BENCH): the robot removed while fallen lies at its penalty spot, supine with its body
        along the touchline (head towards +x of the world; the trunk on the spot, the whole robot outside the field),
        the rest pose's joints; not held: its skill layer (Athlete: settle, then its get-up) or its program's rows
        (Engineer: from the rest pose's row) act on it."""
        r, d = self.rob[name], self.d
        x, y = self.bench_xy(name)
        q = _quat_mul(np.array([0.0, 0.0, 0.0, -1.0]),                         # yaw -pi about z ...
                      np.array([math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0]))   # ... after pitch -pi/2
        d.qpos[r.rq:r.rq + 7] = [x, y, LYING_Z, *q]
        d.qpos[r.jq] = self.rest_q
        d.qvel[r.rv:r.rv + 6] = 0.0
        d.qvel[r.jv] = 0.0
        self.pd[name].reset(self.rest_q)
        for sk in self.skl[name].values():
            sk.reset()
        self.sk[name] = dict(mode="settle", k0=self.k, runs=0)
        self.tgt[name] = self.rest_q.copy()
        self.prog[name] = dict(type="stand")
        self.fallen[name] = self.k                     # lying (the skill layer gets it up); the fall rules do not run
        self.fall[name] = None
        self.held.pop(name, None)
        if name in self.joint:
            self.jrow[name] = self.rest_q.copy()
            self.jplan[name] = None
        self.lying[name] = dict(k0=self.k, up_k=None)
        mujoco.mj_forward(self.m, d)
        self.event("lying_at_bench", robot=name)

    def _lying_step(self, r):
        """A robot lying at its penalty spot (LYING_BENCH): standing UP_HOLD_S there ends the lying (event
        got_up_at_bench); it is then held standing at the spot as any removed robot."""
        lie = self.lying[r]
        if self._standing(r):
            lie["up_k"] = self.k if lie["up_k"] is None else lie["up_k"]
            if (self.k - lie["up_k"]) * CONTROL_DT >= UP_HOLD_S - 1e-9:
                del self.lying[r]
                x, y = self.bench_xy(r)
                self.place(r, x, y, float(np.arctan2(-y, 0.0)))
                self.held.pop(r, None)
                self.stats[r]["get_ups"] += 1
                self.event("got_up_at_bench", robot=r, s=round((self.k - lie["k0"]) * CONTROL_DT, 2))
        else:
            lie["up_k"] = None

    def _handler_assist(self, r):
        """soccer-rc-25 (HANDLER_ASSIST_S): the robot still lies at its penalty spot HANDLER_ASSIST_S after its penalty
        time ran out: its handler stands it up at the spot (held standing as any removed robot) and its penalty runs
        HANDLER_EXTRA_S more."""
        lie, p = self.lying.pop(r), self.penalty[r]
        x, y = self.bench_xy(r)
        self.place(r, x, y, float(np.arctan2(-y, 0.0)))
        self.held.pop(r, None)
        over = (self.k - p["until"]) * CONTROL_DT
        p["until"] = self.k + int(round(HANDLER_EXTRA_S / CONTROL_DT))
        p["assisted"] = True
        self.stats[r]["handler_assists"] = self.stats[r].get("handler_assists", 0) + 1
        self.event("handler_assist", robot=r, lying_s=round((self.k - lie["k0"]) * CONTROL_DT, 2),
                   overdue_s=round(over, 2), extra_s=HANDLER_EXTRA_S)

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
        self.last_touch = None                           # play stopped: the referee puts the ball on the mark (a
        self.arm_fall_touch = None                       # touch of the open play before is no scorer of the kick)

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
                    self.pk = None                       # Law 14.1: the keeper left its line or dived: a goal for
                    self._goal(team, awarded="penalty kick: the goalkeeper left its goal line or dived before the "
                               "kick (HSL Law 14.1)")    # the kicking team (no scorer, not an own goal)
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
        """HSL Law 12.5 ball holding: the robot's convex hull (the collision geometry of its legs, waist and trunk seen
        from above; the arms and the head left out, D10) covers more than half of the ball, i.e. the ball's centre
        lies inside it."""
        d, m = self.d, self.m
        pts = []
        for g in self.rob[r].ghull:
            c = d.geom_xpos[g]
            R = d.geom_xmat[g].reshape(3, 3)
            sz = m.geom_size[g]
            if m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH):
                o, h = (np.zeros(3), sz) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else \
                    (m.geom_aabb[g][:3], m.geom_aabb[g][3:])          # a collision mesh: its bounding box
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        for sz_ in (-1, 1):
                            pts.append((c + R @ (o + np.array([sx, sy, sz_]) * h))[:2])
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
                rows, k0 = np.asarray(cmd["q"], float).reshape(1, NJ), self.k
            else:
                rows = np.asarray(cmd["q"], float).reshape(-1, NJ)[:TRAJ_MAX]
                k0 = int(cmd.get("k0", self.k))          # soccer-rc-11: a k0 already past skips its rows (a late plan
                                                         # starts at its row for this step; up to rc-10 it started at row 0)
            self.jplan[name] = (k0, rows)
            return
        if name in self.joint:
            raise ValueError(f"{name} is under joint control: joints or traj only")
        if t == "walk":
            self.prog[name] = dict(type="walk", v=[float(x) for x in cmd["v"]])
        elif t == "stand":
            self.prog[name] = dict(type="stand")
        elif t == "kick":
            self.prog[name] = self._kick_prog(name, cmd)
            self.stats[name]["kicks"] += 1
        elif t in BALL_SKILL_CMDS:
            why = self.ball_skill_missing(name, t)
            if why:
                raise ValueError(why)
            self.prog[name] = self._ball_skill_prog(name, t, cmd)
        elif t == "look":                              # soccer-rc-11: the head only; the body's command goes on
            self._look(name, cmd)
            return
        else:
            raise ValueError(t)
        if cmd.get("head") is not None:                # a body command's head angles (soccer-rc-11)
            self._look(name, {"yaw": cmd["head"][0], "pitch": cmd["head"][1]})

    def _kick_prog(self, name, cmd):
        """A kick command's program: the learned Kick of the kick slot when the skill library has it (KICK_SKILL), else
        the interim kick (INTERIM_DOC). The kick's direction gets the execution scatter (KICK_AIM_SD: a Gaussian error
        drawn from the match seed, the robot and its kick count; deterministic)."""
        p = float(np.clip(cmd.get("power", 1.0), 0.0, 1.0))
        speed = kick_speed(cmd)
        aim = float(np.clip(cmd.get("aim", 0.0), -INTERIM["aim_max"], INTERIM["aim_max"]))
        err = float(np.random.default_rng([self.seed, ROBOTS.index(name), self.stats[name]["kicks"]]).normal(
            0.0, KICK_AIM_SD)) if KICK_AIM_SD > 0 else 0.0
        style = cmd.get("style", "swing")
        kk = self.skl[name].get("kick")
        if kk is not None:                             # the kick slot: the learned Kick (skills.py)
            foot = {"right": 0, "left": 1}.get(cmd.get("foot") or "", 2)    # the preferred foot (none: either)
            aim_w = self.rob[name].yaw(self.d) + aim + err
            if is_stand_kick(kk):                      # the stand kick: walk to the spot first (STAND_KICK)
                return dict(type="kick", style=style, learned=True, stand=True, phase="approach", power=p, aim=aim,
                            speed=speed, k0=self.k, kicker=kk, aim_w=aim_w, pref=foot, ball0=self.ball_xy(),
                            foot=self._kick_foot(name, aim_w, foot), still_k=0, k_set=None)
            kk.command(aim_w, speed, foot)
            return dict(type="kick", style=style, learned=True, power=p, aim=aim, speed=speed, k0=self.k, kicker=kk,
                        phase="kick", k_set=self.k)
        r, d = self.rob[name], self.d
        yaw0 = r.yaw(d)
        u = np.array([math.cos(yaw0 + aim + err), math.sin(yaw0 + aim + err)])
        p0 = r.xy(d)
        rel = self.ball_xy() - p0
        run = float(np.clip(INTERIM["run_frac"] * speed, INTERIM["run_min"], INTERIM["run_max"]))
        return dict(type="kick", style=style, interim=True, power=p, aim=aim, speed=speed, k0=self.k, yaw0=yaw0,
                    u=u, dir=aim + err, p0=p0, reach=float(rel @ u), off=float(rel[0] * -u[1] + rel[1] * u[0]),
                    run=run, k_end=None, v=cmd.get("v"))

    def ball_skill_missing(self, name, kind):
        """Why robot `name` cannot run the ball skill `kind` (receive / dribble), or None: its weights are not in the
        skill library for this body (or were trained over another walking skill)."""
        if kind not in self.skl[name]:
            return (f"no {kind} skill for {BODY_NAME} yet (rl/skills/{BODY_NAME}/{kind}.npz): the command is refused "
                    "until the platform's trained weights are in")
        return None

    def _ball_skill_prog(self, name, kind, cmd):
        """receive / dribble: the skill commanded now (skills.Receive.command(), skills.Dribble.command(vd))."""
        sk = self.skl[name][kind]
        p = self.prog[name]
        if kind == "receive":
            sk.command()
            self.stats[name]["receives"] += 1
            return dict(type="receive", skill=sk, k0=self.k)
        v = np.asarray(cmd.get("v") or [0.0, 0.0], float)[:2]
        sp = float(np.hypot(*v))
        u = v / sp if sp > 1e-9 else np.array([1.0, 0.0])
        sp = float(np.clip(sp, *DRIBBLE_V))
        yaw = self.rob[name].yaw(self.d)
        c, s_ = math.cos(yaw), math.sin(yaw)
        vd = sp * np.array([c * u[0] - s_ * u[1], s_ * u[0] + c * u[1]])
        if p["type"] == "dribble" and not sk.done:      # a running dribble: the new velocity, no restart
            sk.command(vd, restart=False)
            return dict(p, vd=vd, v=[float(x) for x in v])
        sk.command(vd, restart=True)
        self.stats[name]["dribbles"] += 1
        return dict(type="dribble", skill=sk, k0=self.k, vd=vd, v=[float(x) for x in v])

    # ------------------------------------------------------------------ the head (soccer-rc-11)
    def _look(self, name, cmd):
        """A head request (the `look` command, or a body command's `head`): yaw / pitch (rad; one alone keeps the other
        axis's request), or `at` [x, y] (m, the robot's frame now: x ahead, y left; then a fixed point on the field at
        the ball centre's height, LOOK_AT_Z, that the head keeps the camera's centre on while the robot moves); speed
        (rad/s, at most the motor's HEAD_SPEED_MAX); nothing: back to HEAD_HOLD."""
        sp = cmd.get("speed")
        sp = np.array(HEAD_SPEED_MAX) if sp is None else np.minimum(float(sp), np.array(HEAD_SPEED_MAX))
        if cmd.get("at") is not None:
            r = self.rob[name]
            xy, yaw = r.xy(self.d), r.yaw(self.d)
            a = np.asarray(cmd["at"], float)[:2]
            c, s_ = math.cos(yaw), math.sin(yaw)
            pw = np.array([xy[0] + c * a[0] - s_ * a[1], xy[1] + s_ * a[0] + c * a[1], LOOK_AT_Z])
            self.look[name] = dict(mode="at", p=pw, speed=sp)
            return
        if cmd.get("yaw") is None and cmd.get("pitch") is None:
            self.look[name] = None
            return
        prev = self.look[name]
        base = prev["q"] if prev is not None and prev["mode"] == "angles" else self.head_goal[name]
        q = np.array([base[0] if cmd.get("yaw") is None else float(cmd["yaw"]),
                      base[1] if cmd.get("pitch") is None else float(cmd["pitch"])])
        self.look[name] = dict(mode="angles", q=np.clip(q, self.head_lo, self.head_hi), speed=sp)

    def _head_request(self, name):
        """The head angles the robot's request asks for now (HEAD_HOLD, the angles, or the angles that aim the
        camera at the field point from the trunk's pose now)."""
        lk = self.look[name]
        if lk is None:
            return np.clip(np.array(HEAD_HOLD, float), self.head_lo, self.head_hi)
        if lk["mode"] == "angles":
            return lk["q"]
        r, d = self.rob[name], self.d
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, r.quat(d))
        pt = R.reshape(3, 3).T @ (lk["p"] - d.qpos[r.rq:r.rq + 3])     # the point in the trunk's frame
        return look_angles(self.head_chain, pt, self.head_lo, self.head_hi)

    def _head_targets(self, name):
        """The head joints' PD targets of this control step (skill layer): the goal moves toward the request at most
        speed x 20 ms, then the target is the goal plus the head's gravity and bias torque over kp (HEAD_FF)."""
        lk = self.look[name]
        sp = np.array(HEAD_SPEED_MAX) if lk is None else lk["speed"]
        g = self.head_goal[name]
        g = g + np.clip(self._head_request(name) - g, -sp * CONTROL_DT, sp * CONTROL_DT)
        self.head_goal[name] = g
        if not HEAD_FF:
            return g.copy()
        r = self.rob[name]
        ff = np.clip(self.d.qfrc_bias[r.jv[r.head]] / self.head_kp, -HEAD_FF_MAX, HEAD_FF_MAX)
        return g + ff

    def head_state(self, name, q_head):
        """The robot's head for its state: the angles (rad), the skill layer's goal and request (Athlete robots),
        cam_to_trunk at those angles (4x4, camera OpenCV frame -> trunk frame)."""
        out = dict(yaw=round(float(q_head[0]), 4), pitch=round(float(q_head[1]), 4))
        if name not in self.joint:
            lk = self.look[name]
            out["goal"] = [round(float(x), 4) for x in self.head_goal[name]]
            out["look"] = "hold" if lk is None else lk["mode"]
        out["cam_to_trunk"] = chain_cam_to_trunk(self.head_chain, float(q_head[0]), float(q_head[1])).round(6).tolist()
        return out

    def _interim_cmd(self, name, p):
        """The interim kick's loco command this control step (m/s, m/s, rad/s): walk along the kick's line holding the
        heading until a foot is past the ball's centre (at most INTERIM max_m / max_s), then stand after_s."""
        r, d = self.rob[name], self.d
        i = self.k - p["k0"]
        if p["k_end"] is None:
            if p["reach"] <= 0.0 or p["reach"] > INTERIM["max_m"] or abs(p["off"]) > 0.35:
                why = ("the ball is not ahead within %g m along the kick's line" % INTERIM["max_m"]
                       if abs(p["off"]) <= 0.35 else "the ball is off the kick's line (more than 0.35 m)")
                self.stats[name]["kicks_cancelled"] += 1
                self.event("kick_cancelled", robot=name, why=why)
                self.prog[name] = dict(type="stand")
                return np.zeros(3)
            fwd = max(float((d.site_xpos[sid][:2] - p["p0"]) @ p["u"]) for sid in r.feet)
            if fwd < p["reach"] and i * CONTROL_DT < INTERIM["max_s"]:
                e = float(_wrap(p["yaw0"] - r.yaw(d)))
                a = p["dir"] - (r.yaw(d) - p["yaw0"])        # the line in the body frame
                return np.array([p["run"] * math.cos(a), p["run"] * math.sin(a), float(np.clip(2.0 * e, -1.0, 1.0))])
            p["k_end"] = i
        if i >= p["k_end"] + int(round(INTERIM["after_s"] / CONTROL_DT)):
            self.prog[name] = dict(type="stand")
        return np.zeros(3)

    # ------------------------------------------------------------------ the stand kick's approach (STAND_KICK)
    def _kick_foot(self, name, aim_w, pref):
        """the stand kick's foot (0 left, 1 right of Robot.feet): the command's, else the one nearer the aim line"""
        if pref in (0, 1):
            return 1 if pref == 0 else 0                # (skills: pref 0 right, 1 left)
        r, d = self.rob[name], self.d
        b = self.ball_xy()
        n = np.array([-math.sin(aim_w), math.cos(aim_w)])
        off = [abs(float((d.site_xpos[sid][:2] - b) @ n)) for sid in r.feet]
        return 0 if off[0] <= off[1] else 1

    def _stand_zone(self, name, aim_w, foot=None, ahead=None):
        """the foot (0 left, 1 right) with the ball in the stand kick's zone (or `ahead`, a (min, max) of its own), or
        None (STAND_KICK)"""
        r, d, P = self.rob[name], self.d, STAND_KICK
        ahead_r = ahead
        yaw = r.yaw(d)
        if abs(float(_wrap(yaw - aim_w))) > P["aim_tol"] or float(np.hypot(*self.ball_v())) >= P["ball_still"]:
            return None
        h = np.array([math.cos(yaw), math.sin(yaw)])
        b = self.ball_xy()
        for i, sid in enumerate(r.feet):
            if foot is not None and i != foot:
                continue
            rel = b - d.site_xpos[sid][:2]
            ahead, side = float(rel @ h), float(rel[1] * h[0] - rel[0] * h[1])
            lo, hi = P["ahead"] if ahead_r is None else ahead_r
            if lo <= ahead <= hi and abs(side) < P["side"]:
                return i
        return None

    def _stand_approach(self, name, p):
        """one control step of the stand kick's approach: the walking skill's command (m/s, m/s, rad/s); it starts
        the kick (phase "kick") or calls it off (kick_cancelled). soccer-rc-9: the kicking foot's own
        place (its sole site, not the rest pose's offset) is steered to pre_m behind the ball on the aim line; the
        command never drops below v_min while the foot is off its spot (the walking skill does not step for commands
        of a few cm/s, it sways); the robot stands settle_s at a zero command (the kick was trained after 0.5-1.2 s of
        standing), then kicks if the ball is in the zone, else walks on; the time allowed grows with the distance."""
        r, d, P = self.rob[name], self.d, STAND_KICK
        el = (self.k - p["k0"]) * CONTROL_DT
        b0 = self.ball_xy()
        if float(np.hypot(*(b0 - p["ball0"]))) > P["ball_m"] and p.get("nudges", 0) < P["nudges"] and \
                float(np.hypot(*(b0 - r.xy(d)))) < P["nudge_m"] and float(np.hypot(*self.ball_v())) < P["ball_still"] and \
                not any(o != name and self.fallen[o] is None and self.penalty[o] is None and
                        float(np.hypot(*(b0 - self.rob[o].xy(d)))) < P["nudge_m"] for o in self.rob):
            p["ball0"], p["nudges"] = b0, p.get("nudges", 0) + 1   # its own feet nudged the ball on the way (nobody
                                                                   # else near, the ball near and still): aim anew
        if "max_s" not in p:
            p["max_s"] = min(P["max_s_cap"], P["max_s"] + float(np.hypot(*(self.ball_xy() - r.xy(d)))) / P["v_eff"])
        why = ("no kick position within %g s" % round(p["max_s"], 1) if el > p["max_s"] else
               "the ball moved more than %g m" % P["ball_m"] if float(np.hypot(*(self.ball_xy() - p["ball0"]))) > P["ball_m"]
               else None)
        if why:
            self.stats[name]["kicks_cancelled"] += 1
            self.event("kick_cancelled", robot=name, why=why)
            self.prog[name] = dict(type="stand")
            return np.zeros(3)
        aim, yaw = p["aim_w"], r.yaw(d)
        u = np.array([math.cos(aim), math.sin(aim)])
        foot = p["foot"]
        zone = self._stand_zone(name, aim, foot if p["pref"] != 2 else None)
        if p["phase"] == "approach" and zone is not None:
            p["phase"], p["still_k"] = "settle", 0
        if p["phase"] == "settle":                     # stop: kick once settle_min_s is over with the ball in the
            p["still_k"] += 1                           # zone; walk on after settle_s (standing longer makes the
            if zone is not None and p["still_k"] >= int(round(P["settle_min_s"] / CONTROL_DT)):   # kick worse)
                p.update(phase="kick", k_set=self.k)
                self.stats[name]["kick_t_approach"].append(round(el, 2))
                p["kicker"].command(aim, p["speed"], p["pref"])
                return np.zeros(3)
            if p["still_k"] >= int(round(P["settle_s"] / CONTROL_DT)):
                if zone is not None:                    # set: the kick from here
                    p.update(phase="kick", k_set=self.k)
                    self.stats[name]["kick_t_approach"].append(round(el, 2))
                    p["kicker"].command(aim, p["speed"], p["pref"])
                    return np.zeros(3)
                p["phase"] = "approach"                 # the ball left the zone while standing: walk on
                if p["pref"] == 2:
                    p["foot"] = foot = self._kick_foot(name, aim, 2)
            else:
                return np.zeros(3)
        b = self.ball_xy()
        xy = r.xy(d)
        f = p.setdefault("filt", [float(xy[0]), float(xy[1])])   # the trunk's place low-passed over the steps (the
        al = CONTROL_DT / P["filt_s"]                            # trunk sways +-0.1 m sideways with every step)
        f[0] += al * (float(xy[0]) - f[0]); f[1] += al * (float(xy[1]) - f[1])
        xf = np.array(f)
        fo = self.foot_off[foot]                        # the foot's place in the trunk frame at the rest pose
        R = np.array([[u[0], -u[1]], [u[1], u[0]]])
        spot = b - P["pre_m"] * u - R @ fo              # the trunk's spot: the kicking foot pre_m behind the ball
        n_ = np.array([-u[1], u[0]])
        along, lat = float((xf - spot) @ u), float((xf - spot) @ n_)
        ey = float(_wrap(aim - yaw))
        if p["phase"] == "approach" and -P["stop_back"] < along < P["stop_fwd"] and abs(lat) < P["stop_lat"] \
                and abs(ey) < P["stop_yaw"]:
            p["phase"], p["still_k"] = "settle", 0      # at the spot (low-passed): stand, then kick or walk on
            return np.zeros(3)
        rel = xf - b
        e = spot - xf
        seg = spot - xf                                 # the straight way to the spot passes the ball within clear_m:
        tq = float(np.clip(((b - xf) @ seg) / max(float(seg @ seg), 1e-9), 0.0, 1.0))
        if float(rel @ u) > -(P["pre_m"] + 0.1) and float(np.hypot(*(xf + tq * seg - b))) < P["clear_m"]:
            side = 1.0 if float(rel @ n_) >= 0 else -1.0                 # around it on its own side, never through it
            e = (b - P["around_m"] * u + side * P["around_m"] * n_) - xf
        c, s_ = math.cos(yaw), math.sin(yaw)
        eb = np.array([c * e[0] + s_ * e[1], -s_ * e[0] + c * e[1]])
        dist = float(np.hypot(*eb))
        if dist > P["face_m"]:                          # far: walk facing the point (the gait walks forward best);
            ey = float(_wrap(math.atan2(e[1], e[0]) - yaw))   # near: face the aim
        cap = P["v_max"] * max(0.4, 1.0 - abs(ey) / (2 * P["aim_tol"]))
        if dist < P["near_m"]:
            cap = min(cap, P["v_near"])
        v = 1.5 * eb
        n = float(np.hypot(*v))
        if n > cap:
            v *= cap / n
        elif n < P["v_min"]:                            # a real step, never a creep
            v *= P["v_min"] / max(n, 1e-9)
        return np.array([v[0], v[1], float(np.clip(2.0 * ey, -P["wz_max"], P["wz_max"]))])

    def _cmd_now(self, name):
        """The loco skill's command of this control step from the robot's program (m/s, m/s, rad/s; the skill limits
        its rate)."""
        if self.fallen[name] is not None or self.penalty[name] is not None or name in self.joint:
            return np.zeros(3)
        p = self.prog[name]
        if p["type"] == "walk":
            return walk_physical(p["v"])
        if p["type"] == "kick" and p.get("interim"):
            return self._interim_cmd(name, p)
        if p["type"] == "kick" and p.get("stand") and p["phase"] != "kick":
            return self._stand_approach(name, p)
        return np.zeros(3)

    def kicking(self, name):
        p = self.prog[name]
        return p["type"] == "kick"

    def _abort_kick(self, name):
        """A robot that falls during a kick: the kick ends."""
        p = self.prog[name]
        if p["type"] == "kick":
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

    def _skill_targets(self, name):
        """The skill layer of one robot (the Athlete track; once per control step): a fallen robot gets up by itself
        (limp FALL_SETTLE_S, the getup skill at most GETUP_RUN_S, limp LIMP_S, again; without getup weights it lies
        limp), a standing one runs its kick slot's skill or the loco skill on its program's command, the head on its
        request (soccer-rc-11: _head_targets; the learned skills read the head at HEAD_HOLD, HEAD_OBS). The scripted
        teams on the nat gait keep their own head, and the hold without feed-forward for their kicks (as up to
        soccer-rc-10)."""
        r, sk, skl, d, k = self.rob[name], self.sk[name], self.skl[name], self.d, self.k
        quat, w, q, qd = r.quat(d), r.w_body(d), r.q(d), r.qd(d)
        if self.fallen[name] is not None:
            if sk["mode"] in ("loco", "kick"):
                sk.update(mode="settle", k0=k)
            el = (k - sk["k0"]) * CONTROL_DT
            if (sk["mode"] == "settle" and el >= FALL_SETTLE_S - 1e-9) or (sk["mode"] == "limp" and el >= LIMP_S - 1e-9):
                if "getup" in skl:
                    skl["getup"].reset()
                    sk.update(mode="getup", k0=k, runs=sk.get("runs", 0) + 1)
                else:
                    sk.update(mode="limp", k0=k)
            elif sk["mode"] == "getup" and el >= GETUP_RUN_S - 1e-9:
                sk.update(mode="limp", k0=k)
            if sk["mode"] == "getup":
                return skl["getup"].step(quat, w, q, qd)
            return q                                      # limp: the PD only damps
        if sk["mode"] != "loco":                         # up again (or placed): walking afresh
            got_up = sk["mode"] == "getup"
            skl["loco"].reset()
            sk.update(mode="loco", k0=k, runs=0)
            if getattr(skl["loco"], "is_nat", False):    # the nat gait: Loco takes the robot over from the get-up
                skl["loco"].hold_k = int(round(NAT_GETUP_V1_S / CONTROL_DT))
            if got_up and GETUP_STEP_S > 0:              # from the get-up's end pose: Loco steps in place first
                lo = getattr(skl["loco"], "v1", skl["loco"])
                if hasattr(lo, "step_k"):
                    lo.step_k = int(round(GETUP_STEP_S / CONTROL_DT))
        p = self.prog[name]
        nat = skl["loco"] if getattr(skl["loco"], "is_nat", False) else None
        qs, qds = q, qd                                   # what the learned skills read (HEAD_OBS)
        if nat is None and HEAD_OBS == "hold" and r.head:
            qs, qds = q.copy(), qd.copy()
            qs[r.head], qds[r.head] = HEAD_OBS_POSE[:len(r.head)], 0.0
        if nat is not None:                               # the nat gait: the trunk's velocity, Loco for a kick
            nat.vel = d.qvel[r.rv:r.rv + 3].copy()
            kick = p["type"] == "kick" and p.get("learned") and p.get("phase") == "kick"
            nat.use_v1 = bool(kick) or nat.hold_k > 0
            nat.hold_k = max(0, nat.hold_k - 1)
            if kick or p["type"] in BALL_SKILL_CMDS:
                nat.shadow(quat, w, q, qd)
        if p["type"] in BALL_SKILL_CMDS:               # receive / dribble (skills.BallSkill over this robot's loco)
            bs = p["skill"]
            t = bs.step(quat, w, qs, qds, r.xy(d), self.ball_pos(), self.ball_v(), d.geom_xpos[r.gfoot])
            if p["type"] == "dribble":
                self.stats[name]["dribble_s"] = round(self.stats[name]["dribble_s"] + CONTROL_DT, 2)
            if bs.done:
                if p["type"] == "receive":
                    res = "ok" if bs.ok else "failed" if bs.failed else "timeout"
                    self.stats[name]["receives_" + res] += 1
                    self.event("receive_over", robot=name, result=res)
                else:
                    self.stats[name]["dribble_losses"] += 1
                    self.event("dribble_lost", robot=name)
                self.prog[name] = dict(type="stand")   # the loco skill goes on from the skill's state
            if r.head:
                t[r.head] = self._head_now(name, nat)
            return t
        if p["type"] == "kick" and p.get("learned") and p.get("phase") == "kick":   # the kick slot (skills.Kick)
            kk = p["kicker"]
            t = kk.step(quat, w, qs, qds, r.xy(d), self.ball_pos(), self.ball_v(), d.geom_xpos[r.gfoot])
            if getattr(kk, "struck", False) and not p.get("timed"):
                p["timed"] = True                       # release latencies: from the command, from the set moment
                self.stats[name]["kick_t_release"].append(round((self.k - p["k_set"]) * CONTROL_DT, 2))
                self.stats[name]["kick_t_command"].append(round((self.k - p["k0"]) * CONTROL_DT, 2))
            if kk.done:
                if not getattr(kk, "struck", True):
                    self.stats[name]["kicks_cancelled"] += 1
                    self.event("kick_cancelled", robot=name, why="no strike within the kick's time")
                self.prog[name] = dict(type="stand")   # the loco skill goes on from the kick's state
            if r.head:
                t[r.head] = self._head_now(name, nat)
            return t
        t = skl["loco"].step(quat, w, qs, qds, self._cmd_now(name))
        if nat is not None and nat.head == "own" and not nat.use_v1:
            return t                                    # the nat gait's own head (its rest pose)
        if r.head and not isinstance(skl["loco"], StandSkill):
            t[r.head] = self._head_now(name, nat)
        return t

    def _head_now(self, name, nat):
        """The head joints' targets: the scripted teams on the nat gait the plain hold (their kicks, as up to
        soccer-rc-10), every other skill-layer robot its request (_head_targets)."""
        if nat is not None:
            return np.array(BW["athlete_head"][:len(self.rob[name].head)], float)
        return self._head_targets(name)

    def _joint_targets(self, name):
        """The joint level's row of this control step (clipped to the joint ranges; a non-finite value keeps the
        previous one); after its last row a plan holds it."""
        plan, row = self.jplan.get(name), self.jrow[name]
        if plan is not None:
            k0, rows = plan
            j = min(self.k - k0, len(rows) - 1)
            if j >= 0:
                t = np.where(np.isfinite(rows[j]), rows[j], row)
                row = np.clip(t, self._jlo[name], self._jhi[name])
            if self.k - k0 >= len(rows) - 1:
                self.jplan[name] = None                  # used up: the last row stays
        self.jrow[name] = row
        return row.copy()

    def _physics_tick(self):
        """One control step: every robot's joint targets (the bench: held at the rest pose; the joint level: its row;
        else the skill layer), then SUB physics steps of 5 ms, each robot's JointPD acting on its targets (the 20 ms
        action latency queue inside), the referee's hand on held trunks. Returns the contacts' geom pairs."""
        m, d = self.m, self.d
        held = []
        for r, rb in self.rob.items():
            if self.on_bench(r) and r not in self.lying:
                self.tgt[r] = self.rest_q.copy()          # benched: held standing (the handlers' robot off the field)
                held.append(rb)
            elif r in self.joint and r in self.jrow:
                self.tgt[r] = self._joint_targets(r)
                if self.held.get(r) is not None and self.k < self.held[r] and self.fallen[r] is None:
                    held.append(rb)
            else:
                self.tgt[r] = self._skill_targets(r)
        touched = set()
        for _ in range(SUB):
            self._rolling_resistance()
            for r in ROBOTS:
                self.pd[r].write(d, self.tgt[r])
            mujoco.mj_step(m, d)
            for rb in held:                               # the referee's hand on a held trunk
                d.qpos[rb.rq:rb.rq + 7] = self.held_pose[rb.name]
                d.qvel[rb.rv:rb.rv + 6] = 0.0
            for c in range(d.ncon):
                con = d.contact[c]
                touched.add((int(con.geom1), int(con.geom2)))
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
            if t in self.remote:                  # core 0.5.6: decided in a platform seat's process (its commands
                continue                          # arrive through the plugin's apply, as a seat's acts)
            got = c.decide(self)
            link = getattr(c, "link", None)       # core 0.4.7 (core/parity.py): the seat's act timing (e = k + L)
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
        pairs = self._physics_tick()
        self.k += 1
        if not (self.state in ("ready", "set") and not self.ready["clock"]):
            self.period_k += 1                  # the clock stands still in a period's first ready and set (Law 7.5)
        for n in self.joint:                    # the joint level: the referee lets go of a held robot
            if self.held.get(n) == self.k and not self.on_bench(n):
                self.event("released", robot=n)
        self._referee(pairs)
        self._contact_impulse()
        self._goal_chain_step()
        self.snap()

    def _goal_chain_step(self):
        """the ball and the touches of this control step into the goal chains (goal_chain.py); reads only: the robots
        whose ball contact is new since the last step (the last touch last), the goals the step scored"""
        cur = self.ball_contact
        touched = sorted(r for r, kk in cur.items() if kk != self._gc_contact.get(r) and kk >= 0)
        self._gc_contact = dict(cur)
        lt = self.last_touch
        if lt in touched:
            touched = [x for x in touched if x != lt] + [lt]
        new, self._gc_goals = self.goals[self._gc_goals:], len(self.goals)
        goals = [dict(t=round(g["k"] * CONTROL_DT, 2), team=g.get("team"), robot=g.get("robot"),
                      sign=1 if g.get("team") == "A" else -1, own_goal_world=bool(g.get("own_goal")),
                      penalty=bool(g.get("penalty_kick")), awarded=g.get("why"), period=g.get("period"),
                      k_goal=g.get("k")) for g in new]
        d = self.d
        self.goal_chains.step(self.k, GCH.ball_row(d.qpos[self._bq:self._bq + 3], d.qvel[self._bv:self._bv + 3],
                                                   d.qvel[self._bv + 3:self._bv + 6], d.qpos[self._bq + 3:self._bq + 7]),
                              touched, lt is None, goals)

    def _contact_impulse(self):
        """The normal-force impulse between opponents this control step (PUSH_IMPULSE_NS): the contacts' normal forces
        at the step's end x CONTROL_DT, kept for the last PUSH_WINDOW_S per pair."""
        d, f6, seen = self.d, np.zeros(6), {}
        for i in range(d.ncon):
            con = d.contact[i]
            r1, r2 = self._geom_robot.get(int(con.geom1)), self._geom_robot.get(int(con.geom2))
            if r1 and r2 and r1[0] != r2[0]:
                mujoco.mj_contactForce(self.m, d, i, f6)
                key = tuple(sorted((r1, r2)))
                seen[key] = seen.get(key, 0.0) + abs(float(f6[0])) * CONTROL_DT
        n = int(round(PUSH_WINDOW_S / CONTROL_DT))
        for key in sorted(set(self.push_imp) | set(seen)):
            self.push_imp.setdefault(key, deque(maxlen=n)).append(seen.get(key, 0.0))

    def contact_impulse(self, a, b):
        """N s of contact between robots a and b in the last PUSH_WINDOW_S (opponents only)."""
        return float(sum(self.push_imp.get(tuple(sorted((a, b))), ())))

    def snap(self):
        self.hist.append(dict(k=self.k, qpos=self.d.qpos.copy(), t=round(self.t(), 3), clock=round(self.clock(), 2),
                              period=self.period, score=dict(self.score)))

    # ------------------------------------------------------------------ the referee
    def _referee(self, pairs):
        d = self.d
        k = self.k
        # contacts of this step
        ball_by = set()
        arm_by, body_by, robot_pairs = {}, set(), set()   # the ball's contacts with arm links / other links; robots
        opp = set()
        keeper_touch = post_touch = False
        for g1, g2 in pairs:
            r1, r2 = self._geom_robot.get(g1), self._geom_robot.get(g2)
            if self._bg in (g1, g2):
                o = g2 if g1 == self._bg else g1
                if o in self._geom_robot:
                    ball_by.add(self._geom_robot[o])
                    if o in self._geom_arm:
                        arm_by.setdefault(self._geom_robot[o], []).append(o)
                    else:
                        body_by.add(self._geom_robot[o])
                elif o in self._post:
                    post_touch = True
            elif r1 and r2 and r1 != r2:
                robot_pairs.add(tuple(sorted((r1, r2))))
                if r1[0] != r2[0]:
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
        if ball_by:                                      # the last touch: an arm during a fall / get-up? (goals)
            last = sorted(ball_by, key=lambda r: (-float(np.hypot(*(self.rob[r].xy(d) - bxy))), r))[-1]
            self.arm_fall_touch = (last, k) if (last in arm_by and last not in body_by and self._down_or_falling(last)) \
                else None
        for r in sorted(robot_pairs):                    # a fallen robot touched by another: disturbed (Law 12.5)
            for x in r:
                if self.fall.get(x) is not None:
                    self.fall[x]["disturbed"] = True
        for r in sorted(arm_by):                         # playing with arms or hands (Law 12.5)
            if self._arm_foul(r, arm_by[r], bxy):
                return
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
            if r in self.lying:                         # lying at its spot (LYING_BENCH): released only once standing
                self._lying_step(r)
                if r in self.lying and p and not p.get("pso") and \
                        (k - p["until"]) * CONTROL_DT >= HANDLER_ASSIST_S - 1e-9:
                    self._handler_assist(r)             # soccer-rc-25: the handler stands it up, HANDLER_EXTRA_S more
                if r in self.lying:
                    continue
            if p and not p.get("pso") and k >= p["until"]:
                self._release(r)
            if self.inplace[r] is not None and k >= self.inplace[r]:
                self.inplace[r] = None
                self.event("penalty_over", robot=r, in_place=True)
        # falls and get-ups (HSL 2026: robots get up by themselves; the referee only times them), the player stance
        for r in ROBOTS:
            if self.on_bench(r):
                continue
            self._fall_step(r)
            if not self.on_bench(r):
                self._stance_step(r)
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
                elif k - self.goal_contact_k[r] <= 25 and self.fallen[r] is None:   # soccer-rc-13 (fix C): game.tex
                    # 563 "walks into the goal": a fallen robot against the goal is left to the fall rules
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
        set_play = self.in_set_play()                     # no game stuck during a set play: every count starts
        if self.stuck_anchor is None or np.hypot(*(bxy - self.stuck_anchor)) > LOCAL_STUCK_M or set_play:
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
        self.global_k = 0 if set_play or any(e <= GLOBAL_STUCK_NEAR_M for e in edge.values()) else self.global_k + 1
        if self.global_k * CONTROL_DT > GLOBAL_STUCK_S:
            self._allow_time(self.global_k * CONTROL_DT + READY_S + SET_S)
            return self._stop("global_game_stuck", "dropped")
        if self.still_anchor is None or np.hypot(*(bxy - self.still_anchor)) > LOCAL_STUCK_M or \
                self.state != "play" or set_play:
            self.still_anchor, self.still_k = bxy, 0
        else:
            self.still_k += 1
        if self.still_k * CONTROL_DT > STILL_STUCK_S:  # nobody plays a still ball (STILL_STUCK_S): dropped ball
            self._allow_time(self.still_k * CONTROL_DT + READY_S + SET_S)     # Law 7.6 as for any global game stuck
            return self._stop("global_game_stuck", "dropped", why="ball still")
        self._period_end()

    # ------------------------------------------------------------------ fallen robots, stance, arms (HSL 2026 Law 12.5)
    def _down(self, r):
        rb = self.rob[r]
        return rb.height(self.d) < FALL_Z or rb.tilt(self.d) > FALL_TILT

    def _standing(self, r):
        rb = self.rob[r]
        return rb.height(self.d) >= UP_Z and rb.tilt(self.d) <= UP_TILT

    def _down_or_falling(self, r):
        """fallen, getting up, or falling (the trunk leaning more than FALLING_TILT): the arms rule's exemption"""
        return self.fallen[r] is not None or self.rob[r].tilt(self.d) > FALLING_TILT

    def _fall_step(self, r):
        """One robot's fall record this control step (FALL_Z ... GETUP_ATTEMPTS_DISTURBED; the module's comment)."""
        k, z = self.k, self.rob[r].height(self.d)
        if self.fallen[r] is None:
            if self._down(r):
                self.fallen[r] = k
                self.fall[r] = dict(k0=k, low=z, last_end=k, attempt=None, att_low=z, attempts=0, failed=0,
                                    disturbed=False, up_k=None, sink=None)
                self._abort_kick(r)
                self.prog[r] = dict(type="stand")
                self.stats[r]["falls"] += 1
                self.event("fall", robot=r)
                self._judge_push(r)
            return
        f = self.fall[r]
        if f is None:                                     # (a fallen flag set by a test or a placement)
            f = self.fall[r] = dict(k0=k, low=z, last_end=k, attempt=None, att_low=z, attempts=0, failed=0,
                                    disturbed=False, up_k=None, sink=None)
        if self._standing(r):                            # up: standing UP_HOLD_S ends the fall
            f["up_k"] = k if f["up_k"] is None else f["up_k"]
            if (k - f["up_k"]) * CONTROL_DT >= UP_HOLD_S - 1e-9:
                if f["attempt"] is None:
                    f["attempts"] += 1
                self.fallen[r] = None
                self.fall[r] = None
                self.stats[r]["get_ups"] += 1
                self.event("get_up", robot=r, attempts=f["attempts"], s=round((k - f["k0"]) * CONTROL_DT, 2))
                return
        else:
            f["up_k"] = None
        if f["attempt"] is None:
            f["low"] = min(f["low"], z)
            if z > f["low"] + ATTEMPT_RISE_M:            # the trunk rises: an attempt to get up
                f.update(attempt=k, att_low=f["low"], sink=None)
                f["attempts"] += 1
                self.stats[r]["get_up_attempts"] += 1
                self.event("get_up_attempt", robot=r, n=f["attempts"])
            elif (k - f["last_end"]) * CONTROL_DT > GETUP_START_S:
                return self._incapable(r, "incapable robot (no attempt to get up within %g s)" % GETUP_START_S)
            return
        low_now = z < f["att_low"] + 0.5 * ATTEMPT_RISE_M
        if low_now and f.get("sink") is None:
            f["sink"] = k                                # sank back: failed unless it rises again (ATTEMPT_MERGE_S)
        elif f.get("sink") is not None and z > f["att_low"] + ATTEMPT_RISE_M:
            f["sink"] = None                             # risen again within ATTEMPT_MERGE_S: the same attempt
        sunk = f.get("sink") is not None and (k - f["sink"]) * CONTROL_DT >= ATTEMPT_MERGE_S - 1e-9
        if sunk or (k - f["attempt"]) * CONTROL_DT > ATTEMPT_MAX_S:
            f["failed"] += 1
            self.stats[r]["get_up_failed"] += 1
            f.update(attempt=None, low=z, last_end=k, up_k=None, sink=None)
            self.event("get_up_failed", robot=r, n=f["failed"])
            lim = GETUP_ATTEMPTS_DISTURBED if f["disturbed"] else GETUP_ATTEMPTS
            if f["failed"] >= lim:
                return self._incapable(r, "incapable robot (%d failed attempts to get up)" % f["failed"])

    def _incapable(self, r, why):
        """Law 12.5 Incapable Robot: the standard removal penalty, not counted towards the increments."""
        self.stats[r]["incapable"] += 1
        self._penalize(r, why, counts=False)

    def _stance_step(self, r):
        """Law 12.5 Player Stance: the feet's outer edges more than STANCE_FACTOR x the shoulder width apart for more
        than STANCE_S (a standing robot; fallen ones are judged by the fall rule)."""
        if self.fallen[r] is not None or self.state == "pso_kick":
            self.stance_k[r] = 0
            return
        rb, d = self.rob[r], self.d
        a, b = d.xpos[rb.foot_body[0]][:2], d.xpos[rb.foot_body[1]][:2]
        wide = float(np.hypot(*(a - b))) + self.foot_w > STANCE_FACTOR * self.shoulder_w
        self.stance_k[r] = self.stance_k[r] + 1 if wide else 0
        if self.stance_k[r] * CONTROL_DT > STANCE_S:
            self.stance_k[r] = 0
            self._incapable(r, "incapable robot (a stance wider than %g x the shoulder width for more than %g s)"
                            % (STANCE_FACTOR, STANCE_S))

    def _arm_foul(self, r, geoms, bxy):
        """Law 12.5 Playing with arms or hands: an arm link moving into the ball relative to the trunk (ARM_MOVE_V) of a
        robot that is neither
        fallen, getting up nor falling; the goalkeeper in its own penalty area may. The standard removal penalty and
        the ball put back where the arm touched it (still). In a shoot-out (soccer-rc-33; Law 14: all rules apply
        during a penalty kick) the striker's arm ends its kick with no goal (_pso_step: "other"), with no removal; the
        keeper's arms are allowed. Returns True when it was a foul with a removal."""
        self.stats[r]["arm_touches"] += 1
        pso = self.state == "pso_kick"
        if pso and r != ((self.pso or {}).get("cur") or {}).get("striker"):
            return False                              # the shoot-out's keeper: its arms are allowed (its own area)
        if self._down_or_falling(r) or self.state not in ("play", "kickoff", "pso_kick") or self.on_bench(r):
            return False
        if GOALKEEPER and int(r[1:]) == GOALKEEPER and in_own_area(to_team(r[0], self.rob[r].xy(self.d)), FOOT_TOL_M):
            return False
        m, d = self.m, self.d
        bp = self.ball_pos()
        res, tr = np.zeros(6), np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.rob[r].trunk, tr, 0)
        for g in geoms:
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, g, res, 0)
            u = bp - d.geom_xpos[g]
            u = u / max(float(np.linalg.norm(u)), 1e-6)
            if float((res[3:] - tr[3:]) @ u) > ARM_MOVE_V:          # the arm moving, relative to the trunk
                if pso:                               # soccer-rc-33: the shoot-out striker's arm ends its kick, no
                    cur = self.pso["cur"]             # goal (up to soccer-rc-30 arms were not judged in a shoot-out)
                    if cur.get("arm") is None:
                        cur["arm"] = self.k
                        self.event("pso_arm", robot=r, why="playing with arms or hands")
                    return False
                at = d.geom_xpos[g][:2] + BALL_R * (bp[:2] - d.geom_xpos[g][:2]) / max(
                    float(np.hypot(*(bp[:2] - d.geom_xpos[g][:2]))), 1e-6)
                self._penalize(r, "playing with arms or hands")
                x = float(np.clip(at[0], -(HALF_L - BALL_R), HALF_L - BALL_R))
                y = float(np.clip(at[1], -(HALF_W - BALL_R), HALF_W - BALL_R))
                self.place_ball(x, y)
                mujoco.mj_forward(m, d)
                self.event("ball_replaced", why="playing with arms or hands", robot=r)
                return True
        return False

    def _clear_ball(self, bxy):
        """Clear Ball (HSL Law 12.5; the autoreferee's clear_ball): a ball stuck between a robot's legs (touching it,
        its centre within ROBOT_R of the trunk) for CLEAR_BALL_S is placed CLEAR_BALL_M in front of the robot's edge
        along its heading (on the field); no penalty. At most one robot's per step (by name). Returns the ball's xy."""
        d, k = self.d, self.k
        deb = int(round(TOUCH_DEBOUNCE_S / CONTROL_DT))
        play = self.state in ("play", "kickoff")
        for r in ROBOTS:
            xy = self.rob[r].xy(d)
            if not play or self.on_bench(r) or self.fallen[r] is not None or k - self.ball_contact[r] > deb or \
                    np.hypot(*(bxy - xy)) >= ROBOT_R:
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
        if self.draws:                                      # a fixture that allows a draw (a round robin): no shoot-out
            return self._finish("full_time", "draw", draw=True)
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
                failed = fk["kicker"] is None and np.hypot(*(bxy - fk["spot"])) <= 0.15
                self.event("ball_free", kind=fk["kind"], **({"failed": True} if failed else {}))
                if failed:                                       # HSL Law 13.4 Failed Free Kick (soccer-rc-25): the
                    self.fk = None                               # kick expired untaken, play resumes normally: either
                                                                 # team may play it, the defenders score directly
            else:
                for r in TEAM_ROBOTS[OTHER[fk["team"]]]:
                    # FK_LEAVE_S to leave the region from the award, or from the robot's return from a removal
                    # penalty when that came later (soccer-rc-25: Law 12.5 "a robot making a reasonable effort to
                    # return to the field of play following a standard penalty shall not be penalized for illegal
                    # position", Law 13.3 "players that find themselves in violation ... as the free kick is awarded
                    # must immediately make an effort to move away"; up to soccer-rc-22 a robot released inside the
                    # region was removed again at once for where the referee had put it)
                    if (self.k - max(fk["k0"], self.released_k[r])) * CONTROL_DT < FK_LEAVE_S:
                        continue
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
        """HSL Law 12 pushing: an opponent that pushed the fallen robot over (contact in the last 0.5 s carrying at
        least PUSH_IMPULSE_NS, moving towards it faster than it moved towards the opponent) gets a removal penalty."""
        d, k = self.d, self.k
        best = None
        for (a, b), c in self.contact_opp.items():
            if r not in (a, b) or (k - c["k"]) * CONTROL_DT > PUSH_WINDOW_S or c["n"] == 0:
                continue
            o = b if a == r else a
            if self.contact_impulse(r, o) < PUSH_IMPULSE_NS:
                continue                                   # soccer-rc-13: too little force to have pushed it over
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

    def _goal(self, scorer, awarded=None):
        """A goal for `scorer`: the ball crossed the goal line, or `awarded` (why) by the referee without it (HSL Law
        14.1: the goalkeeper left its line or dived before the penalty kick): then nobody scored it and it is no own
        goal; the free kick, arm and kick-off checks do not apply. The goal record carries penalty_kick when it came
        from a penalty kick of the match (scored or awarded)."""
        pk_goal = bool(awarded) or self.pk is not None
        lt = None if awarded else self.last_touch
        fk = None if awarded else self.fk
        if fk and fk["kicker"] is not None and not fk["other"] and fk["kicker"][0] == fk["team"]:
            s = 1.0 if scorer == "A" else -1.0                 # the goal at x = s * HALF_L
            sy = 1.0 if self.ball_xy()[1] >= 0 else -1.0
            if scorer != fk["team"]:                             # straight into its own goal: corner kick (HSL Law 13)
                self.event("no_goal", team=scorer, why="a free kick went straight into the kicking team's own goal")
                return self._free_kick(scorer, "corner_kick", (s * HALF_L, sy * HALF_W))
            if fk["indirect"]:                                   # a kick-in scores only after another touch
                self.event("no_goal", team=scorer, why="a kick-in went into the goal without another touch")
                return self._free_kick(OTHER[scorer], "goal_kick", (s * (HALF_L - GOAL_AREA[0]), sy * GOAL_AREA[1] / 2))
        af = None if awarded else self.arm_fall_touch
        if af is not None and af[0][0] == scorer:          # Law 12.5: the arms during a fall / get-up: no goal (not an
            s = 1.0 if scorer == "A" else -1.0             # own goal), a goal kick as if the ball had gone wide
            sy = 1.0 if self.ball_xy()[1] >= 0 else -1.0
            self.arm_fall_touch = None
            self.event("no_goal", team=scorer, robot=af[0], why="the ball went in off an arm during a fall or get-up")
            return self._free_kick(OTHER[scorer], "goal_kick", (s * (HALF_L - GOAL_AREA[0]), sy * GOAL_AREA[1] / 2))
        if not awarded and self.ko and scorer == self.ko["team"] and not self._kickoff_goal_ok():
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
        if pk_goal:
            g["penalty_kick"] = True
        if awarded:
            g["why"] = awarded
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

    def _finish(self, kind, how, winner=None, draw=False):
        self.review_hist = list(self.hist)
        if winner is None and not draw:                  # draw: a level match the fixture lets end (winner None)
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
        if cur.get("arm") is not None:                    # the striker played the ball with an arm (Law 12.5): no goal
            res = "other"
        elif s * bp[0] > HALF_L + BALL_R and abs(bp[1]) < GOAL_W / 2 and bp[2] < GOAL_H:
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
        if p["type"] == "kick":
            if p.get("learned") and p.get("phase") in ("approach", "settle"):
                ph = p["phase"]                         # the stand kick's approach / settling before the kick
            elif p.get("learned"):
                kk = p["kicker"]
                ph = kk.phase() if callable(getattr(kk, "phase", None)) else "kick"
            else:
                ph = "run" if p["k_end"] is None else "after"
            cmd = dict(type="kick", style=p.get("style", "swing"), power=p["power"], aim=p["aim"],
                       speed=round(float(p["speed"]), 3), phase=ph, interim=bool(p.get("interim")))
        elif p["type"] == "receive":
            cmd = dict(type="receive", s=round((self.k - p["k0"]) * CONTROL_DT, 2))
        elif p["type"] == "dribble":
            cmd = dict(type="dribble", v=[round(float(x), 3) for x in p["v"]], s=round((self.k - p["k0"]) * CONTROL_DT, 2))
        else:
            cmd = dict(p) if p["type"] == "walk" else dict(type="stand")
        loco = self.skl[name].get("loco")                  # (a joint-level robot has none: its walk command is 0)
        cmd["walk_now"] = [round(float(x), 3) for x in walk_api(loco.cmd if loco is not None else np.zeros(3))]   # the loco skill's command now (after its
        f = self.fall[name]                                                    # rate limit), in the walk's units
        getup = None if self.fallen[name] is None or f is None else dict(
            down_s=round((self.k - f["k0"]) * CONTROL_DT, 2), attempts=f["attempts"], failed=f["failed"],
            attempts_allowed=GETUP_ATTEMPTS_DISTURBED if f["disturbed"] else GETUP_ATTEMPTS,
            skill=self.sk[name]["mode"] if name not in self.joint else None)
        pen = self.penalty[name]
        jp = [round(float(x), 4) for x in d.qpos[r.jq]]
        extra = {}
        if DIAG_TRUE_BALL:                                  # screening only (DIAG_TRUE_BALL): the true ball now
            b = to_team(t, self.ball_xy())
            extra["diag_ball"] = [round(float(b[0]), 4), round(float(b[1]), 4)]
        return dict(robot=name, pose=dict(x=round(float(to_team(t, xy)[0]), 3), y=round(float(to_team(t, xy)[1]), 3),
                                          yaw=round(yaw_to_team(t, yaw), 4)),
                    velocity=dict(vx=round(float(to_team(t, v)[0]), 3), vy=round(float(to_team(t, v)[1]), 3)),
                    imu=dict(roll=round(roll, 4), pitch=round(pitch, 4), yaw=round(yaw_to_team(t, yaw), 4)),
                    trunk_height=round(r.height(d), 3), fallen=self.fallen[name] is not None, getting_up=getup,
                    penalized=self._pen_info(name),
                    command=cmd, joint_pos=jp, head=self.head_state(name, [jp[i] for i in r.head]), **extra)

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
            out = dict(why=p["why"], remaining_s=None if p.get("pso") else
                       round(max(0, p["until"] - self.k) * CONTROL_DT, 2), in_place=False)
            if r in self.lying:                          # soccer-rc-13: lying at its spot, back only once standing
                out["lying"] = True
            return out
        if self.inplace[r] is not None:
            return dict(why="motion in set", remaining_s=round(max(0, self.inplace[r] - self.k) * CONTROL_DT, 2),
                        in_place=True)
        return None

    SET_PLAY = {"kick_in": "throw_in", "goal_kick": "goal_kick", "corner_kick": "corner_kick",
                "direct_free_kick": "direct_free_kick"}

    def in_set_play(self):
        """A set play under way (the GameController's set_play is not none while playing): a free kick before its
        ball is in play, a kick-off before its ball is in play, a penalty kick before the striker's touch. Game stuck
        is not judged then (soccer-rc-25; the autoreferee's check_game_stuck)."""
        return bool((self.fk is not None and not self.fk["in_play"]) or (self.ko is not None and not self.ko["in_play"])
                    or (self.pk is not None and not self.pk["touched"]))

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
                    row=[round(float(x), 5) for x in self.jrow.get(name, self.rest_q)],
                    plan_rows_left=0 if plan is None else max(0, len(plan[1]) - (self.k - plan[0])),
                    held_s=round(max(0, (self.held.get(name) or 0) - self.k) * CONTROL_DT, 2), step=self.k)

    def cam_to_trunk(self, head=None) -> list:
        """4x4 transform from the head camera's frame (OpenCV: x right, y down, z forward) to the trunk frame at the
        head joints `head` ((yaw, pitch) rad; default the Athlete track's BODY_WORLD athlete_head)."""
        m, d, r = self.m, self._kin, self.rob["A1"]
        d.qpos[:] = m.qpos0
        d.qpos[r.rq:r.rq + 7] = [0, 0, 0, 1, 0, 0, 0]
        d.qpos[r.jq] = self.rest_q
        h = BW["athlete_head"] if head is None else head
        for i, a in zip(r.head, h):
            d.qpos[r.jq[i]] = float(a)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        R = d.cam_xmat[r.cam].reshape(3, 3)                 # MuJoCo camera: x right, y up, looks along -z
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = R[:, 0], -R[:, 1], -R[:, 2], d.cam_xpos[r.cam]
        return T.round(6).tolist()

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
            if r in self.absent:                          # off the field: in no state
                continue
            rb = self.rob[r]
            out["robots"][r] = dict(xy=to_team(team, rb.xy(d)), yaw=yaw_to_team(team, rb.yaw(d)),
                                    fallen=self.fallen[r] is not None, bench=self.on_bench(r),
                                    kicking=self.kicking(r))
        return out


# ---------------------------------------------------------------------------------------------- the scripted levels
# The scripted coach (the official fixed opponent L1-L3 and the truth reference) is coach.py (private_official, split
# 2026-10-21); the world only knows which levels exist (plugin.py validates RCB_LEVEL against them).
SCRIPTED_LEVELS = (1, 2, 3)               # soccer-rc-30: L1-L3 = the former levels 2-4 (coach.py; the former warm-up L1 dropped)
