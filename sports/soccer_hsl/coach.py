"""The scripted coach of soccer_hsl: the official fixed opponent's levels L1-L3 (COACH_LEVELS; soccer-rc-30: L1, L2, L3 =
the levels 2, 3 and 4 of soccer-rc-29, the end of the level definitions below), their decision layer
(Coach, plan_robot, the ready-state formations, the pass / shot helpers) and the truth reference (level "reference").
Split from soccer.py (the world) on 2026-10-21 so that the world can be built without the official opponent: soccer.py is
shared physics (the simulator, the practice sandbox), this file is private_official (sport.toml [package]): it is never
in a seat, the practice sandbox or the practice player's container. The world imports it lazily, only for a scripted team
(World(scripted=...)); the code moved unchanged (the goldens replay to the same state hashes).

It reads the world only through its public state (World.truth: the true state, the scripted opponent's privilege).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from soccer import (BOARDS, CENTER_R, CONTEST_M, CONTROL_DT, FREE_KICK_S, GOALKEEPER, GOAL_W, HALF_L, HALF_W, N,  # noqa: F401
                    LOCAL_STUCK_NEAR_M, PEN_AREA_X, PEN_AREA_Y, PEN_MARK, PLAY_X, PLAY_Y, PSO_AIM_Y, ROBOT_R, ROBOTS,
                    ROLL_DECEL, SHOT_AIM_Y, STAGE_M, STEP, STRIKE_ZONE, SWING, SWING_ZONE, TEAM_ROBOTS, World, _wrap,
                    in_own_area, swing_zone, to_team, walk_api)
from soccer_scene import GOAL_D, POST_R  # noqa: E402

# soccer-rc-3 (world soccer-rc-3: the autoreferee's local game stuck, a robot within 0.5 m of the ball from its edge =
# its trunk within STUCK_R of the ball's centre): the scripted players wait outside that radius and do not stay in it
# without a kick under way (the internal screening notes "soccer-rc-3"):
STUCK_R = ROBOT_R + LOCAL_STUCK_NEAR_M
UNSTICK = dict(stage_m=STUCK_R + 0.1,     # the in-walk kick's set-up point behind the ball (STEP stage_m 0.7 before:
                                         # 0.72 m from the ball with the lateral offset, on the radius' edge); the
               window_m=0.15,            # kick starts from at most stage_m + window_m behind it (0.25 before)
               round_m=0.75,             # going round the ball: 0.75 m behind and 0.75 m beside it (1.06 m away)
               press_s=4.0,              # pressing an opponent at the ball (repulsion on): at most 4 s, then
               rest_s=3.0,               # back off this long to back_m behind the ball (on the line to the aim)
               back_m=STUCK_R + 0.3,
               cancels=2, cancel_window_s=8.0,   # a second kick called off within 8 s: back off rest_s
               keeper_m=1.0,             # the goalkeeper's line: 1 m in front of its goal line (0.45 m before)
               keeper_goal_side_m=0.2)   # it clears a ball in its area only from the goal side (no walking round it)
# soccer-rc-9 (HSLBUGS 10-29): the plan's walking corrections per body. The plan (plan_robot go) asks for (vx, vy, wz)
# and assumes the loco skill (rl/skills/<body>/loco.npz) walks it; the T2's skill (loco_04400) does not in two ways
# that matter near a goal (steady state over the last 2 s of 4 s, 45 commands vx -0.3..0.3, vy -0.3..0.3, wz -0.8..0.8):
#   vx_drift   while stepping it walks forward faster than asked by this much (m/s; T2 +0.12 mean, sd 0.05; the T1's
#              offset is not systematic: +0.08 with sd 0.10, about 0 when turning): the plan subtracts it
#   turn_trans while turning towards a heading more than 0.9 rad off the plan keeps this fraction of its translation;
#              the T2 hardly turns with a sideways command under way (vx 0.1, vy -0.17, wz -0.8 m/s, rad/s: wz -0.02,
#              walking forward 0.18 m/s; the T1 -0.17), so it turns on the spot
#   frame_m    within this of a goal's posts or nets (trunk centre; the T2's arms catch on a post while it turns) the
#              plan steps away from them (goal_frame_push) while it turns; 0: off
# Without them a T2 that faces its own goal (walking to the keeper's spot, chasing a ball near the line) walks into the
# posts or the net instead of turning. "Against the goal more than 5 s" removals (HSL Law 12.5 Leaving the Field) in 12
# L2 v L2 matches of 2 x 10 min (seeds 1-12): T2 73 (40 in the ready state) without them, 21 (4) with them; T1 9. The
# T1 keeps the plan as it was (its 12 matches replay identically).
WALK_FIX = {"booster_t1_23dof": dict(vx_drift=0.0, turn_trans=0.3, frame_m=0.0),
            "booster_t2": dict(vx_drift=0.13, turn_trans=0.0, frame_m=0.6)}
WALK = WALK_FIX[__import__("soccer").BODY_NAME]
# The keeper at a penalty kick (HSL Law 14.1, 10-29): "both its feet on the goal line" in the ready state, and on
# its line and on its feet until the striker's touch (else a goal for the kickers; the world: trunk within
# soccer.KEEPER_LINE_M = 0.30 m of the line). Up to HSLBUGS the plan walked it to 0.15 m in front of the line through
# go(), which stands within 2.5 cm of a target and otherwise asks for 1.6 m/s per m of error: a robot that drifts while
# standing (T2 about 0.05-0.1 m/s, T1 about 0.05 m/s) left its line within the 60 s of an untaken kick (setups of 6
# start spots: T2 6 of 6, T1 4 of 6; match hslgait-gpu-t2-noctl-766dc8's goal). keep_line: closed loop on the trunk's
# distance in front of the line, target target_m (the feet, 0.22 m long under the trunk, cover the 5 cm line), back
# with small steps (at least step_v m/s, at most max_v) once it is off by more than tol_m, facing the field; no
# dive. Used by the penalty kick's keeper (ready within near_m of its spot, play until the striker's touch) and by the
# shoot-out's keeper (role pso_keeper). Before the kick it stays at the goal's centre (its y follows the ball only once
# the ball moves faster than 0.5 m/s: the camera estimate's noise made it step sideways, and a T2 stepping back and
# sideways at once walks forward). L1-L3 defending an untaken penalty kick for 60 s (6 start spots x 3 seeds per body
# and level), off its line: T1 39 / 54 before, 3 / 54 with keep_line; T2 51 / 54 before, 18 / 54 with it. 15 of the
# T2's 18 follow an in-place penalty for motion in set: the T2's stand drifts about 0.1 m/s (its walking skill at a
# zero command), the world then holds it standing for 15 s, and it drifts off its line with no way for the plan to
# correct it.
LINE_KEEP = dict(target_m=0.05, tol_m=0.02, step_v=0.06, max_v=0.25, near_m=0.6, y_tol_m=0.08, yaw_tol=0.2)


# ---------------------------------------------------------------------------------------------- scripted coach
COACH_LEVELS = {                            # pos_tol / yaw_tol: how close to the swing kick's spot it kicks
    1: dict(delay_s=0.6, vmax=0.45, vlat=0.25, wmax=0.6, pos_tol=0.10, yaw_tol=0.15, every=5, shoot_m=6.0, feet="both"),
    2: dict(delay_s=0.3, vmax=0.65, vlat=0.35, wmax=0.8, pos_tol=0.07, yaw_tol=0.10, every=3, shoot_m=7.0, feet="both"),
    "ref": dict(delay_s=0.0, vmax=0.8, vlat=0.4, wmax=1.0, pos_tol=0.05, yaw_tol=0.08, every=1, shoot_m=7.5,
                feet="both"),
}
# level 3 (soccer-2v2-6): the strongest scripted team found in the screening: every robot goes for the ball (the
# "chase" plan) at the reference's speed and precision, no delay (the internal screening notes)
COACH_LEVELS[3] = dict(COACH_LEVELS["ref"], style="chase")
# soccer-rc-4 (world soccer-rc-3, the autoreferee's game stuck): level 3 reacts 0.15 s late (0 before). With fewer
# removals it gained about a goal a match against the truth reference (reference vs L3, 24 seeds: 10 wins, goals
# 62:60; soccer-rc-3, 12 seeds: 7 wins, 51:37); 0.15 s brings it back (14 wins, 77:55; the internal screening notes)
COACH_LEVELS[3]["delay_s"] = 0.15
# soccer-2v2-9 (screening on the soccer-2v2-8 physics, 2026-10-12): the 2 v 2 levels kick with the in-walk kick (style
# step), the platform's fastest kick; with the swing kick only, every level lost to the in-walk kick's teams by 6-9 goals
# a match. "reference": the strongest play found, every robot goes for the ball at the reference's speed with the
# in-walk kick (the tools/check stage-5 truth reference); a coordinated plan (one strikes, one covers or presses behind)
# lost to it head to head 4-7 / 40 (the internal screening notes)
for _k in (1, 2, 3):                        # soccer-rc-1: every team size (soccer-2v2-9: 2 v 2)
    COACH_LEVELS[_k] = dict(COACH_LEVELS[_k], step=True)
COACH_LEVELS["reference"] = dict(COACH_LEVELS["ref"], style="chase", step=True)
# soccer-rc-2 (2026-10-22): the official levels L1-L3 are peers on camera observation: the same plans on what
# the team's own head cameras give (CamView: the players' field of view, range, detector hit rates, range error, camera
# latency, memory; own poses exact as the coach format's D14). The true-state levels of soccer-rc-1 stay as "1t",
# "2t", "3t" for screening only (retired from the official ladder; a higher level L4 that may read the truth or be trained long comes later, its asymmetry in its description)
for _k in (1, 2, 3):
    COACH_LEVELS[f"{_k}t"] = dict(COACH_LEVELS[_k])
    COACH_LEVELS[_k] = dict(COACH_LEVELS[_k], obs="camera")
# soccer-rc-10 (2026-10-30, review doc realtime1): on the natural gait (soccer.SCRIPTED_GAIT "nat", a body with
# loco_nat.npz) L1-L3 walk and kick much better than on Loco (truth reference vs L3: 0 / 10 wins, goals 7:47); their
# strength is brought back by weakening their DECISIONS only, never their speed: the reaction delay (delay_s), the
# decision cadence (every, control steps), how loosely they line up a kick (pos_tol / yaw_tol, x their Loco values) and
# the distance they shoot from (shoot_m). Calibrated at x1 on the camera latency L = 2 (world-level matches, a Xeon cluster node, the
# truth reference on Loco vs the level; seeds 11-50): reference vs L1 19 / 20 wins (goals 71:9), vs L2 17 / 20
# (55:19), vs L3 10 / 20 (40:34); ladder L2 vs L1 8 / 10, L3 vs L2 9 / 10 (review doc realtime1, natcal/r4-r5).
NAT_DECISIONS = {1: dict(delay_s=3.0, every=50, pos_tol=0.35, yaw_tol=0.525, shoot_m=2.5),
                 2: dict(delay_s=3.0, every=50, pos_tol=0.21, yaw_tol=0.30, shoot_m=3.0),
                 3: dict(delay_s=2.0, every=25, pos_tol=0.10, yaw_tol=0.16, shoot_m=4.0)}


def _nat_levels():
    """The official levels on the natural gait: NAT_DECISIONS over their Loco parameters."""
    import os as _os
    import soccer as _S
    if _S.SCRIPTED_GAIT != "nat" or not _os.path.exists(_os.path.join(
            _os.path.dirname(_os.path.abspath(__file__)), "rl", "scripted", _S.BODY_NAME, "loco_nat.npz")):
        return
    for k, d in NAT_DECISIONS.items():
        COACH_LEVELS[k] = dict(COACH_LEVELS[k], **d)


_nat_levels()
# level 4: the tactical scripted team (below, "level 4"); the joint-level RL opponent of rl_joint.py
# (our own walking policy trained with PPO on the joint level's GPU world, under a team plan; its team under joint
# control like the agent's) keeps the screening key "rlj" (RL_LEVELS) and stays refused on the full-body world
#
# screening only (the ability-demand test, internal design notes; never an official
# level): the truth reference with one ability switched off. Physical: kicks at 0.6 power with a random aim error (sd
# 0.2 rad), a 0.3 s reaction delay, walking at 0.7 of its speed. Competitive: no shooting decisions (every kick in open
# play becomes walking the ball in: "dribble"), the models' template of the tactics audit (dribble, the second field
# robot following 1.5 m behind the ball: style "follow"), and the reference's plan with roles (style "positional").
SCREEN_LEVELS = {
    "ref_kick": dict(COACH_LEVELS["reference"], power_scale=0.6, aim_sd=0.2),
    "ref_lat": dict(COACH_LEVELS["reference"], delay_s=0.3),
    "ref_slow": dict(COACH_LEVELS["reference"], vmax=0.56, vlat=0.28),
    "ref_dribble": dict(COACH_LEVELS["reference"], dribble=True),
    "ref_template": dict(COACH_LEVELS["reference"], dribble=True, style="follow"),
    "ref_pos": dict(COACH_LEVELS["reference"], style="positional"),
}
COACH_LEVELS.update(SCREEN_LEVELS)
# Prototype (pilot 10-23, screening only): level 2 that defends against a dribbling carrier. "mark": when an opponent
# has the ball (the robot nearest it, within 0.6 m and nearer than any of ours), the second field robot stands in the
# carrier's lane, `mark` m from the ball on the line to the own goal (outside the stuck radius), facing the ball;
# "tackle": the striker, goal-side of such a carrier, pokes the ball away with the quick push instead of pressing.
COACH_LEVELS["2m"] = dict(COACH_LEVELS[2], mark=1.0)
COACH_LEVELS["2mt"] = dict(COACH_LEVELS[2], mark=1.0, tackle=True)
COACH_LEVELS["2t_"] = dict(COACH_LEVELS[2], tackle=True)
# second round: "press_moving" (the press does not time out while the carrier moves the ball), "keeper_rush" (the
# goalkeeper clears a carried ball within 4 m of its goal line)
COACH_LEVELS["2p"] = dict(COACH_LEVELS[2], press_moving=True)
COACH_LEVELS["2pk"] = dict(COACH_LEVELS[2], press_moving=True, keeper_rush=True)
COACH_LEVELS["2pkm"] = dict(COACH_LEVELS[2], press_moving=True, keeper_rush=True, mark=0.8)
COACH_LEVELS["2pkb"] = dict(COACH_LEVELS[2], press_moving=True, keeper_rush=True, mark=0.5)
# third probe: the levels themselves walking the ball in (no kick in open play), on their camera observation
COACH_LEVELS["2d"] = dict(COACH_LEVELS[2], dribble=True)
# tactics study 10-24 (screening only): L2 tackling a carrier with the in-walk kick through the ball ("k"), with the
# lane block ("km"), with the press that does not time out and the goalkeeper rush ("kpk"); the reference passing
# (onetouch passes of the truth reference: Competitive's passing switch on)
COACH_LEVELS["2k"] = dict(COACH_LEVELS[2], ktackle=True)
COACH_LEVELS["2km"] = dict(COACH_LEVELS[2], ktackle=True, mark=1.0)
COACH_LEVELS["2kpk"] = dict(COACH_LEVELS[2], ktackle=True, press_moving=True, keeper_rush=True)
COACH_LEVELS["2kpkm"] = dict(COACH_LEVELS[2], ktackle=True, press_moving=True, keeper_rush=True, mark=0.8)
COACH_LEVELS["3k"] = dict(COACH_LEVELS[3], ktackle=True)
# second round: the "wait" tackle (onto the carrier's lane, then a slow in-walk kick: the ball comes to the foot) and no
# back-off after kicks called off while tackling (the ball moves: no game-stuck risk)
_KW = dict(ktackle=True, ktackle_v=0.15, no_cancel_rest=True)
COACH_LEVELS["2kw"] = dict(COACH_LEVELS[2], **_KW)
COACH_LEVELS["2kwm"] = dict(COACH_LEVELS[2], **_KW, mark=1.2)
COACH_LEVELS["2kwpk"] = dict(COACH_LEVELS[2], **_KW, press_moving=True, keeper_rush=True)
COACH_LEVELS["2kwpkm"] = dict(COACH_LEVELS[2], **_KW, press_moving=True, keeper_rush=True, mark=1.2)
COACH_LEVELS["3kw"] = dict(COACH_LEVELS[3], **_KW)
# third round: the support defender engages a carrier as well (goal-side wait tackle), with the goalkeeper rush
COACH_LEVELS["2e"] = dict(COACH_LEVELS[2], **_KW, engage=True, keeper_rush=True)
COACH_LEVELS["2em"] = dict(COACH_LEVELS[2], **_KW, engage=True, keeper_rush=True, press_moving=True)
# fourth round: both field robots go goal-side of a carrier ("g"), the tackle clears to the wing ("s": aim 0.5 rad
# toward the nearer touchline); L3 with the wing clearance
COACH_LEVELS["2es"] = dict(COACH_LEVELS["2e"], tackle_aim=0.5)
COACH_LEVELS["2eg"] = dict(COACH_LEVELS["2e"], engage_all=True)
COACH_LEVELS["2egs"] = dict(COACH_LEVELS["2e"], engage_all=True, tackle_aim=0.5)
COACH_LEVELS["3kws"] = dict(COACH_LEVELS["3kw"], tackle_aim=0.5)
# what makes 3kw stop the dribbler: L2 with L3's speed (2kwf), L2 with L3's chase plan (2ckw)
COACH_LEVELS["2kwf"] = dict(COACH_LEVELS["2kw"], vmax=0.8, vlat=0.4, wmax=1.0)
COACH_LEVELS["2ckw"] = dict(COACH_LEVELS["2kw"], style="chase")
# a reference that decides: carry while the lane is free and the goal far, shoot near the goal or when blocked
COACH_LEVELS["ref_mix"] = dict(COACH_LEVELS["reference"], mix=True)
COACH_LEVELS["ref_pass"] = dict(COACH_LEVELS["reference"], style="positional", **{"pass": "onetouch"})
COACH_LEVELS["3d"] = dict(COACH_LEVELS[3], dribble=True)
# --------------------------------------------- level 4 (the former numbering; the official L3 since soccer-rc-30)
# L4: the strongest scripted team, above L3, for the Engineer prep-time ladder's long cells (an Opus 2 h program beat
# L3 7:0). A fair, declared practice / evaluation opponent like L1-L3:
# the same bodies, the same gait and kick (the scripted teams' nat gait under NatSwitch, the learned kick), the same
# walking caps as L3 (vmax 0.8, vlat 0.4, wmax 1.0), the same camera model (CamView at the players' camera latency), the
# same platform seat (core 0.5.6); only its DECISIONS and TACTICS differ: L3's decisions as they were before the nat
# gait's recalibration (NAT_DECISIONS: 2 s reaction delay, a decision every 0.5 s) and RoboCup-style team play
# (TacticalCoach below): a time-to-ball striker, a goalkeeper on the ball-goal line, the goal-side "wait" tackle on a
# carrier (_KW), a press that holds while the carrier moves and the keeper's rush on a carried ball near its goal.
# Screening keys "4a".."4h" are the candidates of the L4 screen (screen/ladder.py); COACH_LEVELS[4] is the chosen one
# (official L3 since soccer-rc-30, below).
L4_BASE = dict(COACH_LEVELS["ref"], style="chase", step=True, obs="camera", delay_s=0.15, l4=True)   # L3 before
                                                                                                    # NAT_DECISIONS
L4_DEF = dict(_KW, press_moving=True, keeper_rush=True)                                    # the defending switches
L4_VARIANTS = {
    "4a": dict(L4_BASE),                                         # decisions only (L3's pre-recalibration decisions)
    "4b": dict(L4_BASE, **L4_DEF),                               # + the defending switches
    "4c": dict(L4_BASE, **L4_DEF, tactics=True),                 # + TacticalCoach (striker, keeper, press on the camera ball)
    "4d": dict(L4_BASE, **L4_DEF, tactics=True, mix=True),       # + carry while the lane is free, shoot near / blocked
    "4e": dict(L4_BASE, **L4_DEF, tactics=True, every=5, delay_s=0.1),   # decisions at 10 Hz
    "4f": dict(L4_BASE, **L4_DEF, tactics=True, support="cover"),        # + the second field robot covers / blocks
    "4g": dict(L4_BASE, **L4_DEF, tactics=True, delay_s=0.0),           # no reaction delay beyond the camera's
    "4h": dict(L4_BASE, **L4_DEF, tactics=True, support="cover", mix=True),
}
COACH_LEVELS.update(L4_VARIANTS)
L4_CHOICE = "4d"                                 # the former L4 = the official L3 (screened); SOCCER_L4 (screening only) overrides it
COACH_LEVELS[4] = dict(COACH_LEVELS[__import__("os").environ.get("SOCCER_L4") or L4_CHOICE])
# the joint-level RL opponent (rl_joint.py; refused on the full-body world since soccer-rc-9, 10-27) keeps a
# screening key; it was level 4 up to soccer-rc-11's L4
RL_LEVELS = {"rlj": ("joint", "v3")}         # RLJ_VERSION overrides the weights
if __import__("os").environ.get("RLJ_VERSION"):
    RL_LEVELS["rlj"] = ("joint", __import__("os").environ["RLJ_VERSION"])
for _k, (_kind, _ver) in RL_LEVELS.items():
    COACH_LEVELS[_k] = dict(COACH_LEVELS["reference"], rl=_ver, rl_kind=_kind)
# soccer-rc-30 (the unified level rule, 11-06: exactly three official levels L1 < L2 < L3, the hardest kept, no warm-up
# level): L1, L2, L3 = the levels 2, 3 and 4 defined above (the same parameters and code, renumbered); the former
# warm-up level 1 is dropped. Everything above uses the former numbers (NAT_DECISIONS, the screening keys "1t".."3t",
# "2m", "3k", "4a".."4h", ...: variants of the former levels). Ladder (LEVELS-A 11-06, world level, 2 x 10 min, fresh
# seeds, sides and kick-off alternated): README "Opponent levels".
_FORMER = {_k: COACH_LEVELS.pop(_k) for _k in (1, 2, 3, 4)}
COACH_LEVELS[1], COACH_LEVELS[2], COACH_LEVELS[3] = _FORMER[2], _FORMER[3], _FORMER[4]
del _FORMER


def make_coach(team, level):
    """The scripted team of a level: soccer.Coach, or an RL opponent (rl_opponent.RLCoach, rl_joint.JointTeam)."""
    if level in RL_LEVELS:
        kind, ver = RL_LEVELS[level]
        if kind == "joint":
            # world soccer-rc-9: L4's gait (rl/joint: 12 leg joints of the sai-mujoco T1 lower body, Booster's
            # deployment PD at 2 ms) cannot drive the full-body robots; 10-27: no L4 on soccer-rc-9 (one qualified
            # reference opponent per event instead of per-sport levels)
            raise ValueError("the joint-level RL opponent (rl_joint.py, the 12-joint lower-body gait) does not exist "
                             "on the full-body world soccer-rc-9 (bodies/" + __import__("soccer").BODY_NAME + ")")
        import rl_opponent
        return rl_opponent.RLCoach(team, version=ver)
    if COACH_LEVELS[level].get("l4"):
        return TacticalCoach(team, level)
    return Coach(team, level)
COACH_STYLES = ("positional", "chase", "defensive")   # 5 v 5 team plans (the single-player opponent: positional)
STAND_X = HALF_L - 0.3 if BOARDS else PLAY_X - 0.6  # where the scripted players may walk (the border strip too)
STAND_Y = HALF_W - 0.3 if BOARDS else PLAY_Y - 0.6


def keep_line(lv, p, yaw, kx, y):
    """The keeper's command on its goal line x = kx (team frame; the field on the side of 0): its trunk LINE_KEEP
    target_m in front of the line at y, facing the field, by small corrective steps (closed loop, LINE_KEEP): back onto
    the line first, sideways only once on it; stand while within the tolerances."""
    g = 1.0 if kx > 0 else -1.0
    L = LINE_KEEP
    ex = (kx - g * L["target_m"]) - float(p[0])
    ey = float(y) - float(p[1])
    face = 0.0 if kx < 0 else math.pi
    eyaw = float(_wrap(face - yaw))
    if abs(ex) <= L["tol_m"] and abs(ey) <= L["y_tol_m"] and abs(eyaw) <= L["yaw_tol"]:
        return dict(type="stand")
    vxw = 0.0
    if abs(ex) > L["tol_m"]:
        vxw = math.copysign(min(max(3.0 * abs(ex), L["step_v"]), L["max_v"]), ex)
    vyw = 0.0                                            # the line first: no sideways step while off it (a T2
    if abs(ex) <= 2 * L["tol_m"] and abs(ey) > L["y_tol_m"]:   # stepping back and sideways at once walks forward)
        vyw = float(np.clip(1.5 * ey, -lv["vlat"], lv["vlat"]))
    c, s = math.cos(yaw), math.sin(yaw)
    vx, vy = c * vxw + s * vyw, -s * vxw + c * vyw
    wz = float(np.clip(1.5 * eyaw, -lv["wmax"], lv["wmax"])) if abs(eyaw) > L["yaw_tol"] / 2 else 0.0
    vx -= WALK["vx_drift"]                               # the body's gait walks forward faster than asked (WALK_FIX)
    return dict(type="walk", v=[round(float(x), 3) for x in walk_api([vx, vy, wz])])


def goal_frame_push(p, frame_m):
    """(velocity, near): a repulsion (m/s, team frame) from the nearest point of each goal's frame (the posts, the side
    and back nets; either goal) closer than frame_m to the trunk, 1.2 m/s at the frame falling to 0 at frame_m; near:
    any such point. frame_m 0: none (WALK_FIX)."""
    v, near = np.zeros(2), False
    if frame_m <= 0.0:
        return v, near
    yo, xb = GOAL_W / 2 + 2 * POST_R, HALF_L + GOAL_D
    for s in (-1.0, 1.0):
        x0, x1 = s * HALF_L, s * xb
        segs = [((x0, sy * yo), (x1, sy * yo)) for sy in (-1.0, 1.0)] + [((x1, -yo), (x1, yo))]
        for a, b in segs:
            a, b = np.array(a), np.array(b)
            ab = b - a
            t = float(np.clip(np.dot(p - a, ab) / float(np.dot(ab, ab)), 0.0, 1.0))
            rel = p - (a + t * ab)
            dd = float(np.hypot(*rel))
            if 1e-6 < dd < frame_m:
                v += 1.2 * (frame_m - dd) / frame_m * rel / dd
                near = True
    return v, near


def ready_spots(w, team):
    """{robot: (xy, face)} (team frame): where the scripted team (and the truth reference) walks in the ready state
    (HSL Law 7.1): the kick-off / dropped-ball formations of World.KICKOFF_SPOTS; at a penalty kick the striker
    0.75 m behind the mark inside the penalty area, the others outside the area and the avoidance radius, behind the
    mark, the defending keeper on its goal line."""
    rd = w.ready
    mine = TEAM_ROBOTS[team]
    if rd["kind"] != "penalty_kick":
        ours = rd["kind"] == "kickoff" and w.kickoff_team == team
        spots = World.KICKOFF_SPOTS[N][0 if ours else 1]
        return {r: (np.array(spots[j], float), 0.0) for j, r in enumerate(mine)}
    mark = HALF_L - PEN_MARK
    gk = mine[GOALKEEPER - 1] if GOALKEEPER else None
    out = {}
    if rd["team"] == team:
        field = [r for r in mine if r != gk]
        tr = w.truth(team)
        st = min(field, key=lambda r: (float(np.hypot(*(tr["robots"][r]["xy"] - np.array([mark, 0.0])))), r))
        out[st] = (np.array([mark - 0.75, 0.16]), 0.0)
        rest = [(mark - 2.2, 1.8), (mark - 2.2, -1.8), (mark - 3.2, 0.0), (mark - 3.2, 2.5)]
        for j, r in enumerate([r for r in field if r != st]):
            out[r] = (np.array(rest[j], float), 0.0)
        if gk:
            out[gk] = (np.array([-HALF_L + 0.45, 0.0]), 0.0)
        return out
    kp = rd.get("keeper")
    rest = [(-mark + 1.6, 1.8), (-mark + 1.6, -1.8), (-mark + 2.6, 0.0), (-mark + 2.6, 2.5)]
    others = [r for r in mine if r != kp]
    for j, r in enumerate(others):
        out[r] = (np.array(rest[j], float), 0.0)
    if kp in mine:
        out[kp] = (np.array([-HALF_L + LINE_KEEP["target_m"], 0.0]), 0.0)
    return out


def shoot_m(lv):
    """the scripted players shoot from at most this far: the level's range, within the reach of its kick (soccer-2v2-8)"""
    return min(lv["shoot_m"], shot_range("step" if lv.get("step") else "swing"))


def plan_robot(lv, me, mine, ball, ball_v, robots, role, ref, team):
    """The scripted player's command for robot `me` (team frame values). role: striker | support | keeper | wing_L |
    wing_R | anchor_<i> | pso_striker | pso_keeper | idle. Returns a command dict or None (keep the current one)."""
    st = robots[me]
    if st["bench"] or st["fallen"]:
        return None
    if st["kicking"]:
        return None
    p, yaw = np.asarray(st["xy"], float), float(st["yaw"])
    goal = np.array([HALF_L, 0.0])
    own = np.array([-HALF_L, 0.0])
    others = [np.asarray(robots[o]["xy"], float) for o in robots if o != me and not robots[o]["bench"]]
    avoid = ref.get("avoid")                             # the opponents' free kick: (ball, radius, goal kick?)

    def go(tgt, face=None, vmax=None):
        vmax = vmax or lv["vmax"]
        tgt = np.array([np.clip(tgt[0], -STAND_X, STAND_X), np.clip(tgt[1], -STAND_Y, STAND_Y)])
        if avoid is not None:                            # stay out of the avoidance region (HSL Law 13)
            c, rad, gk = avoid
            u = tgt - c
            dd = float(np.hypot(*u))
            if dd < rad + 0.35:
                u = u / dd if dd > 1e-6 else (own - c) / max(np.hypot(*(own - c)), 1e-6)
                tgt = c + (rad + 0.5) * u
            if gk and tgt[0] > PEN_AREA_X - 0.5 and abs(tgt[1]) < PEN_AREA_Y + 0.5:
                tgt[0] = PEN_AREA_X - 0.6
        e = tgt - p
        dist = float(np.hypot(*e))
        if face is None:
            face = math.atan2(e[1], e[0]) if dist > 0.25 else yaw
        elif dist > 0.8:
            face = math.atan2(e[1], e[0])
        v = 1.6 * e
        for o in others:
            rel = p - o
            dd = float(np.hypot(*rel))
            if 1e-6 < dd < 0.75:
                v += 0.8 * (0.75 - dd) / 0.75 * rel / dd * 1.5
        push, near_frame = goal_frame_push(p, WALK["frame_m"])
        v += push                                        # away from the goalposts and nets (WALK_FIX frame_m)
        if avoid is not None:                            # walk round the avoidance region, not through it
            rel = p - avoid[0]
            dd = float(np.hypot(*rel))
            if 1e-6 < dd < avoid[1] + 0.6:
                v += 2.5 * (avoid[1] + 0.6 - dd) * rel / dd
            if avoid[2] and p[0] > PEN_AREA_X - 0.5 and abs(p[1]) < PEN_AREA_Y + 0.5:
                v[0] -= 1.5                              # a goal kick: out of their penalty area
        sp = float(np.hypot(*v))
        if sp > vmax:
            v *= vmax / sp
        c, s = math.cos(yaw), math.sin(yaw)
        vx, vy = c * v[0] + s * v[1], -s * v[0] + c * v[1]
        err = float(_wrap(face - yaw))
        if abs(err) > 0.9 and not near_frame:            # (at the goal frame it steps away while it turns)
            vx *= WALK["turn_trans"]; vy *= WALK["turn_trans"]
        vx = float(np.clip(vx, -0.5 * vmax, vmax))
        vy = float(np.clip(vy, -lv["vlat"], lv["vlat"]))
        wz = float(np.clip(1.8 * err, -lv["wmax"], lv["wmax"]))
        if abs(vx) < 0.04 and abs(vy) < 0.04 and abs(wz) < 0.06:
            return dict(type="stand")
        vx -= WALK["vx_drift"]                           # the body's gait walks forward faster than asked (WALK_FIX)
        va = walk_api([vx, vy, wz])                      # soccer-rc-9: the plan's m/s, rad/s onto the API's [-1, 1]
        return dict(type="walk", v=[round(float(x), 3) for x in va])

    face_ball = math.atan2(ball[1] - p[1], ball[0] - p[0])
    if role == "idle":
        return dict(type="stand")
    if role == "spot":                                   # the ready state: walk to the position (HSL Law 7.1)
        return go(np.asarray(ref["spot"], float), face=float(ref.get("face", 0.0)), vmax=ref.get("vmax"))
    if role == "pso_keeper":                             # on its goal line (keep_x: the line, team frame)
        kx = float(ref.get("keep_x", -HALF_L))
        y = ref.get("keep_y")
        if y is None:                                    # the goal's centre until the ball is kicked (0.5 m/s:
            y = ball[1] + 0.6 * ball_v[1] if np.hypot(*ball_v) > 0.5 else 0.0   # above the camera estimate's noise)
        y = float(np.clip(y, -GOAL_W / 2 + 0.3, GOAL_W / 2 - 0.3))
        return keep_line(lv, p, yaw, kx, y)
    if role == "keeper":                                 # goalkeeper: on its line, between the ball and the goal
        y = float(np.clip(0.45 * ball[1], -GOAL_W / 2 + 0.3, GOAL_W / 2 - 0.3))
        return go(np.array([-HALF_L + UNSTICK["keeper_m"], y]), face=face_ball)
    if role in ("wing_L", "wing_R"):
        side = 1.0 if role == "wing_L" else -1.0
        tgt = np.array([np.clip(ball[0] - 0.8, -HALF_L + 2.5, HALF_L - 1.5), side * 0.55 * HALF_W])
        return go(tgt, face=face_ball)
    if role.startswith("anchor_"):                       # defensive line at the penalty area's edge
        j = int(role[7:]) - 1
        tgt = np.array([-PEN_AREA_X + 0.5, float(np.clip(0.5 * ball[1] + 1.3 * j, -PEN_AREA_Y, PEN_AREA_Y))])
        return go(tgt, face=face_ball)
    if role == "block":                                  # prototype: in the carrier's lane, goal-side of the ball
        w_ = own - ball
        w_ = w_ / max(float(np.hypot(*w_)), 1e-6)
        return go(ball + float(lv.get("mark", 1.0)) * w_, face=face_ball)
    if role == "follow":                                 # screening: the models' template, 1.5 m behind the ball
        u0 = goal - ball
        u0 = u0 / max(float(np.hypot(*u0)), 1e-6)
        return go(ball - 1.5 * u0, face=face_ball)
    if role == "receive":                                # a pass is on its way to this robot: the planned spot
        return go(np.asarray(ref["spot"], float), face=float(ref["face"]), vmax=ref.get("vmax"))
    if role == "keeper_arc":                             # L4 (TacticalCoach): on the ball-goal line, keeper_m out
        c0 = np.array([-HALF_L, 0.0])
        u0 = ball - c0
        n0 = float(np.hypot(*u0))
        u0 = u0 / n0 if n0 > 1e-6 else np.array([1.0, 0.0])
        tgt = c0 + min(UNSTICK["keeper_m"], 0.35 * n0) * u0
        tgt[0] = max(tgt[0], -HALF_L + 0.35)
        tgt[1] = float(np.clip(tgt[1], -GOAL_W / 2 + 0.25, GOAL_W / 2 - 0.25))
        return go(tgt, face=face_ball)
    if role == "cover":                                  # L4 (TacticalCoach): a teammate has the ball: the rebound
        g0 = np.array([HALF_L, 0.0]) - ball              # spot 1.6 m ahead of it on the line to the goal, 1 m to the
        g0 = g0 / max(float(np.hypot(*g0)), 1e-6)        # side of the field's middle
        sd = np.array([-g0[1], g0[0]])
        if float(np.dot(sd, -ball)) < 0:
            sd = -sd
        return go(ball + 1.6 * g0 + 1.0 * sd, face=face_ball)
    if role == "support":
        b = ball
        tgt = own + 0.42 * (b - own)
        tgt[0] = min(tgt[0], -0.6) if ref.get("defend_half", True) else tgt[0]
        mate = [np.asarray(robots[o]["xy"], float) for o in mine if o != me and not robots[o]["bench"]]
        if N == 2 and mate and in_own_area(mate[0], 0.3) and in_own_area(tgt, 0.3):
            tgt[0] = -(PEN_AREA_X - 0.45)                # the teammate defends inside the area: wait at its edge
        return go(tgt, face=face_ball)
    aim = goal.copy() if ref.get("aim_point") is None else np.asarray(ref["aim_point"], float)
    if role == "pso_striker":
        side = PSO_AIM_Y                                 # a corner (y = +-0.9 on the line)
        aim = np.array([float(ref.get("goal_x", HALF_L)), side if ref.get("aim_left", True) else -side])
    elif role == "striker" and float(np.hypot(*(goal - ball))) < shoot_m(lv) and ref.get("aim_point") is None:
        # a shot: at the corner farther from the opponents between the ball and the goal (they block the middle)
        opps = [np.asarray(robots[o]["xy"], float) for o in robots if o[0] != me[0] and not robots[o]["bench"]]
        best, gap = goal.copy(), -1.0
        for y in (SHOT_AIM_Y, -SHOT_AIM_Y):
            c = np.array([HALF_L, y])
            v = c - ball
            n = float(np.hypot(*v))
            d = min([abs(float(np.cross(v / n, o - ball))) for o in opps if 0 < float(np.dot(o - ball, v)) < n * n]
                    or [9.0])
            if d > gap:
                best, gap = c, d
        aim = best
    u = aim - ball
    u /= max(np.hypot(*u), 1e-6)
    kick_aim = 0.0
    if lv.get("wide") and role == "striker" and ref.get("aim_point") is not None and float(np.hypot(*(ball - p))) > 0.2:
        # passes with the wider aim (soccer-2v2-7): of the feet and aims (0.1 rad steps), the kick spot nearest to reach (walk
        # plus turn, small aims preferred): a fixed choice while the robot walks in
        d = math.atan2(u[1], u[0])
        best = None
        for ft in ("right", "left"):
            lo, hi = (-SWING["aim_max"], SWING["aim_in_max"]) if ft == "right" else (-SWING["aim_in_max"], SWING["aim_max"])
            for a in np.arange(round(lo, 1), hi + 1e-9, 0.1):
                a = float(round(a, 1))
                f = d - a
                fu = np.array([math.cos(f), math.sin(f)])
                zx, zy = swing_zone(a, ft)
                Pc = ball - zx * fu - zy * np.array([-fu[1], fu[0]])
                cost = float(np.hypot(*(Pc - p))) + 0.25 * abs(_wrap(f - yaw)) + 0.6 * abs(a)
                if best is None or cost < best[0] - 1e-9:
                    best = (cost, ft, a)
        _, foot, kick_aim = best
        f = d - kick_aim
        u = np.array([math.cos(f), math.sin(f)])
        zx, zy = swing_zone(kick_aim, foot)
        left = np.array([-u[1], u[0]])
        a_x, r_y = zx, -zy
        rel = p - ball
        behind = float(np.dot(rel, u))
        lat = float(np.dot(rel, left))
    else:
        left = np.array([-u[1], u[0]])
        a_x, r_y = np.mean(SWING_ZONE["ahead"]), np.mean(SWING_ZONE["right"])
        rel = p - ball
        behind = float(np.dot(rel, u))
        lat = float(np.dot(rel, left))
        foot = "right"
        if lv.get("feet") == "both" and lat < -0.03:    # the robot on the ball's right: the left foot
            foot, r_y = "left", -r_y
    P = ball - a_x * u + r_y * left                     # the swing kick's spot: the ball ahead and to the kicking foot's side
    face = math.atan2(u[1], u[0])
    if avoid is not None and role == "striker":          # the opponents' free kick: wait outside the region
        return go(ball + (avoid[1] + 0.5) * (own - ball) / max(np.hypot(*(own - ball)), 1e-6), face=face_ball)
    # an opponent at the ball: press it (only in open play)
    opp_d = min([float(np.hypot(*(np.asarray(robots[o]["xy"]) - ball))) for o in robots
                 if o[0] != me[0] and not robots[o]["bench"]] or [9.0])
    if role == "striker" and ref.get("rest"):           # back off out of the stuck radius (UNSTICK), on the line
        return go(ball - UNSTICK["back_m"] * u, face=face)
    if lv.get("tackle") and role == "striker" and opp_d < 0.6 and behind < -0.6 and not ref.get("kickoff_touch") \
            and ref.get("aim_point") is None:
        # prototype: goal-side of a carrier, the quick push through the ball (no press, no in-walk kick to call off)
        Pp = ball - np.mean(STRIKE_ZONE["ahead"]) * u + np.mean(STRIKE_ZONE["right"]) * left
        ep = Pp - p
        if np.hypot(*ep) < 1.5 * lv["pos_tol"] and abs(_wrap(face - yaw)) < 1.5 * lv["yaw_tol"]:
            return dict(type="kick", power=1.0, style="push")
        if np.hypot(*ep) < 0.6:
            return go(Pp, face=face, vmax=min(lv["vmax"], 0.3))
    if role == "tackle":                                 # prototype: the goal-side defender engages a carrier
        w_ = own - ball
        w_ = w_ / max(float(np.hypot(*w_)), 1e-6)
        if behind >= -0.25 or float(np.hypot(*rel)) >= 1.6:
            return go(ball + 1.0 * w_, face=face_ball)
    if lv.get("ktackle") and role in ("striker", "tackle") and not ref.get("kickoff_touch") and ref.get("aim_point") is None:
        # prototype (tactics study 10-24): an opponent at the ball and this robot goal-side of it: the in-walk kick
        # through the ball (a clearance / tackle; with the steering kick it finds a ball the carrier moves)
        my_d = float(np.hypot(*rel))
        reach_m = 0.6 if lv.get("ktackle_v") else 1.2
        if lv.get("ktackle_v") and opp_d < 0.8 and my_d < 1.6 and behind < -0.25 and my_d >= reach_m:
            # "wait" tackle: onto the carrier's lane, 0.55 m goal-side of the ball, facing it
            w_ = own - ball
            w_ = w_ / max(float(np.hypot(*w_)), 1e-6)
            return go(ball + 0.55 * w_, face=face_ball)
        if opp_d < 0.8 and my_d < reach_m and behind < -0.25:
            err_y = float(_wrap(face - yaw))
            if abs(err_y) < 0.5:
                cmd = dict(type="kick", style="step", power=1.0,
                           v=[round(min(lv["vmax"], lv.get("ktackle_v", STEP["approach_v"])), 3), 0.0,
                              round(float(np.clip(1.8 * err_y, -lv["wmax"], lv["wmax"])), 3)])
                if lat < 0:
                    cmd["foot"] = "left"
                if lv.get("tackle_aim"):                 # a clearance to the wing (toward the nearer touchline)
                    sgn = 1.0 if float(ball[1]) >= 0 else -1.0
                    cmd["aim"] = round(sgn * float(lv["tackle_aim"]), 3)
                    cmd["foot"] = "left" if sgn > 0 else "right"
                    if cmd["foot"] == "right":
                        cmd.pop("foot")
                return cmd
            return go(ball - 0.5 * u, face=face)
    if role == "striker":
        my_d = float(np.hypot(*rel))
        if opp_d < 0.7 and my_d < 1.4 and behind < -0.2:
            ref["_act"] = "press"                        # (Coach limits its time: UNSTICK press_s)
            return go(ball - 0.2 * u, face=face)          # the repulsion stays on (soccer-rc-3)
    drib = bool(lv.get("dribble"))
    if lv.get("mix") and role == "striker":
        # prototype (tactics study 10-24): carry the ball while the lane to the goal is free and the goal is far; shoot
        # when near the goal or when an opponent stands in the lane close ahead (a decision, Competitive)
        gd_ = float(np.hypot(*(goal - ball)))
        ug = (goal - ball) / max(gd_, 1e-6)
        blocked = False
        for o in robots:
            if o[0] == me[0] or robots[o]["bench"] or robots[o]["fallen"]:
                continue
            q = np.asarray(robots[o]["xy"], float) - ball
            along_, across_ = float(q @ ug), abs(float(q[0] * ug[1] - q[1] * ug[0]))
            if 0.0 < along_ < lv.get("mix_block_m", 1.5) and across_ < 0.6:
                blocked = True
        drib = gd_ > lv.get("mix_shoot_m", 3.0) and not blocked
    if drib and role == "striker" and not ref.get("kickoff_touch") and ref.get("aim_point") is None:
        # screening (ability-demand test): no kick in open play, the models' dribble: behind the ball on the line to
        # the aim, then walk through it
        if behind > -0.15:
            side = 1.0 if lat >= 0 else -1.0
            tgt = ball - UNSTICK["round_m"] * u + side * UNSTICK["round_m"] * left
            return go(tgt, face=face if np.hypot(*(p - tgt)) < 0.8 else None)
        if abs(lat) > 0.22 or behind < -1.0:
            return go(ball - 0.45 * u, face=face)
        return go(ball + 0.8 * u, face=face)
    if lv.get("step") and role in ("striker", "pso_striker") and kick_aim == 0.0:
        # the in-walk kick (soccer-2v2-8): line up on the kicking foot's line about 0.7 m behind the ball, then kick
        # walking in (the kick waits for the step that reaches the ball)
        foot_s, ry = ("right", STEP["line_m"]) if lat >= 0 or lv.get("feet") != "both" else ("left", -STEP["line_m"])
        Ps = ball - UNSTICK["stage_m"] * u + ry * left
        err_y = float(_wrap(face - yaw))
        if -UNSTICK["stage_m"] - UNSTICK["window_m"] < behind < -0.35 and abs(lat - ry) < STEP["lat_tol"] and abs(err_y) < STEP["yaw_tol"]:
            if ref.get("no_kick"):
                return dict(type="stand")
            dist_goal = float(np.hypot(*(goal - ball)))
            power = 1.0 if dist_goal < shoot_m(lv) or role == "pso_striker" else 0.6
            if ref.get("kickoff_touch"):
                power = 0.0
            if ref.get("pass_power") is not None:
                power = float(ref["pass_power"])
            c, s_ = math.cos(yaw), math.sin(yaw)
            e_lat = ry - lat                             # move along `left` by e_lat: robot frame lateral velocity
            vy = float(np.clip(1.5 * e_lat * float(-s_ * left[0] + c * left[1]), -lv["vlat"], lv["vlat"]))
            cmd = dict(type="kick", style="step", power=power,
                       v=[round(min(lv["vmax"], STEP["approach_v"]), 3), round(vy, 3),
                          round(float(np.clip(1.8 * err_y, -lv["wmax"], lv["wmax"])), 3)])
            if foot_s != "right":
                cmd["foot"] = foot_s
            return cmd
        if behind > -0.2:                                # not behind the ball: go round it
            side = 1.0 if lat >= 0 else -1.0
            tgt = ball - UNSTICK["round_m"] * u + side * UNSTICK["round_m"] * left
            return go(tgt, face=face if np.hypot(*(p - tgt)) < 0.8 else None)
        return go(Ps, face=face, vmax=min(lv["vmax"], 0.3) if np.hypot(*(Ps - p)) < 0.3 else None)
    if behind > -0.2:                                    # not behind the ball: go round it
        side = 1.0 if lat >= 0 else -1.0
        tgt = ball - 0.75 * u + side * 0.75 * left
        return go(tgt, face=face if np.hypot(*(p - tgt)) < 0.8 else None)
    if role == "striker" and opp_d < CONTEST_M and behind < -0.6 and not ref.get("kickoff_touch") and \
            ref.get("aim_point") is None:
        # an opponent near the ball and room behind it: the quick push (no 2.5 s on one leg beside an opponent)
        Pp = ball - np.mean(STRIKE_ZONE["ahead"]) * u + np.mean(STRIKE_ZONE["right"]) * left
        ep = Pp - p
        if np.hypot(*ep) < 1.5 * lv["pos_tol"] and abs(_wrap(face - yaw)) < lv["yaw_tol"]:
            return dict(type="kick", power=1.0, style="push")
        if np.hypot(*ep) < 0.5:
            return go(Pp, face=face, vmax=min(lv["vmax"], 0.25))
    e = P - p
    if np.hypot(*e) < lv["pos_tol"] and abs(_wrap(face - yaw)) < lv["yaw_tol"]:
        dist_goal = float(np.hypot(*(goal - ball)))
        power = 1.0 if dist_goal < shoot_m(lv) or role == "pso_striker" else 0.6
        if ref.get("kickoff_touch"):
            power = 0.0                                  # kick-off: a short first touch (a goal needs a touch outside the circle)
        if ref.get("pass_power") is not None:
            power = float(ref["pass_power"])
        if ref.get("no_kick"):
            return dict(type="stand")                    # a set play: the receiver is not in place yet
        cmd = dict(type="kick", power=power)
        if foot != "right":
            cmd["foot"] = foot
        if kick_aim:
            cmd["aim"] = round(kick_aim, 4)
        if ref.get("pass_t") is not None:                # a pass: the timed kick of the still ball (a known strike time)
            cmd["at"] = [float(ref["pass_t"]), float(ball[0]), float(ball[1])]
        return cmd
    if abs(lat - r_y) > 0.10 or behind > -(a_x - 0.05):  # off the line or too close: to the staging spot behind it
        return go(ball - (a_x + STAGE_M) * u + r_y * left, face=face)
    return go(P, face=face, vmax=min(lv["vmax"], 0.15) if np.hypot(*e) < 0.4 else None)   # then straight in, slowly


# ------------------------------------------------------------------ passing (the reference's team play, soccer-2v2-7)
PASS = dict(min_m=1.6, max_m=6.5,      # pass length
            arrive_v=1.0,                  # the pass arrives at about this speed (m/s): its power from KICK_V
            lane_m=0.45, opp_react_s=0.4, opp_v=0.65,   # lane clear: no opponent can reach the ball's path first
            open_m=1.1, gain_m=0.5,        # block pass: receiver open, at least this much nearer the goal
            aim_now=0.3,                   # open play: the pass direction within this of the striker's facing
            onetouch_m=4.5, onetouch_cone=1.6, onetouch_open_m=1.0, better_rad=0.12,   # one-touch shot pass
            third_m=4.0,                   # near their goal: a teammate takes a one-touch spot
            arm_s=2.9, strike_s=2.6,       # the receiver arms when the ball arrives >= arm_s later; passer's strike
            setplay_x=1.0,                 # set plays from x > -setplay_x
            onetouch_free_m=1.0, cut_t=3.0,  # cut-back: no opponent this near the ball; the passer's timed kick
            struck_v=0.4, max_s=7.0, plan_s=10.0,
            through_lead=(0.6, 1.0, 1.4), through_gain_m=1.0, through_arrive_v=0.3,   # pass into space ("through")
            through_setup_s=1.0, through_spare_s=0.0)
# power -> the ball's rolling speed once its skid is over (m/s; what roll_time() needs): the swing kick at a still ball
# (soccer-2v2-8 physics; before: the ball's speed off the foot, 0.7-3.5) and the in-walk kick (median of the drill)
KICK_V = ((0.0, 0.8), (0.25, 1.0), (0.5, 1.8), (0.75, 2.45), (1.0, 2.8))
KICK_V_STEP = ((0.0, 0.26), (0.25, 0.55), (0.5, 1.0), (0.75, 1.75), (1.0, 3.56))   # soccer-rc-8: the learned kick
# (rl/kick/v3) at 0.5 + 3 power m/s off the foot, power 1 the strong kick; the ball's speed 0.6 s after the touch (the
# skid over) in the drill; soccer-rc-7 and before: 1.63-2.61


def shot_range(style="swing", arrive_v=0.8):
    """how far (m) a full-power kick of this style rolls before it slows to arrive_v"""
    v = (KICK_V_STEP if style == "step" else KICK_V)[-1][1]
    return (v * v - arrive_v * arrive_v) / (2 * ROLL_DECEL)


def power_for_speed(v, style="swing"):
    """the kick's power for a ball speed (the drills' tables, linear between their points)"""
    tab = KICK_V_STEP if style == "step" else KICK_V
    xs = [p for p, _ in tab]
    vs = [x for _, x in tab]
    return float(np.interp(v, vs, xs))


def roll_time(dist, v0):
    """seconds for a ball rolling at v0 to cover dist (None if it stops first)"""
    disc = v0 * v0 - 2 * ROLL_DECEL * dist
    if disc < 0:
        return None
    return (v0 - math.sqrt(disc)) / ROLL_DECEL


def goal_angle(p):
    """the angle (rad) the goal mouth subtends from p (team frame): how open a shot from there is"""
    a1 = math.atan2(GOAL_W / 2 - p[1], HALF_L - p[0])
    a2 = math.atan2(-GOAL_W / 2 - p[1], HALF_L - p[0])
    return abs(_wrap(a1 - a2))


def one_touch_deflection(v_left):
    """the timed swing's direction error from the ball's velocity across the kick (m/s, + = moving to the kicker's
    left); the step-2 strike drill (right foot, power 1): about 0.3 rad per m/s from the right, 0.6 from the left"""
    return 0.3 * v_left if v_left > 0 else 0.6 * v_left



# ------------------------------------------------------------------------------------------------ camera observation
# The levels as peers (2026-10-21: L1-L3 see what a player sees, with the same latency): CamView turns the world's
# true state into what the team's own head cameras give, with the geometry of the players' cameras (game spec camera:
# 80 degree vertical field of view on 480 x 360 tiles, the floor from about 0.55 m ahead of the trunk), the camera
# latency the players get (core 0.4.7: the seat's declared camera latency, 10 steps; CAM's 5 was the screening's) and the white-ball
# detector's measured reach (the internal screening notes: 83 % of the balls within 10 m found, 62 % at 6-10 m): a
# ball or an opponent counts as seen by a robot when it is ahead of the robot's head camera within its field of view
# and range, then found with that probability; its position carries a range-proportional error; the team keeps the
# last sighting (the ball up to CAM["memory_s"]) and knows its own robots' poses (the players' exact
# self-localization, D14). No occlusion by robots and no pixel detector: a geometric model of the cameras, declared as
# such. Deterministic (its draws come from the world seed, the team and the step).
CAM = dict(hfov=2.0 * math.atan(math.tan(math.radians(40.0)) * 480.0 / 360.0), near=0.55, far=10.0,
           latency_steps=5, p_near=0.95, p_far=0.62, far_from=6.0, noise=0.03, memory_s=6.0, opp_memory_s=1.0)


class CamView:
    def __init__(self, team, seed, latency_steps=None):
        """latency_steps: the players' camera latency (core 0.4.7, core/parity.py: the seat's declared camera latency,
        taskspec sensors / sport.toml [observation] latency_steps, which the plugin hands the coach); None: CAM's."""
        self.team = team
        self.rng = np.random.default_rng([int(seed), 4242, ord(team)])
        self.latency = int(CAM["latency_steps"] if latency_steps is None else latency_steps)
        self.q = deque(maxlen=self.latency + 1)
        self.k_frame = None                                # the step of the frame the cameras show now
        self.reset()

    def reset(self):
        self.q.clear()
        self.ball, self.ball_v, self.ball_k = np.zeros(2), np.zeros(2), None   # the restart spot (the centre mark)
        self.opps = {}

    def _sees(self, cams, p):
        best = None
        for xy, yaw in cams:
            rel = np.asarray(p, float) - xy
            d = float(np.hypot(*rel))
            fwd = rel[0] * math.cos(yaw) + rel[1] * math.sin(yaw)
            bearing = math.atan2(rel[1], rel[0]) - yaw
            bearing = (bearing + math.pi) % (2 * math.pi) - math.pi
            if fwd < CAM["near"] or d > CAM["far"] or abs(bearing) > CAM["hfov"] / 2:
                continue
            best = d if best is None else min(best, d)
        if best is None:
            return None
        pr = CAM["p_near"] if best < CAM["far_from"] else CAM["p_far"]
        return best if self.rng.random() < pr else None

    def __call__(self, w, tr):
        """The team's view: tr (World.truth, team frame) with the ball and the opponents as the cameras give them."""
        self.q.append((w.k, tr))
        # the frame the cameras show (latency_steps ago); none yet in the first latency_steps steps after a reset
        # (core 0.4.7: a player's first frame arrives latency_steps after it is taken, too)
        full = len(self.q) == self.q.maxlen
        self.k_frame, old = self.q[0] if full else (None, None)
        rob = old["robots"] if full else {}
        cams = [(np.asarray(rob[r]["xy"], float), float(rob[r]["yaw"])) for r in TEAM_ROBOTS[self.team]
                if not rob[r]["fallen"] and not rob[r]["bench"]] if full else []
        u = self.rng.random(2)                             # the draws of this step, used or not (determinism)
        d = self._sees(cams, old["ball"]) if full else None
        if d is not None:
            nb = np.asarray(old["ball"], float) + self.rng.normal(0.0, CAM["noise"] * d, 2)
            if self.ball_k is not None and 0 < w.k - self.ball_k <= 25:
                self.ball_v = (nb - self.ball) / ((w.k - self.ball_k) * CONTROL_DT)
            else:
                self.ball_v = np.zeros(2)
            self.ball, self.ball_k = nb, w.k
        elif self.ball_k is not None and (w.k - self.ball_k) * CONTROL_DT > 1.0:
            self.ball_v = np.zeros(2)
        for o in ROBOTS:
            if o[0] == self.team:
                continue
            od = None if not full or rob[o]["bench"] else self._sees(cams, rob[o]["xy"])
            if od is not None:
                self.opps[o] = (np.asarray(rob[o]["xy"], float) + self.rng.normal(0.0, CAM["noise"] * od, 2),
                                float(rob[o]["yaw"]), w.k)
        del u
        robots = {}
        for r, v in tr["robots"].items():
            if r[0] == self.team:
                robots[r] = v                              # its own robots: exact (D14)
                continue
            seen = self.opps.get(r)
            if seen is None or (w.k - seen[2]) * CONTROL_DT > CAM["opp_memory_s"]:
                robots[r] = dict(v, xy=np.array([99.0, 99.0]), fallen=True, bench=True)   # unknown: not planned with
            else:
                robots[r] = dict(v, xy=seen[0], yaw=seen[1])
        return dict(tr, ball=self.ball.copy(), ball_v=self.ball_v.copy(), robots=robots)


class Coach:
    """The scripted team (single-player opponent; the feasibility study's team plans): reacts to the true ball and
    robot positions of `delay_s` ago (its own robots: now); a new decision every `every` control steps. 5 v 5 plans
    (`style`): positional (goalkeeper, striker, a defender, two wings), chase (every field player goes for the ball),
    defensive (goalkeeper, striker, three on the edge of the own penalty area)."""

    def __init__(self, team, level, style="positional"):
        self.team, self.lv = team, COACH_LEVELS[level]
        self.style = self.lv.get("style", style)          # a level may fix its team plan (level 3: chase)
        self.hist = deque(maxlen=max(1, int(round(self.lv["delay_s"] / CONTROL_DT))) + 1)
        self.cam = None                                   # CamView (lv obs "camera"), made with the world's seed
        self.reset()

    def reset(self):
        self.hist.clear()
        if self.cam is not None:
            self.cam.reset()
        self.striker = None
        self.last = {}
        self.plan = None                                 # a pass under way (lv "pass"): passer, receiver, spot, mode
        # out of the stuck radius (UNSTICK): pressing since, backing off until, kicks called off (steps; the count seen)
        self.press_k = {r: None for r in ROBOTS}
        self.rest_until = {r: -1 for r in ROBOTS}
        self.cancel_ks = {r: [] for r in ROBOTS}
        self.cancels_seen = None
        self._ot_keep = None                             # the one-touch spot kept while valid (receiver, X)
        self.log = getattr(self, "log", [])              # the passes' outcomes (screening diagnostics)

    def roles(self, w, tr):
        team = self.team
        mine = TEAM_ROBOTS[team]
        if w.state == "pso_kick" and w.pso:
            cur = w.pso["cur"]
            return {r: ("pso_striker" if r == cur["striker"] else "pso_keeper" if r == cur["keeper"] else "idle")
                    for r in mine}
        if w.pk is not None and not w.pk["touched"]:     # a penalty kick (HSL Law 14.1) before the striker's touch
            if w.pk["team"] == team:
                gk = TEAM_ROBOTS[team][GOALKEEPER - 1] if GOALKEEPER else None
                field = [r for r in mine if r != gk and not tr["robots"][r]["bench"]]
                st = min(field, key=lambda r: (float(np.hypot(*(tr["robots"][r]["xy"] - tr["ball"]))), r)) \
                    if field else None
                return {r: "pso_striker" if r == st else "idle" for r in mine}
            return {r: "pso_keeper" if r == w.pk["keeper"] else "idle" for r in mine}
        avail = [r for r in mine if not tr["robots"][r]["bench"] and not tr["robots"][r]["fallen"]]
        if not avail:
            return {r: "idle" for r in mine}
        ball = tr["ball"]
        dist = {r: float(np.hypot(*(tr["robots"][r]["xy"] - ball))) for r in avail}
        out = {r: "idle" for r in mine}
        gk = TEAM_ROBOTS[team][GOALKEEPER - 1] if GOALKEEPER else None
        field = [r for r in avail if r != gk]
        their_ko = bool(w.ko and not w.ko["in_play"] and w.ko["team"] != team)
        if gk in avail:
            out[gk] = "keeper"
            # the goalkeeper clears a ball in its penalty area when it is the nearest
            # (soccer-rc-3: only from the goal side of the ball; it does not walk round a ball near its own line)
            if in_own_area(ball) and all(dist[gk] <= dist[r] for r in field) and not their_ko and \
                    float(tr["robots"][gk]["xy"][0]) < float(ball[0]) - UNSTICK["keeper_goal_side_m"]:
                out[gk] = "striker"
        if not field:
            return out
        s = self.striker if self.striker in field else None
        best = min(field, key=lambda r: (dist[r], r))
        if s is None or dist[best] + 0.4 < dist[s]:
            s = best
        if their_ko:
            s = None                                     # their kick-off: wait outside the circle
        self.striker = s
        rest = [r for r in field if r != s]
        if self.style == "positional" or (N == 2 and self.style not in ("chase",)):
            if N == 2:
                for r in rest:
                    out[r] = "support"
            elif rest:
                own = np.array([-HALF_L, 0.0])
                dtgt = own + 0.42 * (ball - own)
                dfd = min(rest, key=lambda r: (float(np.hypot(*(tr["robots"][r]["xy"] - dtgt))), r))
                out[dfd] = "support"
                wings = sorted([r for r in rest if r != dfd], key=lambda r: (-float(tr["robots"][r]["xy"][1]), r))
                for r, role in zip(wings, ("wing_L", "wing_R")):
                    out[r] = role
                for r in wings[2:]:
                    out[r] = "support"
        elif self.style == "chase":
            for r in rest:
                out[r] = "striker" if not their_ko else "support"
        elif self.style == "follow":                     # screening: the models' template
            for r in rest:
                out[r] = "follow" if not their_ko else "support"
        else:                                            # defensive
            line = sorted(rest, key=lambda r: (float(tr["robots"][r]["xy"][1]), r))
            for j, r in enumerate(line):
                out[r] = f"anchor_{j}"
        if s is not None:
            out[s] = "striker"
        if self.lv.get("keeper_rush") and gk in avail and not their_ko and float(ball[0]) < -HALF_L + 4.0:
            # prototype: the goalkeeper steps out to a carrier near its goal and clears (goal side of the ball)
            od = [float(np.hypot(*(np.asarray(tr["robots"][o]["xy"], float) - ball))) for o in ROBOTS
                  if o[0] != team and not tr["robots"][o]["bench"] and not tr["robots"][o]["fallen"]]
            if od and min(od) < 0.8 and float(tr["robots"][gk]["xy"][0]) < float(ball[0]) - 0.2:
                out[gk] = "striker"
        if self.lv.get("engage") and s is not None and self.style == "positional":
            # prototype: the opponents have the ball: the support (goal-side) defender engages the carrier too
            od = [float(np.hypot(*(np.asarray(tr["robots"][o]["xy"], float) - ball))) for o in ROBOTS
                  if o[0] != team and not tr["robots"][o]["bench"] and not tr["robots"][o]["fallen"]]
            if od and min(od) < 0.8 and min(od) < min(dist.values()) - 0.1:
                for r in field:
                    if out[r] == "support" or (self.lv.get("engage_all") and out[r] == "striker"):
                        out[r] = "tackle"
        if self.lv.get("mark") and s is not None and self.style == "positional":
            # prototype: the opponents have the ball (their robot nearest it, within 0.6 m, nearer than ours by 0.1 m)
            od = [float(np.hypot(*(np.asarray(tr["robots"][o]["xy"], float) - ball))) for o in ROBOTS
                  if o[0] != team and not tr["robots"][o]["bench"] and not tr["robots"][o]["fallen"]]
            if od and min(od) < 0.6 and min(od) < min(dist.values()) - 0.1:
                for r in field:
                    if out[r] == "support":
                        out[r] = "block"
        return out

    def info_steps(self, k):
        """core 0.4.7 (core/parity.py): the steps of the information its decision at k answers: the camera frame
        (CamView) for the ball and the opponents, its own robots now (exact, as the coach formats' players, D14); a
        true-state level (screening "1t" .. "3t"): the truth."""
        if self.lv.get("obs") == "camera" and self.cam is not None:
            if self.cam.k_frame is None:                   # no frame yet: its own robots and memory only
                return {"state": int(k)}
            return {"camera": int(self.cam.k_frame), "state": int(k)}
        return {"truth": int(k)}

    def _unstick(self, w):
        """The kicks called off since the last decision (World.stats kicks_cancelled): a second one within
        UNSTICK cancel_window_s sends the robot back out of the stuck radius for rest_s."""
        seen = {r: int(w.stats[r]["kicks_cancelled"]) for r in TEAM_ROBOTS[self.team]}
        if self.lv.get("no_cancel_rest"):
            self.cancels_seen = seen
            return
        if self.cancels_seen is not None:
            for r, n in seen.items():
                if n > self.cancels_seen[r]:
                    ks = [k for k in self.cancel_ks[r] if (w.k - k) * CONTROL_DT <= UNSTICK["cancel_window_s"]] + [w.k]
                    if len(ks) >= UNSTICK["cancels"]:
                        self.rest_until[r] = w.k + int(round(UNSTICK["rest_s"] / CONTROL_DT))
                        ks = []
                    self.cancel_ks[r] = ks
        self.cancels_seen = seen

    def _plan(self, w, r, *args):
        """plan_robot with this robot's back-off flag; notes how long it has been pressing (UNSTICK press_s)."""
        ref = dict(args[-1], rest=w.k < self.rest_until[r])
        cmd = plan_robot(*args[:-1], ref, self.team)
        if ref.get("_act") == "press":
            if self.lv.get("press_moving") and self.press_k[r] is not None:
                # prototype: a carrier walking the ball on is no game-stuck risk: the press time counts only while
                # the ball stays within 0.3 m of where it was when the press started
                b0 = self.__dict__.setdefault("press_ball", {}).get(r)
                bn = np.asarray(w.truth(self.team)["ball"], float)
                if b0 is not None and float(np.hypot(*(bn - b0))) > 0.3:
                    self.press_k[r], self.press_ball[r] = w.k, bn
            if self.press_k[r] is None:
                self.press_k[r] = w.k
                self.__dict__.setdefault("press_ball", {})[r] = np.asarray(w.truth(self.team)["ball"], float)
            elif (w.k - self.press_k[r]) * CONTROL_DT > UNSTICK["press_s"]:
                self.rest_until[r] = w.k + int(round(UNSTICK["rest_s"] / CONTROL_DT))
                self.press_k[r] = None
        else:
            self.press_k[r] = None
        return cmd

    def decide(self, w, robots=None):
        tr = w.truth(self.team)
        if self.lv.get("obs") == "camera":               # the peers' observation: what the team's cameras give
            if self.cam is None:
                self.cam = CamView(self.team, w.seed, getattr(self, "cam_latency", None))
            tr = self.cam(w, tr)
        self.hist.append(tr)
        if w.k % self.lv["every"]:
            return {}
        if w.state in ("ready", "set"):                  # HSL Law 7.1: walk to the positions, then stand still
            out = {}
            spots = ready_spots(w, self.team) if w.state == "ready" else {}
            for r in (robots or TEAM_ROBOTS[self.team]):
                if w.state == "set" or r not in spots:
                    cmd = None if tr["robots"][r]["bench"] or w.kicking(r) else dict(type="stand")
                else:
                    sp, face = spots[r]
                    role, ref = "spot", dict(spot=sp, face=face)
                    if w.ready["kind"] == "penalty_kick" and r == w.ready.get("keeper") and \
                            float(np.hypot(*(np.asarray(tr["robots"][r]["xy"], float) - sp))) < LINE_KEEP["near_m"]:
                        role, ref = "pso_keeper", dict(keep_x=-HALF_L, keep_y=0.0)   # the last steps onto its line
                    cmd = plan_robot(self.lv, r, TEAM_ROBOTS[self.team], tr["ball"], tr["ball_v"], tr["robots"],
                                     role, ref, self.team)
                if cmd is not None and cmd != w.prog[r]:
                    out[r] = cmd
            return out
        old = self.hist[0]
        roles = self.roles(w, tr)
        rob = {r: (tr["robots"][r] if r[0] == self.team else old["robots"][r]) for r in ROBOTS}
        avoid = None
        if w.fk and not w.fk["in_play"] and w.fk["team"] != self.team:
            avoid = (to_team(self.team, w.fk["spot"]), CENTER_R, w.fk["kind"] == "goal_kick")
        # shoot-out aim: the same side for both teams in a round (by round and seed), so neither team gets the weaker side
        ref = dict(defend_half=True, aim_left=(w.pso["cur"]["n"] // 2 + w.seed) % 2 == 0 if w.pso else True,
                   goal_x=float(to_team(self.team, (w.pso["goal_x"], 0.0))[0]) if w.pso else HALF_L,
                   keep_x=float(to_team(self.team, (w.pso["goal_x"], 0.0))[0]) if w.pso else -HALF_L,
                   kickoff_touch=bool(w.ko and w.ko["team"] == self.team and not w.ko["touched_outside"]
                                      and float(np.hypot(*tr["ball"])) < CENTER_R), avoid=avoid)
        out = {}
        per = {}
        self._unstick(w)
        if self.lv.get("pass"):
            per = self._passing(w, tr, old, roles, rob, ref)
        for r in (robots or TEAM_ROBOTS[self.team]):
            role = roles[r]
            if w.ko and not w.ko["in_play"]:
                if w.ko["team"] != self.team or role != "striker":
                    role = "idle"
            if r in per:                                 # the pass: the passer's aim / the receiver's spot or kick
                role, rref = per[r]
                if role == "keep":
                    continue
                if role == "cmd":
                    if rref != w.prog[r] and not (rref.get("type") == "kick" and w.kicking(r) and
                                                  rref.get("at") is None):
                        out[r] = rref
                    continue
                cmd = self._plan(w, r, self.lv, r, TEAM_ROBOTS[self.team], old["ball"], old["ball_v"], rob, role,
                                 {**ref, **rref})
                if cmd is not None and (cmd["type"] == "kick" or cmd != w.prog[r]):
                    out[r] = cmd
                continue
            cmd = self._plan(w, r, self.lv, r, TEAM_ROBOTS[self.team], old["ball"], old["ball_v"], rob, role, ref)
            if self.lv.get("pass") and not self.lv.get("pass_never") and role == "striker" and cmd is not None and \
                    cmd["type"] == "kick" and \
                    self.plan is None and w.state == "play" and not (w.ko and not w.ko["in_play"]):
                cmd = self._kick_or_pass(w, tr, r, cmd)
            if cmd is not None and (cmd["type"] == "kick" or cmd != w.prog[r]):
                out[r] = cmd
        if self.lv.get("power_scale") or self.lv.get("aim_sd"):     # screening: a weaker, less accurate kick
            if getattr(self, "_krng", None) is None:
                self._krng = np.random.default_rng([int(w.seed), 9173, ord(self.team)])
            for r, cmd in out.items():
                if cmd.get("type") == "kick" and float(cmd.get("power", 0.0)) > 0.0 and cmd.get("aim") is None:
                    aim = float(np.clip(self._krng.normal(0.0, self.lv.get("aim_sd", 0.0)), -0.3, 0.3))
                    out[r] = dict(cmd, power=round(float(cmd["power"]) * self.lv.get("power_scale", 1.0), 3),
                                  aim=round(aim, 4))
        return out


    # ------------------------------------------------------------------ passing (lv "pass": "block" | "onetouch")
    def _opps(self, tr):
        return [np.asarray(tr["robots"][o]["xy"], float) for o in ROBOTS if o[0] != self.team and
                not tr["robots"][o]["bench"] and not tr["robots"][o]["fallen"]]

    def _mates(self, tr, s):
        return [r for r in TEAM_ROBOTS[self.team] if r != s and not tr["robots"][r]["bench"] and
                not tr["robots"][r]["fallen"] and (GOALKEEPER is None or r != TEAM_ROBOTS[self.team][GOALKEEPER - 1])]

    @staticmethod
    def _lane_clear(a, b, v0, opps, lane_m=None, keeper_x=None):
        """no opponent can reach the straight path a -> b before a ball rolling at v0 gets there"""
        L = float(np.hypot(*(b - a)))
        u = (b - a) / max(L, 1e-6)
        for o in opps:
            if keeper_x is not None and o[0] > keeper_x:
                continue
            sp = float(np.dot(o - a, u))
            if sp < 0.2 or sp > L + 0.3:
                continue
            dperp = abs(float(np.cross(u, o - a)))
            tb = (roll_time(min(sp, L), v0) if v0 else None) or 9.0
            if dperp < (lane_m or PASS["lane_m"]) + PASS["opp_v"] * max(0.0, tb - PASS["opp_react_s"]):
                return False
        return True

    def _get_open(self, tr, roles, s, ball):
        """In possession (our striker within 0.8 m of the ball, every opponent at least 0.6 m farther from it): the
        off-ball field players (2 v 2 support, 5 v 5 wings) move to open spots ahead of the ball (the most advanced
        of a few candidates with no opponent within 1.2 m and a clear line from the ball); otherwise no change."""
        me = np.asarray(tr["robots"][s]["xy"], float)
        d_me = float(np.hypot(*(me - ball)))
        opps = self._opps(tr)
        d_op = min([float(np.hypot(*(o - ball))) for o in opps] or [9.0])
        out = {}
        taken = []
        self._ot_spot = None
        if self.lv.get("pass") == "onetouch" and ball[0] > HALF_L - PASS["third_m"] and d_me < d_op:
            # near their goal: one teammate stands where a pass from the ball runs into its strike zone for a shot
            # (the cut-back: the ball from the side or the front, the robot facing the far corner)
            spot = self._onetouch_spot(tr, s, ball, opps)
            self._ot_spot = spot
            if spot is not None:
                r, S_, face = spot
                out[r] = ("receive", dict(spot=S_, face=face, vmax=0.15 if float(np.hypot(*(
                    S_ - np.asarray(tr["robots"][r]["xy"], float)))) < 0.4 else None))
                taken.append(S_)
        if d_me > 1.0 or d_op < d_me + 0.2:
            return out
        for r, ro in sorted(roles.items()):
            if r in out:
                continue
            if ro not in ("support", "wing_L", "wing_R") or tr["robots"][r]["bench"] or tr["robots"][r]["fallen"]:
                continue
            p = np.asarray(tr["robots"][r]["xy"], float)
            ys = (0.55 * HALF_W,) if ro == "wing_L" else (-0.55 * HALF_W,) if ro == "wing_R" else \
                (0.45 * HALF_W, -0.45 * HALF_W, 0.15 * HALF_W, -0.15 * HALF_W)
            best, bv = None, -1e9
            for dx in (1.2, 2.0, 2.8):
                for y in ys:
                    q = np.array([min(ball[0] + dx, HALF_L - 0.8), y])
                    if min([float(np.hypot(*(o - q))) for o in opps] or [9.0]) < 1.2:
                        continue
                    if any(float(np.hypot(*(t - q))) < 1.5 for t in taken):
                        continue
                    L = float(np.hypot(*(q - ball)))
                    u = (q - ball) / max(L, 1e-6)
                    lane = min([abs(float(np.cross(u, o - ball))) for o in opps
                                if 0.2 < float(np.dot(o - ball, u)) < L] or [9.0])
                    if lane < 0.6:
                        continue
                    val = q[0] - 0.3 * float(np.hypot(*(q - p))) - 0.2 * abs(q[1])
                    if val > bv:
                        best, bv = q, val
            if best is not None:
                taken.append(best)
                out[r] = ("receive", dict(spot=best, face=math.atan2(ball[1] - best[1], ball[0] - best[0])))
        return out

    def _kick_or_pass(self, w, tr, s, cmd):
        """At the moment the striker kicks (lined up, the ball in its strike zone): shoot, or pass to a teammate when
        that is better, with an aim the striker can reach from where it stands (no new line-up: |aim| <= 0.3 rad, the
        kick's own 8 cm correction covers the zone's shift). One-touch: a teammate standing so that the pass runs into
        its right foot's strike zone, facing the goal, with a wider view of the goal than the striker's; block: a
        teammate at least gain_m nearer the goal, open, when the striker is far from the goal. Returns the command."""
        if cmd.get("style", "swing") not in ("swing", "step") or cmd.get("at") is not None:
            return cmd
        ball = np.asarray(tr["ball"], float)
        me = tr["robots"][s]
        yaw = float(me["yaw"])
        foot = cmd.get("foot", "right")
        lo, hi = (-PASS["aim_now"], min(PASS["aim_now"], SWING["aim_in_max"])) if foot == "right" else \
            (-min(PASS["aim_now"], SWING["aim_in_max"]), PASS["aim_now"])
        opps = self._opps(tr)
        goal = np.array([HALF_L, 0.0])
        zx, zy = np.mean(SWING_ZONE["ahead"]), -np.mean(SWING_ZONE["right"])
        mine_ang = goal_angle(ball)
        far = float(np.hypot(*(goal - ball))) > self.lv["shoot_m"] * 0.6
        best, bval = None, -1e9
        for r in self._mates(tr, s):
            st = tr["robots"][r]
            q, yr = np.asarray(st["xy"], float), float(st["yaw"])
            fr = np.array([math.cos(yr), math.sin(yr)])
            for mode in (("onetouch", "block") if self.lv["pass"] == "onetouch" else ("block",)):
                if mode == "onetouch":
                    X = q + zx * fr + zy * np.array([-fr[1], fr[0]])     # its right foot's strike zone
                    yg = X[1] + (HALF_L - X[0]) * math.tan(yr) if abs(_wrap(yr)) < 1.3 else 9.0
                    if abs(yg) > GOAL_W / 2 - 0.15 or float(np.hypot(*(goal - X))) > PASS["onetouch_m"]:
                        continue                         # its shot would miss the goal or be too long
                    frm = math.atan2(ball[1] - X[1], ball[0] - X[0])
                    if abs(_wrap(frm - yr)) > PASS["onetouch_cone"]:
                        continue                         # the pass would come from behind it
                    if goal_angle(X) < mine_ang + PASS["better_rad"]:
                        continue
                else:
                    if not far:
                        continue
                    X = q.copy()
                    if float(np.hypot(*(goal - ball)) - np.hypot(*(goal - X))) < PASS["gain_m"]:
                        continue
                    if min([float(np.hypot(*(o - X))) for o in opps] or [9.0]) < PASS["open_m"]:
                        continue
                L = float(np.hypot(*(X - ball)))
                if not PASS["min_m"] <= L <= PASS["max_m"]:
                    continue
                d = X - ball
                aim = _wrap(math.atan2(d[1], d[0]) - yaw)
                if not lo <= aim <= hi:
                    continue
                v0 = math.sqrt(PASS["arrive_v"] ** 2 + 2 * ROLL_DECEL * L)
                if not self._lane_clear(ball, X, v0, opps):
                    continue
                val = (10.0 if mode == "onetouch" else 0.0) + goal_angle(X)
                if val > bval:
                    best, bval = dict(recv=r, X=X, L=L, v0=v0, mode=mode, aim=aim, S=q.copy(), face=yr), val
        if best is None:
            return cmd
        step = cmd.get("style") == "step"
        out = dict(cmd, aim=round(float(best["aim"]), 4), power=round(power_for_speed(best["v0"], cmd.get("style", "swing")), 4))
        self.plan = dict(passer=s, k0=w.k, struck_k=None, kicked=True, k_kick=w.k, armed=False,
                         t_p=STEP["strike_s"] if step else PASS["strike_s"], **{k: v for k, v in best.items() if k != "aim"})
        return out

    def _through(self, w, tr, s, ball, bv):
        """A pass into space (lv pass "through", soccer-2v2-8): the striker at a still ball outside its shooting range;
        a teammate nearer their goal; the spot X a little ahead of it toward the goal where the ball arrives slowly
        (PASS through_arrive_v); the teammate waits behind X on its kicking foot's line, facing the goal, and kicks
        when the ball is there. Only if every opponent needs clearly longer to reach X than the ball (the passer's
        line-up and kick included) and the path is clear."""
        if float(np.hypot(*bv)) > 0.3 or w.kicking(s):
            return None
        me = np.asarray(tr["robots"][s]["xy"], float)
        if float(np.hypot(*(me - ball))) > 1.2:
            return None
        goal = np.array([HALF_L, 0.0])
        if float(np.hypot(*(goal - ball))) < 0.6 * shoot_m(self.lv):
            return None                                  # near enough: shoot
        opps = self._opps(tr)
        step = bool(self.lv.get("step"))
        t_kick = PASS["through_setup_s"] + (STEP["strike_s"] if step else PASS["strike_s"])
        best, bval = None, -1e9
        for r in self._mates(tr, s):
            q = np.asarray(tr["robots"][r]["xy"], float)
            if GOALKEEPER is not None and int(r[1:]) == GOALKEEPER:
                continue
            ug = (goal - q) / max(float(np.hypot(*(goal - q))), 1e-6)
            for lead in PASS["through_lead"]:
                X = q + lead * ug
                if abs(X[0]) > HALF_L - 0.6 or abs(X[1]) > HALF_W - 0.5:
                    continue
                if float(np.hypot(*(goal - X))) > float(np.hypot(*(goal - ball))) - PASS["through_gain_m"]:
                    continue
                L = float(np.hypot(*(X - ball)))
                if not PASS["min_m"] <= L <= PASS["max_m"]:
                    continue
                v0 = math.sqrt(PASS["through_arrive_v"] ** 2 + 2 * ROLL_DECEL * L)
                if v0 > (KICK_V_STEP if step else KICK_V)[-1][1]:
                    continue
                t_ball = t_kick + (roll_time(L, v0) or 9.0)
                u2 = (goal - X) / max(float(np.hypot(*(goal - X))), 1e-6)
                S_ = X - STEP["stage_m"] * u2 + STEP["line_m"] * np.array([-u2[1], u2[0]])
                if float(np.hypot(*(S_ - q))) / max(self.lv["vmax"] * 0.75, 0.2) > t_ball:
                    continue                             # the receiver would not be there in time
                spare = self.lv.get("through_spare", PASS["through_spare_s"])   # screening variants: riskier passes
                if min([float(np.hypot(*(o - X))) / PASS["opp_v"] for o in opps] or [99.0]) < t_ball + spare:
                    continue                             # an opponent gets to the spot first
                if spare > -5.0 and not self._lane_clear(ball, X, v0, opps):
                    continue
                d = X - ball                              # the receiver itself off the ball's path
                sp = float(np.dot(S_ - ball, d / L))
                if 0.0 < sp < L and abs(float(np.cross(d / L, S_ - ball))) < 0.35:
                    continue
                val = -float(np.hypot(*(goal - X))) + goal_angle(X)
                if val > bval:
                    best, bval = dict(recv=r, X=X, L=L, v0=v0, mode="through", S=S_,
                                      face=math.atan2(u2[1], u2[0])), val
        return best

    def _cutback(self, w, tr, s, ball, bv):
        """Open play near their goal: the striker at a still ball, no opponent within onetouch_free_m, and the teammate
        on the one-touch spot (_get_open put it there; within 0.3 m) with a wider view of the goal: pass to it (the
        striker lines up for the pass; the receiver arms its timed kick when the pass is kicked)"""
        sp = getattr(self, "_ot_spot", None)
        if sp is None or float(np.hypot(*bv)) > 0.3 or w.kicking(s):
            return None
        r, S_, face = sp
        me = np.asarray(tr["robots"][s]["xy"], float)
        if float(np.hypot(*(me - ball))) > 1.2:
            return None
        if float(np.hypot(*(np.asarray(tr["robots"][r]["xy"], float) - S_))) > 0.6:
            return None                                  # it settles while the passer lines up (>= 3 s)
        opps = self._opps(tr)
        if min([float(np.hypot(*(o - ball))) for o in opps] or [9.0]) < PASS["onetouch_free_m"]:
            return None
        fu = np.array([math.cos(face), math.sin(face)])
        X = S_ + np.mean(SWING_ZONE["ahead"]) * fu - np.mean(SWING_ZONE["right"]) * np.array([-fu[1], fu[0]])
        if goal_angle(X) < goal_angle(ball) + PASS["better_rad"]:
            return None
        L = float(np.hypot(*(X - ball)))
        if not PASS["min_m"] <= L <= PASS["max_m"]:
            return None
        v0 = math.sqrt(PASS["arrive_v"] ** 2 + 2 * ROLL_DECEL * L)
        if not self._lane_clear(ball, X, v0, opps, lane_m=0.35):
            return None
        return dict(recv=r, X=X, L=L, v0=v0, mode="onetouch", S=S_, face=face)

    def _setplay_choice(self, tr, s, ball):
        """Our free kick (5 v 5 kick-in, corner, goal kick; the opponents keep their distance until the ball is in
        play): near their goal a one-touch pass (the receiver's spot and facing from _onetouch_spot's geometry, the
        nearest teammate), elsewhere a pass to the most advanced open teammate (block)"""
        opps = self._opps(tr)
        if ball[0] > HALF_L - PASS["third_m"] - 1.0 and self.lv.get("pass") == "onetouch":
            sp = self._onetouch_spot(tr, s, ball, opps)
            if sp is not None:
                r, S_, face = sp
                fu = np.array([math.cos(face), math.sin(face)])
                X = S_ + np.mean(SWING_ZONE["ahead"]) * fu - np.mean(SWING_ZONE["right"]) * np.array([-fu[1], fu[0]])
                L = float(np.hypot(*(X - ball)))
                v0 = math.sqrt(PASS["arrive_v"] ** 2 + 2 * ROLL_DECEL * L)
                if self._lane_clear(ball, X, v0, opps, lane_m=0.35):
                    return dict(recv=r, X=X, L=L, v0=v0, mode="onetouch", S=S_, face=face)
        goal = np.array([HALF_L, 0.0])
        best, bval = None, -1e9
        for r in self._mates(tr, s):
            X = np.asarray(tr["robots"][r]["xy"], float)
            L = float(np.hypot(*(X - ball)))
            if not PASS["min_m"] <= L <= PASS["max_m"]:
                continue
            if min([float(np.hypot(*(o - X))) for o in opps] or [9.0]) < PASS["open_m"]:
                continue
            v0 = math.sqrt(PASS["arrive_v"] ** 2 + 2 * ROLL_DECEL * L)
            if not self._lane_clear(ball, X, v0, opps):
                continue
            val = -float(np.hypot(*(goal - X)))
            if val > bval:
                best, bval = dict(recv=r, X=X, L=L, v0=v0, mode="block", S=X.copy(), face=0.0), val
        return best

    def _onetouch_spot(self, tr, s, ball, opps):
        """(robot, spot, facing) of a teammate for a one-touch shot from a pass from the ball now: X in front of the
        goal, the ball arriving from the robot's front half, no opponent within onetouch_open_m of the spot; the
        teammate nearest the spot. Sticky: the previous X is kept while it stays valid (the receiver settles)."""
        a_x, r_y = np.mean(SWING_ZONE["ahead"]), np.mean(SWING_ZONE["right"])
        mates = self._mates(tr, s)

        def at(X):
            L = float(np.hypot(*(X - ball)))
            if not PASS["min_m"] <= L <= PASS["max_m"]:
                return None
            u = (X - ball) / L
            G = np.array([HALF_L, (GOAL_W / 2 - 0.5) * (-1.0 if X[1] > 0 else 1.0)])
            d = G - X
            shot = math.atan2(d[1], d[0])
            vm = PASS["arrive_v"] * u
            face = shot - one_touch_deflection(float(-math.sin(shot) * vm[0] + math.cos(shot) * vm[1]))
            if abs(_wrap(math.atan2(-u[1], -u[0]) - face)) > PASS["onetouch_cone"] - 0.2:
                return None
            fu = np.array([math.cos(face), math.sin(face)])
            S_ = X - a_x * fu + r_y * np.array([-fu[1], fu[0]])
            if min([float(np.hypot(*(o - S_))) for o in opps] or [9.0]) < PASS["onetouch_open_m"]:
                return None
            return S_, face

        prev = getattr(self, "_ot_keep", None)
        if prev is not None and prev[0] in mates:
            got = at(prev[1])
            if got is not None:
                return prev[0], got[0], got[1]
        best, bc = None, 1e9
        for dx in (1.8, 2.4, 3.0):
            for y in (-0.9, -0.3, 0.3, 0.9):
                X = np.array([HALF_L - dx, y])
                got = at(X)
                if got is None:
                    continue
                for r in mates:
                    c = float(np.hypot(*(got[0] - np.asarray(tr["robots"][r]["xy"], float))))
                    if c < bc:
                        best, bc = (r, X, got[0], got[1]), c
        if best is None:
            self._ot_keep = None
            return None
        self._ot_keep = (best[0], best[1])
        return best[0], best[2], best[3]

    def _passing(self, w, tr, old, roles, rob, ref):
        """The reference's passes: {robot: (role, ref overrides)} for the passer and the receiver of a pass under way
        ({robot: ("cmd", command)}: a direct command; ("keep", None): no new command). Passes start in _kick_or_pass
        (open play: at the moment the striker kicks) or here (lv "setplay": our free kick, the passer waits until the
        receiver is in place). The receiver either stands in the ball's path (block: the ball stops at its legs) or,
        for a one-touch shot, stands so that the ball runs into its strike zone, arms a timed kick at the goal once
        the passer has kicked, and refines it when the pass has left. Without a pass: _get_open."""
        ours_fk = bool(w.fk and not w.fk["in_play"] and w.fk["team"] == self.team)
        if w.state != "play" or (w.ko and not w.ko["in_play"]) or (w.fk and not w.fk["in_play"] and not ours_fk):
            self.plan = None
            return {}
        ball, bv = np.asarray(tr["ball"], float), np.asarray(tr["ball_v"], float)
        dt = CONTROL_DT
        self._plan_end(w, tr, ball, bv)
        pl = self.plan
        if pl is None:
            s = next((r for r, ro in roles.items() if ro == "striker"), None)
            if s is None:
                return {}
            never = self.lv.get("pass_never")            # screening control: the off-ball moves, never a pass
            if ours_fk and self.lv.get("setplay") and ball[0] > -PASS["setplay_x"] and not never:
                c = self._setplay_choice(tr, s, ball)    # our free kick: a pass to a teammate set up for it
                if c is not None:
                    self.plan = dict(passer=s, k0=w.k, struck_k=None, kicked=False, k_kick=None, armed=False,
                                     t_p=PASS["strike_s"], setplay=True, **c)
            if self.plan is None:
                out = self._get_open(tr, roles, s, ball)  # the others move to where a pass can reach them
                c = None if never else self._through(w, tr, s, ball, bv) if self.lv.get("pass") == "through" else \
                    self._cutback(w, tr, s, ball, bv)
                if c is None:
                    return out
                self.plan = dict(passer=s, k0=w.k, struck_k=None, kicked=False, k_kick=None, armed=False,
                                 t_p=PASS["cut_t"], **c)
            pl = self.plan
        out = {}
        passer, recv, X = pl["passer"], pl["recv"], pl["X"]
        if pl["struck_k"] is None:
            if w.kicking(passer):
                if not pl["kicked"]:
                    pl["k_kick"] = w.k
                pl["kicked"] = True
                out[passer] = ("keep", None)
            else:
                ready = True
                if pl.get("setplay"):
                    rs = tr["robots"][recv]
                    dpos = float(np.hypot(*(np.asarray(rs["xy"], float) - pl["S"])))
                    ready = dpos < 0.08 and abs(_wrap(float(rs["yaw"]) - pl["face"])) < 0.08 if pl["mode"] == "onetouch" \
                        else dpos < 0.3
                out[passer] = ("striker", dict(aim_point=X, pass_power=power_for_speed(pl["v0"], "step" if self.lv.get("step") else "swing"),
                                               pass_t=None if pl.get("setplay") else pl["t_p"], no_kick=not ready))
        else:
            out[passer] = ("support", {})
        if self.lv.get("pass_deaf"):                     # B3 weakened: the receiver does not know the pass is coming
            return out
        if pl["mode"] == "through":                      # into space: wait behind the spot, facing their goal
            out[recv] = ("receive", dict(spot=pl["S"], face=pl["face"]))
            return out
        me = tr["robots"][recv]
        p, yaw = np.asarray(me["xy"], float), float(me["yaw"])
        moving = pl["struck_k"] is not None and float(np.hypot(*bv)) > 0.1
        u = bv / float(np.hypot(*bv)) if moving else (X - ball) / max(float(np.hypot(*(X - ball))), 1e-6)
        v = float(np.hypot(*bv)) if moving else pl["v0"]
        if pl["mode"] == "onetouch":
            sproj = float(np.dot(X - ball, u))
            P = ball + u * max(sproj, 0.0)               # where the ball passes nearest the planned point
            t_arr = None
            if pl["struck_k"] is not None:
                t_arr = roll_time(max(sproj, 0.0), v)
            elif pl["k_kick"] is not None:
                t_arr = (pl["k_kick"] - w.k) * dt + pl["t_p"] + (roll_time(pl["L"], pl["v0"]) or 3.0)
            if w.kicking(recv) and w.prog[recv].get("at") is not None:
                if t_arr is not None and pl["struck_k"] is not None:     # refine: the pass has left
                    out[recv] = ("cmd", dict(type="kick", power=1.0, aim=0.0,
                                             at=[round(t_arr, 3), float(P[0]), float(P[1])]))
                else:
                    out[recv] = ("keep", None)
                return out
            if pl["armed"]:                              # the armed kick is over (struck or missed)
                out[recv] = ("keep", None)
                return out
            S, face = pl["S"], pl["face"]
            there = float(np.hypot(*(S - p))) < 0.06 and abs(_wrap(face - yaw)) < 0.06
            if there and t_arr is not None and t_arr > PASS["arm_s"]:
                out[recv] = ("cmd", dict(type="kick", power=1.0, aim=0.0, at=[round(t_arr, 3), float(X[0]), float(X[1])]))
                pl["armed"] = True
                return out
            if pl["struck_k"] is None or (t_arr is not None and t_arr > PASS["arm_s"]):
                out[recv] = ("receive", dict(spot=S, face=face, vmax=0.15 if float(np.hypot(*(S - p))) < 0.4 else None))
                return out
            pl["mode"] = "block"                         # too late to arm: stop the ball instead
        # block: the trunk on the ball's path, facing the ball; after the pass, the earliest reachable point
        face = math.atan2(-u[1], -u[0])
        if pl["struck_k"] is None:
            spot = X
        else:
            spot = None
            for i in range(1, 60):
                t = 0.1 * i
                dist = v * t - 0.5 * ROLL_DECEL * t * t if v > ROLL_DECEL * t else v * v / (2 * ROLL_DECEL)
                q = ball + u * dist
                if float(np.hypot(*(q - p))) / 0.55 + 0.3 <= t:
                    spot = q
                    break
            if spot is None:
                spot = ball + u * max(float(np.dot(p - ball, u)), 0.0)
        out[recv] = ("receive", dict(spot=spot, face=face))
        return out

    def _plan_end(self, w, tr, ball, bv):
        """end a pass plan (and log its outcome): not struck in time, the passer far from the ball or its kick over
        without a strike; after the strike, any touch, 7 s, or the ball stopped"""
        pl, dt = self.plan, CONTROL_DT
        if pl is None:
            return
        passer, recv = pl["passer"], pl["recv"]
        gone = any(tr["robots"][x]["bench"] or tr["robots"][x]["fallen"] for x in (passer, recv))
        t_kick = None if pl["k_kick"] is None else round((pl["k_kick"] - pl["k0"]) * dt, 2)
        if pl["struck_k"] is None:
            pp = w.prog[passer]
            swung = pp["type"] == "kick" and pp.get("kicker") is not None and \
                pp["kicker"].phase() in ("swing", "follow", "retract", "lower")
            if swung and w.k - w.ball_contact[passer] <= 1 and float(np.hypot(*bv)) > PASS["struck_v"]:
                pl["struck_k"] = w.k
                return
            late = (w.k - pl["k0"]) * dt > (FREE_KICK_S - 1.0 if pl.get("setplay") else PASS["plan_s"])
            far = float(np.hypot(*(np.asarray(tr["robots"][passer]["xy"]) - ball))) > 2.0 and not pl.get("setplay")
            if gone or late or far or (pl["kicked"] and not w.kicking(passer)):
                self.log.append(dict(k0=pl["k0"], mode=pl["mode"], end="not_struck", t_kick=t_kick,
                                     why="gone" if gone else "timeout" if late else "far" if far else "kick_over",
                                     passer=passer, recv=recv, setplay=bool(pl.get("setplay"))))
                self.plan = None
            return
        touched = [x for x in ROBOTS if x != passer and w.ball_contact[x] > pl["struck_k"]]
        if gone or touched or (w.k - pl["struck_k"]) * dt > PASS["max_s"] or \
                (float(np.hypot(*bv)) < 0.05 and (w.k - pl["struck_k"]) * dt > 1.0):
            first = min(touched, key=lambda x: w.ball_contact[x]) if touched else None
            self.log.append(dict(k0=pl["k0"], mode=pl["mode"], armed=pl["armed"], end="struck", t_kick=t_kick,
                                 t_prep=round((pl["struck_k"] - pl["k0"]) * dt, 2),
                                 t_flight=round((w.k - pl["struck_k"]) * dt, 2),
                                 by=None if first is None else "recv" if first == recv else
                                 "mate" if first[0] == self.team else "opp", k_end=w.k,
                                 passer=passer, recv=recv, first=first, struck_k=pl["struck_k"],
                                 X=[round(float(x), 3) for x in pl["X"]], v0=round(float(pl["v0"]), 3),
                                 setplay=bool(pl.get("setplay"))))
            self.plan = None


class TacticalCoach(Coach):
    """L3 (soccer-rc-30; the level 4 "L4" of soccer-rc-11 to soccer-rc-29): Coach with RoboCup-style team play, on the same
    observation (CamView) and the same commands. Every L4 key ("4a".."4h", the screen's candidates): the press that holds while the carrier moves the ball (press_moving) measures
    the ball the team's cameras give (Coach._plan reads the true ball there, a screening prototype's shortcut). With
    `tactics`: the striker is the field robot that reaches the ball first (distance at the walking cap, the turn to face
    it at the turning cap, going round a ball it is in front of), switched only when another is 0.5 s quicker; the
    goalkeeper stands on the line from its goal's centre to the ball (keeper_arc); `support` "cover": while the striker
    has the ball the second field robot waits at the rebound spot ahead of it (cover), while an opponent has it the
    second one stands goal-side in the carrier's lane (block); a loose ball: both go for it (chase)."""

    SWITCH_S = 0.5

    def reset(self):
        super().reset()
        self.press_ball = {}

    def _ttb(self, st, ball):
        p, yaw = np.asarray(st["xy"], float), float(st["yaw"])
        e = ball - p
        t = float(np.hypot(*e)) / self.lv["vmax"] + abs(float(_wrap(math.atan2(e[1], e[0]) - yaw))) / self.lv["wmax"]
        g = np.array([HALF_L, 0.0]) - ball
        g = g / max(float(np.hypot(*g)), 1e-6)
        if float(np.dot(p - ball, g)) > -0.2:            # in front of the ball: it has to go round it first
            t += 1.5 / self.lv["vmax"]
        return t

    def roles(self, w, tr):
        out = super().roles(w, tr)
        if not self.lv.get("tactics") or any(v.startswith("pso_") for v in out.values()):
            return out
        team = self.team
        mine = TEAM_ROBOTS[team]
        gk = mine[GOALKEEPER - 1] if GOALKEEPER else None
        if gk is not None and out.get(gk) == "keeper":
            out[gk] = "keeper_arc"
        their_ko = bool(w.ko and not w.ko["in_play"] and w.ko["team"] != team)
        rs = tr["robots"]
        field = [r for r in mine if r != gk and not rs[r]["bench"] and not rs[r]["fallen"]]
        if not field or their_ko:
            return out
        ball = np.asarray(tr["ball"], float)
        t = {r: self._ttb(rs[r], ball) for r in field}
        s = self._l4_striker if getattr(self, "_l4_striker", None) in field else None
        best = min(field, key=lambda r: (t[r], r))
        if s is None or t[best] + self.SWITCH_S < t[s]:
            s = best
        self._l4_striker = s
        if self.lv.get("support") == "cover" and len(field) >= 2:
            d_s = float(np.hypot(*(np.asarray(rs[s]["xy"], float) - ball)))
            d_op = min([float(np.hypot(*(np.asarray(rs[o]["xy"], float) - ball))) for o in ROBOTS
                        if o[0] != team and not rs[o]["bench"] and not rs[o]["fallen"]] or [9.0])
            for r in field:
                if r == s or out.get(r) != "striker":
                    continue
                if d_s < 0.8 and d_s + 0.3 < d_op:
                    out[r] = "cover"
                elif d_op < 0.8 and d_op + 0.2 < d_s:
                    out[r] = "block"
        return out

    def _plan(self, w, r, *args):
        """Coach._plan with the press timed on the camera ball (args: lv, me, mine, ball, ball_v, robots, role, ref)."""
        ref = dict(args[-1], rest=w.k < self.rest_until[r])
        cmd = plan_robot(*args[:-1], ref, self.team)
        if ref.get("_act") == "press":
            bn = np.asarray(args[3], float)
            if self.lv.get("press_moving") and self.press_k[r] is not None:
                b0 = self.press_ball.get(r)
                if b0 is not None and float(np.hypot(*(bn - b0))) > 0.3:
                    self.press_k[r], self.press_ball[r] = w.k, bn
            if self.press_k[r] is None:
                self.press_k[r], self.press_ball[r] = w.k, bn
            elif (w.k - self.press_k[r]) * CONTROL_DT > UNSTICK["press_s"]:
                self.rest_until[r] = w.k + int(round(UNSTICK["rest_s"] / CONTROL_DT))
                self.press_k[r] = None
        else:
            self.press_k[r] = None
        return cmd


# ---------------------------------------------------------------------------------------------- the platform seat
# core 0.5.6 (the official levels play as player seats): the coach decides in a process of its
# own (core/platform_seat.py; plugin.py Soccer.platform_program) from a snapshot of what Coach.decide reads of the
# world, taken by the world after every step (plugin.py SoccerMatch.platform_observe); WorldView gives the coach that
# snapshot through the World's own names. Every step's snapshot carries the step, the seed, the true state of the
# team's frame (World.truth: CamView turns it into what the team's cameras give, at the players' camera latency) and the
# world's coach-reset count; a decision step's (the level's `every`) also the referee state and the robots' programs.
# The decisions are those of the coach inside the world, bit for bit (tests/test_platform_seat.py).
SNAP_FIELDS = ("state", "pk", "ko", "fk", "pso", "ready", "kickoff_team")


class Opaque:
    """A world object inside a robot's program (e.g. the kick skill's instance) in a snapshot: equal only to itself,
    as the object was to anything the coach compares it with."""
    __slots__ = ("kind",)

    def __init__(self, kind):
        self.kind = kind

    def __repr__(self):
        return f"<{self.kind}>"


def _plain(x):
    """A copy of a robot's program with plain values (dicts, lists, numbers, strings, numpy arrays); any other object
    becomes an Opaque: the keys and every comparison the coach makes stay the same."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_plain(v) for v in x)
    if isinstance(x, np.ndarray):
        return x.copy()
    if x is None or isinstance(x, (bool, int, float, str, np.generic)):
        return x
    return Opaque(type(x).__name__)


def snapshot(w, team, every):
    """World w's snapshot for the coach of `team` at step w.k (plain data: picklable, never shared with the world)."""
    import copy
    snap = {"k": int(w.k), "seed": int(w.seed), "resets": int(w.coach_resets), "truth": w.truth(team)}
    if w.k % int(every) == 0:                           # a decision step: what decide() reads besides the truth
        snap["world"] = copy.deepcopy({f: getattr(w, f) for f in SNAP_FIELDS})
        snap["prog"] = {r: _plain(w.prog[r]) for r in TEAM_ROBOTS[team]}
        snap["kicking"] = {r: bool(w.kicking(r)) for r in ROBOTS}
        snap["ball_contact"] = dict(w.ball_contact)
        snap["cancelled"] = {r: int(w.stats[r]["kicks_cancelled"]) for r in TEAM_ROBOTS[team]}
    return snap


class WorldView:
    """The World as Coach.decide reads it, from a snapshot (module text above)."""

    def __init__(self, snap, team):
        self._snap, self._team = snap, team
        self.k, self.seed = snap["k"], snap["seed"]
        for f, v in (snap.get("world") or {}).items():
            setattr(self, f, v)
        self.prog = snap.get("prog") or {}
        self.ball_contact = snap.get("ball_contact") or {}
        self.stats = {r: {"kicks_cancelled": n} for r, n in (snap.get("cancelled") or {}).items()}
        self._kicking = snap.get("kicking") or {}

    def truth(self, team):
        import copy
        if team != self._team:
            raise ValueError("a coach reads its own team's frame only")
        return copy.deepcopy(self._snap["truth"])       # a fresh dict per call, as World.truth makes one

    def kicking(self, name):
        return self._kicking[name]


class CoachProgram:
    """The scripted team's program in its platform seat (core 0.5.6): the coach of the level, fed every step's snapshot
    in order (its reaction buffer, CamView's draws), reset where the world resets it (the snapshot's reset count)."""

    def __init__(self, team, level, cam_latency=None):
        self.team = team
        self.coach = make_coach(team, level)
        if cam_latency is not None:
            self.coach.cam_latency = cam_latency
        self.resets = 0

    def decide(self, job):
        snap = job["obs"]
        if snap["resets"] != self.resets:
            self.coach.reset()
            self.resets = snap["resets"]
        w = WorldView(snap, self.team)
        got = self.coach.decide(w)
        cmds = [{"robot": r, "cmd": c} for r, c in got.items() if c is not None]
        f = getattr(self.coach, "info_steps", None)
        return {"commands": cmds, **({"info_steps": f(w.k)} if cmds and f is not None else {})}
