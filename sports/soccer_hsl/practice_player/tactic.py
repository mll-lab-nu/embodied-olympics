"""soccer_hsl's practice player, mode "tactic" (PPTRAIN 11-02): the strong mode's plan (ref_plan.py, the truth
reference's plan on the declared true state) with RoboCup-style team play added and its decision parameters LEARNED by
black-box search in the official world (matches against a league of the current practice player, the scripted levels
and the truth reference; review doc pptrainsoccerhsl). Its own code: it imports none of the sport's modules (only the
practice player's ref_plan.py) and copies no official level's file.

What it adds to the strong plan (each switched and tuned by the parameter set P; DEFAULT = the strong mode exactly):
  lead_s       chase the ball where it will be in lead_s seconds (the true ball velocity), not where it is
  drib         carry the ball: walk through it toward the goal while the lane ahead is free and the goal far; the
               in-walk kick (a shot) near the goal or when an opponent stands in the lane
  wait         an opponent at the ball and this robot goal-side of it: wait on the carrier's lane wait_d before the
               ball, the in-walk kick through the ball when it comes within reach (a tackle)
  press_moving the press on an opponent at the ball does not time out while the ball moves (no game-stuck risk)
  keeper_arc   the goalkeeper on the line from its goal's centre to the ball (keeper_m out), not on a fixed line
  keeper_rush  the goalkeeper steps out to a carrier within rush_x of its goal line, from the goal side
  second       "chase" (both field robots go for the ball, the strong plan) or "cover": while the robot nearest the
               ball (time to reach it) has it, the other waits on the rebound spot ahead of it
  vmax / vlat / wmax   the walking command's caps (the practice world's gait: forward up to 1.0 m/s)
  opp_rep      extra repulsion (m/s at contact) from opponents within opp_rep_r; no_charge 1: never walk on toward an
               opponent within 0.75 m (pushing is a foul) unless pressing the ball
  prio         which robot gets the one act of a call: 0 round robin (the strong mode); 1 the robot whose command is
               stalest, weighted prio_ball for the robot nearest the ball (a kick always first)
  mate_rep     (PPTRAIN-HSL2) extra repulsion (m/s at contact) from team-mates within mate_rep_r, also while carrying
               the ball: a third of the team's falls came from two team-mates running into each other
  yield_m      (PPTRAIN-HSL2) two field robots both going for the ball within yield_m of each other: the one farther
               from the ball (time to reach it) takes the cover spot until they are apart (0: off)
  calm_s       (PPTRAIN-HSL2) for calm_s after a robot is up again (a get-up, a return from a removal) its walk is
               capped at calm_v m/s and calm_w rad/s: the platform's walking skill takes a robot over from the
               get-up for its first seconds, and full-rate turns then were another third of the falls (0: off)
PPTRAIN-HSL3 (mode tactic3; every one off by default, so tactic and tactic2 play exactly as before):
  mate_nc      explicit yielding: a robot never walks on toward a team-mate within mate_nc_r that has the right of way
               (the team-mates ranked by time to the ball; the goalkeeper first in its own penalty area)
  mate_lead_s  the team-mates' repulsion and yielding use where they will be in mate_lead_s seconds (their velocity)
  charge_r     the no_charge radius (m; 0.75 before)
  opp_side     going round the ball: on the side away from the opponent nearest the ball (else: the nearer side)
  shield       carrying the ball with an opponent within shield_r of it: carry it turned away from that opponent by
               up to shield_a rad
  aim_k        the kick's own aim (the kick command's `aim`, at most aim_tol rad) corrects the heading error: the robot
               kicks once it is lined up on the kick line with the heading within aim_tol (else yaw_tol)
  aim_y        the shot's aim: this far from the goal's centre, the corner farther from the opponents (0.8 before)
  pass_on      a pass instead of a shot or a long kick when the lane to the goal is blocked (an opponent within
               pass_lane_w of it, nearer than pass_lane_m) and a field team-mate is pass_ahead_m nearer to the goal,
               free (no opponent within pass_free_m) and its lane clear; ball speed pass_k m/s per m (0.5-3.5 m/s)
  def_back     an opponent at the ball before any of ours: the field robot second nearest to the ball goes goal-side of
               it, def_d from the ball on the line to its own goal
  keeper_lead_s the goalkeeper places itself on where a ball rolling toward its goal will be in keeper_lead_s seconds
  nc_all       no_charge also while pressing the ball and carrying it (most of the pushing fouls: walking on into an
               opponent in contact while at the ball)
  back_v       in contact range (back_r) of an opponent: step away from it at back_v m/s (the pushing rule judges who
               moves toward whom during a contact)
  fk_hurry     their free kick: no calm_s cap (a robot inside the avoidance region has 5 s to leave it)
  post_r       (PPTRAIN-HSL3 11-03) keep the field robots off their own goal frame: repelled from its posts within post_r
               and never sent behind its goal line within the goal's width + 0.3 m (a steady robot walking into a post
               for 5 s is removed for leaving the field: 0.89 per team per full match on tactic2, all at its own goal)
  drib_skill   carry the ball with the learned dribble skill (the `dribble` command, ball speed drib_sv m/s toward the
               carry direction) instead of walking through it
numpy only, deterministic.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

import ref_plan as RP

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT = dict(vmax=0.8, vlat=0.4, wmax=1.0, shoot_m=7.5, power_far=0.6, lead_s=0.0,
               drib=0, drib_goal_m=3.0, drib_block_m=1.5, drib_block_w=0.6, drib_lat=0.22, drib_through=0.8,
               drib_v=0.0,
               wait=0, wait_d=0.55, wait_reach=0.6, wait_v=0.15,
               press_moving=0, press_s=4.0, rest_s=3.0,
               keeper_arc=0, keeper_m=1.0, keeper_rush=0, rush_x=4.0, rush_opp_m=0.8,
               second="chase", switch_s=0.5, cover_ahead=1.6, cover_side=1.0,
               stage_m=0.8, window_m=0.15, approach_v=0.5, yaw_tol=0.15, lat_tol=0.05, opp_press_m=0.7,
               prio=0, prio_ball=2.0, opp_rep=0.0, opp_rep_r=0.85, no_charge=0,
               mate_rep=0.0, mate_rep_r=1.0, yield_m=0.0, calm_s=0.0, calm_v=0.3, calm_w=0.4,
               mate_nc=0, mate_nc_r=0.8, mate_lead_s=0.0, charge_r=0.75, opp_side=0, shield=0, shield_r=1.0,
               shield_a=0.5, aim_k=0, aim_tol=0.4, aim_y=0.8, pass_on=0, pass_lane_w=0.6, pass_lane_m=2.5,
               pass_ahead_m=1.0, pass_free_m=1.2, pass_max_m=5.0, pass_k=0.6, def_back=0, def_d=1.2,
               keeper_lead_s=0.0, nc_all=0, back_v=0.0, back_r=0.6, fk_hurry=0, drib_skill=0, drib_sv=1.0, post_r=0.0)


def load_params(name="tactic.json"):
    """The learned parameter set shipped with the practice player (practice_player/tactic.json), else DEFAULT."""
    p = os.path.join(HERE, name)
    P = dict(DEFAULT)
    if os.path.isfile(p):
        with open(p) as f:
            P.update(json.load(f).get("params", {}))
    return P


def _tgo(p, yaw, tgt, others, P, face=None, vmax=None, avoid=None, opps=(), mates=(), yield_to=(), keeper=False):
    """ref_plan.cp_go with the parameter set's caps: walk to tgt (team frame), repelled by the other robots."""
    HALF_L, HALF_W = RP.HALF_L, RP.HALF_W
    vmax = vmax or P["vmax"]
    own = np.array([-HALF_L, 0.0])
    tgt = np.array([np.clip(tgt[0], -(HALF_L + 0.4), HALF_L + 0.4), np.clip(tgt[1], -(HALF_W + 0.4), HALF_W + 0.4)])
    if avoid is not None:
        c, rad, gk = avoid
        u = tgt - c
        dd = float(np.hypot(*u))
        if dd < rad + 0.35:
            u = u / dd if dd > 1e-6 else (own - c) / max(np.hypot(*(own - c)), 1e-6)
            tgt = c + (rad + 0.5) * u
        if gk and tgt[0] > RP.PEN_AREA_L_X() - 0.5 and abs(tgt[1]) < RP.PEN_AREA_W / 2 + 0.5:
            tgt[0] = RP.PEN_AREA_L_X() - 0.6
    if P.get("post_r", 0) > 0 and not keeper:          # own goal frame: not behind the goal line near the goal
        if tgt[0] < -HALF_L + 0.3 and abs(tgt[1]) < RP.GOAL_W / 2 + 0.3:
            tgt = np.array([-HALF_L + 0.3, tgt[1]])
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
    if avoid is not None:
        rel = p - avoid[0]
        dd = float(np.hypot(*rel))
        if 1e-6 < dd < avoid[1] + 0.6:
            v += 2.5 * (avoid[1] + 0.6 - dd) * rel / dd
        if avoid[2] and p[0] > RP.PEN_AREA_L_X() - 0.5 and abs(p[1]) < RP.PEN_AREA_W / 2 + 0.5:
            v[0] -= 1.5
    if P.get("post_r", 0) > 0 and not keeper:          # the own goalposts (and the net behind the line)
        for py in (RP.GOAL_W / 2, -RP.GOAL_W / 2):
            rel = p - np.array([-HALF_L, py])
            dd = float(np.hypot(*rel))
            if 1e-6 < dd < P["post_r"]:
                v += 1.5 * (P["post_r"] - dd) / P["post_r"] * rel / dd
        if p[0] < -HALF_L + 0.2 and abs(p[1]) < RP.GOAL_W / 2 + 0.2:
            v[0] += 0.5
    if P.get("mate_rep", 0) > 0:
        for o in mates:
            rel = p - o
            dd = float(np.hypot(*rel))
            if 1e-6 < dd < P["mate_rep_r"]:
                v += P["mate_rep"] * (P["mate_rep_r"] - dd) / P["mate_rep_r"] * rel / dd
    if P["opp_rep"] > 0:
        for o in opps:
            rel = p - o
            dd = float(np.hypot(*rel))
            if 1e-6 < dd < P["opp_rep_r"]:
                v += P["opp_rep"] * (P["opp_rep_r"] - dd) / P["opp_rep_r"] * rel / dd
    if P.get("back_v", 0) > 0:                          # step away from an opponent in contact range
        for o in opps:
            rel = p - o
            dd = float(np.hypot(*rel))
            if 1e-6 < dd < P["back_r"]:
                v += P["back_v"] * rel / dd
    sp = float(np.hypot(*v))
    if sp > vmax:
        v *= vmax / sp
    if P["no_charge"]:
        for o in opps:
            rel = o - p
            dd = float(np.hypot(*rel))
            if 1e-6 < dd < P.get("charge_r", 0.75):
                n = rel / dd
                toward = float(np.dot(v, n))
                if toward > 0:
                    v = v - toward * n
    if P.get("mate_nc"):                                # yield: never walk on toward a team-mate with the right of way
        for o in yield_to:
            rel = o - p
            dd = float(np.hypot(*rel))
            if 1e-6 < dd < P["mate_nc_r"]:
                n = rel / dd
                toward = float(np.dot(v, n))
                if toward > 0:
                    v = v - toward * n
    c, s = math.cos(yaw), math.sin(yaw)
    vx, vy = c * v[0] + s * v[1], -s * v[0] + c * v[1]
    err = float(RP.wrap(face - yaw))
    if abs(err) > 0.9:
        vx *= RP.CP_TURN_TRANS
        vy *= RP.CP_TURN_TRANS
    vx = float(np.clip(vx, -0.5 * vmax, vmax))
    vy = float(np.clip(vy, -P["vlat"], P["vlat"]))
    wz = float(np.clip(1.8 * err, -P["wmax"], P["wmax"]))
    if abs(vx) < 0.04 and abs(vy) < 0.04 and abs(wz) < 0.06:
        return dict(type="stand")
    return dict(type="walk", v=RP.walk_api([vx, vy, wz]))


tgo = _tgo


def step_kick(p, yaw, ball, u, left, lat, ry, foot_s, power, P, speed=None):
    err_y = float(RP.wrap(math.atan2(u[1], u[0]) - yaw))
    c, s_ = math.cos(yaw), math.sin(yaw)
    vy = float(np.clip(1.5 * (ry - lat) * float(-s_ * left[0] + c * left[1]), -P["vlat"], P["vlat"]))
    cmd = dict(type="kick", style="step", power=power,
               v=[round(min(P["vmax"], P["approach_v"]), 3), round(vy, 3),
                  round(float(np.clip(1.8 * err_y, -P["wmax"], P["wmax"])), 3)])
    if foot_s != "right":
        cmd["foot"] = foot_s
    if P.get("aim_k") and abs(err_y) > 1e-3:              # the kick's own aim takes the heading error
        cmd["aim"] = round(float(np.clip(err_y, -min(P["aim_tol"], 0.6), min(P["aim_tol"], 0.6))), 3)
    if speed is not None:                                 # a pass: its launch speed
        cmd["speed"] = round(float(speed), 2)
    return cmd


def tp_plan(me, ball, others, opps, role, ref, P):
    """The plan of one robot (team frame): roles striker, keeper, keeper_arc, support, cover, idle."""
    HALF_L = RP.HALF_L
    p, yaw = np.array([me["pose"]["x"], me["pose"]["y"]]), float(me["pose"]["yaw"])

    def tgo(*a, **k):                                   # the team-mates' repulsion (mate_rep) on every walk
        return _tgo(*a, mates=ref.get("mates_pred", others), yield_to=ref.get("yield_to", ()),
                    keeper=role.startswith("keeper"), **k)
    bv = np.asarray(ref.get("bv", (0.0, 0.0)), float)
    kb = ball                                           # keeper_lead_s: where a ball rolling at its goal will be
    if P.get("keeper_lead_s", 0) > 0 and bv[0] < -0.2:
        kb = ball + P["keeper_lead_s"] * bv
        kb = np.array([max(float(kb[0]), -HALF_L + 0.2), float(np.clip(kb[1], -RP.HALF_W, RP.HALF_W))])
    goal, own = np.array([HALF_L, 0.0]), np.array([-HALF_L, 0.0])
    avoid = ref.get("avoid")
    face_ball = math.atan2(ball[1] - p[1], ball[0] - p[0])
    allo = list(others) + list(opps)
    if role == "idle":
        return dict(type="stand")
    if role == "keeper":
        y = float(np.clip(0.45 * kb[1], -RP.GOAL_W / 2 + 0.3, RP.GOAL_W / 2 - 0.3))
        return tgo(p, yaw, np.array([-HALF_L + P["keeper_m"], y]), allo, P, face=face_ball, avoid=avoid, opps=opps)
    if role == "keeper_arc":
        u0 = kb - own
        n0 = float(np.hypot(*u0))
        u0 = u0 / n0 if n0 > 1e-6 else np.array([1.0, 0.0])
        tgt = own + min(P["keeper_m"], 0.35 * n0) * u0
        tgt[0] = max(tgt[0], -HALF_L + 0.35)
        tgt[1] = float(np.clip(tgt[1], -RP.GOAL_W / 2 + 0.25, RP.GOAL_W / 2 - 0.25))
        return tgo(p, yaw, tgt, allo, P, face=face_ball, avoid=avoid, opps=opps)
    if role == "support":
        tgt = own + 0.42 * (ball - own)
        tgt[0] = min(tgt[0], -0.6)
        return tgo(p, yaw, tgt, allo, P, face=face_ball, avoid=avoid, opps=opps)
    if role == "defend":                                # goal-side of the opponent at the ball
        w_ = own - ball
        w_ = w_ / max(float(np.hypot(*w_)), 1e-6)
        return tgo(p, yaw, ball + P["def_d"] * w_, allo, P, face=face_ball, avoid=avoid, opps=opps)
    if role == "cover":
        g0 = goal - ball
        g0 = g0 / max(float(np.hypot(*g0)), 1e-6)
        sd = np.array([-g0[1], g0[0]])
        if float(np.dot(sd, -ball)) < 0:
            sd = -sd
        return tgo(p, yaw, ball + P["cover_ahead"] * g0 + P["cover_side"] * sd, allo, P, face=face_ball, avoid=avoid, opps=opps)
    aim = goal.copy()
    gd = float(np.hypot(*(goal - ball)))
    if gd < P["shoot_m"]:                                # a shot at the corner farther from the opponents
        best, gap = goal.copy(), -1.0
        ay = P.get("aim_y", RP.CP_SHOT_AIM_Y)
        for y in (ay, -ay):
            c = np.array([HALF_L, y])
            v = c - ball
            n = float(np.hypot(*v))
            d = min([abs(float(np.cross(v / n, o - ball))) for o in opps if 0 < float(np.dot(o - ball, v)) < n * n]
                    or [9.0])
            if d > gap:
                best, gap = c, d
        aim = best
    pass_v = None
    if P.get("pass_on") and not ref.get("kickoff_touch") and avoid is None and ref.get("pass_mates"):
        ua = aim - ball
        na = max(float(np.hypot(*ua)), 1e-6)
        ua = ua / na

        def lane_blocked(d_, n_, w_, m_):
            for o in opps:
                q = o - ball
                al, ac = float(q @ d_), abs(float(q[0] * d_[1] - q[1] * d_[0]))
                if 0.0 < al < min(m_, n_) and ac < w_:
                    return True
            return False
        if lane_blocked(ua, na, P["pass_lane_w"], P["pass_lane_m"]):
            best_m, best_g = None, 1e9
            for q in ref["pass_mates"]:
                dq = q - ball
                nq = float(np.hypot(*dq))
                gq = float(np.hypot(*(goal - q)))
                if not (1.0 < nq < P["pass_max_m"]) or gq > gd - P["pass_ahead_m"]:
                    continue
                if min([float(np.hypot(*(o - q))) for o in opps] or [9.0]) < P["pass_free_m"]:
                    continue
                if lane_blocked(dq / nq, nq, 0.5, nq):
                    continue
                if gq < best_g:
                    best_m, best_g = q, gq
            if best_m is not None:
                gm = (goal - best_m) / max(float(np.hypot(*(goal - best_m))), 1e-6)
                aim = best_m + 0.3 * gm
                pass_v = float(np.clip(0.5 + P["pass_k"] * float(np.hypot(*(aim - ball))), 0.5, 3.5))
    u = aim - ball
    u /= max(np.hypot(*u), 1e-6)
    left = np.array([-u[1], u[0]])
    rel = p - ball
    behind, lat = float(np.dot(rel, u)), float(np.dot(rel, left))
    face = math.atan2(u[1], u[0])
    if avoid is not None:                                # their free kick: wait outside the region
        return tgo(p, yaw, ball + (avoid[1] + 0.5) * (own - ball) / max(np.hypot(*(own - ball)), 1e-6), allo, P,
                   face=face_ball, avoid=avoid)
    opp_d = min([float(np.hypot(*(o - ball))) for o in opps] or [9.0])
    if ref.get("rest"):                                  # back off out of the stuck radius, on the line
        return tgo(p, yaw, ball - RP.CP_UNSTICK["back_m"] * u, allo, P, face=face)
    my_d = float(np.hypot(*rel))
    o_side = None                                       # opp_side: the side away from the opponent nearest the ball
    if P.get("opp_side") and opps:
        on = min(opps, key=lambda o: float(np.hypot(*(o - ball))))
        if float(np.hypot(*(on - ball))) < 2.0:
            o_side = -1.0 if float(np.dot(on - ball, left)) >= 0 else 1.0
    foot_s, ry = ("right", RP.CP_STEP["line_m"]) if lat >= 0 else ("left", -RP.CP_STEP["line_m"])
    if P["wait"] and not ref.get("kickoff_touch"):
        # an opponent at the ball, this robot goal-side of it: wait on the carrier's lane, tackle when it comes
        if opp_d < 0.8 and my_d < 1.6 and behind < -0.25 and my_d >= P["wait_reach"]:
            w_ = own - ball
            w_ = w_ / max(float(np.hypot(*w_)), 1e-6)
            return tgo(p, yaw, ball + P["wait_d"] * w_, allo, P, face=face_ball)
        if opp_d < 0.8 and my_d < P["wait_reach"] and behind < -0.25:
            err_y = float(RP.wrap(face - yaw))
            if abs(err_y) < 0.5:
                cmd = dict(type="kick", style="step", power=1.0,
                           v=[round(min(P["vmax"], P["wait_v"]), 3), 0.0,
                              round(float(np.clip(1.8 * err_y, -P["wmax"], P["wmax"])), 3)])
                if lat < 0:
                    cmd["foot"] = "left"
                return cmd
            return tgo(p, yaw, ball - 0.5 * u, allo, P, face=face)
    if opp_d < P["opp_press_m"] and my_d < 1.4 and behind < -0.2:
        ref["_act"] = "press"
        return tgo(p, yaw, ball - 0.2 * u, allo, P, face=face, opps=opps if P.get("nc_all") else ())
    if P["drib"] and not ref.get("kickoff_touch"):
        ug = (goal - ball) / max(gd, 1e-6)
        blocked = False
        for o in opps:
            q = o - ball
            along_, across_ = float(q @ ug), abs(float(q[0] * ug[1] - q[1] * ug[0]))
            if 0.0 < along_ < P["drib_block_m"] and across_ < P["drib_block_w"]:
                blocked = True
        if gd > P["drib_goal_m"] and not blocked:        # carry: behind the ball on the line, then walk through it
            ug_l = np.array([-ug[1], ug[0]])
            b2, l2 = float(np.dot(rel, ug)), float(np.dot(rel, ug_l))
            fg = math.atan2(ug[1], ug[0])
            if P.get("shield") and opps:                # shield: carry turned away from the opponent nearest the ball
                on = min(opps, key=lambda o: float(np.hypot(*(o - ball))))
                do = float(np.hypot(*(on - ball)))
                if do < P["shield_r"]:
                    so = 1.0 if float(np.dot(on - ball, ug_l)) >= 0 else -1.0
                    a_ = -so * P["shield_a"] * (1.0 - do / P["shield_r"])
                    ca, sa = math.cos(a_), math.sin(a_)
                    ug = np.array([ca * ug[0] - sa * ug[1], sa * ug[0] + ca * ug[1]])
                    ug_l = np.array([-ug[1], ug[0]])
                    b2, l2 = float(np.dot(rel, ug)), float(np.dot(rel, ug_l))
                    fg = math.atan2(ug[1], ug[0])
            if b2 > -0.15:
                side = 1.0 if l2 >= 0 else -1.0
                if o_side is not None:
                    side = o_side
                tgt = ball - RP.CP_UNSTICK["round_m"] * ug + side * RP.CP_UNSTICK["round_m"] * ug_l
                return tgo(p, yaw, tgt, allo, P, face=fg if np.hypot(*(p - tgt)) < 0.8 else None, opps=opps)
            if abs(l2) > P["drib_lat"] or b2 < -1.0:
                return tgo(p, yaw, ball - 0.45 * ug, allo, P, face=fg, opps=opps)
            if P.get("drib_skill"):                     # the learned dribble: the ball's velocity in the robot's frame
                c_, s_ = math.cos(yaw), math.sin(yaw)
                sv = float(P["drib_sv"])
                return dict(type="dribble", v=[round(sv * (c_ * ug[0] + s_ * ug[1]), 3),
                                               round(sv * (-s_ * ug[0] + c_ * ug[1]), 3)])
            return tgo(p, yaw, ball + P["drib_through"] * ug, [], P, face=fg, vmax=P["drib_v"] or None,
                       opps=opps if P.get("nc_all") else ())
    Ps = ball - P["stage_m"] * u + ry * left
    err_y = float(RP.wrap(face - yaw))
    ytol = P["aim_tol"] if P.get("aim_k") else P["yaw_tol"]
    if -P["stage_m"] - P["window_m"] < behind < -0.35 and abs(lat - ry) < P["lat_tol"] and abs(err_y) < ytol:
        power = 1.0 if gd < P["shoot_m"] else P["power_far"]
        if ref.get("kickoff_touch"):
            power = 0.0
        return step_kick(p, yaw, ball, u, left, lat, ry, foot_s, power, P,
                         speed=pass_v if pass_v is not None and not ref.get("kickoff_touch") else None)
    if behind > -0.2:                                    # not behind the ball: go round it
        side = 1.0 if lat >= 0 else -1.0
        if o_side is not None:
            side = o_side
        tgt = ball - RP.CP_UNSTICK["round_m"] * u + side * RP.CP_UNSTICK["round_m"] * left
        return tgo(p, yaw, tgt, allo, P, face=face if np.hypot(*(p - tgt)) < 0.8 else None, opps=opps)
    return tgo(p, yaw, Ps, allo, P, face=face, vmax=min(P["vmax"], 0.3) if np.hypot(*(Ps - p)) < 0.3 else None, opps=opps)


class TacticMixin:
    """decide(): in open play tp_plan with the parameter set self.P; every other state: the camera reference's own.
    act(): the camera reference's act (one act per call) with the robot chosen by P["prio"]."""

    def act(self, view):
        if not self.P.get("prio"):
            return super().act(view)
        now = self.localize(view["state"])
        if now.get("stoppages") != self.unit:
            self.unit = now.get("stoppages")
            self.ball = self.own = None
            self.unit_t = float(now.get("t_sim", 0.0))
        self.perceive(view.get("observation") or {}, now)
        want = self.decide(now)
        rs = now["robots"]
        todo = [r for r, cmd in want.items() if cmd["type"] == "kick" or cmd != self.last_cmd.get(r)
                or rs[r]["command"].get("type") != cmd["type"]]
        if not todo:
            return None
        k = int(now.get("step") or 0)
        sent = self.__dict__.setdefault("tp_sent", {})
        b = np.array(self.ball[0], float) if self.ball is not None else None
        near = min(todo, key=lambda r: float(np.hypot(rs[r]["pose"]["x"] - b[0], rs[r]["pose"]["y"] - b[1]))) \
            if b is not None else None

        def score(r):
            if want[r]["type"] == "kick" or want[r]["type"] != rs[r]["command"].get("type"):
                return 1e9
            return (k - sent.get(r, -10 ** 6)) * (self.P["prio_ball"] if r == near else 1.0)
        r = max(todo, key=lambda x: (score(x), -self.robots.index(x)))
        sent[r] = k
        self.last_cmd[r] = want[r]
        body = {**want[r], "entity": r}
        self.stats["acts"] += 1
        self.stats["kicks"] += int(body.get("type") == "kick")
        return body

    def ttb(self, st, ball):
        p, yaw = np.array([st["pose"]["x"], st["pose"]["y"]]), float(st["pose"]["yaw"])
        e = ball - p
        t = float(np.hypot(*e)) / self.P["vmax"] + abs(float(RP.wrap(math.atan2(e[1], e[0]) - yaw))) / self.P["wmax"]
        g = np.array([RP.HALF_L, 0.0]) - ball
        g = g / max(float(np.hypot(*g)), 1e-6)
        if float(np.dot(p - ball, g)) > -0.2:
            t += 1.5 / self.P["vmax"]
        return t

    def decide(self, now):
        P = self.P
        ref = now["referee"]
        pk = ref.get("penalty_kick")
        if ref.get("state") != "play" or ref.get("shootout") or (pk and not pk.get("striker_touched")) \
                or self.ball is None:
            return super().decide(now)
        rs = now["robots"]
        mine = {r: np.array([rs[r]["pose"]["x"], rs[r]["pose"]["y"]]) for r in self.robots}
        ball = np.array(self.ball[0], float)
        bv = np.asarray(getattr(self, "ball_v", np.zeros(2)), float)
        if P["lead_s"] > 0 and float(np.hypot(*bv)) > 0.3:
            ball = ball + P["lead_s"] * bv
            ball = np.array([np.clip(ball[0], -RP.HALF_L, RP.HALF_L), np.clip(ball[1], -RP.HALF_W, RP.HALF_W)])
        opps = [o for (o, t) in self.opps if now["t_sim"] - t < 1.0]
        k = int(now.get("step") or 0)
        press = self.__dict__.setdefault("cp_press", {})
        press_b = self.__dict__.setdefault("cp_press_b", {})
        rest = self.__dict__.setdefault("cp_rest", {})
        ko, fk = ref.get("kickoff"), ref.get("free_kick")
        their_ko = bool(ko and not ko.get("ball_in_play") and not ko.get("ours"))
        avoid = (np.array(ball, float), RP.CENTER_R, fk.get("kind") == "goal_kick") \
            if fk and not fk.get("ball_in_play") and not fk.get("ours") else None
        kickoff_touch = bool(ko and ko.get("ours") and float(np.hypot(*ball)) < RP.CENTER_R + 0.2)
        avail = [r for r in self.robots if not rs[r]["fallen"] and not rs[r]["penalized"]]
        dist = {r: float(np.hypot(*(mine[r] - ball))) for r in avail}
        roles = {r: "idle" for r in self.robots}
        gk = RP.KEEPER if RP.KEEPER in avail and RP.N_TEAM >= 3 else None
        field = [r for r in avail if r != gk]
        if gk is not None:
            roles[gk] = "keeper_arc" if P["keeper_arc"] else "keeper"
            if RP.in_own_area(ball) and all(dist[gk] <= dist[r] for r in field) and not their_ko and \
                    float(mine[gk][0]) < float(ball[0]) - RP.CP_UNSTICK["keeper_goal_side_m"]:
                roles[gk] = "striker"
            if P["keeper_rush"] and not their_ko and float(ball[0]) < -RP.HALF_L + P["rush_x"]:
                od = [float(np.hypot(*(o - ball))) for o in opps]
                if od and min(od) < P["rush_opp_m"] and float(mine[gk][0]) < float(ball[0]) - 0.2:
                    roles[gk] = "striker"
        for r in field:                                  # every field robot goes for the ball
            roles[r] = "support" if their_ko else "striker"
        if P["second"] == "cover" and len(field) >= 2 and not their_ko:
            t = {r: self.ttb(rs[r], ball) for r in field}
            s = self.__dict__.get("tp_striker") if self.__dict__.get("tp_striker") in field else None
            best = min(field, key=lambda r: (t[r], r))
            if s is None or t[best] + P["switch_s"] < t[s]:
                s = best
            self.tp_striker = s
            d_s = dist[s]
            d_op = min([float(np.hypot(*(o - ball))) for o in opps] or [9.0])
            if d_s < 0.8 and d_s + 0.3 < d_op:
                for r in field:
                    if r != s:
                        roles[r] = "cover"
        if P.get("yield_m", 0) > 0 and len(field) >= 2 and not their_ko:
            st_ = [r for r in field if roles[r] == "striker"]
            if len(st_) >= 2:
                a_, b_ = sorted(st_, key=lambda r: (self.ttb(rs[r], ball), r))[:2]
                if float(np.hypot(*(mine[a_] - mine[b_]))) < P["yield_m"]:
                    roles[b_] = "cover"
        if P.get("def_back") and len(field) >= 2 and not their_ko:
            d_op = min([float(np.hypot(*(o - ball))) for o in opps] or [9.0])
            byd = sorted(field, key=lambda r: (dist[r], r))
            if d_op + 0.3 < dist[byd[0]] and roles[byd[1]] in ("striker", "cover"):
                roles[byd[1]] = "defend"
        vel = self.__dict__.setdefault("tp_vel", {})       # mate_lead_s: the team-mates' velocities (true positions)
        prev = self.__dict__.setdefault("tp_prev", {})
        tn = float(now.get("t_sim", 0.0))
        for r in self.robots:
            q0 = prev.get(r)
            if q0 is not None and 0 < tn - q0[1] < 1.0:
                v_ = (mine[r] - q0[0]) / (tn - q0[1])
                vel[r] = v_ if float(np.hypot(*v_)) < 3.0 else np.zeros(2)
            else:
                vel[r] = np.zeros(2)
            prev[r] = (mine[r].copy(), tn)
        rank = []                                        # mate_nc: the right of way (keeper in its area, time to ball)
        if P.get("mate_nc"):
            rank = sorted(avail, key=lambda r: (0 if (r == gk and RP.in_own_area(mine[r])) else 1,
                                                self.ttb(rs[r], ball), r))
        up = self.__dict__.setdefault("tp_up", {})          # calm_s: the step each robot was up again
        down = self.__dict__.setdefault("tp_down", {})
        for r in self.robots:
            d_ = bool(rs[r]["fallen"] or rs[r]["penalized"])
            if down.get(r) and not d_:
                up[r] = k
            down[r] = d_
        out = {}
        for r in self.robots:
            st = rs[r]
            if st["fallen"] or st["penalized"] or st["command"]["type"] == "kick":
                continue
            role = roles[r]
            if ko and not ko.get("ball_in_play") and (not ko.get("ours") or role != "striker"):
                role = "idle"
            others = [mine[o] for o in self.robots if o != r and o in avail]
            rr = dict(avoid=avoid, kickoff_touch=kickoff_touch, rest=k < rest.get(r, -1), bv=bv)
            if P.get("mate_lead_s", 0) > 0:
                rr["mates_pred"] = [mine[o] + P["mate_lead_s"] * vel[o] for o in self.robots if o != r and o in avail]
            if rank and r in rank:
                rr["yield_to"] = [mine[o] + P.get("mate_lead_s", 0) * vel[o] for o in rank[:rank.index(r)]]
            if P.get("pass_on"):
                rr["pass_mates"] = [mine[o] for o in field if o != r]
            cmd = tp_plan(st, ball, others, opps, role, rr, P)
            if rr.get("_act") == "press":                # at most press_s pressing (a moving ball restarts it)
                if P["press_moving"] and press.get(r) is not None and press_b.get(r) is not None and \
                        float(np.hypot(*(ball - press_b[r]))) > 0.3:
                    press[r], press_b[r] = k, ball.copy()
                if press.get(r) is None:
                    press[r], press_b[r] = k, ball.copy()
                elif (k - press[r]) * 0.02 > P["press_s"]:
                    rest[r] = k + int(round(P["rest_s"] / 0.02))
                    press[r] = None
            else:
                press[r] = None
            if P.get("calm_s", 0) > 0 and cmd.get("type") == "walk" and k - up.get(r, -10 ** 9) < P["calm_s"] / 0.02 \
                    and not (P.get("fk_hurry") and avoid is not None):
                c_ = RP.walk_api([P["calm_v"], P["calm_v"], P["calm_w"]])
                cmd = dict(cmd, v=[float(np.clip(x, -c, c)) for x, c in zip(cmd["v"], c_)])
            out[r] = cmd
        return out
