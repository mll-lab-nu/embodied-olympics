"""court_gpu: the beach volleyball match's court on the GPU: the four robots of a match in one world, batched with
the official twin of the G1 (bodies/gpu/twin.py), the net and the sand, the match's ball (ball_gpu.py) and the
referee's rules as events. An optional Engineer tool: the twin alone (g1_twin.xml) is your robot without the court.

Run it with the kit's Python (/opt/train/bin/python):

    import sys; sys.path[:0] = ["/opt/ro/lib", "/opt/robot/lib"]
    import court_gpu as CG                          # torch first (the kit's import-order rule); the numbers from
                                                    # /opt/ro/g1_court.json
    tw = CG.CourtTwin("/opt/ro/g1_court_twin.xml", "/opt/ro/g1_chain.json", num_envs=2048)
    tw.next_rally()                                 # every world: the robots at their places of a service, the ball
                                                    # on the server's left palm, the whistle
    st = tw.step(rows, kp=kp, kd=kd)                # rows (num_envs, 4, 29): one 10 ms control step of the four robots
    tw.ev                                           # this control step's events (StepEvents: touches, net, crossing,
                                                    # landing, ...) in time order
    tw.point_now, tw.winner, tw.rule                # the rallies decided in this step: the winning half, the rule
    tw.launch(ids, p, v, to_side=-1, at_step=k)     # a ball played over to the half to_side (practice: no service)

What runs as in the match, per world (world frame: the net is the plane x = 0, team 0 = robots 0, 1 starts on x < 0):
  * the robots: the match's world without its looks (world.scene_xml: the sand, the net's collision box, the four G1s
    r0_..r3_ with the contact bits of robot.contact_bits: each touches the other three, the sand and the net), every
    robot under the match's execution chain (g1_chain.json, the same for the four);
  * the ball: ball_gpu.BallPhysics (after every 2 ms physics step: two 1 ms ball steps of world.World.ball_step: its
    flight in the wind, the palms, the bodies and the net by the impulse law, the reaction on the robot);
  * the robots' net touches (MuJoCo Warp's contacts of a robot geom with the net, world.World.net_touches) and their
    contacts with each other (plugin.Volley.robot_contacts: a contact of two robots of the two sides, after the
    control step's last physics step);
  * the referee (referee.py, every rule of a rally: the service, the toss, the three hits, the double contact, the
    catch, the block, reaching over, hindering, the net, the crossing space, under the net, the antenna, landing in or
    out, the service clock and the rally cap) as one Warp kernel, a thread per world, over the control step's events in
    the match's order, at the end of the control step (as plugin.Volley.step: the clocks first);
  * the score and the service order (plugin.Volley.end_rally, resume, setup: one set to 15 with 2 ahead, capped at
    16, the service in turns of 2 points, the halves switched every 5 points) and the falls (D11: fallen and upright
    as world.World.fallen / upright, a robot not up within 3 s of its fall stood up where it lies, plugin.Volley.falls).

What is not the match (parity: tests/test_gpu_kit.py):
  * float32 and MuJoCo Warp for the robots; the referee's times in float64;
  * the order of contacts within one physics step (two robots of the two sides touching the net, or two bumps, in
    the same 2 ms) is by robot index here, MuJoCo's contact order in the match;
  * no cameras (the match's players see the ball and the other robots only in their head cameras), no planner of the
    scripted pair, no power audit (it is recorded, not ruled).

Coordinate mirror: mirror(x) turns a point or velocity to the other half's frame (180 degrees about z, as the
match's court is symmetric about it); mirror_snapshot(snap) turns a whole world round and swaps the teams' slots
(robots 0, 1 <-> 2, 3), so a world seen by the side on x > 0 is a world of the side on x < 0.
Cross-world state transfer: snapshot(ids) -> a dict of the worlds' whole state (robots, chain, ball, rally, score;
times relative to each world's clock); restore(ids, snap) writes it into other worlds (any count: snap rows are taken
in order, repeated if fewer); launch(..., at_step=k) starts a ball in flight in a world at the beginning of its
control step k (e.g. another world's hit, mirrored, at the time it reaches this world's net).
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, "/opt/robot/lib", os.path.abspath(os.path.join(HERE, "..", "..", ".."))):
    # the seat: court_gpu.py / ball_gpu.py in /opt/ro/lib, bodies.gpu in /opt/robot/lib; a checkout: seat/, the
    # repository root (no match code: the numbers of court.py and referee.py are in g1_court.json)
    if (os.path.isfile(os.path.join(_p, "ball_gpu.py")) or os.path.isdir(os.path.join(_p, "bodies", "gpu"))) \
            and _p not in sys.path:
        sys.path.append(_p)

from bodies.gpu import twin as T  # noqa: E402  (torch, torch._dynamo, then warp / mujoco_warp: keep this first)
from bodies.gpu import chain as CH  # noqa: E402

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

wp.init()


def _facts_path() -> str:
    for d in (HERE, os.path.dirname(HERE)):              # a checkout: seat/; the seat: /opt/ro
        p = os.path.join(d, "g1_court.json")
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("g1_court.json")


FACTS = json.load(open(_facts_path()))
R = FACTS["robots"]                                       # 4
TEAMS = FACTS["teams"]                                    # [[0, 1], [2, 3]]
TEAM_OF = [0 if i in TEAMS[0] else 1 for i in range(R)]
SUB = FACTS["steps"]["physics_per_control"]               # 5 physics steps of 2 ms a control step
BALL_SUB = FACTS["steps"]["ball_per_physics"]             # 2 ball steps of 1 ms a physics step
SB = SUB * BALL_SUB
BALL_DT = FACTS["steps"]["ball_dt"]
NJ = 29                                                   # joints per robot (the chain's order)
ARM = slice(15, 29)
PALM, BODY = 0, 1                                         # touch_part
CO = SimpleNamespace(**{k.upper(): v for k, v in FACTS["court"].items()})             # court.py's numbers
RF = SimpleNamespace(**{k.upper(): v for k, v in FACTS["referee"].items()})           # referee.py's
SERVE, HIT, LAUNCH = 0, 1, 2                              # the rally's last hit: its kind
MIRROR_ROBOT = [TEAMS[1 - TEAM_OF[i]][TEAMS[TEAM_OF[i]].index(i)] for i in range(R)]   # 0 <-> 2, 1 <-> 3

# the referee's outcomes (rule, why), referee.py's texts; 0: none
RULES = (("", ""),
         ("12.4.4", "no service within 5 s of the whistle"),
         ("D6", "the rally lasted too long"),
         ("12.4.3", "the server was not in the service zone"),
         ("12.4.1", "the ball was touched before the service hit"),
         ("14.5", "the service was blocked"),
         ("11.4.1", "touched the ball in the opponent's space before their attack hit"),
         ("9.2.2", "held the ball: one hit's contacts lasted over 0.2 s (caught or carried)"),
         ("12.7.2", "the service touched a player of the serving team"),
         ("9.3.4", "double contact: the same player hit the ball twice in a row"),
         ("9.3.1", "four hits"),
         ("11.3.1", "touched the net"),
         ("11.2", "a robot in the opponent's court hindered their hit"),
         ("8.4.4", "the ball crossed the net outside the crossing space"),
         ("8.4.5", "the ball passed completely under the net"),
         ("8.4.3", "the ball touched an antenna"),
         ("8.3", "the ball landed in"),
         ("8.4.1", "the ball landed out"),
         ("12.4.1", "the tossed ball was not served"),
         ("11.4.1", "touched an opponent robot in the opponent's space"))
RULE = {why: k for k, (_, why) in enumerate(RULES)}

# the rally's state: integer and float columns of CourtTwin.rally_i / rally_f (referee.Rally's fields)
RI = ("server", "serving_side", "tossed", "served", "hits", "owner", "received", "has_last", "last_robot",
      "last_kind", "last_side", "blocked", "attack_done", "active", "winner", "rule")
RF_ = ("whistle_t", "toss_t", "last_t", "last_t0", "end_t")
I = {k: j for j, k in enumerate(RI)}
F = {k: j for j, k in enumerate(RF_)}


def mirror(x: torch.Tensor) -> torch.Tensor:
    """A point or velocity (..., 3) (or (..., 2)) from one half's frame to the other's: 180 degrees about z."""
    return torch.cat([-x[..., :2], x[..., 2:]], -1)


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def tile_chain(c: CH.Chain, n: int = R) -> CH.Chain:
    """The chain of n identical robots r0_..r{n-1}_ side by side (rows of n x 29 joints), prefix-free names."""
    kw = {k: (None if getattr(c, k) is None else np.tile(getattr(c, k), n)) for k in CH.ARRAYS}
    tile = (lambda d: None if d is None else {f: np.tile(v, n) for f, v in d.items()})  # noqa: E731
    return dataclasses.replace(
        c, joints=[f"r{i}_{j}" for i in range(n) for j in c.joints],
        actuators=[f"r{i}_{a}" for i in range(n) for a in c.actuators], agent=list(c.agent) * n,
        gravity_comp=list(c.gravity_comp) * n, envelope=tile(c.envelope), sensing=tile(c.sensing), prefix="", **kw)


def service_places(server: int = 0, half0: int = -1):
    """(x, y, yaw) of the four robots at a service (plugin.Volley.setup; g1_court.json): team 0 on half half0."""
    P, out = FACTS["placement"], []
    st = TEAM_OF[server]
    for i in range(R):
        t = TEAM_OF[i]
        h = half0 if t == 0 else -half0
        yaw = P["yaw_half_minus"] if h < 0 else P["yaw_half_plus"]
        if i == server:
            out.append((h * (CO.HALF_L + P["server_x_beyond_end_line"]), P["server_y"], yaw))
        elif t == st:
            out.append((h * P["mate"][0], P["mate"][1], yaw))
        else:
            out.append((h * P["receivers_x"], P["receivers_y"][TEAMS[t].index(i)], yaw))
    return out


# ---------------------------------------------------------------------------------------------- the events
class StepEvents:
    """One control step's events of every world, in slots of the match's order (cleared at the step's start).
    Physics slots s = 0..SUB-1 (2 ms each), ball slots b = s * BALL_SUB + j (1 ms each, j in time order). Written by
    the court (court_gpu) or the ball (ball_gpu.BallPhysics.after_physics); read by the referee at the step's end:
      t_phys (SUB, N) f64     the world's time at the end of physics step s                        court
      t_ball (SB, N) f64      the time at the end of ball step b                                   court
      net (SUB, N, R)         robot r touched the net (between the antennae) in physics step s     court
      root_xy (SUB, N, R, 2)  where each robot stands (its pelvis) after physics step s            court
      toss (SUB, N), toss_t (SUB, N) f64, toss_robot (SUB, N)   the server's ball left its palm     ball
      touch (SB, N, R)        robot r met the ball (an impulse P > 0) in ball step b               ball
        touch_part (SB, N, R) PALM / BODY of its first contact in that step; touch_at (SB, N, R, 3) the met geom's
        centre (the referee's palm_x, palm_z); touch_vx (SB, N, R) the ball's vx just after it; touch_top the
        ball's top since its contact before
      cross (SB, N), cross_point (SB, N, 3), cross_inside (SB, N)   the ball crossed the net's plane   ball
      under (SB, N), antenna (SB, N)                                 completely under the net; an antenna   ball
      land (SB, N), land_point (SB, N, 2), land_top (SB, N)          the ball touched the sand        ball
    One robot's several contacts in one ball step are one touch with its first contact's fields: the referee takes
    contacts of one robot within 0.08 s as one hit and reads only the first's."""

    FLAGS = ("net", "toss", "touch", "cross", "cross_inside", "under", "antenna", "land")

    def __init__(self, n: int, dev):
        b, f64 = torch.bool, torch.float64
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
        self.t_phys, self.t_ball = z(SUB, n, dt=f64), z(SB, n, dt=f64)
        self.net, self.root_xy = z(SUB, n, R, dt=b), z(SUB, n, R, 2)
        self.toss, self.toss_t, self.toss_robot = z(SUB, n, dt=b), z(SUB, n, dt=f64), z(SUB, n, dt=torch.long)
        self.touch, self.touch_part = z(SB, n, R, dt=b), z(SB, n, R, dt=torch.int32)
        self.touch_at, self.touch_vx, self.touch_top = z(SB, n, R, 3), z(SB, n, R), z(SB, n, R)
        self.cross, self.cross_point, self.cross_inside = z(SB, n, dt=b), z(SB, n, 3), z(SB, n, dt=b)
        self.under, self.antenna = z(SB, n, dt=b), z(SB, n, dt=b)
        self.land, self.land_point, self.land_top = z(SB, n, dt=b), z(SB, n, 2), z(SB, n)

    def clear(self):
        for k in self.FLAGS:
            getattr(self, k).zero_()

    def any_touch(self) -> torch.Tensor:
        """(N, R): each robot met the ball in this control step."""
        return self.touch.any(0)


# ---------------------------------------------------------------------------------------------- the referee
@wp.kernel
def _referee_kernel(ri: wp.array2d(dtype=wp.int32), rf: wp.array2d(dtype=wp.float64),
                    sides: wp.array2d(dtype=wp.int32), t_ball: wp.array2d(dtype=wp.float64),
                    t_end: wp.array(dtype=wp.float64), net: wp.array3d(dtype=wp.bool),
                    toss: wp.array2d(dtype=wp.bool), toss_t: wp.array2d(dtype=wp.float64),
                    root_xy: wp.array3d(dtype=wp.vec2f), touch: wp.array3d(dtype=wp.bool),
                    touch_part: wp.array3d(dtype=wp.int32), touch_at: wp.array3d(dtype=wp.vec3f),
                    touch_vx: wp.array3d(dtype=wp.float32), cross: wp.array2d(dtype=wp.bool),
                    cross_inside: wp.array2d(dtype=wp.bool), under: wp.array2d(dtype=wp.bool),
                    antenna: wp.array2d(dtype=wp.bool), land: wp.array2d(dtype=wp.bool),
                    land_point: wp.array2d(dtype=wp.vec2f), end_xy: wp.array2d(dtype=wp.vec2f),
                    ball_end: wp.array(dtype=wp.vec3f), ball_live: wp.array(dtype=wp.bool),
                    bump_side: wp.array(dtype=wp.int32),
                    n_rob: int, n_sub: int, n_ball: int, half_l: wp.float64, half_w: wp.float64,
                    net_top: wp.float64, near_net: wp.float64, interfere: wp.float64, one_action: wp.float64, hold_s: wp.float64,
                    serve_s: wp.float64, cap_s: wp.float64,
                    point: wp.array(dtype=wp.int32)):
    """referee.decide over one control step of world i (plugin.Volley.step's order): the clocks, then per physics step
    the net touches, the toss, and per ball step the touches (robot order), the crossing or passing under, the
    antenna, the landing; then the robots' contacts. The first decision ends the rally (active = 0)."""
    i = wp.tid()
    point[i] = 0
    if ri[i, 13] == 0:                                        # no rally under way
        return
    server = ri[i, 0]
    serving = ri[i, 1]
    tossed = ri[i, 2]
    served = ri[i, 3]
    hits = ri[i, 4]
    owner = ri[i, 5]
    received = ri[i, 6]
    has_last = ri[i, 7]
    last_robot = ri[i, 8]
    last_kind = ri[i, 9]
    last_side = ri[i, 10]
    blocked = ri[i, 11]
    attack = ri[i, 12]
    whistle = rf[i, 0]
    toss_time = rf[i, 1]
    last_t = rf[i, 2]
    last_t0 = rf[i, 3]
    out = int(0)
    winner = int(0)
    rule = int(0)
    out_t = wp.float64(0.0)
    te = t_end[i]
    # the clocks (referee.serve_clock, rally_clock), on the rally as it was before this step's events
    if served == 0 and te - whistle > serve_s:
        out = 1
        winner = -serving
        rule = 1
        out_t = te
    elif te - whistle > cap_s:
        out = 1
        side0 = owner
        if side0 == 0:
            side0 = serving
        winner = -side0
        rule = 2
        out_t = te
    # 11.2 (plugin.Volley.intruders, read at the step's end): robots of the side other than `side` past the net's
    # plane on side's half within INTERFERE_M of the ball (horizontally)
    near_m = int(0)                                           # intruders into the half -1
    near_p = int(0)                                           # into the half +1
    bx = wp.float64(ball_end[i][0])
    by = wp.float64(ball_end[i][1])
    zero = wp.float64(0.0)
    for j in range(n_rob):
        sj = sides[i, j]
        x = wp.float64(end_xy[i, j][0])
        y = wp.float64(end_xy[i, j][1])
        if x * wp.float64(sj) < zero and wp.sqrt((x - bx) * (x - bx) + (y - by) * (y - by)) < interfere:
            if sj > 0:
                near_m = 1
            else:
                near_p = 1
    for s in range(n_sub):
        if out == 0 and served == 1:                          # referee.net_touch (11.3.1)
            for r in range(n_rob):
                if out == 0 and net[s, i, r]:
                    out = 1
                    winner = -sides[i, r]
                    rule = 11
                    out_t = t_ball[s * n_ball + n_ball - 1, i]
        if out == 0 and toss[s, i]:
            tossed = 1
            toss_time = toss_t[s, i]
        for jb in range(n_ball):
            b = s * n_ball + jb
            t = t_ball[b, i]
            for r in range(n_rob):
                if out == 0 and touch[b, i, r]:
                    side = sides[i, r]
                    part = touch_part[b, i, r]
                    px = wp.float64(touch_at[b, i, r][0])
                    pz = wp.float64(touch_at[b, i, r][2])
                    rx = wp.float64(root_xy[s, i, r][0])
                    ry = wp.float64(root_xy[s, i, r][1])
                    vx = wp.float64(touch_vx[b, i, r])
                    near = near_p
                    if side < 0:
                        near = near_m
                    blk = int(0)
                    if wp.abs(rx) < near_net and pz > net_top and owner == -side:     # referee.is_block
                        blk = 1
                    if served == 0 and tossed == 1 and r == server and part == 0:     # service_hit
                        if near == 1:                                                 # hinder
                            out = 1
                            winner = side
                            rule = 12
                        elif wp.abs(rx) <= half_l or wp.abs(ry) > half_w:            # serve_position
                            out = 1
                            winner = -serving
                            rule = 3
                        else:                                                         # start_play
                            served = 1
                            owner = serving
                            hits = 1
                            last_side = serving
                            has_last = 1
                            last_robot = r
                            last_kind = 0
                            last_t = t
                            last_t0 = t
                            attack = 1
                    elif served == 0:                                                 # touch_before_serve
                        out = 1
                        winner = -serving
                        rule = 4
                    elif near == 1:                                                   # hinder
                        out = 1
                        winner = side
                        rule = 12
                    elif blk == 1 and has_last == 1 and last_kind == 0:              # block_on_serve
                        out = 1
                        winner = -side
                        rule = 5
                    elif px * wp.float64(side) < zero and owner == -side and attack == 0:   # reach_over
                        out = 1
                        winner = -side
                        rule = 6
                    elif has_last == 1 and last_robot == r and t - last_t < one_action:   # count_hit: one action
                        last_t = t
                        if t - last_t0 > hold_s:
                            out = 1
                            winner = -side
                            rule = 7
                    elif side == serving and received == 0:
                        out = 1
                        winner = -side
                        rule = 8
                    else:
                        received = 1
                        double = int(0)
                        if side != owner:
                            owner = side
                            hits = 0
                            blocked = 0
                        elif has_last == 1 and last_robot == r and not (blocked == 1 and hits == 1):
                            out = 1
                            winner = -side
                            rule = 9
                            double = 1
                        if double == 0:
                            hits = hits + 1
                            if hits == 1:
                                blocked = blk
                            has_last = 1
                            last_robot = r
                            last_kind = 1
                            last_t = t
                            last_t0 = t
                            last_side = side
                            attack = 0
                            if vx * wp.float64(side) < zero or hits >= 3:
                                attack = 1
                            if hits > 3:
                                out = 1
                                winner = -side
                                rule = 10
                    if out == 1:
                        out_t = t
            ls = last_side
            if ls == 0:
                ls = serving
            if out == 0 and cross[b, i]:                                              # outside_crossing_space
                if cross_inside[b, i]:
                    attack = 1
                else:
                    out = 1
                    winner = -ls
                    rule = 13
                    out_t = t
            if out == 0 and under[b, i]:
                out = 1
                winner = -ls
                rule = 14
                out_t = t
            if out == 0 and antenna[b, i]:
                out = 1
                winner = -ls
                rule = 15
                out_t = t
            if out == 0 and land[b, i]:                                               # landing
                out = 1
                out_t = t
                lx = wp.float64(land_point[b, i][0])
                ly = wp.float64(land_point[b, i][1])
                if served == 0:
                    winner = -serving
                    rule = 18
                elif wp.abs(lx) <= half_l and wp.abs(ly) <= half_w:
                    winner = 1
                    if lx >= zero:
                        winner = -1
                    rule = 16
                else:
                    winner = -last_side
                    rule = 17
    if out == 0 and bump_side[i] != 0:                                                # opponent_contact
        out = 1
        winner = -bump_side[i]
        rule = 19
        out_t = te
    ri[i, 0] = server
    ri[i, 2] = tossed
    ri[i, 3] = served
    ri[i, 4] = hits
    ri[i, 5] = owner
    ri[i, 6] = received
    ri[i, 7] = has_last
    ri[i, 8] = last_robot
    ri[i, 9] = last_kind
    ri[i, 10] = last_side
    ri[i, 11] = blocked
    ri[i, 12] = attack
    rf[i, 1] = toss_time
    rf[i, 2] = last_t
    rf[i, 3] = last_t0
    if out == 1:
        ri[i, 13] = 0
        ri[i, 14] = winner
        ri[i, 15] = rule
        rf[i, 4] = out_t
        point[i] = 1


def run_referee(rally_i, rally_f, sides, ev: StepEvents, t_end, end_xy, ball_p, ball_live, bump_side, cap_s: float,
                point, device, stream=None):
    """The referee kernel over one control step of every world (rally_i / rally_f updated in place; point (N,) int32
    set to 1 where the rally ended: winner and rule in rally_i). sides (N, R) int32, t_end (N,) f64 (the clock at the
    step's end), end_xy (N, R, 2) the pelvises then, ball_p (N, 3) the ball then, bump_side (N,) int32."""
    W = lambda x, dt=None: wp.from_torch(x.contiguous(), dtype=dt) if dt is not None else wp.from_torch(x.contiguous())  # noqa: E731
    wp.launch(_referee_kernel, dim=rally_i.shape[0], device=device, stream=stream,
              inputs=[W(rally_i), W(rally_f), W(sides.int()), W(ev.t_ball), W(t_end.double()), W(ev.net), W(ev.toss),
                      W(ev.toss_t), W(ev.root_xy, wp.vec2f), W(ev.touch), W(ev.touch_part), W(ev.touch_at, wp.vec3f),
                      W(ev.touch_vx), W(ev.cross), W(ev.cross_inside), W(ev.under), W(ev.antenna), W(ev.land),
                      W(ev.land_point, wp.vec2f), W(end_xy.float(), wp.vec2f), W(ball_p.float(), wp.vec3f),
                      W(ball_live), W(bump_side.int()), R, SUB, BALL_SUB, float(CO.HALF_L), float(CO.HALF_W),
                      float(CO.NET_TOP), float(RF.NEAR_NET), float(RF.INTERFERE_M), float(RF.ONE_ACTION_S),
                      float(RF.HOLD_S), float(RF.SERVE_S), float(cap_s)],
              outputs=[W(point)])


def round4(t: torch.Tensor) -> torch.Tensor:
    """round(t, 4) as the match's events take their times (the nearest double to the 4-decimal value)."""
    return torch.round(t * 1e4) / 1e4


class _NoBall:
    """No ball (CourtTwin(ball=False)): the robots and the court only; no ball events."""

    def __init__(self, twin):
        N, dev = twin.n_envs, twin.dev
        self.p = torch.tensor([0.0, 0.0, -5.0], device=dev).repeat(N, 1)
        self.v = torch.zeros(N, 3, device=dev)
        self.live = torch.zeros(N, dtype=torch.bool, device=dev)
        self.held = torch.full((N,), -1, dtype=torch.long, device=dev)

    def after_physics(self, ev, s):
        pass

    def launch(self, ids, p, v):
        pass

    def hold(self, ids, robot):
        pass

    def clear(self, ids):
        pass

    def snapshot(self, ids):
        return {}

    def restore(self, ids, snap):
        pass

    def mirror_snapshot(self, snap):
        return snap


# ---------------------------------------------------------------------------------------------- the twin
class CourtTwin(T.GpuTwin):
    """GpuTwin of the four robots of a match in every world (module docstring). model: g1_court_twin.xml; chain: one
    robot's (g1_chain.json), applied to each; ball: True (ball_gpu.BallPhysics), False (none) or a ball object;
    practice: rallies started by launch() score without the set's flow (plugin.Volley.end_rally for a launched ball).
    auto_stand_up: stand up a robot not up within 3 s of its fall as the match does (True) or only report it.

    Rows, qd, tau, kp, kd: (num_envs, 4, 29) (or (4, 29), (29,) for all); state(): joint_pos (N, 4, 29), ...,
    root_pos (N, 4, 3), root_quat (N, 4, 4) wxyz, root_lin_vel (world), root_ang_vel (the pelvis' frame), ball_pos,
    ball_vel (N, 3), ball_live (N,).
    After each step(): ev (StepEvents), point_now (N,) a rally ended in this step, winner (N,) the half that won it
    (-1 / +1), rule (N,) its index in RULES (rule_text()), score (N, 2) the teams' points, half (N, 2) the teams'
    halves, serving (N,) the team to serve, server (N,) its robot, set_over (N,), fallen (N, 4), stood_up (N, 4)."""

    def __init__(self, model, chain, num_envs: int = 1024, device: str = "cuda:0", ball=True, practice: bool = False,
                 auto_stand_up: bool = True, nconmax: int | None = None, njmax: int | None = None, **kw):
        self._ready = False
        one = chain if isinstance(chain, CH.Chain) else CH.Chain.from_json(chain)
        m = T.load_model(model)
        for i, (x, y, yaw) in enumerate(service_places()):   # qpos0: the robots at their places (the model's own
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"r{i}_floating_base_joint")   # stand them on one
            a = int(m.jnt_qposadr[j])                                                           # spot; physics
            m.qpos0[a:a + 7] = [x, y, FACTS["placement"]["stand_z"], math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        nconmax = nconmax or 256                             # per world (the four standing: about 30; fallen and
        njmax = njmax or 3 * nconmax + 4 * m.njnt            # tangled: a few hundred at most)
        super().__init__(m, tile_chain(one, R), num_envs=num_envs, device=device, prefix="", nconmax=nconmax,
                         njmax=njmax, **kw)
        self.one = one
        m, dev, N = self.m, self.dev, self.n_envs
        self.has_root = False                                # four roots: held and placed here, not by GpuTwin
        L = torch.long
        name = lambda obj, s: mujoco.mj_name2id(m, obj, s)  # noqa: E731
        J, B, G = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM
        root_j = [name(J, f"r{i}_floating_base_joint") for i in range(R)]
        if min(root_j) < 0:
            raise ValueError("the court model needs robots r0_..r3_")
        self.rq7 = torch.tensor([[int(m.jnt_qposadr[j]) + k for k in range(7)] for j in root_j], device=dev, dtype=L)
        self.rv6 = torch.tensor([[int(m.jnt_dofadr[j]) + k for k in range(6)] for j in root_j], device=dev, dtype=L)
        self.pelvis_bodies = [name(B, f"r{i}_pelvis") for i in range(R)]
        self.torso_bodies = [name(B, f"r{i}_torso_link") for i in range(R)]
        self.palm_geoms = torch.tensor([[name(G, f"r{i}_{s}_palm") for s in ("left", "right")] for i in range(R)],
                                       device=dev, dtype=L)
        self.net_geom, self.floor_geom = name(G, "net"), name(G, "floor")
        self.ball_mocap = int(m.body_mocapid[name(B, "ball")])
        owner = np.full(m.ngeom, -1, np.int64)                # world.World.owner: geom -> its robot
        for g in range(m.ngeom):
            for i in range(R):
                if m.geom_contype[g] == 1 << i:
                    owner[g] = i
        self.owner = torch.as_tensor(owner, device=dev)
        hands = {name(B, f"r{i}_{s}_wrist_yaw_link") for i in range(R) for s in ("left", "right")}
        palms = set(self.palm_geoms.flatten().tolist())
        self.parts = [[g for g in range(m.ngeom) if owner[g] == i and g not in palms and int(m.geom_bodyid[g])
                       not in hands] for i in range(R)]       # world.World.parts (the palms cover the hands)
        self.robot_dofs = torch.cat([self.rv6, self.jv.view(R, NJ)], 1)          # (R, 35): World.own(i)["dof"]
        self.stops = [[(int(m.jnt_dofadr[j]), int(m.jnt_qposadr[j]), *map(float, m.jnt_range[j])) for j in range(m.njnt)
                       if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.jnt_limited[j]
                       and int(m.jnt_dofadr[j]) in set(self.robot_dofs[i].tolist())] for i in range(R)]
        not_feet = np.full(m.ngeom, -1, np.int64)             # World.not_feet: geom -> its robot, feet left out
        for g in range(m.ngeom):
            if owner[g] >= 0 and not m.body(int(m.geom_bodyid[g])).name.endswith("ankle_roll_link"):
                not_feet[g] = owner[g]
        self.not_feet = torch.as_tensor(not_feet, device=dev)
        t = wp.to_torch
        self.xmat = t(self.wd.xmat)
        self.contact_geom = t(self.wd.contact.geom).view(-1, 2)
        self.contact_world = t(self.wd.contact.worldid)
        self.contact_pos = t(self.wd.contact.pos).view(-1, 3)
        self.contact_efc = t(self.wd.contact.efc_address)
        self.nacon = t(self.wd.nacon)
        self.efc_force = t(self.wd.efc.force)
        self.c_idx = torch.arange(self.contact_geom.shape[0], device=dev)
        # the match's facts
        self.practice, self.auto_stand_up = bool(practice), bool(auto_stand_up)
        self.rules = FACTS["rules"]
        self.falls_cfg = FACTS["falls"]
        self.ev = StepEvents(N, dev)
        i32, f64 = torch.int32, torch.float64
        self.rally_i = torch.zeros(N, len(RI), dtype=i32, device=dev)
        self.rally_f = torch.zeros(N, len(RF_), dtype=f64, device=dev)
        self.point_now = torch.zeros(N, dtype=torch.bool, device=dev)
        self._point = torch.zeros(N, dtype=i32, device=dev)
        self.winner = torch.zeros(N, dtype=i32, device=dev)
        self.rule = torch.zeros(N, dtype=i32, device=dev)
        self.score = torch.zeros(N, 2, dtype=L, device=dev)
        self.half = torch.tensor([FACTS["first_half"], -FACTS["first_half"]], dtype=i32, device=dev).repeat(N, 1)
        self.serving = torch.zeros(N, dtype=L, device=dev)                       # the team to serve
        self.server = torch.zeros(N, dtype=L, device=dev)
        self.last_server = torch.full((N, 2), -1, dtype=L, device=dev)
        self.scored = torch.zeros(N, dtype=torch.bool, device=dev)
        self.set_over = torch.zeros(N, dtype=torch.bool, device=dev)
        self.launched = torch.zeros(N, dtype=torch.bool, device=dev)             # this rally began with launch()
        self.team_of = torch.as_tensor(TEAM_OF, device=dev)
        self.mirror_robot = torch.as_tensor(MIRROR_ROBOT, device=dev)
        win = max(1, round(self.falls_cfg["fall_load_s"] / self.c.physics_dt))
        self._load = torch.zeros(win, N, R, device=dev)                          # World.load (the D11 window)
        self._load_k = 0
        self.load_peak = torch.zeros(N, R, device=dev)
        self.fallen = torch.zeros(N, R, dtype=torch.bool, device=dev)
        self.down_since = torch.full((N, R), -1.0, dtype=f64, device=dev)       # referee.Falls.down (-1: up)
        self.stood_up = torch.zeros(N, R, dtype=torch.bool, device=dev)
        self.held_pose4 = torch.zeros(N, R, 7, dtype=self.qpos.dtype, device=dev)
        self.clock = torch.zeros(N, dtype=f64, device=dev)    # each world's game time (s): MuJoCo's d.time
        self._sub_i = 0
        self._pend = torch.zeros(N, dtype=torch.bool, device=dev)                # launches waiting for their step
        self._pend_k = torch.zeros(N, dtype=L, device=dev)
        self._pend_p, self._pend_v = torch.zeros(N, 3, device=dev), torch.zeros(N, 3, device=dev)
        self._pend_side = torch.zeros(N, dtype=i32, device=dev)
        if ball is True:
            import ball_gpu
            self.ball = ball_gpu.BallPhysics(self)
        elif ball is False or ball is None:
            self.ball = _NoBall(self)
        else:
            self.ball = ball
        self._ready = True
        self.reset()

    # ------------------------------------------------------------------ helpers
    def _ids(self, ids) -> torch.Tensor:
        return torch.arange(self.n_envs, device=self.dev) if ids is None else \
            torch.as_tensor(ids, device=self.dev).long().reshape(-1)

    def _rows(self, x):
        """(N, 4, 29), (4, 29) or (29,) -> the base's (N, 116) / (116,)."""
        if x is None:
            return None
        x = torch.as_tensor(x, dtype=torch.float32, device=self.dev)
        if x.dim() == 1 and x.shape[0] == NJ:
            x = x.repeat(R)
        elif x.dim() >= 2 and x.shape[-2:] == (R, NJ):
            x = x.reshape(*x.shape[:-2], R * NJ)
        return x

    def time(self) -> torch.Tensor:
        """Each world's game time (s, float64): MuJoCo's d.time as the match accumulates it."""
        return self.clock

    def sides(self) -> torch.Tensor:
        """(N, 4) int32: the half each robot defends now (its team's)."""
        return self.half[:, self.team_of]

    def rule_text(self, idx) -> list:
        return [RULES[int(k)] for k in torch.as_tensor(idx).reshape(-1).tolist()]

    def rally(self) -> dict:
        """The rally's state per world (referee.Rally's fields): tensors (N,)."""
        out = {k: self.rally_i[:, j] for k, j in I.items()}
        out.update({k: self.rally_f[:, j] for k, j in F.items()})
        return out

    # ------------------------------------------------------------------ placing the robots
    def reset(self, env_ids=None, q=None, pos=None, yaw=None, quat=None, hold_root_s: float = 0.0) -> dict:
        """Worlds env_ids (default all): the four robots' joints at q ((k, 4, 29), (4, 29) or (29,); default the
        chain's rest pose: World.place's), roots at pos ((k, 4, 3) or (4, 2/3): x, y (and z; default STAND_Z);
        default the places of a service with robot 0 serving from x < 0) facing yaw ((k, 4) or (4,)) or quat (wxyz),
        at rest; no rally (next_rally() or launch() starts one), the ball off. hold_root_s: every root held that
        long."""
        if not getattr(self, "_ready", False):
            return super().reset(env_ids=env_ids)
        dev = self.dev
        ids = self._ids(env_ids)
        k = len(ids)
        with self._in():
            qj = None if q is None else self._rows(q).expand(k, R * NJ)
            super().reset(env_ids=ids, q=qj)
            if pos is None:
                pl = torch.as_tensor(service_places(), dtype=torch.float32, device=dev)
                p, yw = pl[:, :2].expand(k, R, 2), pl[:, 2].expand(k, R)
            else:
                p = torch.as_tensor(pos, dtype=torch.float32, device=dev).expand(k, R, -1)
                yw = None
            if p.shape[-1] == 2:
                p = torch.cat([p, torch.full((k, R, 1), FACTS["placement"]["stand_z"], device=dev)], -1)
            if quat is not None:
                qu = torch.as_tensor(quat, dtype=torch.float32, device=dev).expand(k, R, 4)
            else:
                yv = yw if yaw is None and yw is not None else \
                    torch.as_tensor(0.0 if yaw is None else yaw, dtype=torch.float32, device=dev).expand(k, R)
                qu = T.yaw_quat(yv)
            pose = torch.cat([p, qu], -1).to(self.qpos.dtype)
            qp = self.qpos[ids]
            qp[:, self.rq7.reshape(-1)] = pose.reshape(k, R * 7)
            self.qpos[ids] = qp
            self.held_pose4[ids] = pose
            self.held_until[ids] = self.k[ids] + int(round(hold_root_s / self.c.control_dt))
            self.rally_i[ids, I["active"]] = 0
            self.point_now[ids] = False
            self.fallen[ids] = False
            self.down_since[ids] = -1.0
            self._load[:, ids] = 0.0
            self.load_peak[ids] = 0.0
            self._pend[ids] = False
            with wp.ScopedDevice(self.wp_device):
                mjw.forward(self.wm, self.wd)
            self.ball.clear(ids)
            st = self.state()
        self._out()
        return st

    def place(self, ids, robot: int, x, y, yaw, arms=None):
        """world.World.place for one robot of worlds ids: standing at (x, y) facing yaw, the legs at the stance, the
        arms at rest (or `arms`, 14), at rest; the chain's rows reset to that pose (the rest of the world unchanged)."""
        ids = self._ids(ids)
        k = len(ids)
        with self._in():
            q = self.rest.view(R, NJ)[robot].expand(k, NJ).clone()
            if arms is not None:
                q[:, ARM] = torch.as_tensor(arms, dtype=torch.float32, device=self.dev)
            cols = self.jq.view(R, NJ)[robot]
            qp = self.qpos[ids]
            qp[:, cols] = q.to(qp.dtype)
            pose = torch.stack([torch.as_tensor(x, dtype=torch.float32, device=self.dev).expand(k),
                                torch.as_tensor(y, dtype=torch.float32, device=self.dev).expand(k),
                                torch.full((k,), FACTS["placement"]["stand_z"], device=self.dev)], -1)
            pose = torch.cat([pose, T.yaw_quat(torch.as_tensor(yaw, dtype=torch.float32, device=self.dev).expand(k))],
                             -1).to(qp.dtype)
            qp[:, self.rq7[robot]] = pose
            self.qpos[ids] = qp
            qv = self.qvel[ids]
            qv[:, self.robot_dofs[robot]] = 0.0
            self.qvel[ids] = qv
            j = torch.arange(robot * NJ, (robot + 1) * NJ, device=self.dev)
            for buf, val in ((self.row, q), (self.meas_q, q), (self.qd_row, 0.0), (self.ff_row, 0.0),
                             (self.tau, 0.0), (self.meas_qd, 0.0)):
                b = buf[ids]
                b[:, j] = val
                buf[ids] = b
            kp, kd = self.kp_row[ids], self.kd_row[ids]
            kp[:, j], kd[:, j] = self.kp0[j], self.kd0[j]
            self.kp_row[ids], self.kd_row[ids] = kp, kd
            self.held_pose4[ids, robot] = pose
            self._load[:, ids, robot] = 0.0
            self.load_peak[ids, robot] = 0.0
            with wp.ScopedDevice(self.wp_device):
                mjw.kinematics(self.wm, self.wd)
        self._out()

    # ------------------------------------------------------------------ rallies
    def next_rally(self, ids=None):
        """plugin.Volley.resume + setup for worlds ids (default all): the halves switched every switch_every points
        (after a point), the robots at their places of a service (the server beyond its end line holding the ball
        on its left palm, its partner and the receivers at their spots; plugin.Volley.setup), the whistle."""
        ids = self._ids(ids)
        if not len(ids):
            return
        sw = self.scored[ids] & (self.score[ids].sum(1) % self.rules["switch_every"] == 0) & \
            (self.score[ids].sum(1) > 0)
        self.half[ids[sw]] = -self.half[ids[sw]]
        self.scored[ids] = False
        self.launched[ids] = False
        self.last_server[ids, self.serving[ids]] = self.server[ids]
        P = FACTS["placement"]
        h0 = self.half[ids, 0]
        srv = self.server[ids]
        for i in range(R):                                    # (x, y, yaw) of robot i in each world
            t = TEAM_OF[i]
            h = (h0 if t == 0 else -h0).float()
            yaw = torch.where(h < 0, torch.full_like(h, P["yaw_half_minus"]), torch.full_like(h, P["yaw_half_plus"]))
            mate_team = self.team_of[srv] == t
            x = torch.where(srv == i, h * (CO.HALF_L + P["server_x_beyond_end_line"]),
                            torch.where(mate_team, h * P["mate"][0], h * P["receivers_x"]))
            k = TEAMS[t].index(i)
            y = torch.where(srv == i, torch.full_like(h, P["server_y"]),
                            torch.where(mate_team, torch.full_like(h, P["mate"][1]),
                                        torch.full_like(h, P["receivers_y"][k])))
            for arms, sel in ((P["server_arms"], srv == i), (None, srv != i)):
                if bool(sel.any()):
                    self.place(ids[sel], i, x[sel], y[sel], yaw[sel], arms)
        with self._in():
            with wp.ScopedDevice(self.wp_device):
                mjw.forward(self.wm, self.wd)
        self.ball.hold(ids, srv)
        self._new_rally(ids, srv, self.half[ids, self.serving[ids]].int())
        self.fallen[ids] = False
        self.down_since[ids] = -1.0

    def _new_rally(self, ids, server, serving_side, t=None):
        ri, rf = self.rally_i, self.rally_f
        ri[ids] = 0
        rf[ids] = 0.0
        ri[ids, I["server"]] = torch.as_tensor(server, device=self.dev).int()
        ri[ids, I["serving_side"]] = torch.as_tensor(serving_side, device=self.dev).int()
        ri[ids, I["last_robot"]] = -1
        ri[ids, I["active"]] = 1
        rf[ids, F["whistle_t"]] = self.clock[ids] if t is None else t
        self.point_now[ids] = False

    def launch(self, ids, p, v, to_side: int = -1, at_step=None):
        """plugin.Volley.launch for worlds ids: the ball in flight from p at v ((k, 3) or (3,), the world frame), the
        opposing side's ball just played over to the half to_side (-1 / +1); any rally under way ends without a
        point; the referee rules it as a ball coming over (not a service). Now, or at the beginning of control step
        at_step of those worlds (an int or one per world; tw.k counts each world's control steps)."""
        ids = self._ids(ids)
        k = len(ids)
        P = torch.as_tensor(p, dtype=torch.float32, device=self.dev).expand(k, 3)
        V = torch.as_tensor(v, dtype=torch.float32, device=self.dev).expand(k, 3)
        S = torch.as_tensor(to_side, device=self.dev).int().expand(k)
        if at_step is not None:
            self._pend[ids] = True
            self._pend_k[ids] = torch.as_tensor(at_step, device=self.dev).long().expand(k)
            self._pend_p[ids], self._pend_v[ids], self._pend_side[ids] = P, V, S
            return
        opp = -S
        team = (self.half[ids] == opp[:, None]).int().argmax(1)
        server = torch.as_tensor(TEAMS, device=self.dev)[team, 0]
        self._new_rally(ids, server, opp)
        ri, rf, t = self.rally_i, self.rally_f, self.clock[ids]
        ri[ids, I["tossed"]] = 1
        ri[ids, I["served"]] = 1
        ri[ids, I["owner"]] = opp
        ri[ids, I["hits"]] = 1
        ri[ids, I["last_side"]] = opp
        ri[ids, I["attack_done"]] = 1
        ri[ids, I["has_last"]] = 1
        ri[ids, I["last_robot"]] = -1
        ri[ids, I["last_kind"]] = LAUNCH
        rf[ids, F["last_t"]] = t
        rf[ids, F["last_t0"]] = t
        self.launched[ids] = True
        self.ball.launch(ids, P, V)

    # ------------------------------------------------------------------ stepping
    def step(self, rows, n: int = 1, qd=None, tau=None, kp=None, kd=None) -> dict:
        """n control steps of the four robots with the same rows ((N, 4, 29), ...); the rallies' events after each
        (ev, point_now, winner, rule: the last step's)."""
        return super().step(self._rows(rows), n=n, qd=self._rows(qd), tau=self._rows(tau), kp=self._rows(kp),
                            kd=self._rows(kd))

    def _phys(self):
        if not self._ready:
            return super()._phys()
        s = self._sub_i
        if s == 0:
            self._begin_control_step()
        super()._phys()
        held = self.k < self.held_until
        if bool(held.any()):                                  # the roots held (a reset's hold_root_s)
            q7, v6 = self.rq7.reshape(-1), self.rv6.reshape(-1)
            n = self.n_envs
            self.qpos[:, q7] = torch.where(held[:, None], self.held_pose4.reshape(n, -1), self.qpos[:, q7])
            self.qvel[:, v6] = torch.where(held[:, None], torch.zeros_like(self.qvel[:, v6]), self.qvel[:, v6])
        ev = self.ev
        self.clock += self.c.physics_dt                       # MuJoCo's d.time (+= timestep each step, float64)
        ev.t_phys[s] = self.clock
        for j in range(BALL_SUB):                             # world.World.ball_step: round(time - j BALL_DT, 4)
            ev.t_ball[s * BALL_SUB + j] = round4(self.clock - (BALL_SUB - 1 - j) * BALL_DT)
        ev.root_xy[s] = self.xpos[:, self.pelvis_bodies, :2].float()
        self._contacts(s)
        self.ball.after_physics(ev, s)
        self._sub_i = s + 1
        if self._sub_i == self.sub:
            self._sub_i = 0
            self._end_control_step()

    def _begin_control_step(self):
        self.ev.clear()
        self.point_now.zero_()
        self.stood_up.zero_()
        if bool(self._pend.any()):                            # launches due at this control step
            due = self._pend & (self._pend_k <= self.k)
            if bool(due.any()):
                ids = due.nonzero().flatten()
                self._pend[ids] = False
                self.launch(ids, self._pend_p[ids], self._pend_v[ids], self._pend_side[ids])

    def _contacts(self, s):
        """After physics step s: the robots' net touches (World.net_touches) and the D11 load of their parts other than
        the feet on the sand and the net (World.ground_load), from MuJoCo Warp's contacts."""
        g = self.contact_geom
        ok = self.c_idx < self.nacon[0]
        g0, g1 = g[:, 0].long(), g[:, 1].long()
        o0, o1 = self.owner[g0], self.owner[g1]
        w = self.contact_world.long()
        n = self.n_envs
        net = ok & (((g0 == self.net_geom) & (o1 >= 0)) | ((g1 == self.net_geom) & (o0 >= 0)))
        who = torch.where(g0 == self.net_geom, o1, o0)
        hit = torch.zeros(n * R, device=self.dev)
        hit.index_add_(0, (w * R + who.clamp_min(0))[net], torch.ones_like(w[net], dtype=torch.float32))
        self.ev.net[s] = hit.view(n, R) > 0
        solid0 = (g0 == self.floor_geom) | (g0 == self.net_geom)
        solid1 = (g1 == self.floor_geom) | (g1 == self.net_geom)
        nf0, nf1 = self.not_feet[g0], self.not_feet[g1]
        lw = torch.where(solid0, nf1, torch.where(solid1, nf0, torch.full_like(nf0, -1)))
        sel = ok & (lw >= 0)
        f = self.efc_force[w.clamp(0, n - 1), self.contact_efc[:, 0].long().clamp_min(0)].float()
        load = torch.zeros(n * R, device=self.dev)
        load.index_add_(0, (w * R + lw.clamp_min(0))[sel], f[sel])
        self._load[self._load_k % self._load.shape[0]] = load.view(n, R)
        self._load_k += 1
        self.load_peak = torch.maximum(self.load_peak, self._load.mean(0))

    def _bumps(self) -> torch.Tensor:
        """(N,) int32: the side at fault for a contact of two robots of the two sides at a point on its opponent's side
        (plugin.Volley.robot_contacts, referee.opponent_contact), after the control step's last physics step; 0 none.
        Of several such contacts in a world: the lowest robot pair's."""
        g = self.contact_geom
        ok = self.c_idx < self.nacon[0]
        o0, o1 = self.owner[g[:, 0].long()], self.owner[g[:, 1].long()]
        w = self.contact_world.long().clamp(0, self.n_envs - 1)
        sd = self.sides()
        s0 = sd[w, o0.clamp_min(0)]
        s1 = sd[w, o1.clamp_min(0)]
        x = self.contact_pos[:, 0]
        b = ok & (o0 >= 0) & (o1 >= 0) & (o0 != o1) & (s0 != s1)
        side = torch.where(x * s0 < 0, s0, torch.where(x * s1 < 0, s1, torch.zeros_like(s0)))
        b = b & (side != 0)
        key = torch.minimum(o0, o1) * R + torch.maximum(o0, o1)
        best = torch.full((self.n_envs,), 1 << 30, dtype=torch.long, device=self.dev)
        best.scatter_reduce_(0, w[b], (key * 4 + (side + 1))[b].long(), reduce="amin")
        out = torch.where(best < (1 << 30), (best % 4).int() - 1, torch.zeros_like(best, dtype=torch.int32))
        return out.int()

    def _end_control_step(self):
        """plugin.Volley.step after the world's step: the falls, the referee over the step's events, the score."""
        t_end = self.clock.clone()
        self._falls(t_end)
        bump = self._bumps()
        end_xy = self.xpos[:, self.pelvis_bodies, :2].float()
        run_referee(self.rally_i, self.rally_f, self.sides(), self.ev, t_end, end_xy, self.ball.p, self.ball.live, bump,
                    self.rules["rally_cap_s"], self._point, self.wp_device, self._stream)
        self.point_now = self._point.bool()
        self.winner = self.rally_i[:, I["winner"]]
        self.rule = self.rally_i[:, I["rule"]]
        if bool(self.point_now.any()):
            self._end_rally(self.point_now.nonzero().flatten())

    def _end_rally(self, ids):
        """plugin.Volley.end_rally for the worlds whose rally ended."""
        wh = self.winner[ids]
        team = (self.half[ids] == wh[:, None]).int().argmax(1)
        self.score[ids, team] += 1
        lau = self.launched[ids] | self.practice
        if bool(lau.all()):
            return
        ids, team = ids[~lau], team[~lau]
        self.scored[ids] = True
        a, b = self.score[ids, 0], self.score[ids, 1]
        hi = torch.maximum(a, b)
        over = ((hi >= self.rules["set_points"]) & ((a - b).abs() >= 2)) | (hi > self.rules["cap_points"])
        self.set_over[ids] = over
        turn = ~over & ((a + b) % self.rules["serves_per_turn"] == 0)
        if bool(turn.any()):
            w = ids[turn]
            self.serving[w] = 1 - self.serving[w]
            mates = torch.as_tensor(TEAMS, device=self.dev)[self.serving[w]]           # (k, 2)
            prev = self.last_server[w, self.serving[w]]
            self.server[w] = torch.where(prev < 0, mates[:, 0], torch.where(mates[:, 0] == prev, mates[:, 1],
                                                                             mates[:, 0]))

    # ------------------------------------------------------------------ the falls (D11)
    def _falls(self, t):
        """world.World.fallen / upright and referee.Falls.due: a robot down for up_within_s is stood up where its
        pelvis lies (plugin.Volley.falls; auto_stand_up) or reported (stood_up)."""
        fc = self.falls_cfg
        z = self.xpos[:, self.pelvis_bodies, 2].float()
        r22 = self.xmat[:, self.torso_bodies].reshape(self.n_envs, R, 9)[..., 8].float()
        self.fallen = (z < fc["fall_z"]) | (r22 < math.cos(fc["fall_tilt_rad"])) | (self.load_peak > fc["fall_load_n"])
        self.load_peak = torch.zeros_like(self.load_peak)
        up = (z > fc["upright_z"]) & (r22 > math.cos(fc["upright_tilt_rad"]))
        down = self.down_since >= 0
        self.down_since = torch.where(~down & self.fallen, t[:, None], self.down_since)
        self.down_since = torch.where(down & up, torch.full_like(self.down_since, -1.0), self.down_since)
        due = (self.down_since >= 0) & (t[:, None] - self.down_since >= fc["up_within_s"])
        self.down_since = torch.where(due, torch.full_like(self.down_since, -1.0), self.down_since)
        self.stood_up = due
        if self.auto_stand_up and bool(due.any()):
            for i in range(R):
                w = due[:, i].nonzero().flatten()
                if len(w):
                    x, y = self._stand_spot(w, i)
                    h = self.sides()[w, i].float()
                    self.place(w, i, x, y, torch.where(h < 0, torch.zeros_like(h), torch.full_like(h, math.pi)))

    def _stand_spot(self, w, i):
        """plugin.Volley.falls' spot for robot i of worlds w: where its pelvis lies, on its own half at least
        STAND_UP_NET off the net, moved sideways as little as possible to stand STAND_UP_APART from the others
        (referee.stand_spot)."""
        fc = self.falls_cfg
        xy = self.xpos[w][:, self.pelvis_bodies, :2].double()
        h = self.sides()[w, i].double()
        p = xy[:, i].clone()
        p[:, 0] = h * torch.clamp(h * p[:, 0], min=fc["stand_up_net_m"])
        others = xy[:, [j for j in range(R) if j != i]]                        # (k, 3, 2)
        apart, margin = fc["stand_up_apart_m"], 0.05
        dx = p[:, None, 0] - others[..., 0]
        root = torch.sqrt(torch.clamp((apart + margin) ** 2 - dx ** 2, min=0.0))
        near = dx.abs() < apart + margin
        cand = torch.cat([p[:, 1:2], torch.where(near, others[..., 1] + root, torch.nan),
                          torch.where(near, others[..., 1] - root, torch.nan)], 1)          # (k, 7)
        q = torch.stack([p[:, None, 0].expand_as(cand), cand], -1)                          # (k, 7, 2)
        clear = (torch.linalg.vector_norm(q[:, :, None, :] - others[:, None], dim=-1) >= apart).all(-1) & \
            ~torch.isnan(cand)
        cost = torch.where(clear, (cand - p[:, 1:2]).abs(), torch.full_like(cand, math.inf))
        # the nearest that clears them all (ties: referee.stand_spot sorts by distance, p's own y first)
        best = cost.argmin(1)
        y = torch.where(torch.isinf(cost.min(1).values), p[:, 1], cand.gather(1, best[:, None])[:, 0])
        return p[:, 0].float(), y.float()

    # ------------------------------------------------------------------ reading the worlds
    def state(self) -> dict:
        st = super().state()
        n = self.n_envs
        out = {k: (v.view(n, R, NJ) if v.dim() == 2 and v.shape[1] == R * NJ else v) for k, v in st.items()}
        if not getattr(self, "_ready", False):
            return out
        out.update(root_pos=self.qpos[:, self.rq7[:, :3]].float(), root_quat=self.qpos[:, self.rq7[:, 3:]].float(),
                   root_lin_vel=self.qvel[:, self.rv6[:, :3]].float(), root_ang_vel=self.qvel[:, self.rv6[:, 3:]].float(),
                   ball_pos=self.ball.p, ball_vel=self.ball.v, ball_live=self.ball.live)
        return out

    def robot_site(self, name: str) -> torch.Tensor:
        """(N, 4, 3): a site of each robot (name without the r<i>_ prefix, e.g. 'left_palm')."""
        ids = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, f"r{i}_{name}") for i in range(R)]
        if min(ids) < 0:
            raise KeyError(name)
        return self.site_xpos[:, ids]

    def tilt_deg(self) -> torch.Tensor:
        """(N, 4): each root's tilt from upright (degrees)."""
        q = self.qpos[:, self.rq7[:, 3:]].float()
        up = 1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2)
        return torch.rad2deg(torch.arccos(torch.clamp(up, -1.0, 1.0)))

    # ------------------------------------------------------------------ cross-world state transfer
    CHAIN_STATE = ("row", "qd_row", "ff_row", "kp_row", "kd_row", "tau", "meas_q", "meas_qd")

    def snapshot(self, ids=None) -> dict:
        """The whole state of worlds ids (robots, chain, ball, rally, score; times relative to each world's clock):
        restore() writes it into any worlds."""
        ids = self._ids(ids)
        now = self.clock[ids]
        rf = self.rally_f[ids].clone()
        rf = rf - now[:, None]
        return {"qpos": self.qpos[ids].clone(), "qvel": self.qvel[ids].clone(),
                "chain": {k: getattr(self, k)[ids].clone() for k in self.CHAIN_STATE},
                "ring": self.ring[:, ids].clone(), "rally_i": self.rally_i[ids].clone(), "rally_f": rf,
                "score": self.score[ids].clone(), "half": self.half[ids].clone(), "serving": self.serving[ids].clone(),
                "server": self.server[ids].clone(), "last_server": self.last_server[ids].clone(),
                "scored": self.scored[ids].clone(), "set_over": self.set_over[ids].clone(),
                "launched": self.launched[ids].clone(),
                "down_for": torch.where(self.down_since[ids] >= 0, now[:, None] - self.down_since[ids],
                                        torch.full_like(self.down_since[ids], -1.0)),
                "load": self._load[:, ids].roll(-(self._load_k % self._load.shape[0]), 0).clone(),   # oldest first
                "load_peak": self.load_peak[ids].clone(),
                "ball": self.ball.snapshot(ids)}

    def restore(self, ids, snap: dict):
        """Write a snapshot into worlds ids (its rows in order, repeated if fewer); their clocks keep running."""
        ids = self._ids(ids)
        k = len(ids)
        m = snap["qpos"].shape[0]
        sel = torch.arange(k, device=self.dev) % m
        now = self.clock[ids]
        with self._in():
            self.qpos[ids] = snap["qpos"][sel]
            self.qvel[ids] = snap["qvel"][sel]
            self.qacc_warmstart[ids] = 0.0
            for key, v in snap["chain"].items():
                getattr(self, key)[ids] = v[sel]
            self.ring[:, ids] = snap["ring"][:, sel]
            self.rally_i[ids] = snap["rally_i"][sel]
            self.rally_f[ids] = snap["rally_f"][sel] + now[:, None]
            for key in ("score", "half", "serving", "server", "last_server", "scored", "set_over", "launched"):
                getattr(self, key)[ids] = snap[key][sel]
            df = snap["down_for"][sel]
            self.down_since[ids] = torch.where(df >= 0, now[:, None] - df, torch.full_like(df, -1.0))
            self._load[:, ids] = snap["load"][:, sel].roll(self._load_k % self._load.shape[0], 0)
            self.load_peak[ids] = snap["load_peak"][sel]
            q7 = self.rq7.reshape(-1)
            self.held_pose4[ids] = self.qpos[ids][:, q7].view(k, R, 7)
            self.held_until[ids] = self.k[ids]
            self._pend[ids] = False
            with wp.ScopedDevice(self.wp_device):
                mjw.forward(self.wm, self.wd)
        self._out()
        self.ball.restore(ids, {kk: (v[sel] if torch.is_tensor(v) and v.shape[:1] == (m,) else v)
                                for kk, v in snap["ball"].items()})

    def mirror_snapshot(self, snap: dict) -> dict:
        """The snapshot turned round (180 degrees about z) with the teams' slots swapped (robots 0, 1 <-> 2, 3): the
        same play seen from the other side, its team now team 0 on its half."""
        out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in snap.items() if k not in ("chain", "ball")}
        mr = self.mirror_robot
        q7, v6 = self.rq7, self.rv6
        qp, qv = snap["qpos"].clone(), snap["qvel"].clone()
        jq, jv = self.jq.view(R, NJ), self.jv.view(R, NJ)
        rz = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=qp.dtype, device=qp.device)          # 180 deg about z
        for i in range(R):
            j = int(mr[i])
            qp[:, q7[i, :3]] = mirror(snap["qpos"][:, q7[j, :3]])
            qp[:, q7[i, 3:]] = _quat_mul(rz.expand(qp.shape[0], 4), snap["qpos"][:, q7[j, 3:]])
            qp[:, jq[i]] = snap["qpos"][:, jq[j]]
            qv[:, v6[i, :3]] = mirror(snap["qvel"][:, v6[j, :3]])
            qv[:, v6[i, 3:]] = snap["qvel"][:, v6[j, 3:]]                               # the pelvis' own frame
            qv[:, jv[i]] = snap["qvel"][:, jv[j]]
        out["qpos"], out["qvel"] = qp, qv
        perm = torch.cat([torch.arange(int(mr[i]) * NJ, (int(mr[i]) + 1) * NJ) for i in range(R)]).to(self.dev)
        out["chain"] = {k: v[:, perm] for k, v in snap["chain"].items()}
        out["ring"] = snap["ring"][:, :, perm]
        ri = snap["rally_i"].clone()
        for k in ("serving_side", "owner", "last_side", "winner"):
            ri[:, I[k]] = -ri[:, I[k]]
        for k in ("server", "last_robot"):
            v = ri[:, I[k]].long()
            ri[:, I[k]] = torch.where(v >= 0, mr[v.clamp_min(0)], v).int()
        out["rally_i"] = ri
        out["score"] = snap["score"][:, [1, 0]]
        out["half"] = -snap["half"][:, [1, 0]]
        out["serving"] = 1 - snap["serving"]
        out["server"] = mr[snap["server"]]
        ls = snap["last_server"][:, [1, 0]]
        out["last_server"] = torch.where(ls >= 0, mr[ls.clamp_min(0)], ls)
        out["down_for"] = snap["down_for"][:, MIRROR_ROBOT]
        out["load"] = snap["load"][:, :, MIRROR_ROBOT]
        out["load_peak"] = snap["load_peak"][:, MIRROR_ROBOT]
        b = self.ball.mirror_snapshot(snap["ball"])
        if "held" in b:
            h = b["held"].long()
            b["held"] = torch.where(h >= 0, mr[h.clamp_min(0)], h)
        out["ball"] = b
        return out

    def info(self) -> dict:
        out = super().info()
        out["court"] = {"robots": R, "teams": TEAMS, "physics_per_control": SUB, "ball_per_physics": BALL_SUB,
                        "rules": self.rules, "falls": self.falls_cfg, "practice": self.practice,
                        "court": {"half_l": CO.HALF_L, "half_w": CO.HALF_W, "net_top": CO.NET_TOP}}
        return out


__all__ = ["CourtTwin", "StepEvents", "RULES", "RULE", "mirror", "tile_chain", "service_places", "PALM", "BODY",
           "SERVE", "HIT", "LAUNCH", "R", "SUB", "BALL_SUB", "SB", "TEAMS", "MIRROR_ROBOT"]
