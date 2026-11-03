"""ball_gpu: the match's tennis ball, net, court and toss device on the GPU, batched with the official twin of your
G1 (bodies/gpu/twin.py). The twin alone is your robot on a floor; BallTwin adds, in every world, what the match has
around the robot: the ball with the match's own physics, the net and its posts as solid bodies, the racket-ball
impact, the ball touching your robot's body, the service's toss device, and the referee's rules on the ball as data.
Every number is read from the simulator's own files (ball.py and court.py, next to this file).

Run it with the kit's Python (/opt/train/bin/python):

    import sys; sys.path[:0] = ["/opt/ro/lib", "/opt/robot/lib"]
    import ball_gpu as BG                          # torch first (the kit's import-order rule), then ball / court
    tw = BG.BallTwin("/opt/robot/g1_tennis_robot_only.xml", "/opt/robot/g1_tennis_chain.json", num_envs=4096)
    tw.place(ids, role="receiver", half=BG.RIGHT)  # robots at the referee's spots in the ready pose (rule G3)
    tw.launch(ids, p, v, w, by=BG.OTHER)           # a ball in flight (your frame), just struck by the other player
    st = tw.step(rows, kp=kp, kd=kd)               # one 10 ms control step of robots, balls and rules
    tw.events, tw.hit, tw.ret, tw.rules            # what happened this step, the last hit, its flight, the rules

The frame of every world is your robot's own frame (as the match gives it to you): the court surface z = 0, the net
in the plane y = 0, your half y < 0, the other half y > 0 (the other player's frame is mirror() of yours).

What runs as in the match (sim/g1world.py World.step, _ball_step, _check_hit, _touch, _contacts, _net_sweep; sim/ball.py
ball_advance, racket_impact), per world:
  * the ball (ball.py, the venue's ball of court.py): quadratic drag, Magnus lift from its spin, gravity, 1 ms
    semi-implicit Euler steps, one per physics step of the robot, in float64 (Warp kernels, the same expressions as
    ball.py); the court bounce (Cross's impulse model with the spin), the net cord (the ball meets the cord and goes
    on), into the net below the cord (the ball stops: dead);
  * the racket: the string plane of the racket site hand_center (its x axis the face normal), its centre crossing the
    plane within one physics step inside the strung ellipse is a hit, inside the frame's outer ellipse a frame
    contact (the ball goes on); a hit is ball.py's two-body impact: the strings' restitution falling towards the
    frame, the friction and the spin, the robot's effective mass at the contact point along the normal (MuJoCo Warp's
    J M^-1 J'), the racket's velocity there (the body's velocity of the physics step, as mj_objectVelocity); the ball
    leaves 0.5 mm off the strings; the opposite impulse acts on the racket at the contact point as a force over the
    ball's dwell time on the strings (4 physics steps), and the racket cannot hit again for 4 physics steps;
  * the ball touching your robot anywhere but the racket's head (the grip and connector included): MuJoCo Warp's
    signed distance between the ball and each collision geom (distance sensors of the model; the ball itself has no
    contacts with the robot, as in the match);
  * the net and its posts: solid boxes and cylinders that the robot and the racket collide with (the match's geometry
    and contact classes); touching them, or the racket's centre or tip passing through the net between two physics
    steps, is a net touch;
  * the toss device of the service (rule D2, the drop serve D13): toss() checks the toss as the referee does, holds
    the ball at rest 0.1 s, then releases it;
  * the rules (sim/referee.py on the ball's events, one world's view): the drop serve's bounce, the strike, the
    service court, the net cord's let, faults, the rally's bounces in and out, double touches, the ball on the body,
    the net touch, the serve's 4 s and the rally's 4 s without an event, the point's 88 s cap; tw.rules holds the
    state and each decision (POINT with the loser, FAULT, LET, DROPPED) with its reason code (REASONS) as data;
  * place(): your robot standing still in the ready pose at the referee's spot of a point (rule G3).

What is not the match (parity: ball_parity.py; the numbers are in your task's instructions):
  * the robot in float32 on MuJoCo Warp of the kit's MuJoCo version, the match on MuJoCo C 3.3.7 in float64 (the
    official twin's parity, bodies/gpu/parity.py): racket paths agree closely, single hits near the rim of the
    strung area, touches near a geom's surface and contacts with the net can come out differently;
  * one robot per world: the other player is a launch state (BallSampler, or a shot of another world: cross-world
    state transfer below); the twin has no score, no point sequence, no serve clock and no camera image (your match
    program sees the ball only through its cameras);
  * the real-limit rules of the match (G2: the joint-velocity and net-collision reflexes that stop a robot, a fallen
    robot held where it lies) do not act: rows execute as sent; tw.fallen reports the match's fall test as data;
  * in a physics step with a hit the touch test is not made (the match tests the ball at its new place, 0.5 mm off
    the strings).

Cross-world state transfer: after a hit, tw.hit holds the ball's state as it leaves the strings (p_out, v_out, w_out)
and its time (time: s on that world's clock); advance(p, v, w, n) flies states n ball steps on (the twin's own
flight), mirror(x) turns a point, velocity or spin to the other half's frame, and launch(ids, p, v, w, at_step=k,
by=OTHER) starts it in worlds ids at the beginning of their control step k. So the shot of one world can be the
incoming ball of any world, at the same time on its clock.

State read and write: snapshot(ids) returns every state of those worlds (robot, execution chain, ball, racket, rules)
as tensors; restore(ids, snap) writes one back (into the same or other worlds).

BallSampler: legal incoming balls in your frame (the other player's serves into your service court, rally shots into
your court), flown with fly() and kept when they do what the rules ask; every range (strike points, speeds,
elevations, spins, landing areas, net clearance) is an argument. sample(n, serve_share) mixes both in the share you
give.
"""
from __future__ import annotations

import math
import os
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), "sim"), "/opt/robot/lib",
           os.path.abspath(os.path.join(HERE, "..", "..", ".."))):
    # the seat: ball.py / court.py next to this file (/opt/ro/lib), bodies.gpu in /opt/robot/lib; a checkout: the
    # sport's sim/ (ball.py, court.py) and the repository root (bodies/gpu)
    if (os.path.isfile(os.path.join(_p, "ball.py")) or os.path.isdir(os.path.join(_p, "bodies", "gpu"))) \
            and _p not in sys.path:
        sys.path.append(_p)

from bodies.gpu import twin as T  # noqa: E402  (torch, torch._dynamo, then warp / mujoco_warp: keep this first)

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

import ball as BL  # noqa: E402
import court as CO  # noqa: E402

wp.init()

# ---------------------------------------------------------------------------------------------- codes and constants
FACE = math.pi / 2                                  # your robot faces the net (+y) at this yaw
SITE, TIP, HAND = "hand_center", "hand_tip", "hand"  # the strings' centre (x axis: face normal, y: width, z: shaft)
HEAD_GEOMS = tuple("hand_" + n for n in CO.RACKET["head"])   # the racket's head: the strings' swept test, not touches
NONE, BOUNCE, CORD, NET, HIT, FRAME, HANDLE, BODY, NET_TOUCH = range(9)       # event codes
EVENTS = ("none", "bounce", "cord", "net", "hit", "frame", "racket_handle", "body", "net_touch")
PARKED, HELD, LIVE, DEAD = range(4)                 # the ball: not in play / on the toss device / in flight / stopped
MODES = ("parked", "held", "live", "dead")
ME, OTHER = 0, 1                                    # the players: this world's robot, the other side (no robot here)
RIGHT, LEFT = 0, 1                                  # the server's half (Rule 17: right = x > 0 in its own frame)
# sim/referee.py (the rules; tests/test_gpu_kit.py checks every value against the referee's)
DROP_SERVE = True
SERVE_STILL_M, AT_REST_M_S, SWING_M_S = 0.30, 0.25, 2.0
SERVE_DECIDE_STEPS, DEAD_STEPS, UNIT_CAP_STEPS = 400, 400, 8800
TOSS_REST_STEPS, TOSS_REACH, TOSS_Z, TOSS_H = 10, 0.9, (0.3, 1.9), (0.0, 1.5)
LET_LIMIT = 3
# sim/g1world.py (tests/test_gpu_kit.py checks them)
PHYS_DT = BL.PHYS_DT
DWELL_STEPS = int(round(BL.DWELL_S / PHYS_DT))
HIT_COOLDOWN = DWELL_STEPS + 1
NET_HALF_T = 0.01
TOUCH_GATE = 2.0
FALL_Z, FALL_UP = 0.45, 0.5
LEAVE_M = 0.0005                                    # the ball leaves the strings this far off them (_check_hit)
# the rules' states, decisions and reasons
IDLE, READY, REST, TOSS, INPLAY, OVER = range(6)
STATES = ("idle", "ready", "rest", "toss", "live", "over")
D_NONE, D_POINT, D_FAULT, D_LET, D_DROPPED = range(5)
DECISIONS = ("none", "point", "fault", "let", "dropped")
REASONS = ("",
           # service faults (referee _serve_fault codes); a fault on the second service is the point (double fault)
           "foot_fault", "drop_position", "drop_not_bounced", "frame", "touched_server", "missed_toss", "net", "out",
           "repeated_let", "undecided",
           # service lets (Rule 22 a) and the toss let fall without a swing (Rule 19 Case 1)
           "let_cord_receiver_racket", "let_cord_receiver_robot", "let_cord_landed_in", "toss_dropped",
           # points (the loser in rules.loser)
           "server_touched_twice", "receiver_struck_service", "service_hit_receiver", "net_touch",
           "not_over_net", "bounced_back", "landed_out", "not_returned", "touched_twice", "struck_before_net",
           "frame_or_handle", "touched_body", "into_net", "dead_not_returned", "dead_not_landed",
           # the point's game-time cap (D9): a let
           "point_cap")
R = {n: i for i, n in enumerate(REASONS)}
TOSS_REFUSALS = ("", "not_your_service", "toss_params", "drop_height", "toss_height", "toss_z", "toss_reach",
                 "toss_behind_baseline", "not_at_rest", "feet")
SPOT_SERVE = (CO.SERVE_SPOT_X, CO.COURT_Y + CO.SERVE_SPOT_BACK)        # referee.SERVE_SPOT / RECEIVE_SPOT (own frame:
SPOT_RECEIVE = (CO.RECEIVE_SPOT_X, CO.COURT_Y + CO.RECEIVE_SPOT_BACK)  # |x| from the centre mark, distance from the net)
PARK = BL.PARK


def spot(role: str, half: int) -> tuple:
    """The pelvis's spot of a point (rule G3, referee.spot) in your frame: role "server" or "receiver", the half of
    the point (RIGHT / LEFT)."""
    x, back = SPOT_SERVE if role == "server" else SPOT_RECEIVE
    return (x if half == RIGHT else -x, -back)


# ---------------------------------------------------------------------------------------------- the flight (Warp)
def _c(x):
    return wp.constant(wp.float64(float(x)))


W_DT, W_G, W_R = _c(BL.PHYS_DT), _c(BL.GRAV), _c(BL.BALL_R)
W_KD, W_KL, W_ALPHA = _c(BL.K_DRAG), _c(BL.K_LIFT), _c(BL.ALPHA)
W_EC, W_MUC, W_EN, W_MUN = _c(BL.E_COURT), _c(BL.MU_COURT), _c(BL.E_NET), _c(BL.MU_NET)
W_RET = _c(-1.0 if BL.RETENTION is None else BL.RETENTION)
W_NETH, W_NETPH, W_POST = _c(CO.NET_H), _c(CO.NET_POST_H), _c(CO.NET_POST)


@wp.func
def _net_top(x: wp.float64) -> wp.float64:
    ax = wp.min(wp.abs(x), W_POST)                       # court.net_top
    return W_NETH + (W_NETPH - W_NETH) * ax / W_POST


@wp.func
def _accel(v: wp.vec3d, w: wp.vec3d) -> wp.vec3d:
    vx = v[0]                                            # ball._accel
    vy = v[1]
    vz = v[2]
    wx = w[0]
    wy = w[1]
    wz = w[2]
    sp = wp.sqrt(vx * vx + vy * vy + vz * vz)
    ax = -W_KD * sp * vx
    ay = -W_KD * sp * vy
    az = -W_G - W_KD * sp * vz
    cx = wy * vz - wz * vy
    cy = wz * vx - wx * vz
    cz = wx * vy - wy * vx
    cn = wp.sqrt(cx * cx + cy * cy + cz * cz)
    if cn > wp.float64(1e-9) and sp > wp.float64(0.1):
        wn = wp.sqrt(wx * wx + wy * wy + wz * wz)
        S = W_R * wn / sp
        cl = S / (wp.float64(2.0) * S + wp.float64(1.0))
        f = W_KL * cl * sp * sp / cn
        ax += f * cx
        ay += f * cy
        az += f * cz
    return wp.vec3d(ax, ay, az)


@wp.func
def _impact(v: wp.vec3d, w: wp.vec3d, n: wp.vec3d, e: wp.float64, mu: wp.float64):
    """ball.impact: the ball (v, w relative to the surface) on a rigid surface of unit normal n."""
    vx = v[0]
    vy = v[1]
    vz = v[2]
    wx = w[0]
    wy = w[1]
    wz = w[2]
    nx = n[0]
    ny = n[1]
    nz = n[2]
    vn = vx * nx + vy * ny + vz * nz
    vo = v
    wo = w
    if vn < wp.float64(0.0):
        rx = -W_R * nx
        ry = -W_R * ny
        rz = -W_R * nz
        ux = vx + (wy * rz - wz * ry)
        uy = vy + (wz * rx - wx * rz)
        uz = vz + (wx * ry - wy * rx)
        un = ux * nx + uy * ny + uz * nz
        tx = ux - un * nx
        ty = uy - un * ny
        tz = uz - un * nz
        tn = wp.sqrt(tx * tx + ty * ty + tz * tz)
        jn = (wp.float64(1.0) + e) * (-vn)
        jx = wp.float64(0.0)
        jy = wp.float64(0.0)
        jz = wp.float64(0.0)
        if tn > wp.float64(1e-12):
            jt = wp.min(mu * jn, tn * W_ALPHA / (wp.float64(1.0) + W_ALPHA))
            jx = -jt * tx / tn
            jy = -jt * ty / tn
            jz = -jt * tz / tn
        vo = wp.vec3d(vx + jn * nx + jx, vy + jn * ny + jy, vz + jn * nz + jz)
        k = wp.float64(1.0) / (W_ALPHA * W_R * W_R)
        wo = wp.vec3d(wx + k * (ry * jz - rz * jy), wy + k * (rz * jx - rx * jz), wz + k * (rx * jy - ry * jx))
    return vo, wo


@wp.func
def _advance(p: wp.vec3d, v: wp.vec3d, w: wp.vec3d):
    """ball.ball_advance: one 1 ms step -> (p', v', w', kind, a, b): kind NONE, BOUNCE (a, b = x, y), CORD (x, z),
    NET (x, z; the ball stops there)."""
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    a = _accel(v, w)
    vx = v[0] + a[0] * W_DT
    vy = v[1] + a[1] * W_DT
    vz = v[2] + a[2] * W_DT
    px = p[0] + vx * W_DT
    py = p[1] + vy * W_DT
    pz = p[2] + vz * W_DT
    po = wp.vec3d(px, py, pz)
    vo = wp.vec3d(vx, vy, vz)
    wo = w
    kind = int(0)
    ea = zero
    eb = zero
    # the net cord (ball._cord)
    y0 = p[1]
    dy = py - p[1]
    xm = p[0] + wp.float64(0.5) * (px - p[0])
    if wp.abs(xm) <= W_POST:
        top = _net_top(xm)
        z0 = p[2] - top
        dz = pz - p[2]
        c = y0 * y0 + z0 * z0 - W_R * W_R
        aa = dy * dy + dz * dz
        if c > zero and aa > zero:
            b = wp.float64(2.0) * (y0 * dy + z0 * dz)
            disc = b * b - wp.float64(4.0) * aa * c
            if disc >= zero:
                s = (-b - wp.sqrt(disc)) / (wp.float64(2.0) * aa)
                if s >= zero and s <= one:
                    cpx = p[0] + s * (px - p[0])
                    cpy = y0 + s * dy
                    cpz = p[2] + s * dz
                    ny = cpy
                    nz = cpz - top
                    nn = wp.sqrt(ny * ny + nz * nz)
                    n = wp.vec3d(zero, ny / nn, nz / nn)
                    if vy * n[1] + vz * n[2] < zero:
                        v2, w2 = _impact(vo, w, n, W_EN, W_MUN)
                        rem = (one - s) * W_DT
                        po = wp.vec3d(cpx + v2[0] * rem, cpy + v2[1] * rem, cpz + v2[2] * rem)
                        vo = v2
                        wo = w2
                        kind = int(2)
                        ea = cpx
                        eb = cpz
    if kind == 0 and ((p[1] > zero) != (py > zero)) and p[1] != py:     # into the net below the cord
        f = p[1] / (p[1] - py)
        xn = p[0] + f * (px - p[0])
        zn = p[2] + f * (pz - p[2])
        if wp.abs(xn) <= W_POST and zn < _net_top(xn) - W_R:
            po = wp.vec3d(xn, zero, wp.max(zn, W_R))
            vo = wp.vec3d(zero, zero, zero)
            wo = wp.vec3d(zero, zero, zero)
            kind = int(3)
            ea = xn
            eb = zn
    if kind == 0 and pz < W_R and vz < zero:                            # the court bounce
        f = one
        if p[2] != pz:
            f = (p[2] - W_R) / (p[2] - pz)
        f = wp.min(wp.max(f, zero), one)
        cx = p[0] + f * (px - p[0])
        cy = p[1] + f * (py - p[1])
        v2 = vo
        w2 = w
        if W_RET < zero:
            v2, w2 = _impact(vo, w, wp.vec3d(zero, zero, one), W_EC, W_MUC)
        else:
            v2 = wp.vec3d(vx * W_RET, vy * W_RET, -W_EC * vz)
        rem = (one - f) * W_DT
        po = wp.vec3d(cx + v2[0] * rem, cy + v2[1] * rem, W_R + v2[2] * rem)
        vo = v2
        wo = w2
        kind = int(1)
        ea = cx
        eb = cy
    return po, vo, wo, kind, ea, eb


@wp.func
def _v3(a: wp.array2d(dtype=wp.float64), i: int) -> wp.vec3d:
    return wp.vec3d(a[i, 0], a[i, 1], a[i, 2])


@wp.func
def _put(a: wp.array2d(dtype=wp.float64), i: int, x: wp.vec3d):
    a[i, 0] = x[0]
    a[i, 1] = x[1]
    a[i, 2] = x[2]


@wp.kernel
def _step_kernel(P: wp.array2d(dtype=wp.float64), V: wp.array2d(dtype=wp.float64), W: wp.array2d(dtype=wp.float64),
                 live: wp.array(dtype=wp.int32), P1: wp.array2d(dtype=wp.float64), V1: wp.array2d(dtype=wp.float64),
                 W1: wp.array2d(dtype=wp.float64), kind: wp.array(dtype=wp.int32), ea: wp.array(dtype=wp.float64),
                 eb: wp.array(dtype=wp.float64)):
    i = wp.tid()
    p = _v3(P, i)
    v = _v3(V, i)
    w = _v3(W, i)
    kind[i] = 0
    ea[i] = wp.float64(0.0)
    eb[i] = wp.float64(0.0)
    if live[i] == 0:
        _put(P1, i, p)
        _put(V1, i, v)
        _put(W1, i, w)
        return
    po, vo, wo, k, a, b = _advance(p, v, w)
    _put(P1, i, po)
    _put(V1, i, vo)
    _put(W1, i, wo)
    kind[i] = k
    ea[i] = a
    eb[i] = b


@wp.kernel
def _advance_kernel(P: wp.array2d(dtype=wp.float64), V: wp.array2d(dtype=wp.float64),
                    W: wp.array2d(dtype=wp.float64), n: wp.array(dtype=wp.int32), dead: wp.array(dtype=wp.int32)):
    i = wp.tid()
    p = _v3(P, i)
    v = _v3(V, i)
    w = _v3(W, i)
    k = int(0)
    while k < n[i] and dead[i] == 0:
        po, vo, wo, kind, a, b = _advance(p, v, w)
        p = po
        v = vo
        w = wo
        if kind == 3:
            dead[i] = 1
        k = k + 1
    _put(P, i, p)
    _put(V, i, v)
    _put(W, i, w)


@wp.kernel
def _fly_kernel(P0: wp.array2d(dtype=wp.float64), V0: wp.array2d(dtype=wp.float64), W0: wp.array2d(dtype=wp.float64),
                active: wp.array(dtype=wp.int32), n_max: int,
                kind: wp.array(dtype=wp.int32), end: wp.array2d(dtype=wp.float64), t_end: wp.array(dtype=wp.float64),
                clear: wp.array(dtype=wp.float64), crossed: wp.array(dtype=wp.int32), x_net: wp.array(dtype=wp.float64),
                cord: wp.array(dtype=wp.int32), apex: wp.array(dtype=wp.float64), Pe: wp.array2d(dtype=wp.float64),
                Ve: wp.array2d(dtype=wp.float64), We: wp.array2d(dtype=wp.float64)):
    """ball.first_landing for every ball: the first bounce (kind BOUNCE, end x, y) or the net (NET, end x, z), its
    time, the clearance over the cord where it first crosses y = 0, whether it touched the cord, its apex and its
    state just after that event."""
    i = wp.tid()
    zero = wp.float64(0.0)
    kind[i] = 0
    t_end[i] = wp.float64(-1.0)
    clear[i] = wp.float64(-1e9)
    crossed[i] = 0
    x_net[i] = zero
    cord[i] = 0
    p = _v3(P0, i)
    v = _v3(V0, i)
    w = _v3(W0, i)
    apex[i] = p[2]
    if active[i] == 0:
        return
    k = int(0)
    done = int(0)
    while k < n_max and done == 0:
        p0 = p
        po, vo, wo, ev, a, b = _advance(p, v, w)
        p = po
        v = vo
        w = wo
        apex[i] = wp.max(apex[i], p[2])
        if crossed[i] == 0 and ((p0[1] > zero) != (p[1] > zero)) and p0[1] != p[1]:
            f = p0[1] / (p0[1] - p[1])
            xn = p0[0] + f * (p[0] - p0[0])
            zn = p0[2] + f * (p[2] - p0[2])
            clear[i] = zn - W_R - _net_top(xn)
            x_net[i] = xn
            crossed[i] = 1
        if ev == 2:
            cord[i] = 1
        if ev == 1 or ev == 3:
            kind[i] = ev
            end[i, 0] = a
            end[i, 1] = b
            t_end[i] = wp.float64(k + 1) * W_DT
            done = 1
        k = k + 1
    _put(Pe, i, p)
    _put(Ve, i, v)
    _put(We, i, w)


def _wp_device(dev: torch.device) -> str:
    return "cpu" if dev.type == "cpu" else f"cuda:{dev.index or 0}"


class _torch_stream:
    """Warp's launch ordered with torch: on a given Warp stream (a twin's own, which its torch work also runs on), or,
    without one, after torch's current stream has finished and synchronised before torch reads the results."""

    def __init__(self, dev: torch.device, stream=None):
        self.dev, self.stream, self.s = dev, stream, None

    def __enter__(self):
        if self.dev.type == "cpu":
            return self
        if self.stream is not None:
            self.s = wp.ScopedStream(self.stream)
            self.s.__enter__()
        else:
            torch.cuda.current_stream(self.dev).synchronize()
        return self

    def __exit__(self, *a):
        if self.s is not None:
            self.s.__exit__(*a)
        elif self.dev.type != "cpu":
            wp.synchronize_device(_wp_device(self.dev))
        return False


def _f64(x, dev, n=None):
    t = torch.as_tensor(x, dtype=torch.float64, device=dev)
    if n is not None and t.dim() == 1:
        t = t.expand(n, -1)
    return t.contiguous()


def fly(p, v, w=None, mask=None, max_s: float = 6.0, stream=None) -> dict:
    """The ball-only flight of every (p, v, w) (N, 3) to its first bounce or the net, in the match's 1 ms steps
    (float64; one Warp kernel, a thread per ball), as ball.first_landing: kind (BOUNCE / NET, NONE if still in the air
    after max_s or not in mask), end (the bounce's x, y, or where it met the net: x, z), t (s), clear (the height over
    the cord where it first crosses the net plane, -1e9 if it does not), x_net (where it crosses), cord (it touched the
    cord), apex (its highest centre), and p / v / w just after that event."""
    dev = torch.as_tensor(p).device
    P = _f64(p, dev)
    N = P.shape[0]
    V = _f64(v, dev)
    Wv = torch.zeros_like(P) if w is None else _f64(w, dev)
    if Wv.shape[0] != N:
        Wv = Wv.expand(N, 3).contiguous()
    act = torch.ones(N, dtype=torch.int32, device=dev) if mask is None else mask.to(torch.int32).contiguous()
    f64, i32 = torch.float64, torch.int32
    out = {"kind": torch.zeros(N, dtype=i32, device=dev), "end": torch.zeros(N, 2, dtype=f64, device=dev),
           "t": torch.zeros(N, dtype=f64, device=dev), "clear": torch.zeros(N, dtype=f64, device=dev),
           "crossed": torch.zeros(N, dtype=i32, device=dev), "x_net": torch.zeros(N, dtype=f64, device=dev),
           "cord": torch.zeros(N, dtype=i32, device=dev), "apex": torch.zeros(N, dtype=f64, device=dev),
           "p": torch.zeros(N, 3, dtype=f64, device=dev), "v": torch.zeros(N, 3, dtype=f64, device=dev),
           "w": torch.zeros(N, 3, dtype=f64, device=dev)}
    if N == 0:
        return out
    Wf = wp.from_torch
    with _torch_stream(dev, stream):
        wp.launch(_fly_kernel, dim=N, device=_wp_device(dev),
                  inputs=[Wf(P), Wf(V), Wf(Wv), Wf(act), int(round(max_s / PHYS_DT))],
                  outputs=[Wf(out["kind"]), Wf(out["end"]), Wf(out["t"]), Wf(out["clear"]), Wf(out["crossed"]),
                           Wf(out["x_net"]), Wf(out["cord"]), Wf(out["apex"]), Wf(out["p"]), Wf(out["v"]),
                           Wf(out["w"])])
    out["cord"] = out["cord"].bool()
    out["crossed"] = out["crossed"].bool()
    return out


def advance(p, v, w, n, stream=None):
    """States (N, 3) flown n ball steps on (an int, or one per state), as the twin flies them (bounces and the net
    cord included; a ball into the net stops there). Returns p, v, w (float64) and dead (N,) bool."""
    dev = torch.as_tensor(p).device
    P = _f64(p, dev).clone()
    N = P.shape[0]
    V = _f64(v, dev).clone()
    Wv = _f64(w, dev).clone() if w is not None else torch.zeros_like(P)
    nn = torch.as_tensor(n, device=dev).to(torch.int32).expand(N).contiguous()
    dead = torch.zeros(N, dtype=torch.int32, device=dev)
    if N:
        Wf = wp.from_torch
        with _torch_stream(dev, stream):
            wp.launch(_advance_kernel, dim=N, device=_wp_device(dev), inputs=[Wf(P), Wf(V), Wf(Wv), Wf(nn), Wf(dead)])
    return P, V, Wv, dead.bool()


def flight_step(p, v, w, stream=None):
    """One ball step (ball.ball_advance) of every ball (N, 3): p', v', w', kind (NONE / BOUNCE / CORD / NET), a, b
    (the event's x, y or x, z)."""
    dev = torch.as_tensor(p).device
    P, V, Wv = _f64(p, dev), _f64(v, dev), _f64(w, dev)
    N = P.shape[0]
    out = [torch.zeros_like(P), torch.zeros_like(P), torch.zeros_like(P), torch.zeros(N, dtype=torch.int32, device=dev),
           torch.zeros(N, dtype=torch.float64, device=dev), torch.zeros(N, dtype=torch.float64, device=dev)]
    live = torch.ones(N, dtype=torch.int32, device=dev)
    if N:
        Wf = wp.from_torch
        with _torch_stream(dev, stream):
            wp.launch(_step_kernel, dim=N, device=_wp_device(dev), inputs=[Wf(P), Wf(V), Wf(Wv), Wf(live)],
                      outputs=[Wf(x) for x in out])
    return tuple(out)


# ---------------------------------------------------------------------------------------------- the racket (torch)
def _cross(a, b):
    return torch.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1)


def _dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def impact(v, w, n, e, mu):
    """ball.impact on tensors (N, 3), float64: the ball (v, w relative to the surface) on a rigid surface of unit
    normal n (towards the ball), normal restitution e, Coulomb friction mu (numbers or (N,)). Returns (v', w')."""
    e = torch.as_tensor(e, dtype=v.dtype, device=v.device).expand(v.shape[:-1])
    mu = torch.as_tensor(mu, dtype=v.dtype, device=v.device).expand(v.shape[:-1])
    vn = _dot(v, n)
    r = -BL.BALL_R * n
    u = v + _cross(w, r)
    un = _dot(u, n)
    t = u - un[..., None] * n
    tn = torch.sqrt(_dot(t, t))
    jn = (1.0 + e) * (-vn)
    slip = tn > 1e-12
    jt = torch.minimum(mu * jn, tn * BL.ALPHA / (1.0 + BL.ALPHA))
    j = torch.where(slip[..., None], -jt[..., None] * t / torch.where(slip, tn, 1.0)[..., None], 0.0)
    v2 = v + jn[..., None] * n + j
    k = 1.0 / (BL.ALPHA * BL.BALL_R * BL.BALL_R)
    w2 = w + k * _cross(r, j)
    go = (vn < 0)[..., None]
    return torch.where(go, v2, v), torch.where(go, w2, w)


def racket_impact(v_ball, w_ball, n_out, v_racket, offcentre2, m_eff):
    """ball.racket_impact on tensors (N, 3) / (N,), float64: the ball after the strings (normal n_out towards the
    ball, the strings' point moving at v_racket, the off-centre measure offcentre2 <= 1, the robot's effective mass
    m_eff there). Returns v_out, w_out, e (the strings' restitution there), e_A (apparent), J (the impulse on the
    ball; the racket gets -J)."""
    e = BL.E_STRINGS * (1.0 - BL.OFFCENTRE_LOSS * offcentre2)
    r = BL.BALL_M / torch.clamp(m_eff, min=1e-6)
    eA = (e - r) / (1.0 + r)
    u2, w2 = impact(v_ball - v_racket, w_ball, n_out, torch.clamp(eA, min=0.0), BL.MU_RACKET)
    v_out = u2 + v_racket
    return v_out, w2, e, eA, BL.BALL_M * (v_out - v_ball)


def mirror(x: torch.Tensor) -> torch.Tensor:
    """A point, velocity or spin (..., 3) from one half's frame to the other's (180 degrees about z)."""
    return torch.cat([-x[..., :2], x[..., 2:]], -1)


def in_box(x, y, half):
    """ball.in_box on tensors: in the RECEIVER's own frame, the service court diagonally opposite a server on its half
    (RIGHT / LEFT; lines are in)."""
    half = torch.as_tensor(half, device=x.device)
    z = torch.zeros_like(x)
    lo = torch.where(half == RIGHT, z, z - CO.COURT_X)
    hi = torch.where(half == RIGHT, z + CO.COURT_X, z)
    return (lo <= x) & (x <= hi) & (-CO.SERVICE_Y <= y) & (y < 0.0)


def in_court(x, y, side):
    """ball.in_court on tensors: side +1 the far singles court (y > 0), -1 one's own (lines are in)."""
    return (x.abs() <= CO.COURT_X) & (0.0 < side * y) & (side * y <= CO.COURT_Y)


def net_top(x):
    return CO.NET_H + (CO.NET_POST_H - CO.NET_H) * torch.clamp(x.abs(), max=CO.NET_POST) / CO.NET_POST


# ---------------------------------------------------------------------------------------------- the rules
class Rules:
    """The referee's rules on one world's ball (sim/referee.py Game._scan, _serve_event, _rally_event, _serve_fault,
    _serve_let, _referee_time), per world, in your frame; ME is this world's robot, OTHER the other side (no robot
    here: its shots arrive as launches). Tensors (N,): state (STATES), serve_phase, server, half, serve_no, lets,
    struck, drop_bounced, cord, swing, expect, last_hitter, bounces (N, 2: ME, OTHER), k0 (the point's first step),
    last_event_k; and the last decision: decision (DECISIONS), loser (ME / OTHER, -1 for none), reason (REASONS),
    fault (the last fault's reason), decided_k; decided_now (N,) bool: a decision in the current step() call."""

    FIELDS = ("state", "serve_phase", "server", "half", "serve_no", "lets", "struck", "struck_k", "drop_bounced",
              "cord", "swing", "pelvis0", "expect", "last_hitter", "bounces", "k0", "last_event_k", "hits", "pending",
              "decision", "loser", "reason", "fault", "decided_k", "decided_now")

    def __init__(self, n: int, device="cpu"):
        dev = self.dev = torch.device(device)
        self.n = n
        L, B = torch.long, torch.bool
        z = lambda dt=L: torch.zeros(n, dtype=dt, device=dev)  # noqa: E731
        self.state, self.serve_phase, self.server, self.half = z(), z(B), z(), z()
        self.serve_no, self.lets, self.struck, self.struck_k = torch.ones(n, dtype=L, device=dev), z(), z(B), z()
        self.drop_bounced, self.cord, self.swing = z(B), z(B), z(B)
        self.pelvis0 = torch.zeros(n, 2, dtype=torch.float64, device=dev)
        self.expect, self.last_hitter = z(), torch.full((n,), -1, dtype=L, device=dev)
        self.bounces = torch.zeros(n, 2, dtype=L, device=dev)
        self.k0, self.last_event_k, self.hits, self.pending = z(), z(), z(), z(B)
        self.decision, self.loser = z(), torch.full((n,), -1, dtype=L, device=dev)
        self.reason, self.fault, self.decided_k, self.decided_now = z(), z(), z(), z(B)
        self._clear = z(B)                                 # the ball to be parked now (a fault, a let, a drop)

    def _ids(self, ids):
        return torch.arange(self.n, device=self.dev) if ids is None else \
            torch.as_tensor(ids, device=self.dev).long().reshape(-1)

    def _set(self, ids, **kw):
        for k, v in kw.items():
            a = getattr(self, k)
            a[ids] = torch.as_tensor(v, dtype=a.dtype, device=self.dev)

    # ---------------------------------------------------------------- starting
    def idle(self, ids=None):
        """No rules for worlds ids: their balls only fly."""
        i = self._ids(ids)
        self._set(i, state=IDLE, pending=False)

    def start_point(self, ids, server, half, k, serve_no=1):
        """A new point (referee _start_point / _new_serve): server ME or OTHER on half RIGHT / LEFT, the first (or
        second) service; at step k of those worlds. ME serving: toss(); OTHER serving: its served ball arrives with
        launch(by=OTHER, serve=True)."""
        i = self._ids(ids)
        server = torch.as_tensor(server, device=self.dev).long().expand(len(i))
        self._set(i, state=READY, serve_phase=True, half=torch.as_tensor(half, device=self.dev).long().expand(len(i)),
                  serve_no=serve_no, lets=0, struck=False, drop_bounced=False, cord=False, swing=False,
                  last_hitter=-1, bounces=0, hits=0, pending=False, decision=D_NONE, loser=-1, reason=0)
        self.server[i] = server
        self.expect[i] = 1 - server
        self.k0[i] = torch.as_tensor(k, device=self.dev).long().expand(len(i))
        self.last_event_k[i] = self.k0[i]

    def struck_by(self, ids, by, k, serve: bool = False, half=None, serve_no=None):
        """A ball just struck by `by` (ME / OTHER) enters worlds ids at step k: a service (serve=True: of server `by`
        on `half`, in flight towards the service court) or a rally shot (the other player to play it)."""
        i = self._ids(ids)
        by = torch.as_tensor(by, device=self.dev).long().expand(len(i))
        if serve:
            if half is None:
                raise ValueError("a service needs its half")
            self.start_point(i, by, half, k, serve_no if serve_no is not None else 1)
            self._set(i, state=INPLAY, struck=True, drop_bounced=True, struck_k=k, hits=1)
            self.last_hitter[i] = by
        else:
            fresh = (self.state[i] == IDLE) | (self.state[i] == OVER)
            self.k0[i] = torch.where(fresh, torch.as_tensor(k, device=self.dev).long(), self.k0[i])
            self._set(i, state=INPLAY, serve_phase=False, struck=True, bounces=0, pending=False, decision=D_NONE,
                      loser=-1, reason=0)
            self.last_hitter[i] = by
            self.expect[i] = 1 - by
            self.hits[i] += 1
        self.last_event_k[i] = torch.as_tensor(k, device=self.dev).long()

    # ---------------------------------------------------------------- decisions
    def _decide(self, m, k, decision, reason, loser=None):
        m = m & ~self.pending
        if not bool(m.any()):
            return m
        self.decision = torch.where(m, decision, self.decision)
        self.reason = torch.where(m, reason if torch.is_tensor(reason) else torch.full_like(self.reason, reason),
                                  self.reason)
        lo = torch.full_like(self.loser, -1) if loser is None else \
            (loser if torch.is_tensor(loser) else torch.full_like(self.loser, loser))
        self.loser = torch.where(m, lo, self.loser)
        self.decided_k = torch.where(m, k, self.decided_k)
        self.decided_now |= m
        return m

    def _point(self, m, k, loser, reason):
        m = self._decide(m, k, D_POINT, reason, loser)
        self.pending |= m
        return m

    def _fault(self, m, k, reason):
        """referee._serve_fault: the second service's fault is the point (the server loses)."""
        m = m & ~self.pending
        if not bool(m.any()):
            return
        reason = reason if torch.is_tensor(reason) else torch.full_like(self.reason, reason)
        self.fault = torch.where(m, reason, self.fault)
        double = m & (self.serve_no >= 2)
        self._point(double, k, self.server, reason)
        single = m & ~double
        self._decide(single, k, D_FAULT, reason)
        self.serve_no = torch.where(single, 2, self.serve_no)
        self._again(single)

    def _let(self, m, k, reason):
        """referee._serve_let: the LET_LIMIT-th let since the last point is a fault."""
        m = m & ~self.pending
        if not bool(m.any()):
            return
        self.lets = torch.where(m, self.lets + 1, self.lets)
        rep = m & (self.lets >= LET_LIMIT)
        self.lets = torch.where(rep, 0, self.lets)
        self._fault(rep, k, R["repeated_let"])
        let = m & ~rep
        self._decide(let, k, D_LET, reason)
        self._again(let)

    def _again(self, m):
        """A new service of the same point (referee _new_serve): the ball parked."""
        self.state = torch.where(m, READY, self.state)
        for f in ("struck", "drop_bounced", "cord", "swing"):
            setattr(self, f, getattr(self, f) & ~m)
        self._clear |= m

    # ---------------------------------------------------------------- one physics step
    def physics_step(self, k, kinds, sides, xs, ys, pos_y, net_touch, racket_speed=None, foot_bad=None,
                     pelvis_xy=None):
        """One physics step's events (referee _scan): kinds / sides / xs / ys (N, E) the step's ball events in order
        (flight, racket, touch; NONE where none; x, y of a bounce, the ball's position x, y of the others), pos_y
        (N, E) the hit's y, net_touch (N,) your robot touching the net; racket_speed, foot_bad (your feet's
        problem: Rule 16 / 18), pelvis_xy for the service (your service only)."""
        tracking = (self.state != IDLE) & (self.state != OVER) & ~self.pending
        if not bool(tracking.any()):
            return
        mine = self.server == ME
        if racket_speed is not None:                                   # Rule 19 b: a swing while the toss is up
            self.swing |= tracking & mine & (self.state == TOSS) & (racket_speed > SWING_M_S)
        if foot_bad is not None:
            m = tracking & mine & ((self.state == TOSS) | (self.state == INPLAY)) & self.serve_phase & ~self.struck
            moved = torch.linalg.vector_norm(pelvis_xy - self.pelvis0, dim=-1) > SERVE_STILL_M
            self._fault(m & (foot_bad | moved), k, R["foot_fault"])
        live = lambda: (self.state == INPLAY) & ~self.pending  # noqa: E731
        self._point(net_touch & live(), k, ME, R["net_touch"])        # Rule 24 g
        for j in range(kinds.shape[1]):
            open_ = ((self.state == TOSS) | (self.state == INPLAY)) & ~self.pending
            m = open_ & (kinds[:, j] != NONE)
            if not bool(m.any()):
                continue
            self.last_event_k = torch.where(m, k, self.last_event_k)
            sv = m & self.serve_phase
            self._serve_event(sv, k, kinds[:, j], sides[:, j], xs[:, j], ys[:, j])
            self._rally_event(m & ~sv, k, kinds[:, j], sides[:, j], xs[:, j], ys[:, j], pos_y[:, j])

    def _serve_event(self, m, k, kind, side, x, y):
        """referee._serve_event: every mask from the state before the event, one decision per world."""
        if not bool(m.any()):
            return
        srv, rcv = self.server, 1 - self.server
        done = torch.zeros_like(m)

        def take(mask):
            mask = mask & ~done
            done.__ior__(mask)
            return mask
        A = m & ~self.struck                                            # the toss in the air
        db, swing0 = self.drop_bounced.clone(), self.swing.clone()
        yes = torch.ones_like(db)
        ysrv = torch.where(srv == ME, y, -y)
        if DROP_SERVE:
            b = A & (kind == BOUNCE) & ~db
            self._fault(take(b & (ysrv >= -CO.COURT_Y)), k, R["drop_position"])
            self.drop_bounced |= take(b)
            self._fault(take(A & (kind == HIT) & (side == srv) & ~db), k, R["drop_not_bounced"])
        h = take(A & (kind == HIT) & (side == srv) & (db if DROP_SERVE else yes))
        self.struck |= h
        self.struck_k = torch.where(h, k, self.struck_k)
        self.state = torch.where(h, INPLAY, self.state)
        self.last_hitter = torch.where(h, srv, self.last_hitter)
        self.hits = self.hits + h.long()
        self._fault(take(A & ((kind == FRAME) | (kind == HANDLE))), k, R["frame"])
        self._fault(take(A & (kind == BODY)), k, R["touched_server"])
        b2 = A & (kind == BOUNCE) & (db if DROP_SERVE else yes)
        self._fault(take(b2 & swing0), k, R["missed_toss"])
        self._again(self._decide(take(b2), k, D_DROPPED, R["toss_dropped"]))
        take(A)                                                         # the rest (cord, net, the other's hit): nothing
        Bm = m & ~A                                                      # the service in flight
        cord0 = self.cord | (Bm & (kind == CORD))
        self.cord = cord0
        take(Bm & (kind == CORD))
        self._fault(take(Bm & (kind == NET)), k, R["net"])
        hit = Bm & (kind == HIT)
        self._point(take(hit & (side == srv)), k, srv, R["server_touched_twice"])
        self._let(take(hit & cord0), k, R["let_cord_receiver_racket"])
        self._point(take(hit), k, rcv, R["receiver_struck_service"])
        tch = Bm & ((kind == FRAME) | (kind == HANDLE) | (kind == BODY))
        self._fault(take(tch & (side == srv)), k, R["touched_server"])
        self._let(take(tch & cord0), k, R["let_cord_receiver_robot"])
        self._point(take(tch), k, rcv, R["service_hit_receiver"])
        bo = Bm & (kind == BOUNCE)
        xr, yr = torch.where(rcv == ME, x, -x), torch.where(rcv == ME, y, -y)
        inb = in_box(xr, yr, self.half)
        self._fault(take(bo & ~inb), k, R["out"])
        self._let(take(bo & cord0), k, R["let_cord_landed_in"])
        good = take(bo)
        self.serve_phase = self.serve_phase & ~good
        self.expect = torch.where(good, rcv, self.expect)
        self.bounces = torch.where(good[:, None], torch.stack([(rcv == ME).long(), (rcv == OTHER).long()], -1),
                                   self.bounces)

    def _rally_event(self, m, k, kind, side, x, y, pos_y):
        """referee._rally_event: every mask from the state before the event, one decision per world."""
        if not bool(m.any()):
            return
        exp, hitter = self.expect.clone(), self.last_hitter.clone()
        e1 = exp.clamp(0, 1)[:, None]
        bexp = self.bounces.gather(1, e1)[:, 0]
        b = m & (kind == BOUNCE)
        half_side = torch.where(y < 0, ME, OTHER)
        r1 = b & (half_side == hitter) & (bexp == 0)
        self._point(r1, k, hitter, R["not_over_net"])
        r2 = b & ~r1 & (half_side != exp)
        self._point(r2, k, exp, R["bounced_back"])
        cnt = b & ~r1 & ~r2
        nb = bexp + cnt.long()
        self.bounces = self.bounces.scatter(1, e1, nb[:, None])
        xo, yo = torch.where(exp == ME, x, -x), torch.where(exp == ME, y, -y)
        out = cnt & (nb == 1) & ~in_court(xo, yo, -1)
        self._point(out, k, hitter, R["landed_out"])
        self._point(cnt & ~out & (nb > CO.BOUNCES), k, exp, R["not_returned"])
        h = m & (kind == HIT)
        twice = h & (side != exp)
        self._point(twice, k, side, R["touched_twice"])
        ys = torch.where(side == ME, pos_y, -pos_y)
        early = h & ~twice & (ys > 0.0)
        self._point(early, k, side, R["struck_before_net"])
        ok = h & ~twice & ~early
        self.last_hitter = torch.where(ok, side, self.last_hitter)
        self.expect = torch.where(ok, 1 - side, self.expect)
        self.bounces = torch.where(ok[:, None], 0, self.bounces)
        self.hits = self.hits + ok.long()
        self._point(m & ((kind == FRAME) | (kind == HANDLE)), k, side, R["frame_or_handle"])
        self._point(m & (kind == BODY), k, side, R["touched_body"])
        self._point(m & (kind == NET), k, hitter, R["into_net"])

    # ---------------------------------------------------------------- the end of a control step
    def control_end(self, k, ball_live):
        """referee._referee_time after a control step (k: the steps done), then the point's end: returns the worlds
        whose ball is parked now (a point decided in this step)."""
        tracking = (self.state != IDLE) & (self.state != OVER) & ~self.pending
        m = self._decide(tracking & (k - self.k0 >= UNIT_CAP_STEPS), k, D_LET, R["point_cap"])
        self.pending |= m
        play = tracking & ~m & ((self.state == TOSS) | (self.state == INPLAY))
        und = play & self.serve_phase & self.struck & (k - self.struck_k >= SERVE_DECIDE_STEPS)
        self._fault(und, k, R["undecided"])
        rally = play & ~self.serve_phase & (~ball_live | (k - self.last_event_k > DEAD_STEPS))
        exp = self.expect.clamp(0, 1)
        bexp = self.bounces.gather(1, exp[:, None])[:, 0]
        self._point(rally & (bexp >= 1), k, self.expect, R["dead_not_returned"])
        self._point(rally & (bexp < 1), k, self.last_hitter, R["dead_not_landed"])
        done = self.pending.clone()
        self.state = torch.where(done, OVER, self.state)
        self.pending = torch.zeros_like(self.pending)
        return done

    def state_dict(self, ids=None) -> dict:
        i = self._ids(ids)
        return {f: getattr(self, f)[i].clone() for f in self.FIELDS}

    def load(self, ids, sd: dict):
        i = self._ids(ids)
        for f in self.FIELDS:
            getattr(self, f)[i] = sd[f].to(self.dev)


# ---------------------------------------------------------------------------------------------- the model
def _touch_geoms(m: mujoco.MjModel, prefix: str = "") -> list:
    """The robot's geoms the ball can touch (g1world Robot.touch_geoms): every collision geom of the robot but the
    racket's head (the strings' swept test) and the feet's strike-sensing boxes, sorted by id."""
    out = []
    head = {prefix + h for h in HEAD_GEOMS}
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) == 0:
            continue
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name in head or "foot_strike" in name:
            continue
        out.append(name)
    return out


def venue_elements(net: bool = True) -> list:
    """The venue's solid parts that a robot of the match meets (g1world.venue_xml): the net (two boxes whose top
    follows the cord from the posts to the strap) and its posts, as MJCF elements (the match's geometry and contact
    classes)."""
    out = []
    if not net:
        return out
    P, H0, H1 = CO.NET_POST, CO.NET_H, CO.NET_POST_H
    th = math.atan2(H1 - H0, P)
    hz = H1 / 2 + 0.06
    for sx, nm in ((1, "net_r"), (-1, "net_l")):
        a = -sx * th
        mx, mz = sx * P / 2, (H0 + H1) / 2
        cx, cz = mx - hz * (-math.sin(a)), mz - hz * math.cos(a)
        q = (math.cos(a / 2), 0.0, math.sin(a / 2), 0.0)
        out.append(ET.Element("geom", name=nm, type="box", pos=f"{cx!r} 0 {cz!r}", quat=" ".join(repr(x) for x in q),
                              size=f"{P / 2 / math.cos(th)!r} {NET_HALF_T} {hz!r}", contype="0", conaffinity="5",
                              rgba="0.08 0.08 0.1 0.45"))
    for sx in (-1, 1):
        out.append(ET.Element("geom", name=f"post{'r' if sx > 0 else 'l'}", type="cylinder",
                              pos=f"{sx * P!r} 0 {(H1 + 0.025) / 2!r}", size=f"{CO.STICK_R} {(H1 + 0.025) / 2!r}",
                              contype="0", conaffinity="5", rgba="0.2 0.2 0.22 1"))
    return out


def court_xml(model, body_touch: bool = True, net: bool = True, prefix: str = "") -> str:
    """The twin model (an MJCF path or string) with the venue: the net and posts (solid), the ball (a mocap sphere
    without contacts) and, with body_touch, one distance sensor between the ball and each geom it can touch."""
    s = str(model)
    xml = s if s.lstrip().startswith("<") else open(os.fspath(model)).read()
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    for el in venue_elements(net):
        world.append(el)
    b = ET.SubElement(world, "body", name="ball", mocap="true", pos=" ".join(repr(float(x)) for x in PARK))
    ET.SubElement(b, "geom", name="ball", type="sphere", size=repr(BL.BALL_R), contype="0", conaffinity="0",
                  group="5", rgba=" ".join(str(c) for c in CO.BALL["rgb"]) + " 1")
    if body_touch:
        m0 = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        sens = root.find("sensor")
        if sens is None:
            sens = ET.SubElement(root, "sensor")
        for g in _touch_geoms(m0, prefix):
            ET.SubElement(sens, "distance", name="balltouch_" + g, geom1="ball", geom2=g, cutoff="0.05")
    return ET.tostring(root, encoding="unicode")


# ---------------------------------------------------------------------------------------------- the twin
class BallTwin(T.GpuTwin):
    """GpuTwin with the match's ball, net, toss device and rules in every world (module docstring). Extra arguments:
    body_touch (the ball's touch test on your robot, default True), net (the net and posts as solid bodies, default
    True), rules (the referee's rules on the ball, default True).

    The ball (N,): ball_p / ball_v / ball_w (float64, your frame), ball_mode (MODES).
    launch(ids, p, v, w, at_step=None, by=None, serve=False, half=None): balls in flight from p, v, w ((k, 3) or (3,)),
      now or at the beginning of control step at_step of those worlds; by: who just struck it (ME / OTHER: the rules
      take it as a shot of that player, a service with serve=True on half), None: the ball only flies (no rules).
    toss(ids, pos, height=0.0): your service's toss device (rules must be at READY with you serving: start_point);
      returns (N,) refusal codes (TOSS_REFUSALS; 0 = accepted).
    hold(ids, p), clear(ids): the ball at rest at p (not in play) / not in play.
    place(ids, role, half): your robot standing still in the ready pose at the referee's spot (rule G3).
    start_point(ids, server, half, serve_no=1): the rules of a new point (rules.start_point at the worlds' steps).
    After each step() (all the step's control steps):
      events (dict): kind (N, 9) bool, each event kind of this call; bounce (N, 2) the last bounce's x, y; cord / net
        (N, 2) x, z; frame (N, 3); touch_geom (N,) the last touching geom's id (-1 none); event (N,) the last kind,
        event_step its control step; first (N,) the first event of the call, first_time its time (s, the end of its
        physics step on that world's clock);
      hit (dict): the last hit per world (pos: where the ball's centre met the plane, p_out / v_out / w_out: the ball
        leaving the strings, v_in, racket_vel, normal, offcentre, e, e_apparent, m_eff, impulse, step, time: s on
        that world's clock); hit_now (N,) bool: a hit in this call;
      ret (dict): the hit's ball flown to its first bounce or the net (fly()): kind, end, t, clear, cord, good (the
        bounce inside the service court of the point when it is your service, else inside the far court; not into
        the net);
      rules (Rules): the state and decisions (rules.decided_now: a decision in this call);
      fallen (N,) bool: the match's fall test (pelvis below 0.45 m or tilted beyond 60 degrees) since the last
        place / reset; net_touched (N,) bool: a net touch in this call."""

    def __init__(self, model, chain, num_envs: int = 1024, device: str = "cuda:0", body_touch: bool = True,
                 net: bool = True, rules: bool = True, **kw):
        self._ready = False
        c = chain if isinstance(chain, T.Chain) else T.Chain.from_json(chain)
        prefix = kw.get("prefix") or c.prefix or ""
        mj = mujoco.MjModel.from_xml_string(court_xml(model, body_touch, net, prefix))
        super().__init__(mj, c, num_envs=num_envs, device=device, **kw)
        m, dev, N = self.m, self.dev, self.n_envs
        self.body_touch, self.net, self.use_rules = bool(body_touch), bool(net), bool(rules)
        name = lambda t, n: mujoco.mj_name2id(m, t, n)  # noqa: E731
        self.site_id = name(mujoco.mjtObj.mjOBJ_SITE, prefix + SITE)
        self.tip_id = name(mujoco.mjtObj.mjOBJ_SITE, prefix + TIP)
        self.hand_id = name(mujoco.mjtObj.mjOBJ_BODY, prefix + HAND)
        self.pelvis_id = int(m.body_rootid[self.hand_id])
        if min(self.site_id, self.tip_id, self.hand_id) < 0:
            raise KeyError("the racket's sites or body are missing from the model")
        self.rk_root = int(m.body_rootid[self.hand_id])
        chain_bodies, b = set(), self.hand_id
        while b > 0:
            chain_bodies.add(b)
            b = int(m.body_parentid[b])
        self.dof_mask = torch.as_tensor([int(m.dof_bodyid[j]) in chain_bodies for j in range(m.nv)], device=dev)
        self.ball_mocap = int(m.body_mocapid[name(mujoco.mjtObj.mjOBJ_BODY, "ball")])
        self.net_geoms = torch.as_tensor([name(mujoco.mjtObj.mjOBJ_GEOM, g) for g in ("net_r", "net_l", "postr",
                                                                                      "postl")] if net else [-1],
                                         device=dev)
        tg = _touch_geoms(m, prefix)
        self.touch_geoms = torch.as_tensor([name(mujoco.mjtObj.mjOBJ_GEOM, g) for g in tg], device=dev)
        self.touch_handle = torch.as_tensor([int(m.geom_bodyid[name(mujoco.mjtObj.mjOBJ_GEOM, g)]) == self.hand_id
                                             for g in tg], device=dev)
        if body_touch:
            self.touch_adr = torch.as_tensor([int(m.sensor_adr[name(mujoco.mjtObj.mjOBJ_SENSOR, "balltouch_" + g)])
                                              for g in tg], device=dev)
        feet = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and m.geom_contype[g] == 1
                and int(m.geom_bodyid[g]) > 0]
        self.feet = torch.as_tensor(feet, device=dev)
        self.feet_r = torch.as_tensor(m.geom_size[feet, 0], dtype=torch.float32, device=dev)
        t = wp.to_torch
        d = self.wd
        self.site_xmat, self.cdof, self.subtree_com, self.cvel = t(d.site_xmat), t(d.cdof), t(d.subtree_com), t(d.cvel)
        self.xmat, self.xipos, self.geom_xpos = t(d.xmat), t(d.xipos), t(d.geom_xpos)
        self.mocap_pos, self.xfrc = t(d.mocap_pos), t(d.xfrc_applied)
        self.con_geom, self.con_world, self.con_type = t(d.contact.geom), t(d.contact.worldid), t(d.contact.type)
        self.nacon = t(d.nacon)
        f64, L, B = torch.float64, torch.long, torch.bool
        z3 = lambda dt=f64: torch.zeros(N, 3, dtype=dt, device=dev)  # noqa: E731
        z = lambda dt=L: torch.zeros(N, dtype=dt, device=dev)  # noqa: E731
        self.ball_p, self.ball_v, self.ball_w = z3(), z3(), z3()
        self.ball_p[:] = torch.as_tensor(PARK, dtype=f64, device=dev)
        self.ball_mode = z(torch.int32)
        self.hold_p, self.release_k, self.release_vz = z3(), z(), z(f64)
        self._p1, self._v1, self._w1 = z3(), z3(), z3()
        self._fk, self._fa, self._fb = z(torch.int32), z(f64), z(f64)
        self._p0 = z3()
        self._live0 = z(B)
        self._pend, self._pend_k = z(B), z()
        self._pend_p, self._pend_v, self._pend_w = z3(), z3(), z3()
        self._pend_by, self._pend_serve, self._pend_half = torch.full((N,), -1, dtype=L, device=dev), z(B), z()
        self._prev_c, self._prev_n, self._prev_ok = z3(), z3(), z(B)
        self.cooldown = z()
        self.imp_F, self.imp_p, self.imp_left = z3(torch.float32), z3(torch.float32), z()
        self._net_c, self._net_t, self._net_ok = z3(torch.float32), z3(torch.float32), z(B)
        self.fallen, self.net_touched, self.hit_now = z(B), z(B), z(B)
        self.events = {"kind": torch.zeros(N, len(EVENTS), dtype=B, device=dev),
                       "bounce": torch.zeros(N, 2, dtype=f64, device=dev),
                       "cord": torch.zeros(N, 2, dtype=f64, device=dev), "net": torch.zeros(N, 2, dtype=f64, device=dev),
                       "frame": z3(), "touch_geom": torch.full((N,), -1, dtype=L, device=dev),
                       "event": z(), "event_step": z(), "first": z(), "first_time": z(f64)}
        self.hit = {k: z3() for k in ("pos", "p_out", "v_out", "w_out", "v_in", "racket_vel", "normal", "impulse")}
        self.hit.update({k: z(f64) for k in ("offcentre", "e", "e_apparent", "m_eff", "time")})
        self.hit["step"] = z()
        self.ret = {"kind": z(torch.int32), "end": torch.zeros(N, 2, dtype=f64, device=dev), "t": z(f64),
                    "clear": z(f64), "cord": z(B), "good": z(B)}
        self.rules = Rules(N, dev)
        self._sub_i = 0
        with wp.ScopedDevice(self.wp_device):
            self._mx = wp.zeros((N, m.nv), dtype=wp.float32)
            self._my = wp.zeros((N, m.nv), dtype=wp.float32)
        self._mxt, self._myt = t(self._mx), t(self._my)
        self._ready = True
        self.reset()

    # ------------------------------------------------------------------ helpers
    def _ids(self, ids):
        return torch.arange(self.n_envs, device=self.dev) if ids is None else \
            torch.as_tensor(ids, device=self.dev).long().reshape(-1)

    def _wp_launch(self, kernel, dim, inputs, outputs=()):
        Wf = wp.from_torch
        wp.launch(kernel, dim=dim, device=self.wp_device, inputs=[Wf(x) if torch.is_tensor(x) else x for x in inputs],
                  outputs=[Wf(x) for x in outputs], stream=self._stream)

    # ------------------------------------------------------------------ the ball
    def launch(self, ids, p, v, w=None, at_step=None, by=None, serve: bool = False, half=None):
        """Balls of worlds ids in flight from p, v, w ((k, 3) or (3,), your frame) (module docstring)."""
        ids = self._ids(ids)
        k = len(ids)
        f64 = torch.float64
        P = torch.as_tensor(p, dtype=f64, device=self.dev).expand(k, 3)
        V = torch.as_tensor(v, dtype=f64, device=self.dev).expand(k, 3)
        Wv = torch.zeros(k, 3, dtype=f64, device=self.dev) if w is None else \
            torch.as_tensor(w, dtype=f64, device=self.dev).expand(k, 3)
        with self._in():
            if at_step is not None:
                self._pend[ids] = True
                self._pend_k[ids] = torch.as_tensor(at_step, device=self.dev).long().expand(k)
                self._pend_p[ids], self._pend_v[ids], self._pend_w[ids] = P, V, Wv
                self._pend_by[ids] = -1 if by is None else int(by)
                self._pend_serve[ids] = bool(serve)
                self._pend_half[ids] = 0 if half is None else torch.as_tensor(half, device=self.dev).long().expand(k)
            else:
                self._launch_now(ids, P, V, Wv, -1 if by is None else int(by), serve, half)
        self._out()

    def _launch_now(self, ids, P, V, Wv, by, serve, half):
        self.ball_p[ids], self.ball_v[ids], self.ball_w[ids] = P, V, Wv
        self.ball_mode[ids] = LIVE
        self._prev_ok[ids] = False                     # g1world ball_set: the string plane starts afresh
        self._pend[ids] = False
        if not self.use_rules:
            return
        if by is None or (not torch.is_tensor(by) and by < 0):
            self.rules.idle(ids)
            return
        by_t = torch.as_tensor(by, device=self.dev).long().expand(len(ids))
        none = by_t < 0
        if bool(none.any()):
            self.rules.idle(ids[none])
        some = ids[~none]
        if len(some):
            sv = torch.as_tensor(serve, device=self.dev).bool().expand(len(ids))[~none]
            hf = None if half is None else torch.as_tensor(half, device=self.dev).long().expand(len(ids))[~none]
            for flag in (True, False):
                sel = sv == flag
                if bool(sel.any()):
                    self.rules.struck_by(some[sel], by_t[~none][sel], self.k[some[sel]], serve=flag,
                                         half=None if hf is None else hf[sel])

    def hold(self, ids, p):
        """The ball at rest at p (k, 3), drawn, not in play (as the toss device holds it)."""
        ids = self._ids(ids)
        with self._in():
            self.ball_p[ids] = torch.as_tensor(p, dtype=torch.float64, device=self.dev).expand(len(ids), 3)
            self.ball_v[ids] = 0.0
            self.ball_w[ids] = 0.0
            self.hold_p[ids] = self.ball_p[ids]
            self.ball_mode[ids] = HELD
            self.release_k[ids] = -1
            self._pend[ids] = False
        self._out()

    def clear(self, ids=None):
        """No ball in play in worlds ids (default all): parked below the court."""
        ids = self._ids(ids)
        self.ball_mode[ids] = PARKED
        self.ball_p[ids] = torch.as_tensor(PARK, dtype=torch.float64, device=self.dev)
        self.ball_v[ids] = 0.0
        self.ball_w[ids] = 0.0
        self.release_k[ids] = -1
        self._pend[ids] = False

    def toss(self, ids, pos, height: float = 0.0) -> torch.Tensor:
        """Your service's toss device (referee toss_check / toss): pos ((k, 3) or (3,)) in your frame, height (the
        drop serve: 0). The ball rests at pos TOSS_REST_STEPS control steps, then rises `height` (0: released from
        rest). Returns (k,) refusal codes (TOSS_REFUSALS; 0 = accepted)."""
        ids = self._ids(ids)
        k = len(ids)
        dev = self.dev
        P = torch.as_tensor(pos, dtype=torch.float64, device=dev).expand(k, 3)
        h = float(height)
        rs = self.rules
        why = torch.zeros(k, dtype=torch.long, device=dev)

        def bad(m, code):
            why[:] = torch.where((why == 0) & m, TOSS_REFUSALS.index(code), why)
        bad((rs.state[ids] != READY) | (rs.server[ids] != ME) | ~rs.serve_phase[ids], "not_your_service")
        bad(~torch.isfinite(P).all(-1) | (not math.isfinite(h)), "toss_params")
        if DROP_SERVE:
            bad(torch.full((k,), h != 0.0, device=dev), "drop_height")
        bad(torch.full((k,), not (TOSS_H[0] <= h <= TOSS_H[1]), device=dev), "toss_height")
        bad((P[:, 2] < TOSS_Z[0]) | (P[:, 2] > TOSS_Z[1]), "toss_z")
        pel = self.qpos[ids][:, self.rq7[:2]].double()
        bad(torch.linalg.vector_norm(P[:, :2] - pel, dim=-1) > TOSS_REACH, "toss_reach")
        bad(P[:, 1] > -CO.COURT_Y - BL.BALL_R, "toss_behind_baseline")
        vel = self.qvel[ids][:, self.rv6[:2]].double()
        bad(torch.linalg.vector_norm(vel, dim=-1) > AT_REST_M_S, "not_at_rest")
        bad(self._feet_problem(rs.half)[ids], "feet")
        ok = why == 0
        if bool(ok.any()):
            a = ids[ok]
            self.hold(a, P[ok])
            self.release_k[a] = self.k[a] + TOSS_REST_STEPS
            self.release_vz[a] = BL.toss_vz(h)
            rs.state[a] = REST
            rs.pelvis0[a] = pel[ok]
            rs.swing[a] = False
            rs.last_event_k[a] = self.k[a]
        return why

    def _feet_problem(self, half) -> torch.Tensor:
        """referee.feet_problem for every world (your frame, the service's half): a foot sphere within 1 cm of the
        floor on or inside the baseline, on the centre mark's or beyond the sideline's extension."""
        g = self.geom_xpos[:, self.feet].double()                       # (N, F, 3)
        down = (g[..., 2] - self.feet_r.double()) <= 0.01
        xs = torch.where((half == RIGHT)[:, None], g[..., 0], -g[..., 0])
        bad = (g[..., 1] >= -CO.COURT_Y) | (xs <= 0.025) | (xs >= CO.COURT_X)
        return (down & bad).any(-1)

    # ------------------------------------------------------------------ the robot
    def place(self, ids, role: str = "receiver", half: int = RIGHT, **kw) -> dict:
        """Your robot standing still in the ready pose (the chain's rest pose, READY_Q) at the referee's spot of a
        point (rule G3: role "server" or "receiver", the point's half), facing the net."""
        ids = self._ids(ids)
        x, y = spot(role, half)
        pos = torch.tensor([x, y, self.base_z], dtype=torch.float32, device=self.dev)
        return self.reset(env_ids=ids, pos=pos, yaw=FACE, **kw)

    def start_point(self, ids, server, half, serve_no: int = 1):
        """The rules of a new point in worlds ids (Rules.start_point at those worlds' steps); the ball parked."""
        ids = self._ids(ids)
        self.clear(ids)
        self.rules.start_point(ids, server, half, self.k[ids], serve_no)

    def reset(self, env_ids=None, keep_ball: bool = False, **kw) -> dict:
        """GpuTwin.reset (the robots of env_ids placed at rest), the racket's records cleared; the ball parked unless
        keep_ball."""
        st = super().reset(env_ids=env_ids, **kw)
        if getattr(self, "_ready", False):
            ids = self._ids(env_ids)
            self.cooldown[ids] = 0
            self.imp_left[ids] = 0
            self.xfrc[ids] = 0.0
            self._prev_ok[ids] = False
            self._net_ok[ids] = False
            self.fallen[ids] = False
            if not keep_ball:
                self.clear(ids)
        return st

    # ------------------------------------------------------------------ stepping
    def step(self, rows, n: int = 1, qd=None, tau=None, kp=None, kd=None) -> dict:
        self.hit_now.zero_()
        self.net_touched.zero_()
        self.events["kind"].zero_()
        self.events["first"].zero_()
        self.rules.decided_now.zero_()
        st = dict(super().step(rows, n=n, qd=qd, tau=tau, kp=kp, kd=kd))
        st.update(ball_pos=self.ball_p, ball_vel=self.ball_v, ball_spin=self.ball_w, ball_mode=self.ball_mode)
        return st

    def racket(self):
        """(strings' centre, rotation: columns = face normal, width, shaft) per world, float64, as the match reads them
        after a physics step."""
        return self.site_xpos[:, self.site_id].double(), self.site_xmat[:, self.site_id].reshape(-1, 3, 3).double()

    def _vel_at(self, body: int, p: torch.Tensor) -> torch.Tensor:
        """The velocity of a point p (N, 3) fixed to body, from the physics step's body velocities (cvel; as
        mj_objectVelocity): v_lin + w x (p - the root's subtree centre of mass)."""
        cv = self.cvel[:, body].double()
        c = self.subtree_com[:, int(self.m.body_rootid[body])].double()
        return cv[:, 3:] + _cross(cv[:, :3], p - c)

    def point_jacobian(self, point):
        """(N, nv, 3): the racket's translational Jacobian at a world point fixed to it (mj_jac on the racket's body)."""
        cd = self.cdof.float()
        r = point.float() - self.subtree_com[:, self.rk_root].float()
        J = cd[..., 3:] + torch.cross(cd[..., :3], r[:, None, :].expand_as(cd[..., :3]), dim=-1)
        return J * self.dof_mask[None, :, None]

    def effective_mass(self, point, n):
        """The whole robot's effective mass at a racket point along unit n (N, 3): 1 / (n J M^-1 J' n) (MuJoCo Warp's
        mass matrix of this physics step's positions, as the match's mj_solveM after its step)."""
        J = self.point_jacobian(point)
        y = (J * n.float()[:, None, :]).sum(-1)
        with wp.ScopedDevice(self.wp_device):
            mjw.factor_m(self.wm, self.wd)
            self._myt.copy_(y)
            mjw.solve_m(self.wm, self.wd, self._mx, self._my)
        return 1.0 / (y.double() * self._mxt.double()).sum(-1).clamp_min(1e-9)

    def _phys(self):
        if not getattr(self, "_ready", False):
            return super()._phys()
        if self._sub_i == 0:
            self._control_start()
        self._pre()
        super()._phys()
        self._sub_i += 1
        self._post()
        if self._sub_i == self.sub:
            self._control_end()
            self._sub_i = 0

    def _control_start(self):
        """The referee's step start: the toss device releases a ball due now; launches due at this control step."""
        rel = (self.ball_mode == HELD) & (self.release_k >= 0) & (self.k >= self.release_k)
        if bool(rel.any()):
            ids = rel.nonzero().flatten()
            v = torch.zeros(len(ids), 3, dtype=torch.float64, device=self.dev)
            v[:, 2] = self.release_vz[ids]
            self.ball_v[ids], self.ball_w[ids] = v, 0.0
            self.ball_mode[ids] = LIVE
            self._prev_ok[ids] = False
            self.release_k[ids] = -1
            st = self.rules.state[ids]
            self.rules.state[ids] = torch.where(st == REST, TOSS, st)
        due = self._pend & (self._pend_k <= self.k)
        if bool(due.any()):
            ids = due.nonzero().flatten()
            for flag in (True, False):
                sel = ids[self._pend_serve[ids] == flag]
                if len(sel):
                    by = self._pend_by[sel]
                    self._launch_now(sel, self._pend_p[sel], self._pend_v[sel], self._pend_w[sel], by, flag,
                                     self._pend_half[sel])

    def _pre(self):
        """Before a physics step: the ball's flight step (it does not depend on the robot), drawn there for the touch
        sensors; the hit's reaction on the racket."""
        live = self.ball_mode == LIVE
        self._live0 = live
        self._p0 = self.ball_p.clone()
        self._wp_launch(_step_kernel, self.n_envs, [self.ball_p, self.ball_v, self.ball_w, live.to(torch.int32)],
                        [self._p1, self._v1, self._w1, self._fk, self._fa, self._fb])
        held = self.ball_mode == HELD
        mp = torch.where(live[:, None], self._p1, torch.where(held[:, None], self.ball_p,
                                                              torch.as_tensor(PARK, dtype=torch.float64,
                                                                              device=self.dev)))
        self.mocap_pos[:, self.ball_mocap] = mp.to(self.mocap_pos.dtype)
        on = self.imp_left > 0
        x = self.xfrc[:, self.hand_id]
        if bool(on.any()):
            R = self.xmat[:, self.hand_id].reshape(-1, 3, 3).float()
            p = self.xpos[:, self.hand_id].float() + (R @ self.imp_p[..., None])[..., 0]
            tq = torch.cross(p - self.xipos[:, self.hand_id].float(), self.imp_F, dim=-1)
            x[:] = torch.where(on[:, None], torch.cat([self.imp_F, tq], -1), 0.0).to(x.dtype)
            self.imp_left = torch.where(on, self.imp_left - 1, self.imp_left)
        else:
            x.zero_()

    def _post(self):
        """After a physics step (g1world World.step's substep): the ball's step applied (court, net), the racket's
        swept test, the touches, the net, the reflex-free records, the rules."""
        N, dev = self.n_envs, self.dev
        live0 = self._live0
        f64 = torch.float64
        self.ball_p = torch.where(live0[:, None], self._p1, self.ball_p)
        self.ball_v = torch.where(live0[:, None], self._v1, self.ball_v)
        self.ball_w = torch.where(live0[:, None], self._w1, self.ball_w)
        fk = torch.where(live0, self._fk.long(), 0)
        self.ball_mode = torch.where(fk == NET, DEAD, self.ball_mode).to(torch.int32)
        E = self.events
        K = torch.zeros(N, 3, dtype=torch.long, device=dev)            # this physics step's ball events (kinds)
        X = torch.zeros(N, 3, dtype=f64, device=dev)
        Y = torch.zeros(N, 3, dtype=f64, device=dev)
        PY = torch.zeros(N, 3, dtype=f64, device=dev)
        S = torch.zeros(N, 3, dtype=torch.long, device=dev)             # the side: ME for racket and body events
        K[:, 0] = fk
        X[:, 0], Y[:, 0] = self._fa, self._fb
        for kind, key in ((BOUNCE, "bounce"), (CORD, "cord"), (NET, "net")):
            mm = fk == kind
            E[key] = torch.where(mm[:, None], torch.stack([self._fa, self._fb], -1), E[key])
        # the racket's swept test (g1world _check_hit)
        c1, R1 = self.racket()
        n1 = R1[:, :, 0]
        live_now = self.ball_mode == LIVE
        check = live0 & live_now & self._prev_ok & (self.cooldown == 0)
        hit = torch.zeros(N, dtype=torch.bool, device=dev)
        if bool(check.any()):
            c0, n0, p0, p1 = self._prev_c, self._prev_n, self._p0, self.ball_p
            s0, s1 = _dot(p0 - c0, n0), _dot(p1 - c1, n1)
            side = torch.where(s0 >= 0, 1.0, -1.0)
            a0, a1 = side * s0, side * s1
            cross = check & (a0 >= BL.BALL_R) & (BL.BALL_R > a1)
            if bool(cross.any()):
                f = ((a0 - BL.BALL_R) / torch.where(cross, a0 - a1, 1.0))[:, None]
                pc = c0 + f * (c1 - c0)
                ps = p0 + f * (p1 - p0)
                nn = n0 + f * (n1 - n0)
                nn = nn / torch.linalg.vector_norm(nn, dim=-1, keepdim=True).clamp_min(1e-12)
                rr = ps - pc
                la, lb = _dot(rr, R1[:, :, 1]), _dot(rr, R1[:, :, 2])
                rho2 = (la / BL.STRUNG_A) ** 2 + (lb / BL.STRUNG_B) ** 2
                hit = cross & (rho2 <= 1.0)
                frame = cross & ~hit & ((la / BL.FRAME_A) ** 2 + (lb / BL.FRAME_B) ** 2 <= 1.0)
                self.cooldown = torch.where(hit | frame, HIT_COOLDOWN, self.cooldown)
                K[:, 1] = torch.where(frame, FRAME, K[:, 1])
                X[:, 1], Y[:, 1], PY[:, 1] = ps[:, 0], ps[:, 1], ps[:, 1]
                E["frame"] = torch.where(frame[:, None], ps, E["frame"])
                if bool(hit.any()):
                    self._hit(hit, pc, ps, rr, nn, side, rho2)
                    K[:, 1] = torch.where(hit, HIT, K[:, 1])
        self._prev_c = torch.where(live0[:, None], c1, self._prev_c)
        self._prev_n = torch.where(live0[:, None], n1, self._prev_n)
        self._prev_ok = self._prev_ok | live0
        # the ball against your robot's geoms (g1world _touch; not in a step with a hit)
        if self.body_touch:
            tl = live0 & (self.ball_mode == LIVE) & ~hit
            gate = torch.linalg.vector_norm(self.ball_p - self.xpos[:, self.pelvis_id].double(), dim=-1) <= TOUCH_GATE
            dd = self.sensordata[:, self.touch_adr]
            on = (dd <= 0.0) & (tl & gate)[:, None]
            anyt = on.any(-1)
            first = torch.argmax(on.to(torch.int8), dim=-1)
            handle = self.touch_handle[first]
            K[:, 2] = torch.where(anyt, torch.where(handle, HANDLE, BODY), 0)
            X[:, 2], Y[:, 2], PY[:, 2] = self.ball_p[:, 0], self.ball_p[:, 1], self.ball_p[:, 1]
            E["touch_geom"] = torch.where(anyt, self.touch_geoms[first], E["touch_geom"])
        # the net: contacts with the net or a post, the racket passing through it (g1world _contacts, _net_sweep)
        nt = torch.zeros(N, dtype=torch.bool, device=dev)
        if self.net:
            na = self.con_geom.shape[0]
            valid = torch.arange(na, device=dev) < self.nacon[0]
            g = self.con_geom.long()
            isnet = torch.isin(g[:, 0], self.net_geoms) | torch.isin(g[:, 1], self.net_geoms)
            cm = valid & isnet & ((self.con_type & 1) != 0)
            nt = torch.zeros(N, dtype=torch.int32, device=dev).index_add_(
                0, self.con_world.long().clamp(0, N - 1), cm.to(torch.int32)) > 0
            pc_, pt_ = self.site_xpos[:, self.site_id], self.site_xpos[:, self.tip_id]
            sw = torch.zeros_like(nt)
            for q0, q1 in ((self._net_c, pc_), (self._net_t, pt_)):
                y0, y1 = q0[:, 1], q1[:, 1]
                crs = ((y0 > 0) != (y1 > 0)) & (y0 != y1)
                f = y0 / torch.where(crs, y0 - y1, torch.ones_like(y0))
                xx = q0[:, 0] + f * (q1[:, 0] - q0[:, 0])
                zz = q0[:, 2] + f * (q1[:, 2] - q0[:, 2])
                sw |= crs & (xx.abs() <= CO.NET_POST) & (zz <= net_top(xx) + 0.005)
            nt = nt | (sw & self._net_ok)
            self._net_c, self._net_t = pc_.clone(), pt_.clone()
            self._net_ok[:] = True
        self.net_touched |= nt
        # after the substep: the cooldown, the fall (g1world Robot.after_substep)
        self.cooldown = torch.clamp(self.cooldown - 1, min=0)
        rq = self.qpos[:, self.rq7]
        up = 1.0 - 2.0 * (rq[:, 4] ** 2 + rq[:, 5] ** 2)
        self.fallen |= (rq[:, 2] < FALL_Z) | (up < FALL_UP)
        # the step's records
        now = (self.k * self.sub + self._sub_i).double() * PHYS_DT
        for j in range(4):
            kk = K[:, j] if j < 3 else torch.where(nt, NET_TOUCH, NONE)
            have = kk != NONE
            E["kind"].scatter_(1, kk[:, None], have[:, None] | E["kind"].gather(1, kk[:, None]))
            E["event"] = torch.where(have, kk, E["event"])
            E["event_step"] = torch.where(have, self.k, E["event_step"])
            fst = have & (E["first"] == NONE)
            E["first"] = torch.where(fst, kk, E["first"])
            E["first_time"] = torch.where(fst, now, E["first_time"])
        E["kind"][:, NONE] = False
        # the rules
        if self.use_rules:
            rs = self.rules
            mine = rs.server == ME
            serving = mine & rs.serve_phase & ((rs.state == TOSS) | (rs.state == INPLAY))
            spd = foot = pel = None
            if bool(serving.any()):
                spd = torch.linalg.vector_norm(self._vel_at(int(self.m.site_bodyid[self.site_id]),
                                                            self.site_xpos[:, self.site_id].double()), dim=-1)
                foot = self._feet_problem(rs.half)
                pel = self.qpos[:, self.rq7[:2]].double()
            rs._clear.zero_()
            rs.physics_step(self.k, K, S, X, Y, PY, nt, spd, foot, pel)
            if bool(rs._clear.any()):
                self.clear(rs._clear.nonzero().flatten())

    def _hit(self, hit, pc, ps, rr, nn, side, rho2):
        """g1world _check_hit's hit for the worlds in hit: the impact, the ball off the strings, the reaction."""
        pt = pc + (rr - _dot(rr, nn)[:, None] * nn)
        v_pt = self._vel_at(self.hand_id, pt)
        n_out = side[:, None] * nn
        m_eff = self.effective_mass(pt, n_out)
        v_in, w_in = self.ball_v, self.ball_w
        v_out, w_out, e, eA, J = racket_impact(v_in, w_in, n_out, v_pt, rho2, m_eff)
        p_out = pt + n_out * (BL.BALL_R + LEAVE_M)
        h = hit[:, None]
        self.ball_p = torch.where(h, p_out, self.ball_p)
        self.ball_v = torch.where(h, v_out, self.ball_v)
        self.ball_w = torch.where(h, w_out, self.ball_w)
        Rh = self.xmat[:, self.hand_id].reshape(-1, 3, 3).double()
        ploc = (Rh.transpose(1, 2) @ (pt - self.xpos[:, self.hand_id].double())[..., None])[..., 0]
        self.imp_F = torch.where(h, (-J / BL.DWELL_S).float(), self.imp_F)
        self.imp_p = torch.where(h, ploc.float(), self.imp_p)
        self.imp_left = torch.where(hit, DWELL_STEPS, self.imp_left)
        H = self.hit
        for key, val in (("pos", ps), ("p_out", p_out), ("v_out", v_out), ("w_out", w_out), ("v_in", v_in),
                         ("racket_vel", v_pt), ("normal", n_out), ("impulse", J)):
            H[key] = torch.where(h, val, H[key])
        for key, val in (("offcentre", torch.sqrt(rho2)), ("e", e), ("e_apparent", eA), ("m_eff", m_eff)):
            H[key] = torch.where(hit, val, H[key])
        H["step"] = torch.where(hit, self.k, H["step"])
        H["time"] = torch.where(hit, (self.k * self.sub + self._sub_i).double() * PHYS_DT, H["time"])
        self.hit_now |= hit
        f = fly(p_out, v_out, w_out, mask=hit, stream=self._stream)
        rs = self.rules
        serve = rs.serve_phase & (rs.server == ME) & ~rs.struck if self.use_rules else torch.zeros_like(hit)
        # the judgement of the flight (your service: the service court of the point; otherwise the far court)
        xr, yr = -f["end"][:, 0], -f["end"][:, 1]
        good = (f["kind"] == BOUNCE) & torch.where(serve & rs.drop_bounced, in_box(xr, yr, rs.half),
                                                   in_court(f["end"][:, 0], f["end"][:, 1], 1))
        Rt = self.ret
        Rt["kind"] = torch.where(hit, f["kind"], Rt["kind"])
        Rt["end"] = torch.where(h, f["end"], Rt["end"])
        Rt["t"] = torch.where(hit, f["t"], Rt["t"])
        Rt["clear"] = torch.where(hit, f["clear"], Rt["clear"])
        Rt["cord"] = torch.where(hit, f["cord"], Rt["cord"])
        Rt["good"] = torch.where(hit, good, Rt["good"])

    def _control_end(self):
        if self.use_rules:
            done = self.rules.control_end(self.k + 1, self.ball_mode == LIVE)
            if bool(done.any()):
                self.clear(done.nonzero().flatten())

    # ------------------------------------------------------------------ state read and write
    _ROBOT = ("qpos", "qvel", "qacc_warmstart", "ctrl", "row", "qd_row", "ff_row", "kp_row", "kd_row", "tau",
              "meas_q", "meas_qd", "k", "held_until", "held_pose")
    _BALL = ("ball_p", "ball_v", "ball_w", "ball_mode", "hold_p", "release_k", "release_vz", "_pend", "_pend_k",
             "_pend_p", "_pend_v", "_pend_w", "_pend_by", "_pend_serve", "_pend_half", "_prev_c", "_prev_n",
             "_prev_ok", "cooldown", "imp_F", "imp_p", "imp_left", "_net_c", "_net_t", "_net_ok", "fallen")

    def snapshot(self, ids=None) -> dict:
        """Every state of worlds ids (robot, execution chain, ball, racket, rules) as tensors (copies)."""
        ids = self._ids(ids)
        with self._in():
            out = {k: getattr(self, k)[ids].clone() for k in self._ROBOT + self._BALL}
            out["ring"] = self.ring[:, ids].clone()
            out["xfrc"] = self.xfrc[ids].clone()
            out["mocap"] = self.mocap_pos[ids].clone()
            if self.biasprm is not None:
                out["biasprm"] = self.biasprm[ids].clone()
            out["rules"] = self.rules.state_dict(ids)
        self._out()
        return out

    def restore(self, ids, snap: dict):
        """Write a snapshot (of as many worlds as ids, or of one world for all of them) into worlds ids."""
        ids = self._ids(ids)
        k = len(ids)

        def fit(x):
            return x if x.shape[0] == k else x.expand(k, *x.shape[1:])
        with self._in():
            for key in self._ROBOT + self._BALL:
                getattr(self, key)[ids] = fit(snap[key].to(self.dev))
            r = snap["ring"].to(self.dev)
            self.ring[:, ids] = r if r.shape[1] == k else r.expand(r.shape[0], k, *r.shape[2:])
            self.xfrc[ids] = fit(snap["xfrc"].to(self.dev))
            self.mocap_pos[ids] = fit(snap["mocap"].to(self.dev))
            if self.biasprm is not None and "biasprm" in snap:
                self.biasprm[ids] = fit(snap["biasprm"].to(self.dev))
            self.rules.load(ids, {f: fit(v) for f, v in snap["rules"].items()})
            with wp.ScopedDevice(self.wp_device):
                mjw.forward(self.wm, self.wd)
        self._out()

    def info(self) -> dict:
        out = super().info()
        out["ball"] = {"dt": PHYS_DT, "ball": dict(CO.BALL), "court": CO.describe(), "body_touch": self.body_touch,
                       "net": self.net, "rules": self.use_rules,
                       "racket": {"E_STRINGS": BL.E_STRINGS, "MU_RACKET": BL.MU_RACKET,
                                  "OFFCENTRE_LOSS": BL.OFFCENTRE_LOSS, "DWELL_S": BL.DWELL_S, "strung": CO.RACKET[
                                      "strung"], "frame": CO.RACKET["frame"]}}
        return out


# ---------------------------------------------------------------------------------------------- legal incoming balls
class BallSampler:
    """Legal incoming balls in your robot's frame (your half y < 0): launch states (p, v, w) of the other player's
    strokes, flown with fly() and kept when they do what the rules ask. Every range is an argument (pairs lo, hi;
    drawn uniformly inside them); spins in rad/s about your frame's axes (topspin of a ball coming to you: w_x > 0)."""

    def __init__(self, device="cpu", seed: int = 0):
        self.dev = torch.device(device)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))

    def _u(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=self.gen, device=self.dev, dtype=torch.float64)

    def _aim(self, p, target, el_deg, speed):
        d = target - p[:, :2]
        az = torch.atan2(d[:, 1], d[:, 0])
        el = torch.deg2rad(el_deg)
        return torch.stack([speed * torch.cos(el) * torch.cos(az), speed * torch.cos(el) * torch.sin(az),
                            speed * torch.sin(el)], -1)

    def _keep(self, n, draw, max_rounds=80):
        out, got = [], 0
        for _ in range(max_rounds):
            p, v, w, ok, extra = draw(max(4 * n, 4096))
            if ok.any():
                out.append((p[ok], v[ok], w[ok], {k: x[ok] for k, x in extra.items()}))
                got += int(ok.sum())
            if got >= n:
                break
        if got < n:
            raise RuntimeError(f"BallSampler: only {got} of {n} balls in {max_rounds} rounds; widen the ranges")
        cat = lambda i: torch.cat([o[i] for o in out])[:n]  # noqa: E731
        X = {k: torch.cat([o[3][k] for o in out])[:n] for k in out[0][3]}
        return {"p": cat(0), "v": cat(1), "w": cat(2), **X}

    def _spin(self, B, topspin, sidespin):
        return torch.stack([self._u(B, *topspin), torch.zeros(B, dtype=torch.float64, device=self.dev),
                            self._u(B, *sidespin)], -1)

    def serves(self, n: int, half=None, hit_x=(0.0, CO.COURT_X), hit_back=(-0.3, 1.5), hit_z=(0.3, 2.0),
               speed=(3.0, 30.0), elevation_deg=(-20.0, 30.0), topspin=(-150.0, 150.0), sidespin=(-100.0, 100.0),
               net_margin: float = 0.0, line_margin: float = 0.0, cord: bool = False) -> dict:
        """n services of the other player into your service court: struck at a point on its half (hit_x: the
        distance from the centre mark towards its half's sideline, hit_back: behind its baseline, hit_z: height),
        clearing the net by net_margin and landing inside the service court of the point line_margin inside the lines
        (lines in; cord: also services that touch the cord, a let in the match). half: the server's half (RIGHT /
        LEFT, None: either). Returns p, v, w (n, 3) float64, half (n,), land (n, 2), t (s)."""
        def draw(B):
            hf = (torch.rand(B, generator=self.gen, device=self.dev) < 0.5).long() if half is None else \
                torch.full((B,), int(half), device=self.dev)
            sx = torch.where(hf == RIGHT, -1.0, 1.0)                     # its right half is your x < 0
            p = torch.stack([sx * self._u(B, *hit_x), CO.COURT_Y + self._u(B, *hit_back), self._u(B, *hit_z)], -1)
            # your service court diagonally opposite: its right = your right (x >= 0)
            tx = torch.where(hf == RIGHT, self._u(B, line_margin, CO.COURT_X - line_margin),
                             -self._u(B, line_margin, CO.COURT_X - line_margin))
            ty = -self._u(B, line_margin, CO.SERVICE_Y - line_margin)
            v = self._aim(p, torch.stack([tx, ty], -1), self._u(B, *elevation_deg), self._u(B, *speed))
            w = self._spin(B, topspin, sidespin)
            f = fly(p, v, w)
            e = f["end"]
            inb = in_box(e[:, 0], e[:, 1], hf)
            ins = inb & (e[:, 0].abs() >= line_margin) & (e[:, 0].abs() <= CO.COURT_X - line_margin) & \
                (e[:, 1] >= -CO.SERVICE_Y + line_margin)
            ok = (f["kind"] == BOUNCE) & ins & f["crossed"] & (f["clear"] >= net_margin) & (cord | ~f["cord"])
            return p, v, w, ok, {"half": hf, "land": e, "t": f["t"]}
        return self._keep(n, draw)

    def rally(self, n: int, hit_x=(-CO.COURT_X - CO.RUNSIDE, CO.COURT_X + CO.RUNSIDE),
              hit_y=(0.5, CO.COURT_Y + CO.RUNBACK), hit_z=(0.1, 2.5), speed=(3.0, 35.0), elevation_deg=(-20.0, 45.0),
              topspin=(-200.0, 200.0), sidespin=(-100.0, 100.0), land_x=None, land_y=None, net_margin: float = 0.0,
              cord: bool = True) -> dict:
        """n rally shots of the other player: struck at a point of the far side (hit_x, hit_y, hit_z), clearing the
        net by net_margin (cord: also shots that touch the cord, good in the match), landing inside your court
        (lines in) within land_x / land_y (default your whole court). Same keys as serves() (half: -1)."""
        lx = (-CO.COURT_X, CO.COURT_X) if land_x is None else land_x
        ly = (-CO.COURT_Y, -1e-3) if land_y is None else land_y

        def draw(B):
            p = torch.stack([self._u(B, *hit_x), self._u(B, *hit_y), self._u(B, *hit_z)], -1)
            t = torch.stack([self._u(B, *lx), self._u(B, *ly)], -1)
            v = self._aim(p, t, self._u(B, *elevation_deg), self._u(B, *speed))
            w = self._spin(B, topspin, sidespin)
            f = fly(p, v, w)
            e = f["end"]
            ok = (f["kind"] == BOUNCE) & in_court(e[:, 0], e[:, 1], -1) & (e[:, 0] >= lx[0]) & (e[:, 0] <= lx[1]) & \
                (e[:, 1] >= ly[0]) & (e[:, 1] <= ly[1]) & f["crossed"] & (f["clear"] >= net_margin) & \
                (cord | ~f["cord"])
            return p, v, w, ok, {"half": torch.full((B,), -1, device=self.dev), "land": e, "t": f["t"]}
        return self._keep(n, draw)

    def sample(self, n: int, serve_share: float, **kw) -> dict:
        """n balls, the share serve_share of them serves(), the rest rally() (kind: 1 serve, 0 rally); kw: serve={...},
        rally={...} their arguments."""
        ns = int(round(n * float(serve_share)))
        parts = []
        if ns:
            s = self.serves(ns, **kw.get("serve", {}))
            s["kind"] = torch.ones(ns, dtype=torch.long, device=self.dev)
            parts.append(s)
        if n - ns:
            r = self.rally(n - ns, **kw.get("rally", {}))
            r["kind"] = torch.zeros(n - ns, dtype=torch.long, device=self.dev)
            parts.append(r)
        out = {k: torch.cat([q[k] for q in parts]) for k in parts[0]}
        j = torch.randperm(n, generator=self.gen, device=self.dev)
        return {k: x[j] for k, x in out.items()}

    @staticmethod
    def from_arrays(p, v, w=None, device="cpu") -> dict:
        """Your own launch states (e.g. balls seen in the practice world), flown: p, v, w (n, 3), your frame."""
        P = torch.as_tensor(np.asarray(p, float), dtype=torch.float64, device=device)
        V = torch.as_tensor(np.asarray(v, float), dtype=torch.float64, device=device)
        Wv = torch.zeros_like(P) if w is None else torch.as_tensor(np.asarray(w, float), dtype=torch.float64,
                                                                   device=device)
        f = fly(P, V, Wv)
        return {"p": P, "v": V, "w": Wv, "land": f["end"], "t": f["t"], "kind": f["kind"]}


__all__ = ["BallTwin", "BallSampler", "Rules", "fly", "advance", "flight_step", "impact", "racket_impact", "mirror",
           "in_box", "in_court", "net_top", "spot", "court_xml", "venue_elements", "EVENTS", "MODES", "STATES",
           "DECISIONS", "REASONS", "TOSS_REFUSALS", "NONE", "BOUNCE", "CORD", "NET", "HIT", "FRAME", "HANDLE", "BODY",
           "NET_TOUCH", "PARKED", "HELD", "LIVE", "DEAD", "ME", "OTHER", "RIGHT", "LEFT", "IDLE", "READY", "REST",
           "TOSS", "INPLAY", "OVER", "D_NONE", "D_POINT", "D_FAULT", "D_LET", "D_DROPPED", "FACE", "SITE"]
