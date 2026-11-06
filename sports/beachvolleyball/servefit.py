"""Regenerates the two-hand services of the scripted pair and the BOSS (serves.json) and of the camera reference and
the oracle (lowlevel/reference/serves.json) in the match's own physics: one G1 alone (world.World, n = 1: the match's
robot under open robot control at the platform's gains, FALCON on its legs, Unitree's motor curves, the ball by the
impulse law of impact.py) standing where a server stands, the ball resting on its left palm (plugin.SERVER_ARMS). While
the right arm winds up and strikes (strokes.rows: a windup posture, held, then each shoulder and elbow joint's target
ramped from its own start), the left arm tosses (plan.serve_rows: the palm up along a velocity, braking: the ball leaves
it; then the arm down and out) so that the ball meets the right palm at a chosen step of the stroke and point of the
palm. A service is judged by the official rule (court.py: over the net between the antennae, down in the other court;
tactics.legal_service with the scripted pair's MARGIN), the server facing as it stands (no turn: as the camera
reference serves).

  opt CASE [ITERS] [POP] [JOBS] [SEED]   a recipe for a case (CASES: where its services should come down, from safe in
             the middle of the court to short just behind the net and the deep corners): samples of the stroke
             (strokefit's box) and of the contact (the point on the palm, the toss's start), from the recipes so far,
             then the cross-entropy method. A sample: the stroke rehearsed without the ball (its palm's track); the
             contact step whose ball comes down nearest the case's spot; the toss aimed there (its velocity corrected
             TOSS_TRIES times by where the released ball would be at the contact); then served NOISE times as a server
             does it in a match: from one of SETTLES (the server standing that long), in a wind of up to WIND_MAX m/s
             (any way), its toss made up for the wind's drift in a reading of it WIND_READ off, the released ball
             scattered by TOSS_NOISE. Its score: the share of legal services, a fifth of their mean margin, less
             DIST_W per m of their landing from the spot (a joint past its speed, an arm in the body or a fall scores
             below 0). -> serves_opt.json (CASE, CASE#2, ...: the KEEP best). --fast: the objective FAST (L3's and the
             BOSS's flat, fast services) -> serves_fast_opt.json
  table [JOBS]  every recipe of serves_opt.json, unchanged and slowed (ALPHA): its stroke, contact and toss found
             again, its nominal ball (the server standing SETTLES[0], no wind) and 4 NOISE served as above (robust:
             their share of legal services) -> serves.json (the platform's: the rows robust at least FLOOR; its rows
             of the high level's arbiter kept) and lowlevel/reference/serves.json (the players': the rows legal in at least ROBUST of them).
             --fast: every recipe of serves_fast_opt.json -> serves_fast.json (L3's and the BOSS's: scripted.FAST)
  eval [JOBS] TABLE...  every open-control row of each table served 4 NOISE times as above (the same draws for
             every row): the share of legal services, the legal ones' flight time (contact to landing), apex and
             height above the net, per family

    python3 servefit.py opt CASE [ITERS] [POP] [JOBS] [SEED] [--out FILE] [--fast]
    python3 servefit.py table [JOBS] [--out SRC] [--fast]
    python3 servefit.py eval [JOBS] TABLE...
(in the sport's directory, the repository and its framework on the path)
"""
from __future__ import annotations

import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

import plan
import plugin as PL
import strokefit as SF
import strokes as S
import tactics
import world as W
from court import ANTENNA_Y, HALF_L, HALF_W, NET_TOP, SCALE, SERVICE_APEX, SERVICE_LINE

HERE = Path(__file__).resolve().parent
OPT = HERE / "serves_opt.json"
FAST_OPT, FAST_TABLE = HERE / "serves_fast_opt.json", HERE / "serves_fast.json"
SERVER = (-HALF_L - 0.6, 0.0)                 # where the server stands (D4), facing the net
CONTROL = "open"                              # the low level's control (every robot of its matches: OpenArbiter)
N_WINDUP, N_HOLD = 40, 10                     # control steps: the stroke's windup and hold
COURT = (HALF_L, HALF_W, NET_TOP, ANTENNA_Y, SERVICE_LINE)
MARGIN = (0.15, 0.1)                          # m: the scripted pair's (scripted.MARGIN)
CASES = {k: (x * SCALE, y * SCALE) for k, (x, y) in {
    "mid": (4.0, 0.0), "midL": (4.0, 1.4), "midR": (4.0, -1.4), "short": (2.0, 0.0), "shortL": (2.0, 1.6),
    "shortR": (2.0, -1.6), "deep": (5.2, 0.0), "deepL": (5.2, 2.2), "deepR": (5.2, -2.2)}.items()}
                                              # (m from the net, m left of the middle): where a case's services come
                                              # down (the server facing the net, no wind; set on the 12 x 6 m court,
                                              # times court.SCALE); family: the name's head
FAMILIES = ("mid", "short", "deep")           # safe, aggressive just behind the net, aggressive deep
FAMILY = "mid_30_55"                          # strokefit's box of the stroke's parameters (its widest)
AIM = ((-0.045, 0.045), (-0.03, 0.03), (0.25, 0.8))   # m, m, s: the ball's centre along the hand and across it from
                                              # the palm's centre at the contact; the toss's start before the contact
REACH, RISE = 0.45, (-0.35, 0.5)              # m: the contact's ball at most REACH (horizontally) from where it
                                              # rests, RISE above it
V_MIN = 5.0                                   # m/s: a contact step's face speed along its normal at least
TOSS_TRIES = 4
TOSS_MISS = 0.03                              # m: a toss aimed this close to the contact's ball at least
RELEASE_GAP = 3                               # control steps: the ball leaves the left palm at least this long
                                              # before the stroke's ramps start (they shake the trunk)
SETTLES = (150, 140, 160)                     # control steps from the whistle to a service's rows (the first: the
                                              # nominal; the others its timing's spread): the players serve then
                                              # (builtin_players SERVE_AT), FALCON's stance settled (it drifts before)
WIND_MAX, WIND_READ = 5.0, 0.5                # m/s: the match's wind (any way), a server's reading of it off (sd)
NOISE = 12
TOSS_NOISE = (0.005, 0.04)                    # m, m/s: the released ball's scatter (sd per axis)
DIST_W = 0.15                                 # the score's loss per m of a service's landing from the case's spot
OBJECTIVES = {"plain": (0.0, 0.0), "fast": (0.4, 10.0)}
                                              # (FAST_W per s, FLOOR_W): fast, L3's and the BOSS's (the net 1.56 m:
                                              # flatter, faster services): the plain score, plus FAST_W per s each
                                              # legal service's flight (contact to landing) is shorter than T_REF (an
                                              # illegal one: nothing), less FLOOR_W per unit of the share of legal
                                              # services below LEGAL_FLOOR. Above the floor the speed rules (the cut
                                              # from 1.57 s, the plain table's median, to 1.15 s earns 0.4 x 0.42 =
                                              # 0.17, the margin lost at the net ~0.05); below it a point of the share
                                              # costs 0.1 + 0.01 + 0.005, as much as 0.29 s off every service: the
                                              # speed does not buy misses (a CEM sample's 12 of 13 legal: -0.35)
T_REF, LEGAL_FLOOR = 2.5, 0.95                # s: above every service's flight; the plain table's share of legal
                                              # services at the 1.56 m net (about)
KEEP = 3                                      # recipes a case keeps (its best ones)
ALPHA = (1.0, 0.9, 0.8)                       # the table's ramps slowed to these shares of their rates
ROBUST = 0.85                                 # the players' rows: a share of legal services at least this
FLOOR = 0.5                                   # the platform's rows (serves.json): a share of legal services at least
                                              # this (revision 22): its players pick a row by its nominal landing, not
                                              # by how robust it is, and at 2 ms the slowed rows served 0.2-0.4 (the
                                              # full table 0.537, its rows >= FLOOR 0.687; 1 ms, every row: 0.679)
TOUCH_AFTER = 6                               # control steps a rehearsal watches after the first touch (D3: one hit)
_W: dict = {}


# ------------------------------------------------------------------------------------------------ one service
def base(control: str, j: int = 0) -> W.World:
    """This process's world of a server standing SETTLES[j] control steps with the ball on its palm (built once; copy
    it)."""
    if (control, 0) not in _W:
        w = W.World(PL.S, [0.0, 0.0, 0.0], [], looks=False, n=1, open_robots=(0,) if control == "open" else ())
        w.place(0, *SERVER, 0.0, PL.SERVER_ARMS)
        mujoco.mj_forward(w.model, w.data)
        w.hold(0)
        for k in range(max(SETTLES)):
            w.step()
            if k + 1 in SETTLES:
                _W[(control, SETTLES.index(k + 1))] = w.copy()
    return _W[(control, j)]


def frame(control: str):
    """The server's frame after SETTLES[0] (its pelvis on the ground, the rotation to its heading): the recipes'."""
    st = base(control).robot_state(0)
    return np.array([st["x"], st["y"], 0.0]), plan.rot_z(st["yaw"])


def command(w, control: str, Q, QD) -> None:
    """The service's arm rows: under open control an arm plan at the platform's gains (world.OPEN_ARM_GAINS: what the
    levels, the BOSS and the reference send); on the high level's arbiter its plan (plan.serve_gains)."""
    if control == "open":
        cmd = {"type": "plan", "groups": ["arms"], "q": Q, "qd": QD, **W.OPEN_ARM_GAINS}
    else:
        kp, kd = plan.serve_gains(w.arbs[0])
        cmd = {"type": "plan", "groups": ["arms"], "q": Q, "qd": QD, "kp": kp, "kd": kd}
    why = w.command(0, cmd)
    if why:
        raise RuntimeError(why)


def rows(w, control: str, p, k_toss: int, v_toss):
    """The service's rows (plan.serve_rows) from the robot of world w now."""
    st = w.robot_state(0)
    return plan.serve_rows(S, planner_body(), st, st["arm_targets"], p, N_WINDUP, N_HOLD, k_toss, v_toss,
                           w.arbs[0].speed[W.ARM])


def planner_body():
    if "body" not in _W:
        _W["body"] = plan.Body(PL.ROBOT)
    return _W["body"]


def track(control: str, p):
    """The stroke rehearsed without the ball (the left arm still): (limits, the right palm's track: per control step
    of the rows, its centre, axes, linear and angular velocity, the effective mass at the face's middle)."""
    w = base(control).copy()
    Q, QD = S.rows(p, w.robot_state(0)["arm_targets"], "right", N_WINDUP, N_HOLD, 0.0, w.arbs[0].speed[W.ARM])
    command(w, control, Q, QD)
    w.arbs[0].rig.selfcol.reset()
    d, g = w.data, w.palms[0][1]
    out, fast, fell = [], 0.0, False
    for k in range(1, len(Q) + 30):
        w.step()
        fast = max(fast, w.over_speed(0))
        T = d.xmat[w.torso[0]].reshape(3, 3)
        if d.xpos[w.pelvis[0]][2] < SF.UPRIGHT_Z or T[2, 2] < math.cos(SF.UPRIGHT_TILT):
            fell = True
            break
        if N_WINDUP + N_HOLD <= k <= len(Q):
            c, n, v, om, me = w.palm_state(1)
            out.append((k, c, d.geom_xmat[g].reshape(3, 3).copy(), v, om, me))
    return {"fell": fell, "over_speed": fast, "self_force": float(w.arbs[0].rig.selfcol.peak_force_10ms)}, out


def judge(P, V, wind, target=None):
    """Balls leaving the server's palm at P with velocity V (the server facing as it stands) in a wind (x, y): (legal
    services (tactics.legal_service: the official rule, MARGIN), their margins in m (the least of how far inside the
    court's lines they land and above the net they cross), their landing's distance from target (x, y), or None;
    their flight from P to the landing in s)."""
    P, V = np.atleast_2d(P), np.atleast_2d(V)
    fl = flight(wind)
    land, top, cross = fl.fly(P, V)
    ok = tactics.legal_service(land, top, cross, -1, COURT, fl.r, MARGIN, SERVICE_APEX)
    x = land[:, 0]
    margin = np.min([x - SERVICE_LINE - MARGIN[0], HALF_L - MARGIN[0] - x, HALF_W - MARGIN[0] - np.abs(land[:, 1]),
                     cross[:, 0] - fl.r - MARGIN[1] - NET_TOP], axis=0)
    dist = None if target is None else np.hypot(*(land[:, :2] - np.asarray(target, float)).T)
    return ok, np.where(np.isfinite(margin), margin, -1.0), dist if dist is None else np.where(np.isfinite(dist), dist,
                                                                                                10.0), land[:, 2]


def flight(wind=(0.0, 0.0)):
    return tactics.Flight(PL.S["ball"] | {"air_density_kg_m3": PL.S["air_density_kg_m3"]}, list(wind))


def spot(case: str):
    """A case's spot in the world (x, y): its distance from the net past it, its side."""
    x, y = CASES[case.split("#")[0]]
    return np.array([x, y])


def contact_step(trk, rest, aim, target):
    """Of the stroke's track the contact step (its index) whose ball (the face's point plus the aim: along the hand,
    across, the ball's centre a radius off the face) the impulse law sends (a ball at rest, the effective mass at the
    face's middle) best (no wind: legal, its margin, near target), less 2 per m beyond the toss's reach of where the
    ball rests (REACH, RISE): (index, the ball's centre, its score, how far beyond the reach it is), or None."""
    r, e, mb = flight().r, PL.S["ball"]["restitution_hand"], PL.S["ball"]["mass_kg"]
    best = None
    for j, (k, c, R, v, om, me) in enumerate(trk):
        n = R[:, 1] if v @ R[:, 1] >= 0 else -R[:, 1]
        B = c + n * (S.FACE + r) + R[:, 0] * aim[0] + R[:, 2] * aim[1]
        vn = float((v + np.cross(om, B - r * n - c)) @ n)
        if vn < V_MIN:
            continue
        dz = B[2] - rest[2]
        far = max(0.0, float(np.hypot(*(B[:2] - rest[:2]))) - REACH, RISE[0] - dz, dz - RISE[1])
        ok, margin, dist, _ = judge(B, (1 + e) * me / (me + mb) * vn * n, (0.0, 0.0), target)
        score = float(np.clip(margin[0], -3.0, 0.5)) + float(ok[0]) - DIST_W * float(dist[0]) - 2.0 * far
        if best is None or score > best[2]:
            best = (j, B, score, far)
    return best


def release(w, control, p, k_toss, v_toss):
    """The service's rows rehearsed with the ball until it leaves the left palm: (rows, (the control step after the
    rows' start, the ball's position and velocity then) or None, the world then)."""
    Q, QD, why = rows(w, control, p, k_toss, v_toss)
    if why:
        return None, None, w
    command(w, control, Q, QD)
    for k in range(1, len(Q)):
        if any(e["kind"] == "toss" for e in w.step()):
            return (Q, QD), (k, w.ball.p.copy(), w.ball.v.copy()), w
        if w.ball.held is None:
            break
    return (Q, QD), None, w


def aim_toss(control: str, p, k_c: int, B, lead: float):
    """The toss started `lead` s before control step k_c of the rows that brings the ball's centre to B then (no
    wind: the rehearsal's; a match's toss is aimed again in its wind): its velocity first that of a ball from 0.1 m
    above where it rests 0.1 s after the toss's start, then corrected TOSS_TRIES times by where the released ball's
    flight is at the contact (plan.toss_step); the ball must have left the palm RELEASE_GAP steps before the stroke's
    first ramp. (k_toss, v_toss, where its ball is at the contact step) of the nearest (within TOSS_MISS), or (None,
    why, None)."""
    w0 = base(control)
    rest, g = w0.ball.p, 9.81
    k_toss = k_c - int(round(lead * plan.RATE))
    T = lead - 0.1
    if k_toss < 1 or T < 0.1:
        return None, "the toss would start too early", None
    ramp = N_WINDUP + N_HOLD + int(math.floor(float(np.min(np.where(p[3] > 0, p[2], np.inf))) * plan.RATE))
    v = np.r_[(B[:2] - rest[:2]) / T, (B[2] - rest[2] - 0.1 + 0.5 * g * T * T) / T]
    fl, best, tries = flight(), (math.inf, None), []
    for _ in range(TOSS_TRIES):
        _, rel, _ = release(w0.copy(), control, p, k_toss, v)
        if rel is None:
            break
        k_r, pr, vr = rel
        if k_r > ramp - RELEASE_GAP:
            return None, "the ball would leave the palm as the stroke starts", None
        if vr[2] <= 0.0:
            return None, "the ball is knocked off the palm, not tossed", None
        t = (k_c - k_r) / plan.RATE
        path = fl.path(pr, vr, t_max=t + 0.02, dt=0.002)
        tries.append((v.copy(), B - next((q for q in path if q[0] >= t), path[-1])[1]))
        best = min(best, (float(np.linalg.norm(tries[-1][1])), v.copy(), B - tries[-1][1]), key=lambda x: x[0])
        v = plan.toss_step(tries, t)
    if best[1] is None or best[0] > TOSS_MISS:
        return None, "the toss does not bring the ball there", None
    return (k_toss, *best[1:])


def compensate(st, v_robot, k_toss: int, k_c: int, wind, rest):
    """The toss's velocity (the world's frame) of a recipe's (v_robot: the robot's frame) by a server facing as in st,
    made up for the drift its reading of the wind (x, y) gives the ball until the contact (as the camera reference
    does: builtin_players Reference.serve_two)."""
    v, T = plan.rot_z(st["yaw"]) @ np.asarray(v_robot, float), (k_c - k_toss) / plan.RATE - 0.1
    p0 = np.asarray(rest, float) + [0.0, 0.0, 0.1]
    drift = flight(wind).path(p0, v, t_max=T)[-1][1] - flight().path(p0, v, t_max=T)[-1][1]
    return v - drift / (T * plan.TOSS_GAIN)


def rehearse(control: str, p, k_toss, v_robot, k_c, noise: int, seed: int = 0):
    """The recipe served 1 + noise times: the nominal one (standing SETTLES[0], no wind), then from a random one of
    SETTLES in a random wind of up to WIND_MAX (its reading WIND_READ off: the toss made up for it, compensate), the
    released ball scattered by TOSS_NOISE, the joint sensors' noise drawn anew (its own stream per service). Each (the ball as it left the right palm (position, velocity) or None: no
    clean touch of the right palm, missed, met by the left palm or the body; the wind (x, y)); the limits of the
    nominal one."""
    g, out, lim = np.random.default_rng(seed), [], None
    for j in range(1 + noise):
        u = base(control, int(g.integers(len(SETTLES))) if j else 0).copy()
        if j:
            sense = u.arbs[0].sense                        # the joint sensors (bodies/sensing.py): a stream of its own
            if sense is not None:                          # for each scattered service (the nominal one: the base's)
                sense.rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, j, sense.stream, 416])))
            s_, a_ = g.uniform(0.0, WIND_MAX), g.uniform(-math.pi, math.pi)
            wind = np.array([s_ * math.cos(a_), s_ * math.sin(a_)])
            read = wind + g.normal(0.0, WIND_READ, 2)
        else:
            wind = read = np.zeros(2)
        u.wind = np.r_[wind, 0.0]
        u.arbs[0].rig.selfcol.reset()
        v = compensate(u.robot_state(0), v_robot, k_toss, k_c, read, u.ball.p)
        _, rel, u = release(u, control, p, k_toss, v)
        if rel is None:
            out.append((None, wind))
        else:
            if j:
                u.ball.p = u.ball.p + g.normal(0, TOSS_NOISE[0], 3)
                u.ball.v = u.ball.v + g.normal(0, TOSS_NOISE[1], 3)
            out.append((touch(u), wind))
        if not j:
            lim = {"fell": False, "over_speed": 0.0, "self_force": float(u.arbs[0].rig.selfcol.peak_force_10ms)}
    return out, lim


def served(balls, target):
    """Served balls [(ball or None, wind)]: (the share legal, their mean margin (no clean touch: -1; clipped to
    [-1, 0.5] m), their mean landing's distance from target (no clean touch: 10 m), each one's flight from the contact
    to the landing in s (nan: not legal))."""
    ok, margin, dist, t = [], [], [], []
    for b, wind in balls:
        if b is None:
            ok.append(False), margin.append(-1.0), dist.append(10.0), t.append(math.nan)
            continue
        o, m_, d_, t_ = judge(b[0], b[1], wind, target)
        ok.append(bool(o[0])), margin.append(float(np.clip(m_[0], -1.0, 0.5))), dist.append(float(min(d_[0], 10.0)))
        t.append(float(t_[0]) + TOUCH_AFTER / plan.RATE if o[0] else math.nan)   # (the ball: TOUCH_AFTER steps on)
    return float(np.mean(ok)), float(np.mean(margin)), float(np.mean(dist)), np.array(t)


def touch(w, steps: int = 80):
    """The ball's first hit in world w from now (the touches of TOUCH_AFTER steps: one hit): (its position, velocity
    after) if it was the right palm's alone (the touched palm nearer the right one now), else None."""
    first = None
    for k in range(steps):
        ev = [e for e in w.step() if e["kind"] == "touch"]
        pl = w.data.geom_xpos[w.palms[0]]
        for e in ev:
            at = np.array([e["palm_x"], e["palm_z"]])
            if e["part"] != "palm" or np.linalg.norm(at - pl[1][[0, 2]]) > np.linalg.norm(at - pl[0][[0, 2]]):
                return None
        if ev and first is None:
            first = k
        if first is not None and k - first >= TOUCH_AFTER:
            return w.ball.p.copy(), w.ball.v.copy()
        if w.ball.p[2] < 0.3:
            return None
    return None


def recipe(case: str, x, control: str = CONTROL, alpha: float = 1.0):
    """A sample's stroke (params, slowed to alpha), contact step, toss and the ball's centre at the contact (the
    toss's): (p, k_c, k_toss, v_toss (the robot's frame), ball_at (the world), aim) or (a score below -1, why) when it
    fails."""
    lo, hi = SF.box(FAMILY)
    p = SF.variant(SF.decode(lo + np.asarray(x[:19]) * (hi - lo)), alpha, (0.0, 0.0))
    aim = [a + t * (b - a) for t, (a, b) in zip(x[19:22], AIM)]
    lim, trk = track(control, p)
    if not SF.ok(lim):
        pen = 3.0 * lim["fell"] + 5.0 * max(0.0, lim["over_speed"] - plan.OVER_SPEED)
        return -3.0 - pen - 0.01 * max(0.0, lim["self_force"] - plan.SELF_FORCE), "limits"
    got = contact_step(trk, base(control).ball.p, aim, spot(case))
    if got is None:
        return -3.0, "no fast palm"
    j, B, pre, far = got
    if far > 0.0:
        return -2.0 + 0.2 * pre, "no contact within the toss's reach"
    k_c = trk[j][0]
    k_toss, v_toss, at = aim_toss(control, p, k_c, B, aim[2])
    if k_toss is None:
        return -1.5, v_toss
    return p, int(k_c), int(k_toss), frame(control)[1].T @ v_toss, at, aim


def score(case: str, x, noise: int = NOISE, full: bool = False, seed: int = 0, control: str = CONTROL,
          objective: str = "plain"):
    """A sample's score (served: the share legal plus a fifth of the mean margin less DIST_W per
    m of the landing from the case's spot, plus FAST_W per s of the legal services' flights under T_REF (a mean over
    every service) less FLOOR_W per unit of the share legal under LEGAL_FLOOR; below -1 when it fails: graded, so
    that the search climbs back) and what it was."""
    got = recipe(case, x, control)
    if len(got) == 2:
        return got[0], {"why": got[1]}
    p, k_c, k_toss, v_robot, at, aim = got
    balls, lim = rehearse(control, p, k_toss, v_robot, k_c, noise, seed)
    if lim["self_force"] > plan.SELF_FORCE:
        return -1.2, {"why": "the arms meet", **lim}
    if all(b is None for b, _ in balls):
        return -1.0, {"why": "no clean touch"}
    legal, m, dist, t = served(balls, spot(case))
    o, R = frame(control)
    info = {"legal": round(legal, 4), "margin": round(m, 3), "dist": round(dist, 3), "t_fly": t_med(t), "k_c": k_c,
            "k_toss": k_toss,
            "v_toss": np.round(v_robot, 4).tolist(), "ball_at": np.round(R.T @ (at - o), 4).tolist(),
            "aim": np.round(aim, 4).tolist(), "control": control}
    if full:
        info["balls"] = [None if b is None else [b[0].round(4).tolist(), b[1].round(4).tolist()] for b, _ in balls]
    w_fast, w_floor = OBJECTIVES[objective]
    quick = float(np.mean(np.where(np.isfinite(t), np.maximum(0.0, T_REF - t), 0.0)))
    return legal + 0.2 * m - DIST_W * dist + w_fast * quick - w_floor * max(0.0, LEGAL_FLOOR - legal), info


def t_med(t):
    """The median of the finite flight times t (s), or None."""
    t = t[np.isfinite(t)]
    return round(float(np.median(t)), 3) if len(t) else None


def _score(args):
    try:
        return score(*args)[0]
    except RuntimeError:
        return -2.0


# ------------------------------------------------------------------------------------------------ opt
def opt(case: str, iters=30, pop=48, jobs=8, seed=0, control=CONTROL, out=OPT, objective="plain"):
    """The cross-entropy method over the stroke and the contact for a case by an objective (OBJECTIVES), from the
    recipes of serves_opt.json and `out` and the fit study's strokes (each iteration its own services' draws: the best
    so far scored again with them); of the best, the mean and the last elite, the KEEP that score best with 4 NOISE
    services go into `out` (CASE, CASE#2, ...)."""
    lo, hi = SF.box(FAMILY)
    dim = 19 + len(AIM)
    g = np.random.default_rng(seed)
    seeds = [np.array(v["x"]) for f in dict.fromkeys([OPT, Path(out)]) if f.exists()
             for v in json.loads(f.read_text()).values()]
    for name, v in json.loads(SF.OPT.read_text()).items():      # the fit study's strokes
        pv = np.array(v["params"])
        seeds.append(np.r_[np.clip((np.r_[[pv[k, i] for i in range(4) for k in range(4)], pv[0, 4:]] - lo) / (hi - lo),
                                   0, 1), [0.5, 0.5, 0.4]])

    def run(X, it):
        return np.array(pool.map(_score, [(case, x, NOISE, False, it, control, objective) for x in X], chunksize=1))
    with Pool(jobs) as pool:
        X = np.vstack([np.array(seeds), np.clip(np.array(seeds) + 0.05 * g.standard_normal((len(seeds), dim)), 0, 1),
                       g.uniform(0, 1, (pop, dim))])
        F = run(X, 0)
        n_el = max(4, pop // 6)
        top = X[np.argsort(-F)[:n_el]]
        mu, sd = top.mean(0), np.maximum(top.std(0), 0.04)
        best = (F.max(), X[F.argmax()])
        for it in range(1, iters + 1):
            X = np.clip(mu + sd * g.standard_normal((pop, dim)), 0, 1)
            X[0] = best[1]
            F = run(X, it)
            best = (F[0], best[1])                               # (scored again with this scatter)
            if F.max() > best[0]:
                best = (F.max(), X[F.argmax()])
            top = X[np.argsort(-F)[:n_el]]
            mu, sd = 0.7 * top.mean(0) + 0.3 * mu, np.maximum(0.7 * top.std(0) + 0.3 * sd, 0.01)
            print(f"{case} it {it}: best {best[0]:.3f} pop {F.max():.3f} mean {np.mean(F):.3f} sd {sd.mean():.3f}",
                  flush=True)
        last = [best[1], mu] + list(top[:4])
        final = pool.map(_full, [(case, x, 4 * NOISE, False, 999, control, objective) for x in last], chunksize=1)
    have = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    for rank, j in enumerate(sorted(range(len(last)), key=lambda j: -final[j][0])[:KEEP]):
        (f, info), x = final[j], last[j]
        have[case if not rank else f"{case}#{rank + 1}"] = {
            "score": round(f, 4), "x": x.round(5).tolist(), "params": SF.decode(lo + x[:19] * (hi - lo)).round(4)
            .tolist(), **info}
        print(case, rank + 1, "score", round(f, 3), info, flush=True)
    Path(out).write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in have.items()) + "\n}\n")


def _full(args):
    try:
        return score(*args)
    except RuntimeError as e:
        return -2.0, {"why": str(e)}


# ------------------------------------------------------------------------------------------------ table
def entry(args):
    """A recipe of serves_opt.json (its case, x) slowed to alpha: its stroke, contact step and toss found again, served
    4 NOISE times as in a match (rehearse): a row of the table (the server's frame after SETTLES[0]: ball_at the ball's
    centre at the contact step (where its toss brings it), point and v_out the nominal ball TOUCH_AFTER steps after
    the contact; family, spot: its case's; robust: the share of legal services; dist: their mean landing's distance
    from the spot (m); t_fly: the median flight of the legal ones, contact to landing (s)), or None."""
    case, x, control, alpha = args
    try:
        got = recipe(case, x, control, alpha)
        if len(got) == 2:
            return None
        p, k_c, k_toss, v_robot, at, aim = got
        balls, lim = rehearse(control, p, k_toss, v_robot, k_c, 4 * NOISE, seed=7)
    except RuntimeError:
        return None
    if balls[0][0] is None or lim["self_force"] > plan.SELF_FORCE:
        return None
    legal, m, dist, t = served(balls, spot(case))
    o, R = frame(control)
    ball = balls[0][0]
    return {"case": case, "family": next(f for f in FAMILIES if case.startswith(f)), "spot": spot(case).tolist(),
            "alpha": alpha, "control": control, "params": p.round(4).tolist(), "n_windup": N_WINDUP, "n_hold": N_HOLD,
            "k_c": k_c, "k_toss": k_toss, "v_toss": np.round(v_robot, 4).tolist(),
            "ball_at": np.round(R.T @ (at - o), 4).tolist(), "point": np.round(R.T @ (ball[0] - o), 4).tolist(),
            "v_out": np.round(R.T @ ball[1], 3).tolist(), "robust": round(legal, 3), "margin": round(m, 3),
            "dist": round(dist, 3), "t_fly": t_med(t)}


def table(jobs=8, src=OPT, fast=False):
    """serves.json (the platform's: the rows of src's recipes under open control, each unchanged and slowed: ALPHA,
    robust at least FLOOR; its rows of the high level's arbiter kept) and lowlevel/reference/serves.json (the players': those ROBUST); fast:
    serves_fast.json alone (every row: L3's and the BOSS's)."""
    have = json.loads(Path(src).read_text())
    todo = [(c, v["x"], CONTROL, a) for c, v in have.items() for a in ALPHA]
    with Pool(jobs) as pool:
        got = [r for r in pool.map(entry, todo, chunksize=1) if r]
    if fast:
        FAST_TABLE.write_text("[\n" + ",\n".join(json.dumps(r) for r in got) + "\n]\n")
        print(FAST_TABLE.name, len(got), "rows of", len(todo), {c: max([r["robust"] for r in got if r["case"] == c],
                                                                       default=None) for c in have}, flush=True)
        return
    path = HERE / "serves.json"
    old = [r for r in json.loads(path.read_text()) if r["control"] != CONTROL] if path.exists() else []
    keep = [r for r in got if r["robust"] >= FLOOR]
    path.write_text("[\n" + ",\n".join(json.dumps(r) for r in old + keep) + "\n]\n")
    mine = [r for r in got if r["robust"] >= ROBUST]
    (HERE / "lowlevel" / "reference" / "serves.json").write_text("[\n" + ",\n".join(json.dumps(r) for r in mine) +
                                                                  "\n]\n")
    print("serves.json", len(keep), "rows of", len(todo), f"({len(got)} served, FLOOR {FLOOR}); players'", len(mine),
          {c: max([r["robust"] for r in got if r["case"] == c], default=None) for c in have}, flush=True)


# ------------------------------------------------------------------------------------------------ eval
def check_row(row):
    """A table's row served 4 NOISE times as in a match (rehearse, seed 7: the same draws for every row): (its family,
    its share of legal services, [(flight s, apex m, height above the net m)] of the legal ones), or None."""
    try:
        balls, _ = rehearse(CONTROL, np.array(row["params"]), row["k_toss"], np.array(row["v_toss"]), row["k_c"],
                            4 * NOISE, seed=7)
    except RuntimeError:
        return None
    legal, _, _, t = served(balls, (0.0, 0.0))
    good = []
    for (b, wind), t_ in zip(balls, t):
        if np.isfinite(t_):
            _, top, cross = flight(wind).fly(b[0], b[1][None])
            good.append((float(t_), float(top[0]), float(cross[0, 0] - NET_TOP)))
    return row.get("family"), legal, good


def evaluate(jobs, tables):
    """Every open-control row of each table served as in a match (check_row): per table and family, the rows, the
    share of legal services (all services), the median row's share, the rows legal in at least 0.95 and ROBUST of
    them, the legal services' median flight (with its quartiles), apex and height above the net."""
    for path in tables:
        rows = [r for r in json.loads(Path(path).read_text()) if r["control"] == CONTROL]
        with Pool(jobs) as pool:
            got = pool.map(check_row, rows, chunksize=1)
        print(f"{path}: {len(rows)} rows, {sum(g is None for g in got)} failed", flush=True)
        for fam in (None, *FAMILIES):
            gs = [g for g in got if g and (fam is None or g[0] == fam)]
            if not gs:
                continue
            share = np.array([g[1] for g in gs])
            good = np.array([x for g in gs for x in g[2]]).reshape(-1, 3)
            q = np.percentile(good, (25, 50, 75), axis=0) if len(good) else np.full((3, 3), np.nan)
            print(f"  {fam or 'all':5s} rows {len(gs):3d}  legal {share.mean():.3f} (row median {np.median(share):.3f};"
                  f" rows >=0.95 {int((share >= 0.95).sum())}, >={ROBUST} {int((share >= ROBUST).sum())})  flight "
                  f"{q[1, 0]:.2f} s ({q[0, 0]:.2f}-{q[2, 0]:.2f})  apex {q[1, 1]:.2f} m  above the net {q[1, 2]:.2f} m",
                  flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    out = a.pop(a.index("--out") + 1) if "--out" in a else None
    fast = "--fast" in a
    a = [x for x in a if x not in ("--out", "--fast")]
    if a[0] == "opt":
        opt(a[1], *(int(x) for x in a[2:]), out=out or (FAST_OPT if fast else OPT),
            objective="fast" if fast else "plain")
    elif a[0] == "table":
        table(*(int(x) for x in a[1:]), src=out or (FAST_OPT if fast else OPT), fast=fast)
    elif a[0] == "eval":
        evaluate(int(a[1]), a[2:])
