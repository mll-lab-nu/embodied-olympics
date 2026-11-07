"""Offline (the practice player's author's tool, not its code): measure the practice partner's swings in the match's
physics and write practice_player/partner_strokes.json (practice_player/partner.py reads it). Each swing of screen/practice_player_recipes.json (a windup
posture, then each joint along a minimum-jerk curve of its own duration and delay; partner_body.swing_rows; its serve's
swing too), as found
and slowed (SLOW), is played once by a robot standing still under open robot control as the partner stands (no
walking policy: its legs in partner.STANCE, every joint at partner.KP / KD; from rest: the windup, the hold, the
swing), and every control step where its right palm's face moves faster than 4 m/s along its normal is kept: the
step after the swing's start, the face's centre, normal and velocity in the robot's frame at the swing's start (x
forward, y left from the pelvis, z up from the ground) and the robot's effective mass there along the normal
(impact.py, the world's own law). The serves (search_serves), from where a server stands (the ball on its left palm):
tosses (TOSS_GRID x TOSS_HEIGHTS) played in the physics, their balls' paths matched to the serve swing's moments of
the left arm, the best refined in the physics; each kept serve with how its toss's ball moves with the toss's start
(toss_jacobian) and, for each of WINDS, the start that brings the tossed ball down to the contact in that wind and
the turn and the windup's start (AIM_TRIES) with which the serve then lands in most often from the standing
robot's slow sway's phases (SWAY), how often, where (wind_tables).

    python3 sports/beachvolleyball/screen/practice_player_tables.py        (from the repository root; mujoco and the sim needed)
"""
from __future__ import annotations

import json
import math
import multiprocessing
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[2] / "framework"), str(HERE.parent), str(HERE.parent / "practice_player")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import impact  # noqa: E402
import partner  # noqa: E402
import partner_body as body  # noqa: E402
import robot as RB  # noqa: E402
from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from plugin import SERVER_ARMS  # noqa: E402

RECIPES = HERE / "practice_player_recipes.json"
SLOW = (1.0, 1.6)                                # each swing as found and slowed (its curves' durations, delays x 1.6:
                                                 # a softer ball for the fast ones that would fly long)
SLOW_SERVE = (1.0, 1.2, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.2, 2.4, 2.6)   # the serve's swing likewise: from
                                                 # behind the line, the far court's length (its ball at 8-10 m/s)
SERVE_ROLL = 0.9                                 # rad: the serve's windup with the shoulder this much further out
                                                 # (the recipe's: its palm brushed the hip and pelvis on the way back
                                                 # and down, 13-57 steps before the ball, and the swing with it)
OUT = HERE.parent / "practice_player" / "partner_strokes.json"
FAST = 4.0                                       # m/s along the face's normal
SERVE_BACK = 4.8                                 # m: the server stands this far behind the net (plugin: HALF_L + 0.6)
TOSS_GRID = [(x, y) for x in (0.15, 0.2, 0.25, 0.3, 0.35) for y in (-0.05, 0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)]
                                                 # m: the tosses' starts tried (the ball on the left palm, the
TOSS_HEIGHTS = (0.3, 0.45, 0.6)                  # server's frame) and their heights (body.toss_rows)
TOSS_Z = 0.95                                    # m: the ball on the left palm before its toss (the server's frame)
SEEDS = 16                                       # serves searched
AIM = 2.6                                        # m: a serve's ball should land this far beyond the net
CLEAR = partner.NET_TOP + 0.105 + 0.2            # m: a kept serve's ball centre over the net at least
WINDS = [(0.0, 0.0)] + [(round(v * math.cos(a), 3), round(v * math.sin(a), 3)) for v in (1.0, 2.0, 3.0, 4.0, 5.0)
                        for a in np.radians(np.arange(0, 360, 30))]   # m/s: the winds of the serves' tables (the
                                                 # server's frame; /spec wind: up to 5 m/s)
SWAY = (0, 25, 50, 100, 150)                     # control steps more on its legs: a standing robot sways slowly (its
                                                 # trunk's pitch 2-3 deg, its pelvis 1 cm), and a serve's ball goes
                                                 # where the sway's phase sends it (0.3-1.3 m apart); each wind's
                                                 # serve is played from each of these phases
IN, OVER_NET = 0.2, 0.1                          # m: a serve in a wind table lands this far inside the lines, its
                                                 # ball's centre passes this far over the net (+ its radius) and
                                                 # this far inside the antennae (+ its radius)
AIM_TRIES = ((-0.08, 0), (-0.04, 0), (0.04, 0), (0.08, 0), (0.0, -2), (0.0, -1), (0.0, 1), (0.0, 2))
                                                 # (rad, control steps): a wind's serve's turn and windup's start tried
PROCS = min(8, os.cpu_count() or 1)              # processes for the wind tables
CTX = None                                       # (the wind tables' shared context: forked)
JAC_COND = 4.0                                   # a kept serve's toss moves smoothly with its start: its jac's
                                                 # condition number below this


def standing():
    plugin = str(HERE.parent / "plugin.py")
    sport = load_plugin(plugin)
    cfg = MatchConfig(sport="beachvolleyball", format="duel", seats=("A", "B"), seed=2, first="A", action_level="low")
    cfg = sport.practice_config(cfg, "A", "practice_player", 5, None)
    m = sport.build(cfg)
    m.W.wind = np.zeros(3)
    j = m.robots_of("B")[0]
    q = np.r_[partner.STANCE, m.W.robot_state(j)["targets"][12:29]]
    why = m.W.command(j, {"type": "joints", "q": q.round(5).tolist(), "kp": partner.KP, "kd": partner.KD})
    if why:
        raise SystemExit(f"refused: {why}")
    for _ in range(100):                         # (settled on its legs)
        m.W.step()
    return m.W, j, json.loads(json.dumps(local.seat_spec(sport, cfg, "A", m, plugin), default=float))


def measure(W0, j, rec, spec):
    W = W0.copy()
    st = W.robot_state(j)
    q17 = np.array(st["targets"][12:29])
    rng = np.array(spec["range_rad"])
    vmax = np.array(spec["speed_rad_s"])
    nw, nh = int(round(rec["windup_s"] / body.DT)), int(round(rec["hold_s"] / body.DT))
    Qw, Vw = body.hermite(q17[10:], np.zeros(7), np.array(rec["q_w"]), np.zeros(7), nw * body.DT, nw)
    Qs, Vs = body.swing_rows(rec["q_w"], rec["q_e"], rec["T"], rec["d"], 35)
    Q7 = np.vstack([Qw, np.tile(rec["q_w"], (nh, 1)), Qs])
    V7 = np.vstack([Vw, np.zeros((nh, 7)), Vs])
    Q, V = np.tile(np.r_[partner.STANCE, q17], (len(Q7), 1)), np.zeros((len(Q7), 29))
    Q[:, 22:], V[:, 22:] = Q7, V7
    why = W.command(j, {"type": "joints", "q": np.clip(Q, rng[:, 0], rng[:, 1]).round(5).tolist(),
                        "qd": np.clip(V, -vmax, vmax).round(4).tolist(), "kp": partner.KP, "kd": partner.KD})
    if why:
        raise SystemExit(f"refused: {why}")
    site = W.model.site(RB.prefix(j) + "right_palm").id
    bid = W.model.site_bodyid[site]
    out, R0, o0 = [], None, None
    for k in range(1, len(Q7) + 1):
        W.step()
        if k == nw + nh:
            s0 = W.robot_state(j)
            R0, o0 = body.rot((0, 0, 1), s0["yaw"]), np.array([s0["x"], s0["y"], 0.0])
        if k <= nw + nh:
            continue
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(W.model, W.data, mujoco.mjtObj.mjOBJ_SITE, site, v6, 0)
        p, y, v = W.data.site_xpos[site].copy(), W.data.site_xmat[site].reshape(3, 3)[:, 1], v6[3:].copy()
        vn = float(v @ y)
        if abs(vn) < FAST:
            continue
        n = np.sign(vn) * y
        me = impact.effective_mass(W.model, W.data, bid, p, -n, W.dofs[j], W.stops[j])[0]
        out.append([k - nw - nh, *np.round(R0.T @ (p - o0), 4), *np.round(R0.T @ n, 4), *np.round(R0.T @ v, 3),
                    round(float(me), 3)])
    if W.fallen(j):
        raise SystemExit(f"{rec}: the robot fell")
    return out


def server(W0, j):
    """W0 with robot j where a server stands (behind the middle of its end line, the ball on its left palm:
    plugin.SERVER_ARMS), SETTLE_S on its legs as the partner holds them (its wait from the whistle)."""
    W = W0.copy()
    W.place(j, SERVE_BACK, 0.0, math.pi, SERVER_ARMS)
    W.hold(j)
    q = np.r_[partner.STANCE, W.robot_state(j)["targets"][12:29]]
    W.command(j, {"type": "joints", "q": q.round(5).tolist(), "kp": partner.KP, "kd": partner.KD})
    for _ in range(int(round(partner.SETTLE_S / body.DT))):
        W.step()
    if W.ball.held != j:
        raise SystemExit("the server dropped the ball")
    return W


def toss_of(W, j, arm, ball, height, r):
    """The server's toss in W: the left palm's posture with the ball resting at `ball` (its frame; the face up
    within 0.1 rad) and its rows up to `height` (body.toss_rows), or None."""
    st = W.robot_state(j)
    tp, tR = body.trunk(st)
    goal = np.array([st["x"], st["y"], 0.0]) + body.rot((0, 0, 1), st["yaw"]) @ np.asarray(ball, float)
    q, up = np.array(st["targets"][15:22]), np.array([0.0, 0.0, 1.0])
    for _ in range(3):
        q, _, _ = arm.ik(goal - up * (r + partner.FACE), up, q, tp, tR, iters=80)
    pc, n, *_ = arm.fk(q, tp, tR)
    n = n if n[2] > 0 else -n
    if np.linalg.norm(pc + n * (r + partner.FACE) - goal) > 0.01 or n[2] < np.cos(0.1):
        return None
    Qt, Vt, _ = body.toss_rows(arm, q, tp, tR, height, settle=0)
    return {"q": q.round(5).tolist(), "rows": Qt.round(5).tolist(), "qd": Vt.round(4).tolist(), "height": height}


def toss_jacobian(Ws, j, P, arm, r, spec, sv, s):
    """How the tossed ball's point at the contact's height (coming down) moves with the toss's start (2 x 2: per m of
    the start's x, y; the toss_of of the start moved by 2 cm, played without a swing), or None."""
    st = Ws.robot_state(j)
    tp, tR = body.trunk(st)
    R0, o0 = body.rot((0, 0, 1), st["yaw"]), np.array([st["x"], st["y"], 0.0])
    pc, n, *_ = arm.fk(np.array(sv["toss"]["q"]), tp, tR)
    n = n if n[2] > 0 else -n
    ball = R0.T @ (pc + n * (r + partner.FACE) - o0)
    z = sv["contact"]["p"][2]

    def down(dx, dy):
        t = toss_of(Ws, j, arm, ball + [dx, dy, 0.0], sv["toss"]["height"], r)
        if t is None:
            return None
        path = toss_path(Ws, j, P, t, spec)
        top = int(np.argmax(path[:, 3]))
        d = np.flatnonzero(path[top:, 3] < z)
        return None if not len(d) else path[top + d[0], 1:3]

    b, bx, by = down(0.0, 0.0), down(0.02, 0.0), down(0.0, 0.02)
    if b is None or bx is None or by is None:
        return None
    return (np.c_[bx - b, by - b] / 0.02).round(3).tolist()


def play_serve(Ws, j, P, toss, s, turn, k_wind, spec, wind=None):
    """One serve in the physics from Ws (server()), its rows partner.serve_rows_of's. ({hit, fell, gap: the striking
    palm's closest to the ball, land: where its ball lands (the server's frame), net, legal (partner._legal), inside
    (IN, OVER_NET: wind_shift's), release, contact}, the ball's path from the toss's start until a touch: rows
    (k, x, y, z) in the server's frame)."""
    W = Ws.copy()
    st = W.robot_state(j)
    R0, o0 = body.rot((0, 0, 1), st["yaw"]), np.array([st["x"], st["y"], 0.0])
    if wind is not None:                          # (the server's frame)
        W.wind = R0 @ np.r_[np.asarray(wind, float)[:2], 0.0]
    Q17, V17, r_end = P.serve_rows_of(np.array(st["targets"][12:29]), 0, partner.Toss(toss), s, turn, k_wind)
    Q = np.hstack([np.tile(partner.STANCE, (len(Q17), 1)), Q17])
    V = np.hstack([np.zeros((len(Q17), 12)), V17])
    rng, vmax = np.array(spec["range_rad"]), np.array(spec["speed_rad_s"])
    why = W.command(j, {"type": "joints", "q": np.clip(Q, rng[:, 0], rng[:, 1]).round(4).tolist(),
                        "qd": np.clip(V, -vmax, vmax).round(3).tolist(), "kp": partner.KP, "kd": partner.KD})
    if why:
        raise SystemExit(f"refused: {why}")
    site = W.model.site(RB.prefix(j) + s.side + "_palm").id
    k0 = int(round(partner.MOVE_S / body.DT)) + partner.SETTLE_ROWS
    path, touch, gap = [], None, 9.0
    for k in range(1, min(r_end, len(Q)) + 40):
        for e in W.step():
            if e.get("kind") == "touch" and touch is None:
                touch = dict(e, k=k)
        if touch is None:
            if k >= k0:
                path.append([k - k0, *(R0.T @ (W.ball.p - o0))])
            if k >= k0 + k_wind:
                gap = min(gap, float(np.linalg.norm(W.ball.p - W.data.site_xpos[site])))
        elif k >= touch["k"] + 3:
            break
    out = {"fell": bool(W.fallen(j)), "gap": round(gap, 3)}
    if touch is None or touch["robot"] != j or touch["part"] != "palm" or W.ball.held is not None:
        return dict(out, hit=False), np.array(path)
    P.flight.wind = W.wind.copy()
    land, net = P._flights(W.ball.p[None].copy(), W.ball.v[None].copy())
    net_y = crossing_y(P, W.ball.p, W.ball.v)
    P.flight.wind = np.zeros(3)
    path = np.array(path)
    k_r = len(toss["rows"]) + 3                  # (the ball off the palm)
    i_r = np.flatnonzero(path[:, 0] == k_r) if len(path) else []
    if not len(i_r) or i_r[0] + 1 >= len(path):  # (touched before it was off the palm)
        return dict(out, hit=False), path
    i_r = int(i_r[0])
    rel = {"k": k_r, "p": path[i_r, 1:].round(4).tolist(),
           "v": ((path[i_r + 1, 1:] - path[i_r - 1, 1:]) / (2 * body.DT)).round(3).tolist()}
    con = {"k": int(path[-1, 0]), "p": path[-1, 1:].round(4).tolist(), "v": (R0.T @ W.ball.v).round(3).tolist()}
    inside = bool(-partner.HALF_L + IN < land[0, 0] < -IN and abs(land[0, 1]) < partner.HALF_W - IN and
                  net[0] > partner.NET_TOP + P.r + OVER_NET and abs(net_y) < partner.HALF_W - P.r - IN)
    return dict(out, hit=True, land=(R0.T @ (land[0] - o0)).round(3).tolist(), net=round(float(net[0]), 3),
                legal=bool(P._legal(land, net, 1)[0]), inside=inside, release=rel, contact=con), path


def crossing_y(P, p, v):
    """Where a ball from p at v crosses the net's plane sideways (y; partner._flights's steps, its wind)."""
    p, v = np.array(p, float), np.array(v, float)
    for _ in range(150):
        p0 = p.copy()
        u = v - P.flight.wind
        v = v + (partner.eyes.G - P.flight.k * np.linalg.norm(u) * u) * 0.02
        p = p + v * 0.02
        if p0[0] * p[0] <= 0:
            return float(0.5 * (p0[1] + p[1]))
        if p[2] < P.r:
            break
    return 9.0


def wind_shift(args):
    """One serve in one wind (the server's frame): the toss's start moved until its ball comes down through the
    contact's point (by the serve's jac, up to 5 times; from the first of the sway's phases), then the serve played
    from each phase, its turn and windup's start refined by a coordinate search (AIM_TRIES, up to 2 rounds) for the
    most phases in, then the least score. {wind, shift, turn, k: the turn's and the windup start's change, ok: the
    share of the phases where it hit, stood, and its ball passed over the net by OVER_NET, IN inside the antennae,
    and landed IN inside the lines, land: where its balls land (the mean of those hit)}."""
    sv, w = args
    Wss, j, P, arm, r, spec, s = CTX
    Ws = Wss[0]
    st = Ws.robot_state(j)
    tp, tR = body.trunk(st)
    R0, o0 = body.rot((0, 0, 1), st["yaw"]), np.array([st["x"], st["y"], 0.0])
    pc, n, *_ = arm.fk(np.array(sv["toss"]["q"]), tp, tR)
    n = n if n[2] > 0 else -n
    ball = R0.T @ (pc + n * (r + partner.FACE) - o0)
    c, J = np.array(sv["contact"]["p"]), np.array(sv["jac"])
    shift, toss = np.zeros(2), sv["toss"]
    fail = {"wind": list(w), "shift": [0.0, 0.0], "turn": 0.0, "k": 0, "ok": 0.0, "land": None}
    for _ in range(5):
        toss = toss_of(Ws, j, arm, ball + np.r_[shift, 0.0], sv["toss"]["height"], r) if shift.any() else sv["toss"]
        if toss is None:
            return fail
        path = toss_path(Ws, j, P, toss, spec, wind=w)
        top = int(np.argmax(path[:, 3]))
        d = np.flatnonzero(path[top:, 3] < c[2])
        if not len(d):
            return fail
        miss = c[:2] - path[top + d[0], 1:3]
        if np.linalg.norm(miss) < 0.008:
            break
        shift = shift + np.linalg.solve(J, miss)
        if np.linalg.norm(shift) > 0.15:
            return fail

    def trial(turn, k):
        res = [play_serve(W, j, P, toss, s[sv["stroke"]], turn, k, spec, wind=w)[0] for W in Wss]
        ok = float(np.mean([x["hit"] and x["inside"] and not x["fell"] for x in res]))
        return (-ok, float(np.mean([score(x) for x in res]))), res

    at = (float(sv["turn"]), int(sv["k_wind"]))
    key, res = trial(*at)
    for _ in range(2):
        if key[0] <= -1.0 and key[1] < 1.0:
            break
        improved = False
        for dt, dk in AIM_TRIES:
            y = (at[0] + dt, at[1] + dk)
            if y[1] < len(toss["rows"]) + 2:
                continue
            ky, ry = trial(*y)
            if ky < key:
                at, key, res, improved = y, ky, ry, True
        if not improved:
            break
    lands = [x["land"] for x in res if x["hit"]]
    return {"wind": list(w), "shift": shift.round(4).tolist(), "turn": round(at[0] - float(sv["turn"]), 3),
            "k": at[1] - int(sv["k_wind"]), "ok": round(-key[0], 2),
            "land": np.mean(lands, axis=0).round(3).tolist() if lands else None}


def wind_tables(Ws, j, P, arm, r, spec, strokes, serves):
    """Each serve's wind table: wind_shift for each of WINDS, from Ws and its sway's phases (SWAY; processes: one
    serve and wind each)."""
    global CTX
    Wss = []
    for n in SWAY:
        W = Ws.copy()
        for _ in range(n):
            W.step()
        Wss.append(W)
    CTX = (Wss, j, P, arm, r, spec, {s.name: s for s in strokes})
    jobs = [(sv, w) for sv in serves for w in WINDS]
    with multiprocessing.get_context("fork").Pool(PROCS) as pool:
        out = pool.map(wind_shift, jobs, chunksize=1)
    for i, sv in enumerate(serves):
        sv["winds"] = out[i * len(WINDS):(i + 1) * len(WINDS)]
        print("winds", sv["stroke"], round(sum(x["ok"] for x in sv["winds"]), 1), "of", len(WINDS), flush=True)
    return serves


def toss_path(Ws, j, P, toss, spec, wind=None):
    """A toss alone (the left palm back to rest after it: P.away, a right arm's swing long after) played in the
    physics: the ball's path from the toss's start until it lands or meets a robot (play_serve's)."""
    return play_serve(Ws, j, P, toss, P.away, 0.0, 200, spec, wind=wind)[1]


def score(res):
    """How far a serve is from a good one: its ball's landing from the far court's deep middle (m), and penalties."""
    if not res["hit"]:
        return 20.0 + res["gap"]
    x, y = res["land"][0] - (SERVE_BACK + AIM), res["land"][1]
    return abs(x) + abs(y) + 5.0 * max(0.0, CLEAR - res["net"]) + 3.0 * (not res["legal"]) + 10.0 * res["fell"]


def search_serves(Ws, j, P, arm, r, spec, strokes):
    """The serves: each toss of TOSS_GRID x TOSS_HEIGHTS played in the physics (the ball's path down from it,
    measured: the toss drifts, unlike its plan), each of the left arm's serve-swing moments (the arm that tosses: the
    right's lie beyond its reach) matched to each path as a return's (the waist turned to the ball where the path
    comes down through the moment's height; the windup after the ball has left the palm; the impact law, without
    wind); the SEEDS best, each the best of its toss, played in the physics and refined by a coordinate search over
    the windup's start and the turn; a serve kept when its ball clears the net by CLEAR and lands inside by 0.5 m,
    with how its toss's ball moves with the toss's start (toss_jacobian: the partner moves the start against the
    wind's drift; kept when that is smooth: JAC_COND)."""
    cands = []
    for x0, y0 in TOSS_GRID:
        for hgt in TOSS_HEIGHTS:
            toss = toss_of(Ws, j, arm, (x0, y0, TOSS_Z), hgt, r)
            if toss is None:
                continue
            path = toss_path(Ws, j, P, toss, spec)
            if len(path) < 10:
                continue
            top = int(np.argmax(path[:, 3]))
            kk, B = path[top:, 0], path[top:, 1:]
            if len(kk) < 5:
                continue
            Vb = np.gradient(B, body.DT, axis=0)
            best = None
            for s in strokes:
                face = s.p + s.n * (r + partner.FACE)
                for i in range(len(s.k)):
                    d = np.flatnonzero(B[:, 2] < face[i, 2])
                    if not len(d):
                        continue
                    jj = int(d[0])
                    k_c = int(kk[jj])
                    k_wind = k_c - int(s.k[i]) - s.hold - s.windup
                    rel, off = B[jj, :2], face[i, :2]
                    miss = abs(np.linalg.norm(rel) - np.linalg.norm(off))
                    turn = float(partner.wrap(np.arctan2(rel[1], rel[0]) - np.arctan2(off[1], off[0])))
                    if k_wind < len(toss["rows"]) + 2 or miss > 0.06 or abs(turn) > 0.8:
                        continue
                    nv, vv = partner.turned(np.array([turn]), s.n[i:i + 1])[0], partner.turned(np.array([turn]), s.v[i:i + 1])[0]
                    un = float((vv - Vb[jj]) @ nv)
                    if un <= 0:
                        continue
                    vout = Vb[jj] + 1.6 * s.m[i] / (s.m[i] + 0.27) * un * nv
                    land, net = P._flights(np.array([[SERVE_BACK - B[jj, 0], -B[jj, 1], B[jj, 2]]]),
                                           np.array([[-vout[0], -vout[1], vout[2]]]))
                    sc = abs(land[0, 0] + AIM) + abs(land[0, 1]) + 5.0 * max(0.0, CLEAR - net[0]) + 10.0 * miss
                    if best is None or sc < best[0]:
                        best = (sc, {"toss": toss, "stroke": s, "turn": turn, "k_wind": k_wind})
            if best is not None:
                cands.append(best)
                print("toss", (x0, y0, hgt), "best %.2f" % best[0], best[1]["stroke"].name, flush=True)
    cands.sort(key=lambda c: c[0])
    out = []
    for _, x in cands[:SEEDS]:
        s = x["stroke"]
        res, _ = play_serve(Ws, j, P, x["toss"], s, x["turn"], x["k_wind"], spec)
        best = (score(res), x, res)
        for _ in range(4):                        # coordinate search
            improved = False
            for key, steps in (("k_wind", (-2, -1, 1, 2)), ("turn", (-0.08, -0.04, 0.04, 0.08))):
                for d in steps:
                    y = dict(best[1], **{key: best[1][key] + d})
                    res, _ = play_serve(Ws, j, P, y["toss"], s, y["turn"], int(y["k_wind"]), spec)
                    sc = score(res)
                    if sc < best[0] - 1e-3:
                        best, improved = (sc, y, res), True
            if not improved or best[0] < 0.3:
                break
        sc, y, res = best
        print("serve", s.name, "score %.2f" % sc, res, flush=True)
        if res["hit"] and res["legal"] and not res["fell"] and res["net"] >= CLEAR:
            sv = {"stroke": s.name, "turn": round(float(y["turn"]), 4), "k_wind": int(y["k_wind"]),
                  "land": res["land"], "net": res["net"], "release": res["release"], "contact": res["contact"],
                  "toss": y["toss"]}
            sv["jac"] = toss_jacobian(Ws, j, P, arm, r, spec, sv, s)
            if sv["jac"] is not None and np.linalg.cond(np.array(sv["jac"])) < JAC_COND:
                out.append(sv)
    return out


def main():
    rec = json.loads(RECIPES.read_text())
    W0, j, full = standing()
    spec = W0.arbs[j].spec()
    arm, r = body.Arm(full["robot"]["arm_chain"]["left"], "left"), full["ball"]["diameter_m"] / 2
    out = {"serves": [], "returns": []}
    serve = {"name": "serve", "rec": {k: rec["serve"][k] for k in ("windup_s", "hold_s", "q_w", "q_e", "T", "d")}}
    serve["rec"]["q_w"] = [q - SERVE_ROLL if i == 1 else q for i, q in enumerate(serve["rec"]["q_w"])]   # (out)
    for s in rec["returns"] + [serve]:            # (the serve's swing among them: the far court from behind the line)
        for f in (SLOW_SERVE if s is serve else SLOW):
            rc = dict(s["rec"], T=[round(t * f, 3) for t in s["rec"]["T"]], d=[round(d * f, 3) for d in s["rec"]["d"]])
            c = measure(W0, j, rc, spec)
            name = s["name"] + ("" if f == 1.0 else f"_x{f:g}")
            if c:
                out["returns"].append({"name": name, "rec": rc, "contacts": c})
            print(name, len(c), "moments, fastest", max((abs(np.dot(x[4:7], x[7:10])) for x in c), default=0.0))
    P = partner.Partner.__new__(partner.Partner)          # (its rows, flight and law only: no wind)
    P.r, P.flight = r, partner.eyes.Flight(full)
    P.rest = {"left": full["robot"]["stand"][15:22], "right": full["robot"]["stand"][22:29]}
    strokes = [partner.Stroke(d, "left") for d in out["returns"] if d["name"].startswith("serve")]
    P.away = partner.Stroke(next(d for d in out["returns"] if d["name"] == "serve"), "right")
    Ws = server(W0, j)
    out["serves"] = wind_tables(Ws, j, P, arm, r, spec, strokes, search_serves(Ws, j, P, arm, r, spec, strokes))
    OUT.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
