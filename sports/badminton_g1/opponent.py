"""The platform's opponent of format match: the reference player, a peer G1 with the same racket and the same skill
layer as yours (act / move / toss, lowered by act.py on a copy of its robot), at your timing and with your information.

Parity (core 0.4.7, core/parity.py; sport.toml [parity], [[asymmetry]]):
  timing       every decision names its decision step k (the world state it answers) and takes effect at k + L,
               the seat's act lead (MatchConfig.timing: L of sport.toml [timing] at the skill layer); it is planned off
               the world thread meanwhile (a worker process in real time, in place when the Host waits); a plan that comes late
               takes effect late (its rows of passed steps skipped)
  information  the state channel: its own robot (as observe gives a seat), what it heard (serves and hits, at once, as
               `heard`), the serve's phase; the camera channel: Eyes, a geometric model of the seat's two head
               cameras (the G1's stereo pair: the same poses, 58 degree field of view, 480 x 360 tiles, the frame of
               every 20 ms snapshot delivered at the camera latency the Host keeps, 6 control steps): the cork's
               centre projected into each camera where the seat's detector would find it (in front, not cut by the
               image's edge, not too close), with the detector's measured pixel error and misses (EYE_QU, EYE_QV, EYE_MISS), turned back into rays and fit
               by the seat's own Tracker (perceive.py: the flight model through the rays since the shot); the other
               robot's pelvis where that camera sees it (EYE_OTHER of noise). Not modelled (declared, OP1): which corks
               a robot, the racket or a post hides (the misses are drawn at the measured rate, not where they happen)
Brain(style): what a side does from what it sees (its own frame):
  serve    SERVE_DELAY steps after the serve opens: one of the serves a G1 delivered legally in the feasibility gate
           (opp_serves.json), high and deep or short by the style's share, lowered like an act
  return   from the first fit of its rays (MIN_FRAMES frames since the shot), again RELOOK steps later and once more
           LAST_LOOK steps before the planned contact (each new plan replaces the last): the contacts on the fitted
           flight its walk and arm reach in time (strokes.candidates), the aims ordered by the style (reference: the
           landing point the other robot needs the most time to reach, by its walking speeds, against the shot's
           flight time), each candidate lowered (act.lower) and rehearsed on a copy of its robot with the shuttle as it
           sees it (the platform's compute; a seat's act is previewed on the robot only), the first that lands in
           kept, up to `plans` of them
  recover  RECOVER steps after its own hit: walk back to its base
STYLES: the reference ("ref", the official opponent) and the single-tactic players the qualification plays it against
(screen/qualify.py: the same machinery, one fixed tactic each).
"""
from __future__ import annotations

import json
import math
import os
import time
import tomllib
from pathlib import Path

import numpy as np

import act as ACT
import robot as RB
import contact as CT
import court as C
import perceive as PC
import plan as PL
import rally as RL
import strokes as SK
import world as W

_TOML = tomllib.loads((Path(__file__).resolve().parent / "sport.toml").read_text())
SKILL_L = int(_TOML["timing"]["layer_delay_steps"]["skill"])   # the seat's L at the skill layer (the default timing)
CAMERA_LAT = int(_TOML["observation"]["latency_steps"])           # the seat's camera latency

SERVE_DELAY = 50                    # control steps after the serve opens
SERVE_SLACK = 100                   # control steps: a serve takes effect this much after L (its planning: 5-13 s of
                                    # CPU on a cluster node, 10-28; the server has 300 steps to toss, court.SERVE_WINDOW_STEPS)
RECOVER = 35                        # control steps after its hit before it walks back
SCREEN = int(os.environ.get("BMG1_SCREEN", "8"))   # candidates screened (strokes.screen) for the ones worth lowering
PAIRS, EVERY, PLANS = (int(x) for x in os.environ.get("BMG1_SEARCH", "3,8,1").split(","))   # (diagnostics may widen it)
                                    # rehearsed: the platform's search for every style (10-28: p50 1.5 s, p90 4.1 s CPU
                                    # a decision, inside L = 4.0 s of wall time at x20)
LAUNCH_W = float(os.environ.get("BMG1_LAUNCH_W", "0.05"))   # the fit's soft launch point (perceive.Tracker.set_launch)
LAUNCH_Z = 1.1                      # m: its height (the contacts' middle)
MIN_FRAMES = int(os.environ.get("BMG1_MIN_FRAMES", "5"))   # camera frames (20 ms apart) since the shot before the first fit
RELOOK = 15                         # control steps after a decision: the next look (a new fit, a new plan)
LOOKS = 3                           # decisions per shot at most once a stroke is planned
LOOKS_MOVING = 8                    # ... and while it still moves first (no stroke reachable yet)
LAST_LOOK = 45                      # steps before the planned contact: the final look's decision (>= L + margin)
# the seat's detector on the seat's images (diag/eyecal.py, 2026-10-27: 739 corks in view of side 1's head cameras
# over both halves, 0.7-4.5 m away): its pixel error against the projection of the true position, as 21 quantiles per
# axis (the error is drawn from them: p50 |error| 0.07 / 0.12 px, p90 0.35 / 0.77 px, rare partial occlusions of up
# to 13 px), and the share of corks in view it misses (hidden behind a robot, the racket or a post)
EYE_QU = (-9.276, -0.377, -0.201, -0.145, -0.113, -0.094, -0.074, -0.063, -0.049, -0.038, -0.025, -0.013, -0.003,
          0.009, 0.024, 0.042, 0.06, 0.082, 0.142, 0.323, 12.626)
EYE_QV = (-4.551, -0.784, -0.291, -0.232, -0.201, -0.179, -0.161, -0.145, -0.129, -0.115, -0.103, -0.09, -0.078,
          -0.06, -0.044, -0.021, -0.002, 0.026, 0.098, 0.729, 3.604)
EYE_MISS = 0.022
EYE_OTHER = 0.05                    # m: the other robot's pelvis as the camera sees it
CORK_R = 0.06                       # m: the drawn cork's radius (scene.py): its image must not touch the edge
FOVY = RB.CAM_FOVY                  # the seat's head cameras' vertical field of view (robot.py)
TILE = PC.TILE
F_PIX = 0.5 * TILE[1] / math.tan(math.radians(FOVY) / 2)
WALK_V = (0.38, 0.7, 0.5)           # m/s sideways, m/s forward / back, s to get going: the walk the aims are timed by
BASE = (-0.25, -float(os.environ.get("BMG1_BASE_Y", "0.35")))              # (m left of the centre line, share of the half length): where a side waits in a
                                    # rally (a right-handed robot a step left of the middle: its forehand covers more)
SAFE_AIMS = ((0.0, 0.72), (-0.3, 0.72), (0.3, 0.72), (0.0, 0.58))   # centre-safe: middle-deep
PRESS_AIMS = tuple((x, y) for y in (0.75, 0.4) for x in (-0.55, 0.55))
PRESS_MARGIN = 0.35                 # s: press a corner only when the other robot needs this much longer than the flight
STYLES = {
    # the reference (10-28 rebuild): centre-safe, high deep serves, a corner only when the other is clearly out of
    # position; the platform's light search (PLANS, SCREEN, PAIRS, EVERY) like every style
    "ref": dict(aims="safe_press", serve_high=1.0, serve_aim="margin", base=BASE),
    # the previous reference (10-27): aims and serves by the other's time margin, the heavy search (over the
    # real-time budget: p90 17 s of CPU a decision)
    "ref1027": dict(aims="margin", serve_high=None, serve_aim="margin", base=BASE, plans=3, screen=30, pairs=8,
                    every=4),
    # single tactics (qualification baselines)
    "safe": dict(aims=((0.0, 0.7), (0.0, 0.55), (-0.4, 0.7), (0.4, 0.7)), serve_high=1.0, base=BASE),
    "short": dict(aims=((-0.7, 0.35), (0.7, 0.35), (0.0, 0.35), (0.0, 0.5)), serve_high=0.0,
                  base=BASE),
    "deep": dict(aims=((-0.75, 0.85), (0.75, 0.85), (0.0, 0.85), (0.0, 0.7)), serve_high=1.0,
                 base=BASE),
    "corner": dict(aims=((0.75, 0.85), (0.75, 0.65), (0.4, 0.85), (0.0, 0.7)), serve_high=1.0,
                   base=BASE),
    "sshort": dict(aims="margin", serve_high=0.0, base=BASE),
    "shigh": dict(aims="margin", serve_high=1.0, base=BASE),
}
SERVE_NET_CLEAR, SERVE_LINE_MARGIN = 0.12, 0.10    # m: the reference serves only serves this clear of the net / lines
LEVELS = {1: "short", 2: "ref", 3: "safe"}   # format match's level -> style at the Athlete track (the skill layer, x20;
                                    # LEVELS-A 11-06): net shots and short serves < the reference's aims < the plain
                                    # centre-safe style (10-28 qualification: "short" won 0 of 12 against "ref", "safe"
                                    # 10 of 12; the official opponent of every level until 11-06 was "safe"). The
                                    # Engineer track's levels (x1) are joint-layer programs: CAMERA_LEVELS below
MARGIN_AIMS = tuple((x, y) for y in (0.75, 0.55, 0.38) for x in (-0.55, 0.0, 0.55))   # inside the lines: room for the
                                    # stroke's scatter (the 10-27 qualification: corner aims lost points to errors)


# ---------------------------------------------------------------------------------------------- the camera model
def project(cam, p):
    """Pixel (u, v) and depth of point p in a camera {pos, forward, up} (scene.camera_poses), or None behind it."""
    pos, fwd, up = (np.asarray(cam[k], float) for k in ("pos", "forward", "up"))
    right = np.cross(fwd, up)
    d = np.asarray(p, float) - pos
    z = float(d @ fwd)
    if z <= 0.05:
        return None
    return TILE[0] / 2 + F_PIX * float(d @ right) / z, TILE[1] / 2 - F_PIX * float(d @ up) / z, z


def unproject(cam, uv):
    pos, fwd, up = (np.asarray(cam[k], float) for k in ("pos", "forward", "up"))
    right = np.cross(fwd, up)
    d = fwd + right * (uv[0] - TILE[0] / 2) / F_PIX - up * (uv[1] - TILE[1] / 2) / F_PIX
    return pos, d / np.linalg.norm(d)


def visible(uv_z) -> bool:
    """Where the seat's detector finds the cork: its disc inside the tile, not touching the edge, under 4000 px."""
    if uv_z is None:
        return False
    u, v, z = uv_z
    r = F_PIX * CORK_R / z
    return r < 35.0 and r < u < TILE[0] - 1 - r and r < v < TILE[1] - 1 - r


class Eyes:
    """The camera channel of a platform side: snapshots of every 20 ms (its cameras' poses, the cork's and the other
    robot's true positions in its frame), delivered by the PlatformLink at the seat's camera latency; rays with the
    detector's noise (seeded by the snapshot's step: a replay never needs them, it applies the recorded commands)."""

    def __init__(self, seed, side, role=None):
        self.seed, self.side = int(seed), int(side)
        self.role = self.side if role is None else int(role)   # SEATVAR: the random streams' key (the side it plays
        #                                                        in the match format's default arrangement: robot B)
        self.last = None

    def snapshot(self, g, k):
        if k % 2:                                        # the seat's frames: one every 20 ms (match.CAM_EVERY); between
            return self.last                             # them the last frame again, so that the link can deliver a
        #                                                  frame at any step (an odd latency: frame c at c + 5)
        import scene as SC
        s = self.side
        cams = SC.camera_poses(g.worlds[s].data.qpos, g.court)
        p = RL.to_side(s, g.sh.p) if g.sh.live else None
        other = RL.to_side(s, np.r_[RL.to_side(1 - s, np.r_[g.worlds[1 - s].ground_xy(0), 0.0])])[:2]
        self.last = {"k": int(k), "cams": cams, "p": None if p is None else [float(x) for x in p],
                     "other": [float(x) for x in other]}
        return self.last

    def rays(self, snap):
        """[(origin, direction)] of the cork in this snapshot's cameras (0, 1 or 2 rays)."""
        if snap is None or snap.get("p") is None:
            return []
        rng = np.random.default_rng([self.seed, 11, self.role, int(snap["k"])])
        out = []
        q = np.linspace(0.0, 1.0, len(EYE_QU))
        for cam in snap["cams"]:
            uvz = project(cam, snap["p"])
            a, b, miss = rng.uniform(size=3)
            if visible(uvz) and miss >= EYE_MISS:
                out.append(unproject(cam, (uvz[0] + float(np.interp(a, q, EYE_QU)),
                                           uvz[1] + float(np.interp(b, q, EYE_QV)))))
        return out

    def other(self, snap):
        if snap is None:
            return None
        rng = np.random.default_rng([self.seed, 13, self.role, int(snap["k"])])
        return (np.asarray(snap["other"], float) + rng.normal(0.0, EYE_OTHER, 2)).tolist()


def fit(obs, k_at, rounds=3, prior=None, min_frames=None, min_span=None):
    """The shuttle's state (p, v) at control step k_at from rays [(k, origin, direction)], or None while the fit does
    not hold: perceive.Tracker's flight fit (the seat's own), refit up to `rounds` times without the rays it misses by
    more than max(8 mm, 3 x the median miss) (a partly hidden cork; with the detector's measured errors the plain fit's
    p90 error 0.3 s ahead was 1.1 m, this one's 9 cm: diag/eyecal.py)."""
    tr = PC.Tracker()
    if min_frames is not None:
        tr.MIN_FRAMES = int(min_frames)
    if min_span is not None:
        tr.MIN_SPAN = float(min_span)
    for kk, o, d in obs:
        d = np.asarray(d, float)
        tr.obs.append((kk * W.DT, np.asarray(o, float), np.eye(3) - np.outer(d, d)))
    if prior is not None:                           # (step, point, weight): a soft point the flight passes at that step
        kp, pp, wp = prior                          # (the launch: the hit's step heard, near the hitter; weight = the
        tr.obs.insert(0, (kp * W.DT, np.asarray(pp, float), float(wp) * np.eye(3)))   # rays' miss / its own sigma)
    keep = [x for x in tr.obs if obs[-1][0] * W.DT - x[0] <= tr.WINDOW]
    got = None
    for _ in range(rounds + 1):
        got = tr.solve_rays(keep)
        if got is None:
            return None
        miss = got[6]
        lim = max(0.008, 3.0 * float(np.median(miss)))
        if not (miss > lim).any():
            break
        keep = [x for x, mm in zip(keep, miss) if mm <= lim]
    t0, p, v, rms = got[0], got[1], got[2], got[3]
    if not np.isfinite(rms) or rms > 0.02:
        return None
    return PC.rollout(p, v, max(0.0, k_at * W.DT - t0))


# ---------------------------------------------------------------------------------------------- the brain
def reach_time(o, a):
    """Seconds the other robot (pelvis o, in this side's frame: it faces -y) needs before its racket can meet a shuttle
    at a (xy): its forehand meets contacts REACH_R to its right and REACH_L to its left, REACH_F in front of it and
    REACH_B behind without a step (the platform's stances); beyond that it walks (WALK_V)."""
    dx = a[0] - o[0]                                    # > 0: towards the other robot's left (its frame is turned)
    dy = a[1] - o[1]                                    # < 0: in front of it (towards the net)
    ex = max(0.0, dx - REACH_L) if dx >= 0 else max(0.0, -dx - REACH_R)
    ey = max(0.0, -dy - REACH_F) if dy < 0 else max(0.0, dy - REACH_B)
    if ex == 0.0 and ey == 0.0:
        return 0.0
    return math.hypot(ex / WALK_V[0], ey / WALK_V[1]) + WALK_V[2]


REACH_R, REACH_L, REACH_F, REACH_B = 0.75, 0.3, 0.6, 0.3   # m: a G1's forehand reach without a step (strokes.STANCE_OFFSETS)


class Brain:
    def __init__(self, style: str = "ref", court: C.Court = C.COURT):
        self.style = style
        self.lv = STYLES[style]
        self.court = court

    def aims(self, other_xy, contact, rng):
        """The aims in this side's frame (the far half), best first."""
        c = self.court
        if self.lv["aims"] == "safe_press":             # centre-safe; a corner only when the other is clearly out of it
            safe = [(x * c.X, y * c.Y) for x, y in SAFE_AIMS]
            if other_xy is None:
                return safe
            o = np.asarray(other_xy, float)
            q = np.asarray(contact if contact is not None else (0.0, -0.5 * c.Y, 1.0), float)
            best = None
            for x, y in PRESS_AIMS:
                a = (x * c.X, y * c.Y)
                dist = math.hypot(a[0] - q[0], a[1] - q[1])
                flight = 0.25 + 0.18 * dist if a[1] < 0.5 * c.Y else 0.45 + 0.17 * dist
                m = reach_time(o, a) - flight
                if m > PRESS_MARGIN and (best is None or m > best[0]):
                    best = (m, a)
            return ([best[1]] if best else []) + safe
        if self.lv["aims"] != "margin":
            return [(x * c.X, y * c.Y) for x, y in self.lv["aims"]]
        aims = [(x * c.X, y * c.Y) for x, y in MARGIN_AIMS]
        if other_xy is None:
            return aims
        o = np.asarray(other_xy, float)                 # the other robot in this side's frame (far half: y > 0)
        q = np.asarray(contact if contact is not None else (0.0, -0.5 * c.Y, 1.0), float)

        def margin(a):
            reach = reach_time(o, a)
            dist = math.hypot(a[0] - q[0], a[1] - q[1])
            flight = 0.25 + 0.18 * dist if a[1] < 0.5 * c.Y else 0.45 + 0.17 * dist   # high and deep flies longer
            return reach - flight + rng.uniform(0.0, 0.15)
        return sorted(aims, key=margin, reverse=True)

    def serve_high(self, rng) -> bool:
        if self.lv["serve_high"] is None:              # any kind: the serve choice decides (serve_aim)
            rng.uniform()
            return True
        return rng.uniform() < self.lv["serve_high"]


def rehearse(w, stroke, sh, court) -> dict:
    """A lowered stroke played on a copy of the robot (World w at its effect step) against the shuttle as estimated
    (sh = (p, v) in the robot's frame at that step): {hit, lands_in, land, speed}."""
    w2 = w.copy()
    for c in ACT.stroke_commands(stroke, w2.k):
        w2.command(0, c)
    shut = RL.Shuttle(court)
    shut.launch(sh[0], sh[1], hitter=0)
    hit = None
    for _ in range(400):
        RL.step_all([w2], shut)
        hit = next((e for e in shut.events if e["kind"] == "hit"), None)
        if hit or not shut.live:
            break
    if hit is None:
        return {"hit": False, "lands_in": False}
    P, V, how = C.predict(hit["pos"], hit["v_out"], court)
    L = P[-1]
    return {"hit": True, "lands_in": bool(how == "floor" and court.in_court(L[0], L[1], +1)),
            "land": [round(float(L[0]), 2), round(float(L[1]), 2)], "speed": round(hit["speed"], 2)}


def plan_return(w, body, brain, sh, other_xy, rng_seed, window=None, deadline=None):
    """The return's act for a robot (World w at the effect step) and a shuttle state sh = (p, v) at that step in its
    frame: (lowered stroke or None, info). Each candidate is lowered (act.lower) and rehearsed with the shuttle as
    estimated; the first that lands in is taken, else the closest preview."""
    rng = np.random.default_rng(rng_seed)
    lo, hi = window if window else (None, None)
    P, _ = SK.flight(sh[0], sh[1])
    contact = next((p for p in P if p[1] < -0.3 and p[2] < 1.6), None)
    cands, info = SK.candidates(w, brain.court, body, sh, aims=brain.aims(other_xy, contact, rng), aim_major=True,
                                maxpairs=brain.lv.get("pairs", PAIRS), maxtries=brain.lv.get("screen", SCREEN),
                                first_step=lo, last_step=hi, every=brain.lv.get("every", EVERY), quick=True)
    tried, best, n = [], None, 0
    for cand in cands:
        if n >= brain.lv.get("plans", PLANS):
            break
        if deadline is not None and time.time() > deadline:     # real time: out of budget, the best so far
            info = dict(info, out_of_time=True)
            break
        why = SK.screen(w, body, cand)
        if why:
            tried.append("screened: " + str(why)[:40])
            continue
        j, q, qv, stance, off, err, (hs, aim, th, sp, nrm, vel) = cand
        sol = C.solve_launch(q, np.array(aim), [th], vmax=1.5 * SK.HEAD_MAX + 6.0, net_margin=SK.NET_MARGIN,
                             net_top=brain.court.NET_TOP)      # the quick table's launch, solved exactly
        if sol:
            nrm, vel = CT.solve(qv, sol[0][2])
        a = {"t": j * W.DT, "pos": q.tolist(), "normal": nrm.tolist(), "vel": vel.tolist(), "base": stance.tolist()}
        got = ACT.lower(w.copy(), body, a, np.random.default_rng([*rng_seed, len(tried)]))
        if got["status"] != "ok":
            tried.append(got.get("why"))
            continue
        n += 1
        reh = rehearse(w, got["stroke"], sh, brain.court)
        if got["info"].get("moving_toward") is not None:   # (the act's own move-first: a candidate it cannot swing)
            tried.append("no swing")
            continue
        tried.append({"miss": round(got["info"]["preview_miss"], 2), **reh})
        out = (got, dict(info, act=a, tried=tried, aim=list(aim), landed=bool(reh["lands_in"])))
        if reh["lands_in"]:
            return out
        if best is None or got["info"]["preview_miss"] < best[0]["info"]["preview_miss"]:
            best = out
    return best if best is not None else (None, dict(info, tried=tried))


REPERTOIRE = Path(__file__).resolve().parent / "opp_serves.json"
_REP = {}


def repertoire():
    """The serves a G1 server delivered legally from its spots in the feasibility gate (diag/gate.py serves): per
    court, each the act relative to the pelvis, the toss and its time, the target kind (high: deep, else short)."""
    if "r" not in _REP:
        _REP["r"] = json.loads(REPERTOIRE.read_text()) if REPERTOIRE.is_file() else []
    return _REP["r"]


def plan_serve(w, body, brain, right, rng_seed, deadline=None):
    """The serve from the server's spot (World w at the decision's effect step): (lowered stroke, the toss (pos, its
    step offset from the effect step), info) or (None, None, info). From the repertoire (its legal serves for this
    court and scale, high or short by the style's share, in a seeded order), else searched (strokes.serve_options)."""
    rng = np.random.default_rng(rng_seed)
    base = w.ground_xy(0)
    scale = round(brain.court.scale, 3)
    rep = [r for r in repertoire() if bool(r["right"]) == bool(right) and round(r.get("scale", 0.4), 3) == scale
           and r.get("spots", "central") == brain.court.spots]
    high = brain.serve_high(rng)
    if rep and brain.lv.get("serve_aim") == "margin":   # serves with room for the execution scatter only
        rep = [r for r in rep if r.get("net_clear", 1.0) >= SERVE_NET_CLEAR and
               r.get("line_margin", 1.0) >= SERVE_LINE_MARGIN] or rep
    if rep:
        pick = rep if brain.lv["serve_high"] is None else [r for r in rep if r["high"] == high] or rep
        order = rng.permutation(len(pick))
        if brain.lv.get("serve_aim") == "margin":       # the receiver at its spot (court.spot, its frame mirrored)
            recv = C.mirror(brain.court.spot(right))
            key = [reach_time(recv, C.mirror(np.array(r["land"]))) - float(r.get("t_flight", 1.0))
                   + rng.uniform(0.0, 0.3) for r in pick]
            order = np.argsort(key)[::-1]
        tried, best = [], None
        for i in order[:12]:
            if deadline is not None and time.time() > deadline and best is not None:
                break                                   # real time: out of budget, the closest so far
            r = pick[int(i)]
            a = {"t": r["act"]["t"], "pos": (np.r_[base, 0.0] + np.array(r["act"]["pos"])).tolist(),
                 "normal": r["act"]["normal"], "vel": r["act"]["vel"], "base": base.tolist()}
            w2 = w.copy()
            w2.command(0, {"type": "walk", "v": [0.0, 0.0, 0.0]})
            got = ACT.lower(w2, body, a, np.random.default_rng([*rng_seed, len(tried)]))
            tried.append(got.get("why") or round(got["info"]["preview_miss"], 2))
            if got["status"] == "ok":
                toss = (np.array(a["pos"]) + np.array(r["act"]["toss_rel"])).tolist()
                k_toss = int(round(r["act"]["toss_after_s"] / W.DT))
                out = (got, (toss, k_toss), dict(serve=r["i"], high=r["high"], tried=tried))
                if got["info"]["preview_miss"] <= 2.0:
                    return out
                if best is None or got["info"]["preview_miss"] < best[0]["info"]["preview_miss"]:
                    best = out
        if best is not None:                    # none within its tolerances: the closest (a serve beats a fault)
            return best
    c = brain.court
    sx = -1.0 if right else 1.0
    target = np.array([sx * rng.uniform(0.3, 0.7) * c.X, rng.uniform(0.80, 0.92) * c.Y]) if high else \
        np.array([sx * rng.uniform(0.25, 0.6) * c.X, c.SHORT + rng.uniform(0.1, 0.3)])
    tried = []
    for off, pc, ptoss, t_fall, n, vh, hs, th in SK.serve_options(base, target, court=c):
        T = 0.9
        a = {"t": T, "pos": pc.tolist(), "normal": n.tolist(), "vel": vh.tolist(), "base": base.tolist()}
        w2 = w.copy()
        w2.command(0, {"type": "walk", "v": [0.0, 0.0, 0.0]})
        got = ACT.lower(w2, body, a, np.random.default_rng([*rng_seed, len(tried)]))
        tried.append(got.get("why") or round(got["info"]["preview_miss"], 2))
        if got["status"] == "ok" and got["info"]["preview_miss"] <= 2.0:
            k_toss = int(round(T / W.DT)) - int(round(t_fall / W.DT))
            return got, (ptoss.tolist(), k_toss), dict(target=target.tolist(), tried=tried, head=round(hs, 2))
        if len(tried) >= 8:
            break
    return None, None, dict(target=target.tolist(), tried=tried)


# ---------------------------------------------------------------------------------------------- the worker side
_CTX = {}


def _ctx():
    if "w" not in _CTX:
        import match as M
        spec = M.robot_spec()
        _CTX["w"], _CTX["body"] = W.World(spec), PL.Body(spec)
    return _CTX["w"], _CTX["body"]


DEADLINE_SHARE = 0.8                # real time: a plan stops searching at this share of its wall budget (decided to
                                    # effect step) and keeps the best it has: never late (10-28: 4 of 49 commands came
                                    # late on a cluster node, p90 4.4 s and max 6.0 s against 4.4 s)
PLANNER_NICE = 10                   # the planning processes yield to the world's step loop (where it shares their cores)


def _worker_init():
    try:
        os.nice(PLANNER_NICE)
    except OSError:
        pass
    # on the platform seat's CPUs (sport.toml [platform_seat] cpus, RO_PLATFORM_CPUS; the world's
    # other threads and processes leave them); without them (a test, a tool), the CPUs it inherited
    from core import workers
    cpus = workers.platform_cpus()
    if cpus:
        try:
            os.sched_setaffinity(0, cpus)
        except (AttributeError, OSError):
            pass


def _warm() -> bool:
    """A planning process's first work, done before the match: its robot world and the stroke tables' imports. It
    holds its process a moment, so that the second warm-up starts the second process (a ProcessPoolExecutor spawns
    one on demand: otherwise mid-match, when two plans first overlap)."""
    _ctx()
    time.sleep(1.0)
    return True


def run_job(job) -> dict:
    """A decision planned from its snapshot (any process): the robot's world restored, stepped to the effect step with
    the commands in force, then the serve or the return planned there."""
    t0 = time.monotonic()
    w, body = _ctx()
    w.restore(job["snap"])
    for _ in range(int(job["k_eff"]) - int(job["snap"]["k"])):
        w.step()
    brain = Brain(job["style"], C.Court(job["scale"], job["net"]))
    out = {"kind": job["kind"]}
    if job["kind"] == "serve":
        got, toss, info = plan_serve(w, body, brain, job["right"], job["seed"], deadline=job.get("deadline"))
        out.update(stroke=got and got.get("stroke"), toss=toss, info=info)
    else:
        if job.get("truth") is not None:                # a truth-reading side (diagnostics only, never official)
            p, v = (np.asarray(x, float) for x in job["truth"])
            sh = PC.rollout(p, v, (int(job["k_eff"]) - int(job["k"])) * W.DT)
        else:
            launch = None                               # the shot's step as heard, the hitter as seen, 1.1 m up
            if LAUNCH_W and job.get("other") is not None and job.get("shot_k") is not None:
                launch = (int(job["shot_k"]), [float(job["other"][0]), float(job["other"][1]), LAUNCH_Z], LAUNCH_W)
            sh = fit(job["rays"], int(job["k_eff"]), prior=launch)
        if sh is None:
            out.update(stroke=None, info={"why": "no fit"})
        else:
            win = None
            if job.get("near") is not None:             # a later look: contacts near the last plan's first
                c = int(job["near"]) - int(job["k_eff"])
                win = (max(SK.FIRST_STEP, c - 15), c + 15)
            dl = job.get("deadline")
            got, info = plan_return(w, body, brain, sh, job.get("other"), job["seed"], window=win, deadline=dl)
            if (got is None or not info.get("landed")) and win is not None and not (dl and time.time() > dl):
                got2, info2 = plan_return(w, body, brain, sh, job.get("other"), job["seed"], deadline=dl)
                if got2 is not None and (got is None or info2.get("landed")):
                    got, info = got2, info2
            if job.get("relook") and not info.get("landed"):
                got = None                              # a later look keeps the last plan unless it found a better one
            out.update(stroke=got and got.get("stroke"), info=info,
                       est=[np.round(sh[0], 4).tolist(), np.round(sh[1], 4).tolist()])
            if got is None and not job.get("relook"):  # move first: no stroke yet, walk towards where it comes down
                P, _ = SK.flight(sh[0], sh[1])
                own = [q for q in P if q[1] < -0.3]
                q = next((q for q in own if q[2] <= 1.3), own[-1] if own else None)
                if q is not None:
                    out["cmd"] = ACT.move_command(ACT.approach(q))
                    out["info"] = dict(info, moving=[round(float(x), 3) for x in q[:2]])
    out["plan_s"] = round(time.monotonic() - t0, 3)
    return out


class Opponent:
    """A platform side in the match: decisions at the world step from its channels, planned off the world thread,
    each command carrying its decision step (the core holds it until decided + L)."""

    def __init__(self, style: str, seed: int, side: int = 1, court: C.Court = C.COURT, timing=None,
                 sense: str = "camera", lead: int | None = None, role=None):
        from core import parity
        self.brain = Brain(style, court)
        self.style, self.seed, self.side, self.court = style, int(seed), side, court
        self.role = side if role is None else int(role)   # SEATVAR: its random streams' key (default: its side)
        self.timing = timing or parity.SeatTiming(plan=SKILL_L, camera=CAMERA_LAT, state=0)
        self.lead = max(self.timing.lead(), int(lead or 0))   # never sooner than the seat's L; at the joint layer
        # (L = 0) its decisions still take the skill layer's L to plan (a handicap: core/parity.py)
        self.link = parity.PlatformLink(self.timing, side="opponent")
        self.link.model("state", "its own robot as Match.observe gives a seat; what it heard, the serve's phase")
        self.link.model("camera", "a geometric model of the seat's head cameras (poses, field of view, the detector's "
                                  "edge and size limits and pixel noise; no occlusion) fit by the seat's Tracker")
        self.eyes = Eyes(seed, side, self.role)
        self.sense_mode = sense                         # "camera" (official) or "truth" (diagnostics)
        self.jobs: list[dict] = []
        self.n_jobs = 0
        self.seen: set = set()
        self.looks: dict = {}                           # shot key -> [decision steps]
        self.planned: dict = {}                         # shot key -> the latest plan's contact step
        self.retry: dict = {}                           # shot key -> the step a first look that saw too little retries
        self.stroked: set = set()                       # shot keys with a stroke planned (until then it moves first)
        self.obs: list = []                             # (k, origin, direction) since the shot
        self.shot_k = None
        self.view = None                                # the newest delivered camera snapshot
        self.pool = None
        self.log: list[dict] = []
        self.warm = os.environ.get("BMG1_WARM_POOL", "1") == "1"   # start the planners before the match (below)
        self.wall_step = None                           # real time: wall seconds a control step (DT x slowdown)

    def warm_up(self):
        """Start the planning processes and load their worlds now (before t0): spawning them at the first point cost
        a real-time match 1.5-5 s of world time on a loaded cluster node, at the first plan and again when two plans
        first overlapped (10-28: two voided matches). Nothing waits for them."""
        if self.warm and self.pool is None and os.environ.get("RO_INLINE_PLATFORM") != "1":
            self._pool()
            for _ in range(2):
                self.pool.submit(_warm)

    def _pool(self):
        if self.pool is None:
            import concurrent.futures as cf
            import multiprocessing as mp
            self.pool = cf.ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn"),
                                               initializer=_worker_init)
        return self.pool

    # decisions (the world thread: cheap)
    def tick(self, g) -> None:
        leg, k, s = g.leg, g.k, self.side
        snap = self.eyes.snapshot(g, k)
        if snap is not None:
            got = self.link.sense("camera", k, snap)
            if got is not None and (self.view is None or got["k"] != self.view["k"]):
                self.view = got
                if self.shot_k is not None and got["k"] > self.shot_k:
                    self.obs += [(got["k"], o.tolist(), d.tolist()) for o, d in self.eyes.rays(got)]
        if leg.get("state") == "held" and leg["server"] == s and ("serve", leg["point"]) not in self.seen and \
                k >= leg["ready"] + SERVE_DELAY:
            self.seen.add(("serve", leg["point"]))
            self._job(g, "serve", right=leg["right"])
        if leg.get("state") in ("served", "rally") and leg.get("turn") == s and leg.get("last_k") is not None:
            key = (leg["point"], leg["last_k"])
            if self.shot_k != leg["last_k"]:            # heard: a new shot towards it (the state channel, at once)
                self.shot_k, self.obs = leg["last_k"], []
            looks = self.looks.setdefault(key, [])
            frames = len({o[0] for o in self.obs})
            due = False
            if len(looks) < LOOKS_MOVING and (frames >= MIN_FRAMES or self.sense_mode == "truth") and \
                    k >= self.retry.get(key, 0) and not any(jj.get("key") == list(key) and jj["result"] is None
                                                            and not jj.get("relook") for jj in self.jobs):
                if not looks:
                    due = True
                elif key not in self.stroked and k >= looks[-1] + RELOOK:
                    due = True                          # moving first: plan again as it closes in
                elif len(looks) >= LOOKS:
                    due = False
                elif len(looks) == 1 and k >= looks[-1] + RELOOK:
                    due = True
                elif self.planned.get(key) is not None and k >= self.planned[key] - LAST_LOOK and \
                        k >= looks[-1] + RELOOK:
                    due = True
            if due:
                looks.append(k)
                self._job(g, "return", rays=list(self.obs), other=self.eyes.other(self.view), key=list(key),
                          shot_k=int(self.shot_k),
                          near=self.planned.get(key), relook=self.planned.get(key) is not None,
                          truth=[list(RL.to_side(s, g.sh.p)), list(RL.to_side(s, g.sh.v))]
                          if self.sense_mode == "truth" else None)
        if leg.get("last_hitter") == s and leg.get("state") in ("served", "rally") and \
                ("recover", leg["point"], leg["last_k"]) not in self.seen and k >= leg["last_k"] + RECOVER:
            self.seen.add(("recover", leg["point"], leg["last_k"]))
            bx, by = self.brain.lv["base"]
            self.jobs.append({"id": self._id(), "k": k, "k_eff": k + self.lead, "kind": "move", "fut": None,
                              "info_steps": {"state": k},
                              "result": {"kind": "move", "cmd": ACT.move_command((bx, by * self.court.Y))}})

    def unit_over(self):
        """The point is over: the queued decisions never take effect (as a seat's acts)."""
        self.link.clear()
        for j in self.jobs:
            if j.get("fut") is not None:
                j["fut"].cancel()
        self.jobs, self.obs, self.shot_k, self.view = [], [], None, None
        self.link.reset_views()

    def _id(self):
        self.n_jobs += 1
        return self.n_jobs

    def _job(self, g, kind, **kw):
        k = g.k
        cam_k = self.view["k"] if self.view is not None else None
        job = {"id": self._id(), "kind": kind, "k": k, "k_eff": k + self.lead + (SERVE_SLACK if kind == "serve" else 0),
               "style": self.style,
               "scale": self.court.scale, "net": self.court.NET_TOP, "seed": [self.seed, self.role, self.n_jobs],
               "snap": g.worlds[self.side].snapshot(), "fut": None, "result": None,
               "info_steps": {"state": k, **({"camera": cam_k} if kind == "return" and cam_k is not None else {})},
               **kw}
        if self.wall_step:                              # real time: the plan must be back before its effect step
            job["deadline"] = time.time() + DEADLINE_SHARE * (job["k_eff"] - k) * self.wall_step
        self.jobs.append(job)

    # planning (off the world thread)
    def _start(self, job):
        if job["fut"] is not None or job["result"] is not None:
            return
        if os.environ.get("RO_INLINE_PLATFORM") == "1" or self.pool is False:
            return
        job["fut"] = self._pool().submit(run_job, _payload(job))

    def due(self, k: int, wait: bool) -> list:
        """Its decisions whose plans are ready, as platform commands with their decision step (the core applies each
        at decided + L, later if the plan came late)."""
        if not wait:
            for j in self.jobs:
                if j["result"] is None and j["fut"] is None:
                    self._start(j)
        out = []
        for j in list(self.jobs):
            if j["result"] is None:
                if j["fut"] is None and (wait or self.pool is False or os.environ.get("RO_INLINE_PLATFORM") == "1"):
                    j["result"] = run_job(_payload(j))
                elif j["fut"] is not None and (j["fut"].done() or (wait and k >= j["k_eff"])):
                    j["result"] = j["fut"].result()
                elif not wait and self.wall_step and k >= int(j["k_eff"]):
                    self._overdue(j, k)                 # real time: never a late command
                    continue
                else:
                    continue
            r = j["result"]
            if not j.get("seen_result"):                # once: its notes, the plan's contact, the shot's state
                j["seen_result"] = True
                self._noted(j, r)
            if k < int(j["k_eff"]):                     # held until decided + L (parity: never sooner, and the
                continue                                # core's measured delay is then the seat's)
            self.jobs.remove(j)
            if r["kind"] == "return" and not r.get("stroke") and not r.get("cmd"):
                continue                                # nothing to do: the last plan stays in force
            # decided_step = the effect step less the core's lead (the seat's L): at the joint layer (L 0) the
            # opponent still acts 20 steps after its information (a handicap: older information, the seat's action
            # delay), and the core does not count its commands as late plans (plan_miss)
            cmd = {"type": "platform", "job": int(j["id"]), "kind": r["kind"], "k_eff": int(j["k_eff"]),
                   "decided_step": int(j["k_eff"]) - int(self.timing.lead()), "info_steps": dict(j["info_steps"])}
            for key in ("stroke", "toss", "cmd"):
                if r.get(key):
                    cmd[key] = r[key]
            out.append(cmd)
        return out

    def _overdue(self, j, k):
        """Real time: a plan not back by its effect step never takes effect late. A serve is put off (its decision
        step moves with it: older information, a handicap; the server has 300 steps to toss); any other plan is
        dropped, as a seat's act that missed its step would be (the robot keeps its last commands)."""
        if j["kind"] == "serve":
            j["k_eff"] = int(k) + 1 + int(self.timing.lead())
            j["postponed"] = int(j.get("postponed", 0)) + 1
            return
        self.jobs.remove(j)
        self.log.append({"k": int(j["k"]), "k_eff": int(j["k_eff"]), "kind": j["kind"], "ok": False, "plan_s": None,
                         "info": {"why": "overdue: dropped at the effect step"}})

    def _noted(self, j, r):
        if True:
            if r["kind"] == "return" and r.get("stroke") and j.get("key"):
                a = (r.get("info") or {}).get("act") or {}
                if a.get("t") is not None:
                    self.planned[tuple(j["key"])] = int(j["k_eff"]) + int(round(float(a["t"]) / W.DT))
            self.log.append({"k": int(j["k"]), "k_eff": int(j["k_eff"]), "kind": r["kind"],
                             "ok": bool(r.get("stroke") or r.get("cmd")), "plan_s": r.get("plan_s"),
                             "info": _short(r.get("info"))})
            if r["kind"] == "return" and r.get("stroke") and j.get("key"):
                self.stroked.add(tuple(j["key"]))
            if r["kind"] == "return" and not r.get("stroke") and not r.get("cmd"):
                if (r.get("info") or {}).get("why") == "no fit" and j.get("key"):
                    looks = self.looks.get(tuple(j["key"]))   # not a look: it saw too little; again at the next frame
                    if looks and looks[-1] == j["k"]:
                        looks.pop()
                        self.retry[tuple(j["key"])] = int(j["k"]) + 4

    def report(self) -> dict:
        return self.link.report()

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None


def _payload(job):
    return {k: v for k, v in job.items() if k not in ("fut", "result")}


def install(m, side: int, cmd: dict) -> dict:
    """A platform command takes effect now (live or replayed): the stroke's world commands from its planned effect
    step (rows of steps already passed skipped by the world), the toss at its step (pending), a move."""
    out = {}
    k_eff = int(cmd.get("k_eff", m.k))
    if cmd.get("stroke"):
        for c in ACT.stroke_commands(cmd["stroke"], k_eff):
            why = m.command(side, c)
            if why:
                out.setdefault("refused", []).append(why)
    if cmd.get("cmd"):
        why = m.command(side, cmd["cmd"])
        if why:
            out.setdefault("refused", []).append(why)
    if cmd.get("toss"):
        pos, rel = cmd["toss"]
        m.pending_toss[side] = (k_eff + int(rel), pos)
    return out


def _short(info):
    if not isinstance(info, dict):
        return info
    return {k: info[k] for k in ("n_contacts", "n_pairs", "tried", "aim", "target", "head", "why", "serve", "high")
            if k in info}


# ---------------------------------------------------------------------------------------------- joint-layer opponents
# Format match's official levels at the Engineer track (the joint layer, x1; LEVELS-A 11-06: three official levels,
# L1 < L2 < L3, the practice player none of them): joint-layer programs of the platform at your information. Each
# plays robot B at the joint layer as the practice player's programs do, but where those read the shuttle's true
# state, these read the camera model's fit (Eyes, the seat's Tracker: the model of OP1), from the shot's FIT_FRAMES-th
# frame on; their decisions carry their decision step (and the camera step) and take effect at the seat's L.
#   1  the Engineer reference's planner (truthpartner's: engref's walking policy, canned strokes and its random legal
#      serve) without the receive library (the receive before G1RECV 11-02) on the fit
#   2  the same with the receive library (rl/g1_recv.npz, G1RECV 11-02) and the hard-serve draw (hardserve.py: each
#      legal serve weighted by how often it won outright in reference duels; PPTRAIN 11-02)
#   3  a rally controller trained in the GPU twin (twinstroke's controller with its own weights, opp_l3_policy.npz: the
#      line r3m@1161, trained with a reward for landing away from the lines; the practice player's are another line,
#      r2a@1153) on the fit, re-reading the descent at every new fit; its serves and placement are level 2's
CAMERA_LEVELS = {1: ("truthpartner:TruthPartner", None, {"recv_lib": None}),
                 2: ("truthpartner:TruthPartner", None, {"hard_serves": True}),
                 3: ("twinstroke:TwinStrokePartner", "opp_l3_policy.npz", {"hard_serves": True})}
# Format match's retest-only levels (sport.toml [devworld.practice_player] platform_levels; never offered to a seat:
# not in [formats.match] levels, the official ladder, the seeds, the instruction or /spec): the platform's practice
# player (practice_player/, in the simulator directory only when these levels are declared: tools/sportlib.py) as the
# opponent, playing robot B as it plays it in a practice world (the shuttle's true state)
PARTNERS = {21: "truthpartner:TruthPartner",            # the Engineer reference planning from the shuttle's true state
            22: "twinstroke:TwinStrokePartner"}         # the default practice player (its learned rally controller)
# BADL1 11-15: a weaker first level for the fixed-opponent ladder, L1W < L2 < L3 (level 11; practice_player/weakpartner.py:
# level 1's program with a reaction time, a seeded swing-timing error, slower walking and the easy-serve draw), a
# retest-only level (sport.toml [devworld.practice_player] platform_levels: never offered to a seat) that reads the
# shuttle's true state as levels 1-3 do under OP3
WEAK_LEVELS = {11: ("weakpartner:WeakTruthPartner", None, {})}
PARTNER_TIMEOUT_S = float(os.environ.get("PRACTICE_PLAYER_TIMEOUT_S") or 10)   # a decision's wait (the practice
#                                                         player service's per-call deadline, core/practice_player.py)
FIT_FRAMES = int(os.environ.get("BMG1_PARTNER_FRAMES", "5"))   # camera frames since the shot before the first fit
# BMFIX 11-13 (Chi): what the Engineer track's official levels read (sport.toml [platform_seat] engineer_levels_read):
# "camera" = the camera model's fit (above), "truth" = the shuttle's true state at the decision step as levels 21 / 22
# read it (declared asymmetry OP3): the same three programs and weights, no fit and so no fit latency at x1
ENGINEER_LEVELS_READ = str((_TOML.get("platform_seat") or {}).get("engineer_levels_read") or "camera")
assert ENGINEER_LEVELS_READ in ("camera", "truth"), ENGINEER_LEVELS_READ


def _camera_class(cls):
    """A learned rally controller (twinstroke) on the camera fit: the descent it reads when a shot comes (from the
    truth: once, exact) is read again at every new fit (fit_k), the first fit's being the roughest."""
    if not hasattr(cls, "control"):
        return cls

    class Camera(cls):
        _fit_k = None

        def control(self, st, rb, jl):
            tr = rb.get("practice_truth") or {}
            fk = tr.get("fit_k")
            if self.mine_prev and tr.get("live") and fk is not None and fk != self._fit_k:
                import twinstroke as TS
                self.thr = TS.through_points(np.asarray(tr["shuttle_pos"], float),
                                             np.asarray(tr["shuttle_vel"], float))
                self.thr_k = int(st.get("step", 0))
            self._fit_k = fk if tr.get("live") else None
            return super().control(st, rb, jl)

    Camera.__name__ = Camera.__qualname__ = "Camera" + cls.__name__
    return Camera


def _partner_class(ref: str, camera: bool = False):
    import importlib
    import sys
    d = str(Path(__file__).resolve().parent / "practice_player")
    if d not in sys.path:
        sys.path.insert(0, d)
    mod, cls = ref.split(":")
    c = getattr(importlib.import_module(mod), cls)
    return _camera_class(c) if camera else c


def _partner_make(ref, spec, seat, seed, policy=None, camera=False, attrs=None):
    cls = _partner_class(ref, camera)
    if policy:
        p = cls(spec, seat, seed, policy=str(Path(__file__).resolve().parent / policy))
    else:
        p = cls(spec, seat, seed)
    attrs = dict(attrs or {})
    if attrs.pop("hard_serves", False):                 # the hard-serve draw (hardserve.py; as TruthHardPartner)
        import hardserve as HS
        p.ref = HS.HardServeReference(spec, seat, seed)
        p.ref.eye.T_BIAS = 0.0
        p.seen = -1
    for k, v in attrs.items():                          # the level's settings of the Engineer reference it drives
        setattr(p.ref, k, v)
    return p


def _camera_truth(job, k, last):
    """An official level's camera fit, in its player's process (BMFIX 11-13): the shot's rays since it was heard
    (job: shot_k, obs, frame_k, launch, as PartnerOpponent._see collected them in the world) -> the fit (fit(): the
    seat's Tracker, about 0.1 s of CPU), rolled out to the decision step k as the practice_truth the player reads.
    `last` holds the latest fit that held for this shot (a fit that does not hold keeps it, as the in-world fit
    kept its estimate). Returns (practice_truth, last, fitted)."""
    if not job:
        return ({"shuttle_pos": [0.0, 0.0, -5.0], "shuttle_vel": [0.0, 0.0, 0.0], "live": False, "step": int(k)},
                None, False)
    if last is not None and last[0] != job["shot_k"]:
        last = None
    sh = fit(job["obs"], int(job["frame_k"]), prior=job.get("launch"))
    if sh is not None:
        last = (job["shot_k"], int(job["frame_k"]), sh[0], sh[1])
    if last is None:
        return ({"shuttle_pos": [0.0, 0.0, -5.0], "shuttle_vel": [0.0, 0.0, 0.0], "live": False, "step": int(k)},
                None, sh is not None)
    p, v = PC.rollout(last[2], last[3], (k - last[1]) * W.DT)
    return ({"shuttle_pos": [round(float(x), 4) for x in p], "shuttle_vel": [round(float(x), 4) for x in v],
             "live": True, "step": int(k), "fit_k": int(last[1])}, last, sh is not None)


def _partner_proc(conn, ref, spec, seat, seed, policy=None, camera=False, attrs=None):
    """The player's process in a real-time world (on the platform seat's CPUs, _worker_init): one player for the
    whole match; ("act", id, view) -> ("act", id, body, seconds) or ("fault", id, why); None ends it. An official
    level's decision carries its camera job: ("act", id, view, job) -> ("act", id, body, seconds, {"fit_s", "fitted"});
    the fit runs here, before the player's act (_camera_truth): its time is part of the decision's latency."""
    _worker_init()
    try:
        p = _partner_make(ref, spec, seat, seed, policy, camera, attrs)
        conn.send(("ready", getattr(p, "every_s", 0.02)))
    except Exception as e:  # noqa: BLE001
        conn.send(("fault", 0, f"{type(e).__name__}: {e}"[:300]))
        return
    last = None
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        i, view = msg[1], msg[2]
        cam = len(msg) > 3
        t0 = time.perf_counter()
        try:
            if cam:
                k = int((view.get("state") or {}).get("step", 0))
                tr, last, fitted = _camera_truth(msg[3], k, last)
                view["state"].setdefault("robot", {})["practice_truth"] = tr
                t1 = time.perf_counter()
                body = p.act(view)
                conn.send(("act", i, body, time.perf_counter() - t1, {"fit_s": (t1 - t0) if msg[3] else None,
                                                                       "fitted": fitted}))
            else:
                body = p.act(view)
                conn.send(("act", i, body, time.perf_counter() - t0))
        except (BrokenPipeError, EOFError):     # the world closed the match while this decision was in flight
            return
        except Exception as e:  # noqa: BLE001  (the player failed: no act this time, as in its practice world)
            conn.send(("fault", i, f"{type(e).__name__}: {e}"[:300]))


class PartnerOpponent:
    """A joint-layer opponent on robot B: a retest-only level's (PARTNERS: the practice player, with what its practice
    world gives it, core/practice.py opponent practice_player: the view of its seat, the whitelisted state of its robot
    with the shuttle's true state, sport.toml [devworld.practice_player] truth_state; no images: realtime_images =
    false; Match.partner_view) or an official level's (CAMERA_LEVELS: the same view with the camera model's fit in
    place of the truth, camera = True). A decision every `every` control steps (the class's every_s) while a point is
    in play and none is in flight, its act body checked by the joint layer (Match.partner_parse) and applied at the
    boundary where the world has it (the joint layer's L = 0; in the Engineer task the seat's L is 0 too, so its
    commands carry their decision step and the core measures them; with a seat's L > 0 (the Athlete task) a retest
    level's are untimed: held to the seat's L, an official level's carry their decision step and are held to it + L).
    Where the core waits for the platform (core/local.py, the synchronous worlds) the player runs in this process,
    deterministic, as its synchronous practice world runs it; in real time in one process of its own on the platform
    seat's CPUs ([platform_seat] cpus, RO_PLATFORM_CPUS): the world never waits for it, an act takes effect at the
    first boundary after it is back (its computing time is its latency, as a practice player's in a real-time
    practice world: core/practice.py RTPracticePlayer).
    `match` gives partner_view / partner_spec / partner_parse and `reviewed` for its side (Match: robot B)."""

    def __init__(self, level: int, seed: int, match, side: int = 1, timing=None, role=None):
        from core import parity
        self.level, self.seed, self.side, self.m = int(level), int(seed), side, match
        self.role = side if role is None else int(role)   # SEATVAR: its random streams' key and its player's seat
        #                                                   letter (default: its side)
        self.camera = self.level in CAMERA_LEVELS and ENGINEER_LEVELS_READ == "camera"
        self.ref, self.policy, self.attrs = CAMERA_LEVELS[self.level] if self.level in CAMERA_LEVELS else \
            WEAK_LEVELS[self.level] if self.level in WEAK_LEVELS else \
            (PARTNERS[self.level], None, {})       # an official level reading the truth: its own program (OP3)
        self.timing = timing or parity.SeatTiming(plan=0, camera=CAMERA_LAT, state=0)
        self.link = parity.PlatformLink(self.timing, side="opponent")
        self.link.model("state", "its own robot as Match.observe gives a seat (the practice player's view)")
        if self.camera:
            self.link.model("camera", "a geometric model of the seat's head cameras (poses, field of view, the "
                                      "detector's edge and size limits and pixel noise; no occlusion) fit by the "
                                      "seat's Tracker")
        else:
            self.link.model("truth", "the shuttle's true position and velocity (its practice world's declared "
                                     "truth_state)")
        self.timed = self.camera or self.timing.lead() == 0
        self.fit_frames = FIT_FRAMES
        self.eyes = Eyes(seed, side, self.role) if self.camera else None
        self.view = None                        # the newest delivered camera snapshot
        self.shot_k = None
        self.obs: list = []                     # (k, origin, direction) since the shot
        self.est = None                         # (frame step, p, v): the latest fit of the shot coming to it
        self.fit_job = None                     # real time (BMFIX 11-13): the rays for the player's process to fit
        self.n_fits = 0
        self.player = None                      # in this process
        self.proc = self.conn = None            # in its own (real time)
        self.every = None
        self.n = 0
        self.pending = None                     # (id, decision step, camera step) in flight
        self.ready: list = []                   # [(decision step, camera step, body)] back, not yet applied
        self.next_k = 0
        self.log: list = []
        self.stats = {"decisions": 0, "acts": 0, "refused": 0, "faults": 0, "dropped": 0, "late": [], "act_s": []}
        self.fit_s: list = []                   # real time: the camera fit's time in the player's process per decision
        self.wall_step = None

    # the player
    def _begin_inline(self):
        if self.player is None:
            self.player = _partner_make(self.ref, self.m.partner_spec(), "B" if self.role else "A", self.seed,
                                        self.policy, self.camera, self.attrs)
            self.every = max(1, int(round(float(getattr(self.player, "every_s", 0.02)) / W.DT)))

    def warm_up(self):
        """Real time: the player's process, started and its player built before t0 (it loads its policies)."""
        if self.proc is not None or os.environ.get("RO_INLINE_PLATFORM") == "1":
            return
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_partner_proc, args=(child, self.ref, self.m.partner_spec(),
                                                            "B" if self.role else "A", self.seed, self.policy,
                                                            self.camera, self.attrs),
                                daemon=True, name="practice-player" if not self.camera else "opponent-player")
        self.proc.start()
        child.close()
        if not self.conn.poll(120):
            raise RuntimeError(f"the player {self.ref} did not start")
        msg = self.conn.recv()
        if msg[0] != "ready":
            raise RuntimeError(f"the player {self.ref} could not begin: {msg[2]}")
        self.every = max(1, int(round(float(msg[1]) / W.DT)))

    # the camera channel (official levels)
    def _see(self, g, k):
        """Every step: the camera model's snapshot as the seat's latency delivers it; the rays of the shot coming to
        it (heard at once: the state channel), refit at each new frame from the FIT_FRAMES-th on. In real time
        (BMFIX 11-13: the player's own process) the world only collects the rays: the fit runs in the player's
        process with each decision (_camera_truth), so its ~0.1 s of CPU is the decision's latency and never the
        world's (in the world thread it held every second 10 ms step for about 0.12 s)."""
        snap = self.eyes.snapshot(g, k)
        got = self.link.sense("camera", k, snap) if snap is not None else None
        leg, s = g.leg, self.side
        if not (leg.get("state") in ("served", "rally") and leg.get("turn") == s and leg.get("last_k") is not None):
            self.shot_k, self.obs, self.est, self.fit_job = None, [], None, None
            return
        if self.shot_k != leg["last_k"]:
            self.shot_k, self.obs, self.est, self.fit_job = int(leg["last_k"]), [], None, None
        if got is None or (self.view is not None and got["k"] == self.view["k"]):
            return
        self.view = got
        if got["k"] <= self.shot_k:
            return
        self.obs += [(got["k"], o.tolist(), d.tolist()) for o, d in self.eyes.rays(got)]
        if len({o[0] for o in self.obs}) < self.fit_frames:
            return
        other = self.eyes.other(got)
        launch = (self.shot_k, [float(other[0]), float(other[1]), LAUNCH_Z], LAUNCH_W) \
            if LAUNCH_W and other is not None else None
        if self.proc is not None:               # real time: the player's process fits (with its next decision)
            self.fit_job = {"shot_k": int(self.shot_k), "obs": list(self.obs), "frame_k": int(got["k"]), "launch": launch}
            return
        sh = fit(self.obs, int(got["k"]), prior=launch)
        if sh is not None:
            self.est = (int(got["k"]), sh[0], sh[1])
            self.n_fits += 1

    def _view(self, k):
        view = self.m.partner_view()
        if self.camera:                         # the camera fit where the practice player reads the truth
            rb = view["state"].setdefault("robot", {})
            if self.est is not None:
                p, v = PC.rollout(self.est[1], self.est[2], (k - self.est[0]) * W.DT)
                rb["practice_truth"] = {"shuttle_pos": [round(float(x), 4) for x in p],
                                        "shuttle_vel": [round(float(x), 4) for x in v],
                                        "live": True, "step": int(k), "fit_k": int(self.est[0])}
            else:
                rb["practice_truth"] = {"shuttle_pos": [0.0, 0.0, -5.0], "shuttle_vel": [0.0, 0.0, 0.0],
                                        "live": False, "step": int(k)}
        return view

    # decisions (the world thread, after each step)
    def tick(self, g) -> None:
        m, k = self.m, g.k
        if self.proc is None:
            self._begin_inline()
        if self.camera and not g.done:
            self._see(g, k)
        if g.done or len(g.points) > m.reviewed or self.pending is not None or k < self.next_k or k % self.every:
            return
        self.link.sense("state", k, k)
        if not self.camera:
            self.link.sense("truth", k, k)
        cam_k = self.view["k"] if self.camera and self.view is not None else None
        view = self._view(k)
        self.n += 1
        self.stats["decisions"] += 1
        if self.proc is None:
            t0 = time.perf_counter()
            try:
                body = self.player.act(view)
            except Exception:  # noqa: BLE001  (no act this time, as in its practice world)
                self.stats["faults"] += 1
                return
            self.stats["act_s"].append(time.perf_counter() - t0)
            self.ready.append((k, cam_k, body))
        elif self.camera:                       # BMFIX 11-13: the camera fit travels with the decision
            self.conn.send(("act", self.n, view, self.fit_job))
            self.pending = (self.n, k, cam_k)
        else:
            self.conn.send(("act", self.n, view))
            self.pending = (self.n, k, cam_k)

    def _receive(self, wait: bool):
        while self.pending is not None and self.conn.poll(PARTNER_TIMEOUT_S if wait else 0):
            msg = self.conn.recv()
            if msg[1] != self.pending[0]:
                continue                        # a stale answer (its point is over)
            if msg[0] == "act":
                self.ready.append((self.pending[1], self.pending[2], msg[2]))
                self.stats["act_s"].append(float(msg[3]))
                if len(msg) > 4:                    # an official level's decision: its camera fit (BMFIX 11-13)
                    if msg[4].get("fitted"):
                        self.n_fits += 1
                    if msg[4].get("fit_s") is not None:   # a decision with rays to fit
                        self.fit_s.append(float(msg[4]["fit_s"]))
            else:
                self.stats["faults"] += 1
            self.pending = None
        if wait and self.pending is not None:   # no answer within the deadline: no act this time
            self.stats["faults"] += 1
            self.pending = None

    def due(self, k: int, wait: bool) -> list:
        if self.proc is not None:
            self._receive(wait)
        out = []
        for dk, ck, body in self.ready:
            self.next_k = max(self.next_k, -(-int(k) // self.every) * self.every)
            if body is None:
                continue
            from core.sport import Refused
            try:
                cmd = dict(self.m.partner_parse(body))
            except Refused:
                self.stats["refused"] += 1
                continue
            self.stats["acts"] += 1
            self.stats["late"].append(int(k) - int(dk))
            if self.timed:
                info = {"state": int(dk), **({"camera": int(ck)} if ck is not None else {})} if self.camera else \
                    {"state": int(dk), "truth": int(dk)}
                cmd.update(decided_step=int(dk), info_steps=info)
            out.append(cmd)
        self.ready = []
        return out

    def unit_over(self):
        """The point is over: an act in flight or not yet applied never takes effect (as in its practice world)."""
        self.stats["dropped"] += len(self.ready) + (self.pending is not None)
        self.ready, self.pending, self.next_k = [], None, 0
        self.shot_k, self.obs, self.est, self.view, self.fit_job = None, [], None, None, None
        self.link.clear()
        self.link.reset_views()

    def report(self) -> dict:
        st = dict(self.stats)
        late, act_s = np.asarray(st.pop("late") or [0]), np.asarray(st.pop("act_s") or [0.0])
        return {**self.link.report(), "partner": self.ref, "every_steps": self.every, **st,
                **({"camera_fits": self.n_fits, "policy": self.policy} if self.camera else {}),
                **({"fit_in_player_process": True, "fit_ms": {
                    "n": len(self.fit_s), "p50": round(1e3 * float(np.percentile(self.fit_s, 50)), 3),
                    "p99": round(1e3 * float(np.percentile(self.fit_s, 99)), 3), "max": round(1e3 * max(self.fit_s), 3)}}
                   if self.camera and self.fit_s else {}),
                "effect_after_decision_steps": {"p50": float(np.percentile(late, 50)), "max": int(late.max())},
                "act_ms": {"p50": round(1e3 * float(np.percentile(act_s, 50)), 3),
                           "p99": round(1e3 * float(np.percentile(act_s, 99)), 3)}}

    def close(self):
        if self.conn is not None:
            try:
                self.conn.send(None)
            except (OSError, ValueError):
                pass
            self.conn = None
        if self.proc is not None:
            self.proc.join(timeout=2)
            self.proc = None
