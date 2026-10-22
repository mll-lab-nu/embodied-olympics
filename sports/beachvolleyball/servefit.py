"""Regenerates the two-hand services of the scripted server (serves.json) and of the low level's oracle
(lowlevel/reference/serves.json) in the match's own physics: one G1 alone (world.World, n = 1: the match's robot, its
arbiter or open control, FALCON standing, Unitree's motor curves, the ball by the impulse law of impact.py) standing
where a server stands, the ball resting on its left palm (plugin.SERVER_ARMS). While the right arm winds up and strikes
(strokes.rows: a windup posture, held, then each shoulder and elbow joint's target ramped from its own start), the left
arm tosses (plan.serve_rows: the palm up along a velocity, braking: the ball leaves it; then the arm down and out) so
that the ball, just past the top of its flight, meets the right palm at a chosen step of the stroke and point of the
palm. A service's ball is judged by the scripted pair's flight model (tactics.legal_service, its MARGIN) with the
server turned to aim it down the middle.

  opt CASE [ITERS] [POP] [JOBS] [SEED]   a recipe for a design case (CASES: the wind along the court, + behind the
             server; the D12 apex): random samples of the stroke (strokefit's box) and of the contact (the point on the
             palm, how far past the top of its flight the ball is met), then the cross-entropy method. A sample: the
             stroke rehearsed without the ball (its palm's track); the contact step whose ball the impulse law sends
             best; the toss aimed there (its velocity corrected TOSS_TRIES times by where the released ball would be
             at the contact); then rehearsed with the ball, and NOISE times again from the release with the ball moved
             and sped up at random (TOSS_NOISE: the toss's scatter). Its score: the share of those balls that are
             legal services in the case's wind, and their mean margin (m; a joint past its speed, an arm in the body
             or a fall scores below 0). -> serves_opt.json
  table [JOBS]  every recipe of serves_opt.json rehearsed again under the arbiter (the scripted server) and open
             robot control (the oracle), unchanged and with its ramps slowed (ALPHA): its toss aimed again, its balls
             (nominal and NOISE scattered: their mean and spread in the robot's frame) -> serves.json,
             lowlevel/reference/serves.json

    python3 servefit.py opt CASE [ITERS] [POP] [JOBS] [SEED] [--from CASE] [--control open] [--out FILE]
    python3 servefit.py table [JOBS]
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
from court import ANTENNA_Y, HALF_L, HALF_W, NET_TOP, SERVICE_LINE

HERE = Path(__file__).resolve().parent
OPT = HERE / "serves_opt.json"
SERVER = (-HALF_L - 0.6, 0.0)                 # where the server stands (D4), facing the net
SETTLE = 50                                   # control steps it stands before its service (scripted.SETTLE)
N_WINDUP, N_HOLD = 40, 10                     # control steps: the stroke's windup and hold
COURT = (HALF_L, HALF_W, NET_TOP, ANTENNA_Y, SERVICE_LINE)
MARGIN = (0.15, 0.1)                          # m: the scripted pair's (scripted.MARGIN)
CASES = {f"{a:g}{'+' if w >= 0 else '-'}{abs(w):g}": (w, a) for a in (4.0, 3.0) for w in (-5.0, -2.5, 0.0, 2.5, 5.0)}
FAMILY = "mid_30_55"                          # strokefit's box of the stroke's parameters (its widest)
AIM = ((-0.045, 0.045), (-0.03, 0.03), (0.25, 0.8))   # m, m, s: the ball's centre along the hand and across it from
                                              # the palm's centre at the contact; the toss's start before the contact
REACH, RISE = 0.45, (-0.35, 0.5)              # m: the contact's ball at most REACH (horizontally) from where it
                                              # rests, RISE above it
TURN = 0.6                                    # rad: the server turns at most this far to aim (scripted.SERVE_TURN)
V_MIN = 6.0                                   # m/s: a contact step's face speed along its normal at least
TOSS_TRIES = 4
RELEASE_GAP = 3                               # control steps: the ball leaves the left palm at least this long
                                              # before the stroke's ramps start (they shake the trunk)
NOISE = 12
TOSS_NOISE = (0.01, 0.08)                     # m, m/s: the released ball's scatter (sd per axis)
KEEP = 3                                      # recipes a case keeps (its best ones)
ALPHA = (1.0, 0.95, 0.9)                     # the table's ramps slowed to these shares of their rates
TOUCH_AFTER = 6                               # control steps a rehearsal watches after the first touch (D3: one hit)
_W: dict = {}


# ------------------------------------------------------------------------------------------------ one service
def settled(control: str) -> W.World:
    """This process's world of a server standing with the ball on its palm (built and settled once; copy it)."""
    if control not in _W:
        w = W.World(PL.S, [0.0, 0.0, 0.0], [], looks=False, n=1, open_robots=(0,) if control == "open" else ())
        w.place(0, *SERVER, 0.0, PL.SERVER_ARMS)
        mujoco.mj_forward(w.model, w.data)
        w.hold(0)
        for _ in range(SETTLE):
            w.step()
        _W[control] = w
    return _W[control]


def frame(control: str):
    """The settled server's frame (its pelvis on the ground, the rotation to its heading): the recipes' frame."""
    st = settled(control).robot_state(0)
    return np.array([st["x"], st["y"], 0.0]), plan.rot_z(st["yaw"])


def command(w, control: str, Q, QD) -> None:
    """The service's arm rows: the arbiter's plan (plan.serve_gains) or, under open control, an arm plan at the
    platform's gains (the oracle's)."""
    if control == "open":
        cmd = {"type": "plan", "groups": ["arms"], "q": Q, "qd": QD}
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
    w = settled(control).copy()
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


def judge(P, V, wind: float, apex: float):
    """Balls leaving the server's palm at P with velocity V (the server facing the net), the server turned (TURN at
    most) so that their mean aims down the middle: (legal services (tactics.legal_service), their margins in m: the
    least of how far inside the court's lines and past the service line they land, above the net they cross and above
    the apex they rise)."""
    P, V = np.atleast_2d(P), np.atleast_2d(V)
    psi = float(np.clip(-math.atan2(float(np.mean(V[:, 1])), float(np.mean(V[:, 0]))), -TURN, TURN))
    Rz = plan.rot_z(psi)
    o = np.array([*SERVER, 0.0])
    P, V = o + (P - o) @ Rz.T, V @ Rz.T
    fl = flight(wind)
    land, top, cross = fl.fly(P, V)
    ok = tactics.legal_service(land, top, cross, -1, COURT, fl.r, MARGIN, apex + MARGIN[1])
    x = land[:, 0]
    margin = np.min([x - SERVICE_LINE - MARGIN[0], HALF_L - MARGIN[0] - x, HALF_W - MARGIN[0] - np.abs(land[:, 1]),
                     cross[:, 0] - fl.r - MARGIN[1] - NET_TOP, top - apex - MARGIN[1]], axis=0)
    return ok, np.where(np.isfinite(margin), margin, -1.0)


def flight(wind: float):
    if ("flight", wind) not in _W:
        _W[("flight", wind)] = tactics.Flight(PL.S["ball"] | {"air_density_kg_m3": PL.S["air_density_kg_m3"]},
                                              [wind, 0.0])
    return _W[("flight", wind)]


def contact_step(trk, rest, aim, wind: float, apex: float):
    """Of the stroke's track the contact step (its index) whose ball (the face's point plus the aim: along the hand,
    across, the ball's centre a radius off the face) the impulse law sends (a ball at rest, the effective mass at the
    face's middle) best, less 2 per m beyond the toss's reach of where the ball rests (REACH, RISE): (index, the ball's
    centre, its score, how far beyond the reach it is), or None (no step fast enough)."""
    r, e, mb = flight(wind).r, PL.S["ball"]["restitution_hand"], PL.S["ball"]["mass_kg"]
    best = None
    for j, (k, c, R, v, om, me) in enumerate(trk):
        n = R[:, 1] if v @ R[:, 1] >= 0 else -R[:, 1]
        B = c + n * (S.FACE + r) + R[:, 0] * aim[0] + R[:, 2] * aim[1]
        vn = float((v + np.cross(om, B - r * n - c)) @ n)
        if vn < V_MIN:
            continue
        dz = B[2] - rest[2]
        far = max(0.0, float(np.hypot(*(B[:2] - rest[:2]))) - REACH, RISE[0] - dz, dz - RISE[1])
        ok, margin = judge(B, (1 + e) * me / (me + mb) * vn * n, wind, apex)
        score = float(np.clip(margin[0], -3.0, 0.5)) + float(ok[0]) - 2.0 * far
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
    first ramp. (k_toss, v_toss, where its ball is at the contact step) of the nearest, or (None, why, None)."""
    w0 = settled(control)
    rest, g = w0.ball.p, 9.81
    k_toss = k_c - int(round(lead * plan.RATE))
    T = lead - 0.1
    if k_toss < 1 or T < 0.1:
        return None, "the toss would start too early", None
    ramp = N_WINDUP + N_HOLD + int(math.floor(float(np.min(np.where(p[3] > 0, p[2], np.inf))) * plan.RATE))
    v = np.r_[(B[:2] - rest[:2]) / T, (B[2] - rest[2] - 0.1 + 0.5 * g * T * T) / T]
    fl, best, tries = flight(0.0), (math.inf, None), []
    for _ in range(TOSS_TRIES):
        _, rel, _ = release(w0.copy(), control, p, k_toss, v)
        if rel is None:
            break
        k_r, pr, vr = rel
        if k_r > ramp - RELEASE_GAP:
            return None, "the ball would leave the palm as the stroke starts", None
        t = (k_c - k_r) / plan.RATE
        path = fl.path(pr, vr, t_max=t + 0.02, dt=0.002)
        tries.append((v.copy(), B - next((q for q in path if q[0] >= t), path[-1])[1]))
        best = min(best, (float(np.linalg.norm(tries[-1][1])), v.copy(), B - tries[-1][1]), key=lambda x: x[0])
        v = plan.toss_step(tries, t)
    return (k_toss, *best[1:]) if best[1] is not None else (None, "the ball does not leave the palm", None)


def rehearse(control: str, p, k_toss, v_toss, noise: int, seed: int = 0):
    """The service rehearsed with the ball: its balls (the nominal one first, then `noise` from the release with the
    ball scattered by TOSS_NOISE), each (where it left the right palm, its velocity) or None (no clean touch of the
    right palm: missed, or met by the left palm or the body); the limits."""
    w = settled(control).copy()
    w.arbs[0].rig.selfcol.reset()
    Qs, rel, w = release(w, control, p, k_toss, v_toss)
    if rel is None:
        return [None] * (1 + noise), {"fell": False, "over_speed": 0.0, "self_force": 0.0}
    snap, g = w.copy(), np.random.default_rng(seed)
    out, lim = [], None
    for j in range(1 + noise):
        u = snap.copy() if j else w
        if j:
            u.ball.p = u.ball.p + g.normal(0, TOSS_NOISE[0], 3)
            u.ball.v = u.ball.v + g.normal(0, TOSS_NOISE[1], 3)
        out.append(touch(u))
        if not j:
            lim = {"fell": False, "over_speed": 0.0, "self_force": float(u.arbs[0].rig.selfcol.peak_force_10ms)}
    return out, lim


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


def score(case: str, x, noise: int = NOISE, full: bool = False, seed: int = 0, control: str = "arbiter"):
    """A sample's score (the share of legal balls plus a fifth of their mean margin, clipped to [-1, 0.5] m; below -1
    when it fails: graded, so that the search climbs back), and what it was: its stroke, contact, toss and balls."""
    wind, apex = CASES[case]
    lo, hi = SF.box(FAMILY)
    p = SF.decode(lo + x[:19] * (hi - lo))
    aim = [a + t * (b - a) for t, (a, b) in zip(x[19:22], AIM)]
    lim, trk = track(control, p)
    if not SF.ok(lim):
        pen = 3.0 * lim["fell"] + 5.0 * max(0.0, lim["over_speed"] - plan.OVER_SPEED)
        return -3.0 - pen - 0.01 * max(0.0, lim["self_force"] - plan.SELF_FORCE), {"why": "limits", **lim}
    rest = settled(control).ball.p
    got = contact_step(trk, rest, aim, wind, apex)
    if got is None:
        return -3.0, {"why": "no fast palm"}
    j, B, pre, far = got
    if far > 0.0:
        return -2.0 + 0.2 * pre, {"why": "no contact within the toss's reach"}
    k_c = trk[j][0]
    k_toss, v_toss, _ = aim_toss(control, p, k_c, B, aim[2])
    if k_toss is None:
        return -1.5, {"why": v_toss}
    balls, lim = rehearse(control, p, k_toss, v_toss, noise, seed)
    hit = [b for b in balls if b is not None]
    if lim["self_force"] > plan.SELF_FORCE:
        return -1.2, {"why": "the arms meet", **lim}
    if not hit:
        return -1.0, {"why": "no clean touch"}
    ok, margin = judge(np.array([b[0] for b in hit]), np.array([b[1] for b in hit]), wind, apex)
    legal = float(ok.sum()) / len(balls)
    m = float(np.mean(np.r_[np.clip(margin, -1.0, 0.5), [-1.0] * (len(balls) - len(hit))]))
    o, R = frame(control)
    info = {"legal": round(legal, 4), "margin": round(m, 3), "k_c": int(k_c), "k_toss": int(k_toss),
            "v_toss": np.round(R.T @ v_toss, 4).tolist(), "ball_at": np.round(R.T @ (B - o), 4).tolist(),
            "aim": np.round(aim, 4).tolist(), "control": control}
    if full:
        info["balls"] = [None if b is None else [b[0].round(4).tolist(), b[1].round(4).tolist()] for b in balls]
    return legal + 0.2 * m, info


def _score(args):
    try:
        return score(*args)[0]
    except RuntimeError:
        return -2.0


# ------------------------------------------------------------------------------------------------ opt
def opt(case: str, iters=30, pop=48, jobs=8, seed=0, start=None, control="arbiter", out=OPT):
    """The cross-entropy method over the stroke and the contact for a case (each iteration its own scatter of the
    toss: the best so far scored again with it); of the best, the mean and the last elite, the KEEP that score best
    with 4 NOISE balls go into `out` (serves_opt.json: CASE, CASE#2, ...)."""
    lo, hi = SF.box(FAMILY)
    dim = 19 + len(AIM)
    g = np.random.default_rng(seed)
    have = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    seeds = [np.array(v["x"]) for k, v in have.items() if start and k.split("#")[0] == start]
    for name, v in json.loads(SF.OPT.read_text()).items():      # the fit study's strokes
        pv = np.array(v["params"])
        seeds.append(np.r_[np.clip((np.r_[[pv[k, i] for i in range(4) for k in range(4)], pv[0, 4:]] - lo) / (hi - lo),
                                   0, 1), [0.5, 0.5, 0.4]])

    def run(X, it):
        return np.array(pool.map(_score, [(case, x, NOISE, False, it, control) for x in X], chunksize=1))
    with Pool(jobs) as pool:
        X = np.vstack([np.clip(s + 0.05 * g.standard_normal((pop // 2, dim)), 0, 1) for s in seeds] +
                      [g.uniform(0, 1, (2 * pop, dim))])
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
        final = pool.map(_full, [(case, x, 4 * NOISE, False, 999, control) for x in last], chunksize=1)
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
    """A recipe of serves_opt.json (its case, x) under a control with its ramps slowed to alpha: its stroke, contact
    step and toss found again, rehearsed with 4 NOISE scattered balls: a row of the table (the settled server's frame,
    frame: ball_at the ball's centre at the contact step (where its toss brings it), point and v_out the
    nominal ball TOUCH_AFTER steps after the contact; sd: the scattered balls' spread of speed, elevation and azimuth
    (m/s, deg, deg); clean: the share met by the right palm alone; legal: the share legal in the recipe's case), or
    None."""
    case, x, control, alpha = args
    wind, apex = CASES[case.split("#")[0]]
    lo, hi = SF.box(FAMILY)
    p = SF.variant(SF.decode(lo + np.asarray(x[:19]) * (hi - lo)), alpha, (0.0, 0.0))
    aim = [a + t * (b - a) for t, (a, b) in zip(x[19:22], AIM)]
    try:
        lim, trk = track(control, p)
        got = contact_step(trk, settled(control).ball.p, aim, wind, apex) if SF.ok(lim) else None
        if got is None or got[3] > 0.0:
            return None
        k_c = trk[got[0]][0]
        k_toss, v_toss, at = aim_toss(control, p, k_c, got[1], aim[2])
        if k_toss is None:
            return None
        balls, lim = rehearse(control, p, k_toss, v_toss, 4 * NOISE, seed=7)
    except RuntimeError:
        return None
    hit = [b for b in balls if b is not None]
    if balls[0] is None or len(hit) < 0.8 * len(balls) or lim["self_force"] > plan.SELF_FORCE:
        return None
    ok, _ = judge(np.array([b[0] for b in hit]), np.array([b[1] for b in hit]), wind, apex)
    (o, R), V = frame(control), np.array([b[1] for b in hit]) @ frame(control)[1]   # (the robot's frame)
    sp, el = np.linalg.norm(V, axis=1), np.degrees(np.arcsin(V[:, 2] / np.linalg.norm(V, axis=1)))
    az = np.degrees(np.arctan2(V[:, 1], V[:, 0]))
    return {"case": case, "apex": apex, "alpha": alpha, "control": control, "params": p.round(4).tolist(),
            "n_windup": N_WINDUP, "n_hold": N_HOLD, "k_c": int(k_c), "k_toss": int(k_toss),
            "v_toss": np.round(R.T @ v_toss, 4).tolist(), "ball_at": np.round(R.T @ (at - o), 4).tolist(),
            "point": np.round(R.T @ (balls[0][0] - o), 4).tolist(), "v_out": np.round(R.T @ balls[0][1], 3).tolist(),
            "sd": [round(float(np.std(sp)), 3), round(float(np.std(el)), 2), round(float(np.std(az)), 2)],
            "clean": round(len(hit) / len(balls), 3), "legal": round(float(ok.sum()) / len(balls), 3)}


def table(jobs=8, src=OPT):
    """serves.json (the arbiter's rows: the scripted server's) and lowlevel/reference/serves.json (open control's: the
    oracle's) from the recipes of src, each unchanged and slowed (ALPHA)."""
    have = json.loads(Path(src).read_text())
    todo = [(c, v["x"], control, a) for control in ("arbiter", "open") for c, v in have.items() for a in ALPHA]
    with Pool(jobs) as pool:
        rows_ = [r for r in pool.map(entry, todo, chunksize=1) if r]
    for control, path in (("arbiter", HERE / "serves.json"), ("open", HERE / "lowlevel" / "reference" / "serves.json")):
        got = [r for r in rows_ if r["control"] == control]
        path.write_text("[\n" + ",\n".join(json.dumps(r) for r in got) + "\n]\n")
        print(path.name, control, len(got), "of", len(todo) // 2, "recipes",
              {c: max([r["legal"] for r in got if r["case"] == c], default=None) for c in have}, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    kw = {}
    for flag, key in (("--from", "start"), ("--control", "control"), ("--out", "out")):
        if flag in a:
            kw[key] = a.pop(a.index(flag) + 1)
            a.remove(flag)
    if a[0] == "opt":
        opt(a[1], *(int(x) for x in a[2:]), **kw)
    elif a[0] == "table":
        table(*(int(x) for x in a[1:]), **({"src": kw["out"]} if "out" in kw else {}))
