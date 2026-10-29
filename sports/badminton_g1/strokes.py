"""Stroke search for a G1 with a racket (the platform's players, the scripted opponents and the feasibility gate): from
the shuttle's state, the contacts on its flight that the robot can reach in time and the racket states that send it
to a target (court.solve_launch for the flight, contact.solve for the racket: no slip on the face).

  candidates()  the tries, best first: (contact step j, contact point q, the shuttle's velocity there qv, stance, the
                stance's offset, the walk's predicted error, (head speed, aim, launch angle, launch speed, n, v_head))
  serve_options()  a serve's racket states: the toss point and its fall, the contact below 1.15 m, the launch into the
                receiver's diagonal service court
All positions in the robot's own frame (its half y < 0, facing +y).
"""
from __future__ import annotations

import math

import numpy as np

import navigate as NV

import contact as CT
import court as C
import plan as PL
import robot as RB
import world as W

DT = W.DT
PER_STEP = int(round(DT / C.SHUTTLE_DT))   # shuttle steps per control step (10): flight()'s sample PER_STEP j - 1 is at step j
assert abs(PER_STEP * C.SHUTTLE_DT - DT) < 1e-12
FACE = W.FACE
HEAD_MAX = 9.5                  # m/s: the fastest racket head a stroke asks for (the G1's envelope: B9 / README)
NEAR = 0.5                      # m: a stance counts as reached if the predicted walk ends this close
Z_RANGE = (0.25, 1.95)          # m: contact heights the racket head reaches
STANCE_OFFSETS = tuple((f, r) for f in (-0.35, -0.15, 0.05, 0.25, 0.45, 0.65) for r in (0.75, 0.5, 0.25, 0.0, -0.3))
                                # (forward, right) of the contact from the pelvis
THETAS = (45, 35, 55, 25, 60, 15, 5, -5, -15, 65)   # launch angles tried (deg above the horizontal)
IK_STARTS, IK_OPTS = 4, 5       # the reach screen: IK starts, strokes per contact x stance pair
QUICK_IK_STARTS, QUICK_IK_OPTS, QUICK_PAIRS = 1, 2, 40   # quick: fewer starts and strokes, at most 40 pairs screened
AIMS = ((-0.85, 0.88), (0.85, 0.88), (0.0, 0.67), (-0.85, 0.34), (0.85, 0.34), (0.0, 0.36), (0.0, 0.93))
                                # targets as shares of (half width, half length) on the opponent's half
NET_MARGIN = 0.15
FIRST_STEP = int(math.ceil((PL.LEAD * DT + PL.CRUISE + 0.06) / DT))   # the earliest contact an act can plan (act.lower)


def walk_prediction(w, goal, n=300):
    nav = NV.Navigator(w.spec["walking"], goal[0], goal[1], None, FACE, hold_face=True)
    st = w.robot_state(0)
    return st, NV.rows(nav, st, int(n))


def flight(p, v, n_max=4000, drag=1.0):
    """The shuttle's flight in its SHUTTLE_DT (1 ms) steps (no net, no floor stop beyond z <= 0): P, V."""
    P, V = [], []
    p, v = tuple(float(x) for x in p), tuple(float(x) for x in v)
    k = C.K_DRAG * drag
    for _ in range(n_max):
        vx, vy, vz = v
        c = k * math.sqrt(vx * vx + vy * vy + vz * vz) * C.SHUTTLE_DT
        v = (vx - c * vx, vy - c * vy, vz - C.GRAV * C.SHUTTLE_DT - c * vz)
        p = (p[0] + v[0] * C.SHUTTLE_DT, p[1] + v[1] * C.SHUTTLE_DT, p[2] + v[2] * C.SHUTTLE_DT)
        P.append(p)
        V.append(v)
        if p[2] <= 0:
            break
    return np.array(P), np.array(V)


def strokes_to(q, qv, aims, head_max=HEAD_MAX, thetas=THETAS, court=C.COURT, n_speeds=100, table_dt=0.002):
    """The racket states at contact point q (shuttle arriving at qv) that send it to each aim: [(head speed, aim, theta,
    launch speed, n, v_head)], slowest head first per aim."""
    out = []
    for aim in aims:
        for th, sp, v_out, _ in C.solve_launch(q, np.array(aim), thetas, vmax=1.5 * head_max + 6.0,
                                               net_margin=NET_MARGIN, net_top=court.NET_TOP, n_speeds=n_speeds,
                                               dt=table_dt):
            n, vh = CT.solve(qv, v_out)
            hs = float(np.linalg.norm(vh))
            if hs <= head_max:
                out.append((hs, tuple(aim), th, sp, n, vh))
    return out


def aims_of(court, shares=AIMS):
    return [(x * court.X, y * court.Y) for x, y in shares]


def candidates(w, court, body, sh, aims=None, aim_major=False, maxpairs=16, maxtries=40, z_range=None, drag=1.0,
               first_step=None, pref=None, drop=(), last_step=None, every=2, quick=False):
    """The tries for a shuttle at sh = (p, v) (the robot's frame) now: round robin over the contact x stance pairs,
    best first. A pair is kept if the predicted walk gets the pelvis within NEAR of the stance by the contact and the
    arm reaches the contact with the stroke's face (plan.Body.iks on the trunk predicted there, clear of the body)."""
    P, V = flight(sh[0], sh[1], drag=drag)
    aims = aims_of(court) if aims is None else [tuple(a) for a in aims]
    zr = Z_RANGE if z_range is None else z_range
    seed = np.array(RB.READY)
    j0 = FIRST_STEP if first_step is None else first_step
    pairs, n_contacts = [], 0
    walks = {}
    n_steps = len(P) // PER_STEP                       # the flight's control steps
    n_walk = min(300, (n_steps if last_step is None else min(n_steps, last_step)) + 15) if quick else 300
    for j in range(j0, n_steps + 1, every):
        i = PER_STEP * j - 1
        if i >= len(P) or (last_step is not None and j > last_step):
            break
        q, qv = P[i], V[i]
        if not (zr[0] <= q[2] <= zr[1] and -(court.Y + 0.7) <= q[1] <= -0.25 and abs(q[0]) <= court.X + 0.6):
            continue
        opts = strokes_to(q, qv, aims, court=court, **({"n_speeds": 40, "table_dt": 0.005} if quick else {}))
        if not opts:
            continue
        n_contacts += 1
        opts.sort(key=(lambda o: (aims.index(o[1]), o[0])) if aim_major else (lambda o: o[0]))
        for off in STANCE_OFFSETS:
            if off in drop:
                continue
            stance = q[:2] - np.array([off[1], off[0]])
            key = (round(float(stance[0]) / 0.05) * 0.05, round(float(stance[1]) / 0.05) * 0.05) if quick else \
                (round(float(stance[0]), 2), round(float(stance[1]), 2))
            if key not in walks:
                walks[key] = walk_prediction(w, stance, n=n_walk)
            st, rows = walks[key]
            root = PL.trunk_at(st, j * DT, rows, body.vy_gain)
            err = float(np.hypot(root[0] - stance[0], root[1] - stance[1]))
            if err <= NEAR:
                root[2] = st["z"]
                pairs.append([j, q.copy(), qv.copy(), stance, off, err, opts, (st, root)])

    def score(c):
        return -c[5] - (0.1 if 0.7 <= c[1][2] <= 1.6 else 0.0) + (pref(c) if pref else 0.0)
    pairs.sort(key=score, reverse=True)
    kept, n_strokes = [], 0
    n_opts, n_starts = (QUICK_IK_OPTS, QUICK_IK_STARTS) if quick else (IK_OPTS, IK_STARTS)
    for ci, c in enumerate(pairs):
        if quick and ci >= QUICK_PAIRS:
            break
        j, q, qv, stance, off, err, opts, (st, root) = c
        tp, tR = PL.torso_frame(st, root)
        if not 0.15 <= float(np.hypot(*(q[:2] - tp[:2]))) <= 1.15 or not body.reach_ok(tp, tR, "right", q):
            continue
        fit = [o for o in opts[:n_opts] if any(body.clear("right", qq) for qq in
                                                body.iks(tp, tR, "right", q, o[4], seed, starts=n_starts))]
        if fit:
            seen, first, rest = set(), [], []
            for o in fit:
                (rest if o[1] in seen else first).append(o)
                seen.add(o[1])
            n_strokes += len(fit)
            kept.append((j, q, qv, stance, off, err, fit if aim_major else first + rest))
            if len(kept) >= maxpairs:
                break
    info = {"n_contacts": n_contacts, "n_pairs": len(kept), "n_strokes": n_strokes, "flight_steps": n_steps}
    per = [[(j, q, qv, stance, off, err, o) for o in fit] for j, q, qv, stance, off, err, fit in kept]
    out, r = [], 0
    while len(out) < maxtries and any(r < len(x) for x in per):
        for x in per:
            if r < len(x) and len(out) < maxtries:
                out.append(x[r])
        r += 1
    return out, info


def screen(w, body, cand) -> str | None:
    """A cheap check of a candidate before it is lowered (no preview): the swing's rows exist (IK clear of the body,
    joint ranges and speeds) for the trunk the predicted walk gives at the contact. None if it passes, else why."""
    j, q, qv, stance, off, err, (hs, aim, th, sp, n, vel) = cand
    w2 = w.copy()
    w2.command(0, {"type": "walk_plan", "goal": [float(stance[0]), float(stance[1]), 0.8], "face": FACE,
                   "hold_face": True})
    st, rows = walk_prediction(w2, stance)
    t_rel = j * DT - PL.LEAD * DT
    got, why = PL.hit(body, st, st["arm_targets"], t_rel, "right", q, n, vel, rows[PL.LEAD:] if rows else None,
                      clear=True)
    return None if got is not None else why


def plan_try(w, body, cand, lead=PL.LEAD):
    """A candidate's walk (walk_plan goal) and swing (plan.swing, previewed) for the robot of World w now: the
    commands to send now ({walk}, {arms with k0}) or (None, why)."""
    j, q, qv, stance, off, err, (hs, aim, th, sp, n, vel) = cand
    w2 = w.copy()
    walk = {"type": "walk_plan", "goal": [float(stance[0]), float(stance[1]), 0.8], "face": FACE, "hold_face": True}
    w2.command(0, walk)
    st, rows = walk_prediction(w2, stance)
    got = PL.swing(body, w2, 0, {"in_s": j * DT, "arm": "right", "p": q, "n": n, "vel": vel}, rows)
    if got["cmd"] is None:
        return None, got["why"], got
    return (walk, dict(got["cmd"], k0=w.k + lead)), None, got


# ---------------------------------------------------------------------------------------------- the serve
SERVE_ZS = (1.10, 1.02, 0.95)  # m: the serve's contact heights tried (below 1.15 m, Law 9.1.6; the G1's shoulder is at
                                # about 1.1 m, so its forehand at shoulder height is a legal serve)
SERVE_DROP = 0.35               # m: the toss point above the contact (released from rest)
SERVE_OFFSETS = ((0.25, 0.65), (0.1, 0.7), (0.35, 0.55), (0.0, 0.75), (0.45, 0.45), (0.2, 0.5), (0.35, 0.45),
                 (0.45, 0.3), (0.5, 0.15))   # (forward, right) of the contact from the pelvis


def serve_options(base, target, thetas=(55, 50, 60, 45, 40, 65, 30, 25, 20), head_max=HEAD_MAX, court=C.COURT):
    """The serve's tries from a pelvis at `base` to a target (xy, the server's frame: on the far half): [(offset,
    contact point, toss point, fall time, n, v_head, head speed, theta)]."""
    t_fall = C.fall_time(1.0 + SERVE_DROP, 1.0)
    v_in = np.array([0.0, 0.0, -flight_speed_after(t_fall)])
    out = []
    for z, off in [(z, o) for o in SERVE_OFFSETS for z in SERVE_ZS]:
        pc = np.array([base[0] + off[1], base[1] + off[0], z])
        for th, sp, v_out, _ in C.solve_launch(pc, np.array(target), thetas, vmax=1.5 * head_max + 4.0,
                                               net_margin=NET_MARGIN, net_top=court.NET_TOP):
            if v_out[2] <= 0.3:
                continue
            n, vh = CT.solve(v_in, v_out)
            hs = float(np.linalg.norm(vh))
            if hs <= head_max:
                out.append((off, pc, pc + np.array([0.0, 0.0, SERVE_DROP]), t_fall, n, vh, hs, th))
                break
    return out


def flight_speed_after(t):
    """The speed of a shuttle t s after its release from rest (falling)."""
    p, v, s = (0.0, -1.0, 10.0), (0.0, 0.0, 0.0), 0.0
    while s < t - 1e-9:
        p, v = C.sh_step(p, v)
        s += C.SHUTTLE_DT
    return -v[2]
