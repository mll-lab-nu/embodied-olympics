"""The stroke library of the platform's planner (numpy only; private, as plan.py): fast one-arm strokes measured in the
match's physics, for the hits the planner's IK swing cannot make (it moves a palm at up to about 6 m/s, and a ball
leaves a palm of its effective mass, 0.34-0.66 kg, about as fast as the palm moves: a service needs 10-14 m/s).

A stroke (strokefit.py: the fit study's strokes, optimised in the match's physics, and their variants slowed and
re-aimed): the stroke arm goes to a windup posture (a minimum-jerk move), holds it, then each shoulder and elbow joint's
target ramps from its windup angle towards its end angle at a share of its speed limit from its own start time (the
proximal joints first), the rate fed forward; the wrists hold a posture that aims the palm. Its contacts: every control
step of the stroke where the palm's face moves fast along its normal, with the face's point, normal and velocity in the
robot's frame at the stroke's start (x forward, y left from the pelvis, z up from the ground) and the robot's effective
mass there along the normal (impact.py). strokes.npz holds the right arm's (the left arm's: mirrored), measured on the
high level's arbiter (`arbiter`: an arm plan at the body's servo gains) and under open robot control (`open`).

    LIB = Library()                                 # strokes.npz
    rows(params, arms_now, side, n_windup, n_hold, shift, vmax) -> (Q, QD)    the stroke's arm rows
    windup_steps(params, arms_now, side, vmax, share) -> the shortest windup within a share of the joints' speeds
    along(track, path, r, e, m, delays) -> where a ball on its path meets a palm moving along a preview's track
    LIB.table(key, side) -> contacts (C, 12)       COLS: stroke, step after its start, point, normal, velocity, mass
    miss(tab, p, n, speed, tol) -> each contact's miss of a hit (its tolerances)
    spec(lib, keys, faster) -> a few contacts of some tables (/spec strokes; the low level's oracle)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

DT = 0.01
COLS = {"variant": 0, "k": 1, "pt": slice(2, 5), "n": slice(5, 8), "vs": slice(8, 11), "m_eff": 11}   # a contact:
                              # its stroke, the control step after the stroke's start, the palm face's point, normal
                              # and velocity in the robot's frame at the stroke's start (x forward, y left from the
                              # pelvis, z up from the ground), the effective mass there
FACE = 0.026                  # m: the palm box's half thickness (its face off its centre)
FILE = Path(__file__).resolve().with_name("pp_strokes.npz")
MIRROR = np.array([1, -1, -1, 1, -1, 1, -1])      # a right arm's angles as the left arm's (roll and yaw axes flip)
FLIP = np.array([1, -1, 1])                        # a right arm's contact (point, normal, velocity) as the left's
ACROSS = 0.07                                      # m: a ball's centre this far across the palm's normal meets its face
TABLES = ("arbiter", "open")
AFTER = 0.3                                        # s: the stroke arm holds its end angles this long after its ramps


def minjerk(s):
    """The minimum-jerk profile and its slope on [0, 1]."""
    return 10 * s**3 - 15 * s**4 + 6 * s**5, 30 * s**2 - 60 * s**3 + 30 * s**4


def rows(params, arms_now, side: str, n_windup: int, n_hold: int, shift: float, vmax):
    """The 14 arm targets and their rates per control step (from the next one) of a stroke (params: (4, 7) of the
    right arm: windup angles, end angles, ramp start in s after the stroke's start, ramp rate as a share of the speed
    limit, 0 for a held joint) by arm `side`: from arms_now the stroke arm to its windup angles (minimum jerk over
    n_windup steps), held n_hold steps, then each ramped joint from its windup angle towards its end angle at its rate
    from its start, every ramp `shift` s later (a stroke timed between control steps), held at the end AFTER s after
    the last ramp; the other arm held where it is sent now. vmax: the 14 arm joints' speed limits."""
    s = slice(0, 7) if side == "left" else slice(7, 14)
    sign = MIRROR if side == "left" else 1.0
    qw, qf, t0, share = params[0] * sign, params[1] * sign, params[2], params[3]
    rate = share * np.asarray(vmax, float)[s]
    span = qf - qw
    ramped = rate > 0
    t_end = max((t0 + np.abs(span) / np.where(ramped, rate, 1.0))[ramped], default=0.0)
    n = n_windup + n_hold + int(math.ceil((t_end + shift + AFTER) / DT))
    q0 = np.asarray(arms_now, float)
    Q, QD = np.tile(q0, (n, 1)), np.zeros((n, 14))
    for k in range(n):
        if k < n_windup:                                      # the windup
            f, df = minjerk((k + 1) / n_windup)
            Q[k, s] = q0[s] + f * (qw - q0[s])
            QD[k, s] = df * (qw - q0[s]) / (n_windup * DT)
            continue
        tau = (k + 1 - n_windup - n_hold) * DT - t0 - shift  # the ramps: from the stroke's start
        d = np.clip(rate * tau, 0.0, np.abs(span))
        Q[k, s] = qw + np.sign(span) * d
        QD[k, s] = np.where((d > 0) & (d < np.abs(span)), np.sign(span) * rate, 0.0)
    return Q, QD


def windup_steps(params, arms_now, side: str, vmax, share: float) -> int:
    """The fewest control steps of a windup from arms_now that keeps the stroke arm's joints within `share` of their
    speed limits (a minimum-jerk move peaks at 1.875 x its mean speed)."""
    s = slice(0, 7) if side == "left" else slice(7, 14)
    sign = MIRROR if side == "left" else 1.0
    span = np.abs(params[0] * sign - np.asarray(arms_now, float)[s])
    return max(1, int(math.ceil(float(np.max(1.875 * span / (share * np.asarray(vmax, float)[s]))) / DT)))


def along(track, path, r: float, e: float, m: float, delays):
    """Where a ball on path (tactics.Flight.path, fine steps) meets the face of a palm moving along track (world.preview
    track: control steps from now, centre, face normal, linear and angular velocity, effective mass), the palm's motion
    delayed by each of delays (s): its face FACE in front of its centre, the ball's centre r off the face and at most
    ACROSS across the normal from the centre. Per delay: (the time from now, the ball's centre then, its velocity after
    the impulse law with that effective mass and restitution e, the ball of mass m), nan where they do not meet."""
    tk = np.array([x[0] for x in track]) * DT
    C, N, V, W, M = (np.array([x[j] for x in track]) for j in range(1, 6))
    tb = np.array([q[0] for q in path])
    B, Vb = np.array([q[1] for q in path]), np.array([q[2] for q in path])
    s = tb[None, :] - np.asarray(delays, float)[:, None]                      # (delay, time): the palm's own time
    live = (s >= tk[0]) & (s <= tk[-1])
    at = lambda X: np.stack([np.interp(s, tk, X[:, c]) for c in range(X.shape[1])], -1)  # noqa: E731
    c, n, v, w, me = at(C), at(N), at(V), at(W), np.interp(s, tk, M)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    rel = B[None] - c
    along_n = np.einsum("dtk,dtk->dt", rel, n)
    gap = along_n - FACE - r
    across = np.linalg.norm(rel - along_n[..., None] * n, axis=-1)
    hit = live & (gap <= 0) & (across <= ACROSS) & np.c_[np.zeros((len(s), 1), bool), gap[:, :-1] > 0]   # (arriving)
    out_t, out_p, out_v = np.full(len(s), np.nan), np.full((len(s), 3), np.nan), np.full((len(s), 3), np.nan)
    for d in np.flatnonzero(hit.any(axis=1)):
        j = int(np.argmax(hit[d]))
        nn, pt = n[d, j], B[j] - r * n[d, j]                                  # the face point the ball meets
        vs = v[d, j] + np.cross(w[d, j], pt - c[d, j])
        un = float((Vb[j] - vs) @ nn)
        out_t[d], out_p[d] = tb[j], B[j]
        out_v[d] = Vb[j] - (1 + e) * me[d, j] / (me[d, j] + m) * min(un, 0.0) * nn
    return out_t, out_p, out_v


def miss(tab, p, n, speed: float, tol):
    """Each contact's miss of a hit (its palm's centre p, normal n, speed along n; the contacts' frame): the largest of
    its errors as shares of the tolerances tol (m; deg; m/s and its share of the speed)."""
    nn = tab[:, COLS["n"]]
    centre = tab[:, COLS["pt"]] - FACE * nn
    vn = np.einsum("ij,ij->i", tab[:, COLS["vs"]], nn)
    return np.max([np.linalg.norm(centre - np.asarray(p, float), axis=1) / tol[0],
                   np.degrees(np.arccos(np.clip(nn @ np.asarray(n, float), -1.0, 1.0))) / tol[1],
                   np.abs(vn - speed) / (tol[2] + tol[3] * abs(speed))], axis=0)


CELL = (30.0, 15.0, 3.0)      # deg, deg, m/s: spec keeps one contact per cell of the outgoing ball's azimuth, elevation
                              # and speed


def spec(lib, keys: dict, faster: float, m: float, e: float) -> dict:
    """A few contacts of some tables (keys: {name: (table, a ball coming in, the box of its centre at the contact
    (forward, left, up ranges), the outgoing ball's elevation range (deg))}), of the right arm's strokes (the palm
    faster than `faster`): of each cell of CELL of the ball sent out (mass m, restitution e) the first, rows of COLS
    rounded to mm."""
    out = {}
    for name, (key, v_in, box, elev) in keys.items():
        tab = lib.table(key, "right")
        n, vs, me = tab[:, COLS["n"]], tab[:, COLS["vs"]], tab[:, COLS["m_eff"]]
        b = tab[:, COLS["pt"]] + n * 0.1065
        un = np.minimum(np.einsum("ij,ij->i", np.asarray(v_in, float) - vs, n), 0.0)
        vo = np.asarray(v_in, float) - ((1 + e) * me / (me + m) * un)[:, None] * n
        sp = np.linalg.norm(vo, axis=1)
        el, az = np.degrees(np.arcsin(vo[:, 2] / sp)), np.degrees(np.arctan2(vo[:, 1], vo[:, 0]))
        keep = np.flatnonzero((np.einsum("ij,ij->i", vs, n) > faster) & (el >= elev[0]) & (el <= elev[1]) &
                              ((b >= np.array(box)[:, 0]) & (b <= np.array(box)[:, 1])).all(axis=1))
        cell = np.c_[np.floor(az[keep] / CELL[0]), np.floor(el[keep] / CELL[1]), np.floor(sp[keep] / CELL[2])]
        out[name] = np.round(tab[keep[np.sort(np.unique(cell, axis=0, return_index=True)[1])]], 3).tolist()
    return out


class Library:
    """strokes.npz: params (V, 4, 7) of the right arm's strokes (rows), family (V,) of names, contacts per table of
    TABLES (C, 12: COLS), the windup and hold (control steps) of those at rest."""

    def __init__(self, path=FILE):
        z = np.load(path)
        self.params, self.family, self.names = z["params"], z["family"], [str(x) for x in z["names"]]
        self.contacts = {k: z[k] for k in TABLES if k in z}
        self.n_windup, self.n_hold = int(z["n_windup"]), int(z["n_hold"])

    def table(self, key: str, side: str):
        """The contacts of the strokes by arm `side` (the left arm's mirrored) of table `key` (TABLES)."""
        c = self.contacts[key].copy()
        if side == "left":
            for k in ("pt", "n", "vs"):
                c[:, COLS[k]] *= FLIP
        return c
