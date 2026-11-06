"""tennis_g1: the ball, the court bounce, the net cord and the racket law (no robot). The ball physics and the rule
helpers are tennis_h1's (sim/ball.py there: the Franka sport's sim/tn.py ball, net cord and impact law), with the
venue of court.py (default the ITF red court with the stage 3 ball; the net cord sagging from the posts to the strap)
and a racket law of real physics:

Ball (court.BALL, the venue's ITF ball): drag 0.5 rho C_D A |v| v (C_D 0.55: Goodwill, Chin & Haake 2004, as the
Franka sport), Magnus lift C_L = 1 / (2 + 1/S), S = r|w|/|v| (Watts & Ferrer / Goodwill), spin constant in flight;
integrated beside the robots' physics at 1 ms (semi-implicit Euler, plain floats: deterministic).
Court bounce: Cross's impulse model (restitution court e_court, friction mu_court, I = 0.55 m r^2).
Net cord: a ball whose centre comes within r of the cord (y = 0, z = court.net_top(x), |x| <= NET_POST) bounces off
it (restitution 0.3, friction 0.3) and goes on (ITF Rule 25 a); a ball crossing y = 0 lower is stopped (dead).

The racket law (physground M10, no gain): the strings meet the ball where its centre crosses the moving string plane
between two physics steps (swept, g1world), inside the strung ellipse. The ball meets the racket as a two-body
collision along the strings' normal: the racket's side is the effective mass M_eff of the WHOLE robot at the contact
point (1 / (n . J M^-1 J^T . n), MuJoCo's joint-space inertia: racket, arm, torso, the floating base), the ball's
side its mass m; the relative normal velocity reverses with the strings' coefficient of restitution E_STRINGS (lower
towards the frame: OFFCENTRE_LOSS), the tangential part with friction MU_RACKET (the ball's spin from it). In the
racket's frame this is the impact law on a fixed surface with the apparent restitution
    e_A = (e - m / M_eff) / (1 + m / M_eff)     (Cross; Brody)
and the impulse -m dv on the ball is applied, reversed, to the racket at the contact point (g1world: spread over
DWELL_S, the ball's dwell time on the strings): the arm recoils as its real inertia makes it. Nothing multiplies the
speed: the ball leaves with at most (1 + e) v_racket,n + e v_in,n in the normal direction.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from . import court as C
except ImportError:
    import court as C        # type: ignore

PHYS_DT = 0.001
GRAV = 9.81
# ---- ball and air (court.BALL)
BALL_M, BALL_R, C_D = C.BALL["mass"], C.BALL["radius"], C.BALL["c_d"]
RHO = 1.21                                          # air at 20 C (kg/m^3)
BALL_A = math.pi * BALL_R ** 2
K_DRAG = 0.5 * RHO * C_D * BALL_A / BALL_M          # 1/m
K_LIFT = 0.5 * RHO * BALL_A / BALL_M                # 1/m (times C_L)
ALPHA = 0.55                                        # I = ALPHA m r^2 (a thick-walled hollow sphere; the Franka sport)
E_COURT, MU_COURT = C.BALL["e_court"], C.BALL["mu_court"]
RETENTION = C.BALL.get("tangent_retention")          # a venue's simpler bounce law (ATHLETE's): None = Cross's model
E_NET, MU_NET = 0.3, 0.3                            # the net cord (the Franka sport's; ESTIMATE 0.2-0.4)
# ---- racket (bodies/hands/racket.xml: the adult racket)
E_STRINGS = C.BALL["e_strings"]   # the ball-strings coefficient of restitution at the head centre (relative
                        # velocities; the racket's recoil is NOT in it: the effective mass is). Yellow ball 0.83: with
                        # a free racket's effective mass at the head centre (0.19 kg, bodies/hands/tennis_racket.xml)
                        # it gives the apparent restitution e_A = 0.40 Cross / Brody measured for a hand-held racket at
                        # the sweet spot (tennis_h1's E_RACKET; the Franka sport's rigidly held racket used 0.82).
                        # Other balls: court.BALLS (scaled by their court restitution, ESTIMATE)
MU_RACKET = 0.4         # ball-strings friction (the Franka sport, tennis_h1)
OFFCENTRE_LOSS = 0.25   # the restitution falls by up to 25 % towards the frame (the Franka sport, tennis_h1)
DWELL_S = 0.004         # the ball's dwell time on the strings (4-5 ms, Brody; the reaction impulse is spread over it)
STRUNG_A, STRUNG_B = C.RACKET["strung"]   # the strung area's half axes (racket local y, z; court.HAND's racket)
FRAME_A, FRAME_B = C.RACKET["frame"]     # the frame's outer half axes
# ---- court (court.py)
COURT_X, COURT_Y, SERVICE_Y = C.COURT_X, C.COURT_Y, C.SERVICE_Y
NET_H, NET_POST = C.NET_H, C.NET_POST
net_top = C.net_top
PARK = (0.0, 0.0, -5.0)               # the ball before its toss (below the court: never drawn, never in play)


def _accel(vx, vy, vz, wx, wy, wz):
    sp = math.sqrt(vx * vx + vy * vy + vz * vz)
    ax = -K_DRAG * sp * vx
    ay = -K_DRAG * sp * vy
    az = -GRAV - K_DRAG * sp * vz
    cx = wy * vz - wz * vy; cy = wz * vx - wx * vz; cz = wx * vy - wy * vx      # w x v
    cn = math.sqrt(cx * cx + cy * cy + cz * cz)
    if cn > 1e-9 and sp > 0.1:
        wn = math.sqrt(wx * wx + wy * wy + wz * wz)
        S = BALL_R * wn / sp
        cl = S / (2.0 * S + 1.0)                     # 1 / (2 + 1/S)
        f = K_LIFT * cl * sp * sp / cn
        ax += f * cx; ay += f * cy; az += f * cz
    return ax, ay, az


def impact(v, w, n, e, mu):
    """Impulse law of the ball (velocity v, spin w, relative to the surface) on a rigid, infinitely massive surface with
    unit normal n towards the ball: normal restitution e, Coulomb friction mu; the tangential impulse stops the contact
    point's sliding (rolling) or is limited by friction. Returns (v', w') relative to the surface (tn.impact)."""
    vx, vy, vz = v; wx, wy, wz = w; nx, ny, nz = n
    vn = vx * nx + vy * ny + vz * nz
    if vn >= 0:
        return tuple(v), tuple(w)
    rx, ry, rz = -BALL_R * nx, -BALL_R * ny, -BALL_R * nz
    ux = vx + (wy * rz - wz * ry); uy = vy + (wz * rx - wx * rz); uz = vz + (wx * ry - wy * rx)
    un = ux * nx + uy * ny + uz * nz
    tx, ty, tz = ux - un * nx, uy - un * ny, uz - un * nz
    tn = math.sqrt(tx * tx + ty * ty + tz * tz)
    jn = (1.0 + e) * (-vn)
    if tn > 1e-12:
        jt = min(mu * jn, tn * ALPHA / (1.0 + ALPHA))
        jx, jy, jz = -jt * tx / tn, -jt * ty / tn, -jt * tz / tn
    else:
        jx = jy = jz = 0.0
    v2 = (vx + jn * nx + jx, vy + jn * ny + jy, vz + jn * nz + jz)
    k = 1.0 / (ALPHA * BALL_R * BALL_R)
    w2 = (wx + k * (ry * jz - rz * jy), wy + k * (rz * jx - rx * jz), wz + k * (rx * jy - ry * jx))
    return v2, w2


def court_bounce(v, w):
    """The court bounce: Cross's impulse model (E_COURT, MU_COURT, the spin) or, for a venue with a tangent retention
    (ATHLETE's), the normal speed times E_COURT and the tangential times the retention (spin unchanged)."""
    if RETENTION is None:
        return impact(v, w, (0.0, 0.0, 1.0), E_COURT, MU_COURT)
    return (v[0] * RETENTION, v[1] * RETENTION, -E_COURT * v[2]), tuple(w)


def _cord(p, q):
    """The net cord: the first point of the step p -> q where the ball's centre comes within BALL_R of the cord (y = 0,
    z = net_top(x), |x| <= NET_POST), as (fraction, contact point, unit normal from the cord) or None."""
    y0, dy = p[1], q[1] - p[1]
    xm = p[0] + 0.5 * (q[0] - p[0])
    if abs(xm) > NET_POST:
        return None
    top = net_top(xm)
    z0, dz = p[2] - top, q[2] - p[2]
    c = y0 * y0 + z0 * z0 - BALL_R * BALL_R
    if c <= 0.0:
        return None
    a = dy * dy + dz * dz
    if a <= 0.0:
        return None
    b = 2.0 * (y0 * dy + z0 * dz)
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    s = (-b - math.sqrt(disc)) / (2.0 * a)
    if not (0.0 <= s <= 1.0):
        return None
    cp = (p[0] + s * (q[0] - p[0]), y0 + s * dy, p[2] + s * dz)
    ny, nz = cp[1], cp[2] - top
    nn = math.hypot(ny, nz)
    return s, cp, (0.0, ny / nn, nz / nn)


def ball_advance(p, v, w):
    """One 1 ms step: (p', v', w', event) with event None, ("bounce", x, y), ("cord", x, z) (the ball touched the net
    cord and goes on, ITF Rule 25 a) or ("net", x, z) (into the net below the cord: dead)."""
    ax, ay, az = _accel(v[0], v[1], v[2], w[0], w[1], w[2])
    vx = v[0] + ax * PHYS_DT; vy = v[1] + ay * PHYS_DT; vz = v[2] + az * PHYS_DT
    px = p[0] + vx * PHYS_DT; py = p[1] + vy * PHYS_DT; pz = p[2] + vz * PHYS_DT
    hit = _cord(p, (px, py, pz))
    if hit is not None:
        s, cp, n = hit
        if vy * n[1] + vz * n[2] < 0.0:
            v2, w2 = impact((vx, vy, vz), w, n, E_NET, MU_NET)
            rem = (1.0 - s) * PHYS_DT
            q = (cp[0] + v2[0] * rem, cp[1] + v2[1] * rem, cp[2] + v2[2] * rem)
            return q, v2, w2, ("cord", cp[0], cp[2])
    if (p[1] > 0) != (py > 0) and p[1] != py:
        f = p[1] / (p[1] - py)
        xn = p[0] + f * (px - p[0]); zn = p[2] + f * (pz - p[2])
        if abs(xn) <= NET_POST and zn < net_top(xn) - BALL_R:
            return (xn, 0.0, max(zn, BALL_R)), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ("net", xn, zn)
    if pz < BALL_R and vz < 0:
        f = (p[2] - BALL_R) / (p[2] - pz) if p[2] != pz else 1.0
        f = min(max(f, 0.0), 1.0)
        cx = p[0] + f * (px - p[0]); cy = p[1] + f * (py - p[1])
        v2, w2 = court_bounce((vx, vy, vz), w)
        rem = (1.0 - f) * PHYS_DT
        return ((cx + v2[0] * rem, cy + v2[1] * rem, BALL_R + v2[2] * rem), v2, w2, ("bounce", cx, cy))
    return (px, py, pz), (vx, vy, vz), w, None


def predict(p, v, w, n_max=6000, stop_bounces=2):
    """Ball-only flight: arrays P, V, W (N, 3) after 1..N steps of 1 ms and the events [(i, kind, x, y_or_z)], until
    `stop_bounces` bounces or the net (inclusive)."""
    p = tuple(float(x) for x in p); v = tuple(float(x) for x in v); w = tuple(float(x) for x in w)
    P, V, Wl, ev = [], [], [], []
    nb = 0
    for i in range(n_max):
        p, v, w, e = ball_advance(p, v, w)
        P.append(p); V.append(v); Wl.append(w)
        if e is not None:
            ev.append((i, e[0], e[1], e[2]))
            if e[0] == "net":
                break
            if e[0] == "cord":
                continue
            nb += 1
            if nb >= stop_bounces:
                break
    return np.array(P), np.array(V), np.array(Wl), ev


def first_landing(p, v, w, n_max=6000):
    """(x, y) of the first bounce, the net clearance at y = 0 (height above the cord, or None if it does not cross),
    and the flight time; None landing for a ball into the net."""
    p = tuple(float(x) for x in p); v = tuple(float(x) for x in v); w = tuple(float(x) for x in w)
    clear = None
    for i in range(n_max):
        p0 = p
        p, v, w, e = ball_advance(p, v, w)
        if (p0[1] > 0) != (p[1] > 0) and p0[1] != p[1] and clear is None:
            f = p0[1] / (p0[1] - p[1])
            xn = p0[0] + f * (p[0] - p0[0]); zn = p0[2] + f * (p[2] - p0[2])
            clear = zn - BALL_R - net_top(xn)
        if e is not None and e[0] != "cord":
            if e[0] == "net":
                return None, clear, (i + 1) * PHYS_DT
            return (e[1], e[2]), clear, (i + 1) * PHYS_DT
    return None, clear, n_max * PHYS_DT


def apparent_e(e: float, m_eff: float) -> float:
    """The apparent restitution in the racket's frame for strings restitution e and the robot's effective mass m_eff at
    the contact point (two-body impact; a fixed surface for m_eff -> infinity)."""
    r = BALL_M / max(float(m_eff), 1e-6)
    return (e - r) / (1.0 + r)


def racket_impact(v_ball, w_ball, n_out, v_racket, offcentre2, m_eff):
    """The ball after the strings: unit normal n_out towards the ball, the strings' point moving at v_racket, the
    off-centre measure offcentre2 = (la / STRUNG_A)^2 + (lb / STRUNG_B)^2 <= 1, the robot's effective mass m_eff at the
    point. Returns (v_out, w_out, e (the strings' restitution there), e_A (apparent), impulse on the ball (N s, world))."""
    e = E_STRINGS * (1.0 - OFFCENTRE_LOSS * offcentre2)
    eA = apparent_e(e, m_eff)
    vr = np.asarray(v_racket, float)
    vb = np.asarray(v_ball, float)
    u = tuple(float(x) for x in vb - vr)
    u2, w2 = impact(u, tuple(float(x) for x in w_ball), tuple(float(x) for x in n_out), max(eA, 0.0), MU_RACKET)
    v_out = np.array(u2) + vr
    J = BALL_M * (v_out - vb)                      # the impulse the strings gave the ball; the racket gets -J
    return tuple(float(x) for x in v_out), tuple(float(x) for x in w2), e, eA, J


def gain_bound(v_in_n: float, v_racket_n: float, e: float = E_STRINGS) -> float:
    """The largest normal exit speed real physics allows (the gain probe): (1 + e) v_racket,n + e |v_in,n|."""
    return (1.0 + e) * max(v_racket_n, 0.0) + e * abs(v_in_n)


# ---------------------------------------------------------------------- the court's areas (ITF Rules 1, 17; own frame)
def in_box(x, y, half):
    """In the RECEIVER's own frame: the service court diagonally opposite a server on its `half` (the server's right
    half faces the receiver's right service court, x >= 0; lines are in)."""
    lo, hi = (0.0, COURT_X) if half == "right" else (-COURT_X, 0.0)
    return lo <= x <= hi and -SERVICE_Y <= y < 0.0


def in_court(x, y, side):
    """side +1: the opponent's singles court (y > 0), -1: one's own (lines are in)."""
    return abs(x) <= COURT_X and (0.0 < side * y <= COURT_Y)


def toss_vz(height):
    """The upward speed that makes a ball tossed straight up rise `height` m (the integrator with drag; bisection)."""
    if height <= 0:
        return 0.0
    lo, hi = 0.0, 2.0 * math.sqrt(2 * GRAV * height) + 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        p, v, w, z = (0.0, -20.0, 10.0), (0.0, 0.0, mid), (0.0, 0.0, 0.0), 10.0
        while v[2] > 0:
            p, v, w, _ = ball_advance(p, v, w)
            z = max(z, p[2])
        lo, hi = (mid, hi) if z - 10.0 < height else (lo, mid)
    return round(0.5 * (lo + hi), 9)


def drop_rebound(e: float, ball: dict | None = None, h0: float = 2.54) -> float:
    """The ITF rebound test (Appendix I) in this simulator: the ball (court.BALLS entry; default the venue's) dropped
    from h0 (its bottom) onto a rigid floor of restitution e, with its own drag; the height its bottom rebounds to."""
    b = C.BALL if ball is None else ball
    k = 0.5 * RHO * b["c_d"] * math.pi * b["radius"] ** 2 / b["mass"]
    r = b["radius"]
    z, vz = h0 + r, 0.0
    while True:                                   # down
        vz += (-GRAV - k * abs(vz) * vz) * PHYS_DT
        z += vz * PHYS_DT
        if z <= r:
            break
    vz = -e * vz
    z = r
    top = z
    while vz > 0:                                 # up
        vz += (-GRAV - k * abs(vz) * vz) * PHYS_DT
        z += vz * PHYS_DT
        top = max(top, z)
    return top - r


def e_for_rebound(height: float, ball: dict) -> float:
    """The restitution that makes drop_rebound give `height` (bisection)."""
    lo, hi = 0.3, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if drop_rebound(mid, ball) < height else (lo, mid)
    return 0.5 * (lo + hi)
