"""The racket meets the shuttle (numpy only; the players' toolkit ships this file unchanged): a rigid-body impact.

No gain, no multiplier: the shuttle (a point of mass M_SHUTTLE) and the racket (the robot's effective mass at the
contact point, from its own model: m_n = 1 / (n' J M^-1 J' n), J the contact point's Jacobian, M the robot's mass
matrix; arm, racket and body included) exchange an impulse along the string face's normal n and, by Coulomb friction,
along the face:
    u    = (v_head - v_in) . n_out                    the approach speed (n_out: the face the head moves towards)
    J_n  = (1 + e) mu_n u,          mu_n = 1 / (1 / M_SHUTTLE + 1 / m_n)
    w    = the shuttle's slip along the face relative to the head; J_t = min(mu_t |w|, MU J_n) against the slip
    v_out = v_in + (J_n n_out - J_t w / |w|) / M_SHUTTLE        the racket gets the opposite impulse
The strung area is the oval inside the frame (racket.xml: the frame 0.20 x 0.23 m, the strings an ellipse of half axes
HEAD_W across the face and HEAD_H along the shaft). A contact at (w, h) from the head centre (w across the face: the
racket site's y axis; h along the shaft: its z axis) lies rho = sqrt((w / HEAD_W)^2 + (h / HEAD_H)^2) of the way to the
strings' edge (rim()). The string bed's coefficient of restitution with the shuttle is E_CENTRE at the head centre and
falls off towards the frame: e = E_CENTRE (1 - E_EDGE_LOSS rho^2). A shuttle that crosses the string plane outside
the oval (rho > 1) is not hit (the frame itself is not modelled as a hitting surface). With m_n >> M_SHUTTLE a centred hit sends a resting shuttle away at (1 + e) ~ 1.5 x the head's normal
speed (the usual "the shuttle leaves at about 1.5 x the racket head's speed" of the sports-science literature); an
incoming shuttle rebounds at e x its normal speed.

solve() is the inverse used by the platform's players and offered to yours: the head state that sends a shuttle
arriving at v_in away at v_out without slip (the head's velocity along the face equals the shuttle's, so no friction
acts), for a nominal effective mass.
"""
from __future__ import annotations

import numpy as np

M_SHUTTLE = 0.0051           # kg: BWF Law 2.6 (4.74-5.50 g)
HEAD_W = 0.085               # m: the strung oval's half-width, across the face (racket.xml "strings": the frame's inside)
HEAD_H = 0.10                # m: the strung oval's half-height, along the shaft (the racket head 0.23 x 0.20 m outside)
R_HEAD = HEAD_H              # m: the strung area's largest half axis (r / R_HEAD is rho on the shaft's axis)
E_CENTRE = 0.52              # the string bed's restitution with a shuttle at the head centre (ESTIMATE, sport.toml D9)
E_EDGE_LOSS = 0.30           # e falls by this share at the strings' edge (rho = 1) (off-centre hits lose speed: ~5 % within 1 SD of
                             # the mean impact point in 2 386 measured smashes, Nicholls et al.)
MU = 0.4                     # Coulomb friction between the cork and the strings (ESTIMATE)
M_NOMINAL = 0.25             # kg: the nominal effective mass solve() assumes (the G1 arm and racket: 0.12-0.6 kg
                             # measured over the strokes of the feasibility gate; the ratio m/(m + M_SHUTTLE) moves
                             # the exit speed by under 3 % over that range)


def rim(w: float, h: float) -> float:
    """rho: how far a point of the string plane at w across the face and h along the shaft (m, from the head centre)
    lies towards the strings' oval edge (0 at the centre, 1 on the edge; > 1 outside the strung area: no hit)."""
    return float(np.hypot(float(w) / HEAD_W, float(h) / HEAD_H))


def restitution(r: float = 0.0, rho: float | None = None) -> float:
    """e at a contact rho of the way to the strings' edge (rim()); without rho, r (m) is taken along the shaft's axis
    (rho = r / R_HEAD)."""
    x = float(r) / R_HEAD if rho is None else float(rho)
    return E_CENTRE * (1.0 - E_EDGE_LOSS * min(1.0, x) ** 2)


def impact(v_head, v_in, n, m_n: float, m_t: float | None = None, r: float = 0.0, rho: float | None = None):
    """The shuttle's velocity after the hit and the impulse on the shuttle (N s, world): (v_out, impulse, info).
    v_head: the racket's velocity at the contact point; v_in: the shuttle's; n: the face normal (either face);
    m_n, m_t: the robot's effective mass at the point along n and along the slip (m_t defaults to m_n); rho (or r):
    where on the strings (restitution())."""
    v_head, v_in, n = (np.asarray(x, float) for x in (v_head, v_in, n))
    n = n / np.linalg.norm(n)
    rel = v_head - v_in
    n_out = n if float(rel @ n) >= 0.0 else -n
    u = float(rel @ n_out)
    if u <= 0.0:
        return v_in.copy(), np.zeros(3), {"approach": u, "e": 0.0}
    e = restitution(r, rho)
    mu_n = 1.0 / (1.0 / M_SHUTTLE + 1.0 / float(m_n))
    jn = (1.0 + e) * mu_n * u
    slip = -(rel - (rel @ n_out) * n_out)             # the shuttle's velocity along the face relative to the head
    s = float(np.linalg.norm(slip))
    jt_vec = np.zeros(3)
    if s > 1e-9:
        mu_t = 1.0 / (1.0 / M_SHUTTLE + 1.0 / float(m_t if m_t is not None else m_n))
        jt_vec = -min(mu_t * s, MU * jn) * slip / s
    imp = jn * n_out + jt_vec
    return v_in + imp / M_SHUTTLE, imp, {"approach": u, "e": e, "normal_impulse": jn, "slip": s,
                                         "stuck": bool(s <= 1e-9 or mu_t * s <= MU * jn) if s > 1e-9 else True}


def solve(v_in, v_out, m_n: float = M_NOMINAL, r: float = 0.0, rho: float | None = None):
    """The racket state (face normal n, head velocity v_head) that sends a shuttle arriving at v_in away at v_out with no
    slip on the face (so no friction): n along v_out - v_in, the head's velocity along the face that of the shuttle, its
    normal speed from the restitution. (n, v_head)."""
    v_in, v_out = np.asarray(v_in, float), np.asarray(v_out, float)
    d = v_out - v_in
    dv = float(np.linalg.norm(d))
    if dv < 1e-9:
        raise ValueError("v_out equals v_in: no hit")
    n = d / dv
    k = (1.0 + restitution(r, rho)) / (1.0 + M_SHUTTLE / float(m_n))   # dv = k (v_head - v_in) . n
    vn_in = float(v_in @ n)
    v_head = v_in - vn_in * n + (vn_in + dv / k) * n
    return n, v_head
