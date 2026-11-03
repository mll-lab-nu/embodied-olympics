"""The venue and the shuttle of G1 badminton (numpy only; the players' toolkit ships this file unchanged).

Frame: a robot's own frame, x to its right, y towards the net and the opponent, z up; its half is y < 0, the net is the
plane y = 0. The match keeps the shuttle in robot A's frame; robot B's frame is A's turned 180 degrees about z
(mirror(): x, y -> -x, -y).

The court is the BWF court with every line at SCALE of its length (BWF Laws 1.1-1.6) and the net at its BWF height
(Law 1.10: 1.524 m at the centre; the posts on the doubles side lines). Why a smaller court and how SCALE was chosen:
sport.toml [[deviations]] D8, README.md (the feasibility gate). The shuttle is a point mass under gravity and the
real shuttle's quadratic drag (terminal speed 6.8 m/s: dv/dt = g - K |v| v, K = g / V_TERM^2), integrated at 1 ms;
no spin, no wind, no bounce (the rally ends when it reaches the floor).
"""
from __future__ import annotations

import math
import os

import numpy as np

# ---------------------------------------------------------------------------------------------- the shuttle
GRAV = 9.81
V_TERM = 6.8                                   # m/s: a feather shuttle's terminal speed (Cooke 1996: 6.7-6.9 m/s)
K_DRAG = GRAV / V_TERM ** 2                    # 0.212 per metre
SHUTTLE_DT = 0.001                             # s: the shuttle's integration step, its own (the robots' physics step is
                                               # sport.toml [timing] physics_dt_s, 2 ms: the shuttle steps twice per it)

# ---------------------------------------------------------------------------------------------- the court
SCALE = 0.4                                    # the court's lengths x SCALE of the BWF court (D8; the feasibility gate)
NET_TOP = 1.524                                # BWF Law 1.10 (kept: a human-sized robot)
SPOTS = os.environ.get("BMG1_SPOTS", "forehand")   # where the referee places the robots before a serve (D4): "forehand"
                                               # = FOREHAND_SHIFT left of the service court's middle (a right-handed robot
                                               # meets most of its court with its forehand), "central" = 0.3 x scale m
                                               # from the centre line (the 10-21 build)
FOREHAND_SHIFT = 0.25                          # m: the pelvis this far left of its service court's middle (the
                                               # platform's stances meet contacts 0.3 m left to 0.75 m right of it)


class Court:
    """The court's lines at a scale of the BWF court (a robot's own frame: its half y < 0)."""

    def __init__(self, scale: float = SCALE, net_top: float = None, spots: str = None):
        self.scale = s = float(scale)
        self.spots = SPOTS if spots is None else spots
        self.X = 2.59 * s                       # singles side lines |x| (BWF singles court 5.18 m wide)
        self.Y = 6.70 * s                       # back lines |y| (13.40 m long); also the singles long service line
        self.POST_X = 3.05 * s                  # the posts on the doubles side lines (6.10 m apart)
        self.SHORT = 1.98 * s                   # short service lines |y| (1.98 m from the net)
        self.SPOT = (0.3 * s, -4.0 * s)         # where a robot stands before a serve, in its right service court
        self.NET_TOP = NET_TOP if net_top is None else float(net_top)

    def in_court(self, x, y, side: int) -> bool:
        """side +1: the far half (the opponent's), -1: the near half (lines are in)."""
        return abs(x) <= self.X and 0.0 < side * y <= self.Y

    def in_service(self, x, y, right: bool) -> bool:
        """A receiver's service court in the RECEIVER's frame (its half y < 0): between the short service line and the
        back line, its right court x >= 0 (lines are in). Laws 9.1, 10.1: the serve lands in the court diagonally
        opposite the server's, the receiver's right court when the server's score is even."""
        return (0.0 <= x <= self.X if right else -self.X <= x <= 0.0) and -self.Y <= y <= -self.SHORT

    def spot(self, right: bool) -> np.ndarray:
        """A robot's pelvis before a serve (own frame): in its right service court when the server's score is even."""
        if self.spots == "forehand":
            mid = 0.5 * self.X if right else -0.5 * self.X
            return np.array([mid - FOREHAND_SHIFT, self.SPOT[1]])
        return np.array([self.SPOT[0] if right else -self.SPOT[0], self.SPOT[1]])

    def describe(self) -> dict:
        return {"scale_of_bwf": self.scale, "spots": self.spots, "singles_half_width_m": round(self.X, 4), "half_length_m": round(self.Y, 4),
                "posts_x_m": round(self.POST_X, 4), "short_service_line_m": round(self.SHORT, 4),
                "net_top_m": self.NET_TOP, "serve_spot_right_court_xy": [round(float(x), 4) for x in self.spot(True)],
                "serve_spot_left_court_xy": [round(float(x), 4) for x in self.spot(False)]}


COURT = Court()


def mirror(p) -> np.ndarray:
    """A point or velocity from one robot's frame to the other's (180 degrees about z)."""
    p = np.asarray(p, float)
    return np.array([-p[0], -p[1], p[2]]) if p.shape == (3,) else np.array([-p[0], -p[1]])


# ---------------------------------------------------------------------------------------------- flight
def sh_step(p, v):
    """One SHUTTLE_DT (1 ms) step of the shuttle (python floats; semi-implicit Euler)."""
    vx, vy, vz = v
    c = K_DRAG * math.sqrt(vx * vx + vy * vy + vz * vz) * SHUTTLE_DT
    vx -= c * vx
    vy -= c * vy
    vz -= GRAV * SHUTTLE_DT + c * vz
    return (p[0] + vx * SHUTTLE_DT, p[1] + vy * SHUTTLE_DT, p[2] + vz * SHUTTLE_DT), (vx, vy, vz)


def net_cross(p, p1, court: Court = COURT):
    """(x, z, outside) where the step p -> p1 crosses the net plane and does not pass over the net: below the net top
    between the posts, or anywhere outside the posts (BWF Law 13.3.2: passing outside the posts is not passing over
    the net; G1FIX / D-exg1-d, Chi 11-02; outside: True); else None."""
    if (p[1] > 0) != (p1[1] > 0) and p[1] != p1[1]:
        f = p[1] / (p[1] - p1[1])
        z = p[2] + f * (p1[2] - p[2])
        x = p[0] + f * (p1[0] - p[0])
        if abs(x) > court.POST_X:
            return x, z, True
        if z < court.NET_TOP:
            return x, z, False
    return None


def predict(p, v, court: Court = COURT, n_max: int = 8000):
    """Shuttle-only flight from (p, v): (P, V, how) with P, V (N, 3) after 1..N steps of SHUTTLE_DT (1 ms), until the
    floor (how "floor", inclusive) or the net (how "net": the step that crossed the net plane below its top)."""
    p = tuple(float(x) for x in p)
    v = tuple(float(x) for x in v)
    P, V = [], []
    how = "air"
    for _ in range(n_max):
        p1, v1 = sh_step(p, v)
        P.append(p1)
        V.append(v1)
        if net_cross(p, p1, court) is not None:
            how = "net"
            break
        p, v = p1, v1
        if p[2] <= 0.0:
            how = "floor"
            break
    return np.array(P), np.array(V), how


def flight_table(p0, heading, thetas_deg, speeds, dt=0.002, t_max=4.0):
    """Vectorised planar flights from p0 along `heading` (unit xy) for every (theta, speed): the horizontal range at
    the floor, the height at the net plane y = 0 (nan if never crossed), the flight time. A solver's table (2 ms
    steps); the flight itself is the 1 ms 3-D integration."""
    th = np.deg2rad(np.asarray(thetas_deg, float))[:, None]
    sp = np.asarray(speeds, float)[None, :]
    vh = (np.cos(th) * sp).ravel()
    vz = (np.sin(th) * sp).ravel()
    n = vh.size
    h = np.zeros(n)
    z = np.full(n, float(p0[2]))
    s_net = (-p0[1] / heading[1]) if abs(heading[1]) > 1e-9 else np.inf
    rng_, znet, tf = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    alive = np.ones(n, bool)
    for i in range(int(t_max / dt)):
        s = np.sqrt(vh * vh + vz * vz)
        c = K_DRAG * s * dt
        vh = vh - c * vh
        vz = vz - GRAV * dt - c * vz
        h1, z1 = h + vh * dt, z + vz * dt
        cross = alive & (h < s_net) & (h1 >= s_net)
        if cross.any():
            f = (s_net - h[cross]) / (h1[cross] - h[cross])
            znet[cross] = z[cross] + f * (z1[cross] - z[cross])
        land = alive & (z1 <= 0.0)
        if land.any():
            f = z[land] / (z[land] - z1[land])
            rng_[land] = h[land] + f * (h1[land] - h[land])
            tf[land] = (i + f) * dt
            alive &= ~land
        h, z = h1, z1
        if not alive.any():
            break
    shp = (len(thetas_deg), len(speeds))
    return rng_.reshape(shp), znet.reshape(shp), tf.reshape(shp)


def solve_launch(p0, target, thetas, vmax, net_margin=0.15, vmin=1.0, net_top=None, n_speeds=100, dt=0.002):
    """Launch velocities from p0 that land at `target` (xy) and pass the net top by at least net_margin: one per launch
    angle (degrees above the horizontal, in the order given) that works. [(theta, speed, v (3,), flight time)].
    n_speeds, dt: the table's resolution (a coarser one for a quick search)."""
    p0, target = np.asarray(p0, float), np.asarray(target, float)
    d = target - p0[:2]
    H = float(np.linalg.norm(d))
    if H < 1e-6:
        return []
    hd = d / H
    speeds = np.linspace(vmin, vmax, int(n_speeds))
    R, ZN, TF = flight_table(p0, hd, thetas, speeds, dt=dt)
    crosses = (p0[1] > 0) != (target[1] > 0)
    out = []
    for i, th in enumerate(thetas):
        r = R[i]
        ok = np.isfinite(r)
        if not ok.any():
            continue
        r_ok, s_ok, zn, tf = r[ok], speeds[ok], ZN[i][ok], TF[i][ok]
        j = np.nonzero(r_ok >= H)[0]
        if len(j) == 0:
            continue
        j = int(j[0])
        if j == 0:
            v, f, j0 = s_ok[0], 0.0, 0
        else:
            f = (H - r_ok[j - 1]) / (r_ok[j] - r_ok[j - 1])
            v, j0 = s_ok[j - 1] + f * (s_ok[j] - s_ok[j - 1]), j - 1
        if crosses:
            z_net = zn[j0] + f * (zn[j] - zn[j0]) if j > 0 else zn[0]
            if not np.isfinite(z_net) or z_net < (NET_TOP if net_top is None else net_top) + net_margin:
                continue
        t_f = tf[j0] + f * (tf[j] - tf[j0]) if j > 0 else tf[0]
        thr = math.radians(th)
        vel = np.array([hd[0] * v * math.cos(thr), hd[1] * v * math.cos(thr), v * math.sin(thr)])
        out.append((float(th), float(v), vel, float(t_f)))
    return out


# ---------------------------------------------------------------------------------------------- the serve
TOSS_REACH, TOSS_Z, TOSS_H_MAX = 1.0, (0.5, 1.8), 0.5   # m: the toss point near the server's pelvis, its height, the rise
SERVE_MAX_Z = 1.15                             # Law 9.1.6: the whole shuttle below 1.15 m at the hit (judged at its point)
READY_STEPS = 100                              # 1 s after play resumes the receiver is ready (the serve opens)
SERVE_WINDOW_STEPS = 300                       # then the server has 3 s to toss (undue delay, Law 9.1.1, D6)
SETTLE_STEPS = 60                              # the robots stand 0.6 s after their placement (FALCON settles) first


def toss_problem(p, h, pelvis) -> str | None:
    """Why a toss (point p in the server's frame, rise h) is not allowed for a server whose pelvis is at `pelvis`."""
    p = np.asarray(p, float)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        return "the toss point must be 3 finite numbers"
    if not (isinstance(h, (int, float)) and math.isfinite(h) and 0.0 <= h <= TOSS_H_MAX):
        return f"the toss height must be 0-{TOSS_H_MAX} m (0: released from rest)"
    if not TOSS_Z[0] <= p[2] <= TOSS_Z[1]:
        return f"the toss point must be {TOSS_Z[0]}-{TOSS_Z[1]} m high"
    d = float(np.hypot(p[0] - pelvis[0], p[1] - pelvis[1]))
    if d > TOSS_REACH:
        return f"the toss point must be within {TOSS_REACH} m (horizontally) of your pelvis; it is {d:.2f} m away"
    if p[1] > -0.5:
        return "the toss point must be on your half, y <= -0.5"
    return None


def toss_vz(h) -> float:
    """The upward speed that makes a shuttle rise h metres under gravity and quadratic drag (exact for the continuous
    model: h = V_TERM^2 / (2 g) ln(1 + vz^2 / V_TERM^2))."""
    return float(V_TERM * math.sqrt(math.expm1(2.0 * GRAV * float(h) / V_TERM ** 2)))


def fall_time(z0, z1) -> float:
    """Seconds a shuttle released from rest at height z0 takes to fall to z1."""
    p, v, t = (0.0, -1.0, float(z0)), (0.0, 0.0, 0.0), 0.0
    while p[2] > z1:
        p, v = sh_step(p, v)
        t += SHUTTLE_DT
    return t
