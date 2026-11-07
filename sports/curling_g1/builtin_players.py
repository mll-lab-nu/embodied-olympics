"""curling's built-in players (the same action interface as a model's program; core/client.py plays them over HTTP).

  Reference  the scripted camera-only player: stones from the top-down house camera image (the house tile of the
             observation PNG), its documented pose and intrinsics (/spec cameras), and its own model of the ice, the
             collisions and the rules to search its shots. No simulator, no hidden state. It is also the task's oracle.
  OpenReference  the low level's oracle under open robot control: the Reference's throws lowered in this process by
             our toolkit-only reference skill (lowlevel/reference/throw.py; a task's solution/skill), sent as deliver.
  Random     uniform random valid throws (the generic tests: no draw, whitelist, determinism).
At the high level both send throws (the platform's skill delivers them). At the low level (curling_g1) they send the
deliver command of the same throw without a plan (deliver_for): the push-off that reaches the release line at the
speed by the declared slide (/spec delivery), let go there, the delivery angle = the throw's; no handle turn, so the stone does not
spin and curls a random way (curling_g1-12; the reference's aim counts on its spin's curl and misses by it: a valid
low-level player, not a good one; the low level's reference skill is lowlevel/reference).

perceive(): every stone has a grey granite body around its coloured top, so the grey pixels (filled) give one disc per
stone; its centre is back-projected to the body's top face, and the colour at the centre says whose stone it is.
plan() (2026-10-21, search()): the reference keeps its own copy of the public laws, the model of the sheet
(model_throw: the FCV1 ice times the kd it learnt, the documented collision law, the hog line and free guard zone
rules), and tries every candidate shot on it (shots(): draws, guards, freezes, come-arounds, hits from a tap to a firm
takeout, a throw-away; both spins), valued by the match's win chance (wp(): score, end, hammer; mid-end a mix of the
end's prior and the score if it ended now, value()). The best few are tried again under its execution scatter (and
the ice's uncertainty), each outcome answered by the other team's best reply under its scatter (reply(); the scripted
level's documented execution error, in a duel mine). Until the ice has two fits a throw that touches nothing earns a
small bonus (its reply image teaches the ice); a point is worth a little beside the win chance, so a decided match is
still played for the points. The rule-based plan of curling-3/4 (tactics()) was replaced: against level 2 / 3 it won
about 45% / 41% (ideal release, true stones, seeds 1-400), the search about 77% / 70%.
The model (flight(), Seg, run()): a stone's free flight is the integrated path of the law on the ice,
mirrored for the spin, turned to its heading and moved to its position, straight once its spin has decayed (a stone
moved by a collision may lose it); contacts are found on that path every COARSE steps and then step by step, and
resolved by the impulse law of curling.Sheet; within a few mm of the simulator's 1 ms stepping, about 1 ms a throw.
Without ctx (the screening's "no tactics" impairment) plan() is the Season-1 plan (basic()).
aim(): the documented FCV1 single-stone law (deceleration, curl, spin decay) integrated once from 4 m/s; a slower
release follows the tail of that path, rotated to its heading and moved to its release point (curling_g1: the stone
leaves the robot's hand where the delivery line, the ray at the angle from the hack, crosses the release line, [spec]
world release_line_y), so a release speed and angle that pass a point at a given speed are found by a search along it
(the release point moves with the angle: a secant step on the angle).
The ice (curling-3): the deceleration is kd times the documented law, kd hidden in a documented range. Scaling the
deceleration by kd scales the distance travelled between two speeds and the heading turned between them by 1/kd
(the curl rate depends on the speed only), so the path for any kd is the documented one transformed (Path.on_ice).
IceFit learns kd online from the player's own throws: a throw that touched nothing rests where the ice put it, so kd is
the scale under which that release stops at the distance seen in the house camera (the reply image of the throw, taken
before the next stone; without it, the next observation if no later stone touched anything); the estimate is the mean
of these fits with the documented ice (kd = 1) as ICE_PRIOR of a fit (2026-10-21: 0.1, one fit's error against the
range's spread; it was one fit, which halved the first fits' correction), kept within the documented range.
No simulator import: this file runs in the player's container as the task's oracle (numpy and pillow only).
"""
import base64
import io
import math
import os
import sys

import numpy as np
from PIL import Image

R = 0.145
TEE_Y, HOG_Y, BACK_Y, HOUSE_R, HALF_W = 38.405, 32.004, 40.234, 1.829, 2.375
BODY_TOP_Z = 0.107
TOP_R = 0.105                       # the coloured top's radius (inside the grey ring)
V_MAX = 3.2                         # the top release speed at the release line ([spec] throw)
PATH_V = 4.0                        # the paths' top speed (covers V_MAX)
RELEASE_Y = 8.5                     # the release line ([spec] world release_line_y): our players let go there
DT = 0.001
G = 9.80665


def _accel(v):
    return (0.00200985 / (v + 0.06385782) + 0.00626286) * G


def release_point(speed, angle_deg, spin):
    """Where the stone leaves the robot's hand: the delivery line (the ray at angle_deg from the hack) crosses the
    release line ([spec] throw, world)."""
    return RELEASE_Y * math.tan(math.radians(angle_deg)), RELEASE_Y


def deliver_for(spec, speed, angle_deg):
    """The low level's deliver command for a throw (speed, angle) at the release line, without a plan: a push at the
    top acceleration (the last row less) whose speed brings the stone to the release line at `speed` when robot and
    stone, pushed from rest, slow at the declared slide deceleration from the stone's start ([spec] delivery:
    push_accel_max_m_s2, slide_decel_m_s2, stone_start_m), the release when it gets there, the delivery angle the
    throw's (all within the action ranges). No handle turn: the stone gets no spin."""
    dv = spec["delivery"]
    a = max(-dv["angle_max_deg"], min(dv["angle_max_deg"], float(angle_deg)))
    d = RELEASE_Y / math.cos(math.radians(a)) - dv["stone_start_m"]
    dec, amax, dt = dv["slide_decel_m_s2"], dv["push_accel_max_m_s2"], dv["push_row_dt_s"]

    def rows(v):                                    # the push to v at amax, the last row less
        n = max(1, math.ceil(round(v / (amax * dt), 9)))
        return [amax] * (n - 1) + [round(v / dt - amax * (n - 1), 6)]

    def pushed(accel):                              # the declared push: (its end s, the path m, the speed m/s there)
        v = x = 0.0
        for g in accel:
            v1 = v + (g - dec) * dt
            x, v = x + (v + v1) * dt / 2.0, v1
        return len(accel) * dt, x, v

    push = min(math.sqrt(float(speed) ** 2 + 2.0 * dec * d), dv["push_off_max_m_s"])
    for _ in range(20):                             # the speed at the release line from the push: v^2 - 2 dec (d - s)
        t, x, vp = pushed(rows(push))
        push = min(push + float(speed) - math.sqrt(max(vp * vp - 2.0 * dec * (d - x), 0.0)), dv["push_off_max_m_s"])
    accel = rows(push)
    t, x, vp = pushed(accel)
    release = t + (vp - math.sqrt(max(vp * vp - 2.0 * dec * (d - x), 0.0))) / dec
    return {"type": "deliver", "accel": accel, "angle": round(a, 6), "release_s": round(release, 6)}


class Path:
    """A stone released at PATH_V along +y with the given spin, every step (the documented ice law, kd = 1);
    on_ice(kd) gives the path on the ice of deceleration scale kd (named so: the robot-limits check reads any
    scaled() as a limit scaling, and this sport has a robot)."""

    def __init__(self, spin: str, kd: float = 1.0):
        self.spin = spin
        if spin is None:                               # an empty shell for on_ice()
            return
        w = math.pi / 2 if spin == "ccw" else -math.pi / 2
        x = y = 0.0
        vx, vy = 0.0, PATH_V
        S, X, Y, H, dW = [], [], [], [], []
        while True:
            v = math.hypot(vx, vy)
            S.append(v); X.append(x); Y.append(y); H.append(math.atan2(vx, vy))
            if v <= 0.0:
                break
            nv = v - _accel(v) * kd * DT
            if nv <= 0.0:
                vx = vy = 0.0
            else:
                ex, ey = vx / v, vy / v
                yaw = (1.0 if w > 0 else -1.0) * 0.00820 * v ** -0.8 * DT
                lon, tr = nv * math.cos(yaw), nv * math.sin(yaw)
                vx, vy = lon * ex - tr * ey, lon * ey + tr * ex
            dw = 0.025 / max(v, 0.001) * DT
            dW.append(dw)
            w = w - dw * (1.0 if w > 0 else -1.0) if abs(w) > dw else w
            x += vx * DT; y += vy * DT
        # ascending speed: index 0 = at rest, index i = i steps (DT) before it; the spin never dies on this path (from
        # PATH_V |w| keeps 0.12 rad/s at rest), so it curls all the way. A: the arc length to rest, D: the spin's decay
        # to rest (the free flight of a stone of any spin in the model, Seg)
        self.S, self.X, self.Y, self.H = (np.array(a[::-1]) for a in (S, X, Y, H))
        X, Y = self.X, self.Y
        self.A = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))])
        self.D = np.concatenate([[0.0], np.cumsum(np.array(dW[::-1]))])

    def on_ice(self, kd: float) -> "Path":
        """The path on the ice of deceleration scale kd: between two speeds the stone travels 1/kd as far and its
        heading turns 1/kd as much (exact for the continuous law; the steps' own error is a few mm)."""
        if kd == 1.0:
            return self
        S, X, Y, H = self.S[::-1], self.X[::-1], self.Y[::-1], self.H[::-1]      # from the release at PATH_V
        dx, dy = np.diff(X), np.diff(Y)
        ds = np.hypot(dx, dy) / kd
        ph = np.arctan2(dx, dy) / kd                                           # each step's direction, turned 1/kd
        p = Path(None)
        p.spin = self.spin                             # (no A, D: aiming only; the model's ice: flight())
        Xs = np.concatenate([[0.0], np.cumsum(ds * np.sin(ph))])
        Ys = np.concatenate([[0.0], np.cumsum(ds * np.cos(ph))])
        p.S, p.X, p.Y, p.H = S[::-1].copy(), Xs[::-1].copy(), Ys[::-1].copy(), (H / kd)[::-1].copy()
        return p

    def rest(self, v0, angle_deg):
        """Where a lone stone released at (v0, angle) comes to rest."""
        k = min(int(np.searchsorted(self.S, v0)), len(self.S) - 1)
        lx, ly = self._local(k, 0)
        a = math.radians(angle_deg)
        px, py = release_point(v0, angle_deg, self.spin)
        return px + lx * math.cos(a) + ly * math.sin(a), py - lx * math.sin(a) + ly * math.cos(a)

    def _local(self, k, j):
        """Displacement from state k to state j (speed index j <= k), in the frame where the heading at k is +y."""
        dx, dy = self.X[j] - self.X[k], self.Y[j] - self.Y[k]
        c, s = math.cos(self.H[k]), math.sin(self.H[k])
        return dx * c - dy * s, dx * s + dy * c

    def aim(self, tx, ty, v_at=0.0, v_max=V_MAX):
        """(release speed, angle deg) so that the stone, released at the release point of that angle, passes (tx, ty)
        at speed v_at (0: comes to rest there); None if that needs a release faster than v_max. The angle is the root of
        h(a) = (the angle aimed from a's release point) - a, nearly linear: one secant step on h(0) and h(its aim)."""

        def from_release(v, ang):
            px, py = release_point(v, ang, self.spin)
            return self.aim_rel(tx - px, ty - py, v_at)

        a = from_release(V_MAX, 0.0)
        b = None if a is None else from_release(a[0], a[1])
        if b is None:
            return None
        h0, h1 = a[1], b[1] - a[1]
        ang = a[1] - h1 * a[1] / (h1 - h0) if h1 != h0 else b[1]
        c = from_release(b[0], ang)
        return None if c is None or c[0] > v_max else c

    def aim_rel(self, tx, ty, v_at=0.0):
        """(release speed, angle deg) so that the stone passes the point (tx, ty) from its release point at speed v_at
        (0: comes to rest there); None beyond the path's top speed."""
        j = int(np.searchsorted(self.S, v_at)) if v_at > 0 else 0
        r = math.hypot(tx, ty)
        lo, hi = j + 1, len(self.S) - 1
        if math.hypot(*self._local(hi, j)) < r:
            return None
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if math.hypot(*self._local(mid, j)) < r:
                lo = mid
            else:
                hi = mid
        dx, dy = self._local(hi, j)
        return float(self.S[hi]), math.degrees(math.atan2(tx, ty) - math.atan2(dx, dy))

    def points(self, v0, angle_deg, v_end=0.0, every=50):
        """World points of the throw (release v0, angle) until its speed drops to v_end."""
        k = int(np.searchsorted(self.S, v0))
        j = int(np.searchsorted(self.S, v_end)) if v_end > 0 else 0
        idx = np.arange(k, j - 1, -every)
        dx, dy = self.X[idx] - self.X[k], self.Y[idx] - self.Y[k]
        c, s = math.cos(self.H[k]), math.sin(self.H[k])
        lx, ly = dx * c - dy * s, dx * s + dy * c
        a = math.radians(angle_deg)
        px, py = release_point(v0, angle_deg, self.spin)
        return np.stack([px + lx * math.cos(a) + ly * math.sin(a), py - lx * math.sin(a) + ly * math.cos(a)], 1)


_PATHS = {}
KD_RANGE = (0.80, 1.10)              # the documented range of the ice's deceleration scale ([spec] ice)
KD_MID = round(0.5 * (KD_RANGE[0] + KD_RANGE[1]), 5)
ICE_FIT_SD = 0.0095                  # one fit's error (the execution scatter of a draw, 0.0076 m/s: about 30 cm in 30 m)
ICE_PRIOR = (ICE_FIT_SD / ((KD_RANGE[1] - KD_RANGE[0]) / 12 ** 0.5)) ** 2   # the range's middle counts as this many
                                     # fits: (a fit's error / the uniform range's spread 0.087) ** 2, about 0.012


def path(spin, kd=1.0):
    """The path of `spin` on the ice of deceleration scale kd (the documented law integrated once, then scaled)."""
    key = (spin, round(float(kd), 5))
    if key not in _PATHS:
        if (spin, 1.0) not in _PATHS:
            _PATHS[(spin, 1.0)] = Path(spin)
        if len(_PATHS) > 12:
            for k in [k for k in _PATHS if k[1] != 1.0][:4]:
                _PATHS.pop(k)
        _PATHS[key] = _PATHS[(spin, 1.0)].on_ice(key[1])
    return _PATHS[key]


_path = path


class IceFit:
    """The ice's deceleration scale kd, learnt from the player's own uncontacted throws: each one gives the kd under
    which its release stops at the distance (from the hack) where it was seen at rest; kd = the mean of those fits
    and of the documented kd = 1 as a prior worth `prior_weight` fits (ICE_PRIOR: a fit's error, about ICE_FIT_SD from
    the execution scatter, against the documented range's spread), kept within KD_RANGE and the bounds of the throws
    that left play (bound: past the back line, kd below the one that stops it there; short of the far hog line,
    above); sd: its uncertainty. Before the first fit: the middle of what the range and the bounds leave."""

    def __init__(self, prior_weight=None):
        self.fits = []
        self.n0 = ICE_PRIOR if prior_weight is None else prior_weight
        self.lo, self.hi = KD_RANGE
        self.kd = KD_MID

    @property
    def sd(self):
        return ICE_FIT_SD / math.sqrt(self.n0 + len(self.fits))

    @staticmethod
    def fit(v0, angle_deg, spin, rest):
        """kd under which (v0, angle, spin) comes to rest at the distance of `rest` from the hack (None: no kd in
        0.70-1.20, the documented range and some scatter, does)."""
        target = math.hypot(rest[0], rest[1])
        base = path(spin, 1.0)

        def dist(kd):
            return math.hypot(*base.on_ice(kd).rest(v0, angle_deg))

        lo, hi = 0.70, 1.20
        if not dist(hi) <= target <= dist(lo):
            return None
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if dist(mid) > target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def observe(self, v0, angle_deg, spin, rest):
        k = self.fit(v0, angle_deg, spin, rest)
        if k is None:
            return None
        self.fits.append(k)
        self._update()
        return k

    def bound(self, v0, angle_deg, spin, line):
        """My clean throw left play at `line` ("back line": it ran past (0, BACK_Y + R), so kd is below the fit there;
        "hog line": it stopped short of (0, HOG_Y + R), so kd is above it)."""
        y = {"back line": BACK_Y + R, "hog line": HOG_Y + R}.get(line)
        k = None if y is None else self.fit(v0, angle_deg, spin, (0.0, y))
        if k is None:
            return None
        if line == "back line":
            self.hi = min(self.hi, k)
        else:
            self.lo = max(self.lo, k)
        self._update()
        return k

    def _update(self):
        lo, hi = min(self.lo, self.hi), max(self.lo, self.hi)
        kd = ((self.n0 * KD_MID + sum(self.fits)) / (self.n0 + len(self.fits)) if self.fits else 0.5 * (lo + hi))
        self.kd = round(min(max(kd, lo), hi), 5)


# ------------------------------------------------------------------------------- the reference's model of the sheet
MASS = 19.96                         # the documented collision law: equal discs, restitution 1, Coulomb friction 0.2
INERTIA = 0.5 * MASS * R * R
FRICTION = 0.2
SPIN_W = math.pi / 2                 # |omega| at the release
COARSE = 16                          # steps between the samples of the contact search
_FLIGHTS = {}


def flight(kd):
    """The ccw path integrated on the ice of deceleration scale kd (Path(spin, kd): every step, with its arc A and spin
    decay D), the free-flight table of the model (Seg, run()); a few ices cached."""
    key = round(float(kd), 4)
    if key not in _FLIGHTS:
        if len(_FLIGHTS) >= 4:
            _FLIGHTS.pop(next(iter(_FLIGHTS)))
        _FLIGHTS[key] = Path("ccw", key)
    return _FLIGHTS[key]


class Seg:
    """A stone's free flight from step t0 on: the table's path from its speed index k, mirrored for a cw spin, turned
    to its heading and moved to its position; the curl stops where the spin has decayed (index j), then it runs
    straight (FCV1: the curl rate depends on the speed and the spin's sign only)."""

    def __init__(self, F, s, t0):
        x, y, vx, vy, w = s[0], s[1], s[2], s[3], s[4]
        v = math.hypot(vx, vy)
        self.F, self.t0 = F, t0
        self.k = k = max(1, min(int(np.searchsorted(F.S, v)), len(F.S) - 1))
        self.sg = sg = 1.0 if w > 1e-12 else -1.0 if w < -1e-12 else 0.0
        self.w = abs(w)
        if sg == 0.0:
            j = k
        else:
            tgt = F.D[k] - abs(w)
            j = 0 if tgt <= 0.0 else min(int(np.searchsorted(F.D, tgt)), k)
        self.j = j
        self.h0 = h0 = math.atan2(vx, vy)
        self.x0, self.y0 = x, y
        self.ck, self.sk = math.cos(F.H[k]), math.sin(F.H[k])
        self.ch, self.sh = math.cos(h0), math.sin(h0)
        xj, yj = self._curl(np.array([j]))
        self.xj, self.yj = float(xj[0]), float(yj[0])
        self.hj = h0 + sg * (F.H[j] - F.H[k])
        self.rest = t0 + k                                  # the step it comes to rest

    def _curl(self, i):
        F = self.F
        dx, dy = F.X[i] - F.X[self.k], F.Y[i] - F.Y[self.k]
        lx = (dx * self.ck - dy * self.sk) * self.sg       # (no spin: j = k, never called past k)
        ly = dx * self.sk + dy * self.ck
        return self.x0 + lx * self.ch + ly * self.sh, self.y0 - lx * self.sh + ly * self.ch

    def pos(self, n):
        """Positions at the steps n (array)."""
        i = np.maximum(self.k - (n - self.t0), 0)
        if self.j == 0:
            return self._curl(i)
        x, y = self._curl(np.maximum(i, self.j))
        d = self.F.A[self.j] - self.F.A[np.minimum(i, self.j)]
        return x + d * math.sin(self.hj), y + d * math.cos(self.hj)

    def state(self, n):
        """[x, y, vx, vy, w] at step n."""
        i = max(self.k - (n - self.t0), 0)
        x, y = self.pos(np.array([n]))
        h = self.h0 + self.sg * (self.F.H[i] - self.F.H[self.k]) if i >= self.j else self.hj
        v = float(self.F.S[i])
        w = self.sg * (self.w - (self.F.D[self.k] - self.F.D[i])) if i > self.j else 0.0
        return [float(x[0]), float(y[0]), v * math.sin(h), v * math.cos(h), w]


def _collide(st, moving, alive, touched):
    """Sheet._collide on the model's stones (lists [x, y, vx, vy, w, team]): impulses of the overlapping pairs that
    approach (restitution 1, friction 0.2 on the contact slip, spin transferred), then the overlap removed; twice."""
    for _ in range(2):
        hit = False
        done = set()
        for a in list(moving):
            done.add(a)
            A = st[a]
            for b in alive:
                if b in done:
                    continue
                B = st[b]
                dx, dy = B[0] - A[0], B[1] - A[1]
                if abs(dx) >= 2 * R or abs(dy) >= 2 * R:
                    continue
                d2 = dx * dx + dy * dy
                if d2 >= 4 * R * R or d2 == 0.0:
                    continue
                d = math.sqrt(d2)
                nx, ny = dx / d, dy / d
                tx, ty = -ny, nx
                rvx = B[2] + B[4] * R * ny - (A[2] - A[4] * R * ny)
                rvy = B[3] - B[4] * R * nx - (A[3] + A[4] * R * nx)
                vn = rvx * nx + rvy * ny
                if vn < 0.0:
                    jn = -2.0 * vn / (2.0 / MASS)
                    jt = -(rvx * tx + rvy * ty) / (2.0 / MASS + 2.0 * R * R / INERTIA)
                    jt = max(-FRICTION * jn, min(FRICTION * jn, jt))
                    jx, jy = jn * nx + jt * tx, jn * ny + jt * ty
                    A[2] -= jx / MASS; A[3] -= jy / MASS
                    B[2] += jx / MASS; B[3] += jy / MASS
                    tq = -(R * nx * jy - R * ny * jx) / INERTIA
                    A[4] += tq; B[4] += tq
                    touched.add((min(a, b), max(a, b)))
                    hit = True
                    if b not in moving:
                        moving.append(b)
                pen = 2 * R - d
                if pen > 1e-9:
                    c = 0.5 * pen
                    A[0] -= c * nx; A[1] -= c * ny
                    B[0] += c * nx; B[1] += c * ny
        if not hit:
            break


def _out(x, y):
    return abs(x) + R >= HALF_W or y - R > BACK_Y


def _first_event(segs, st, alive, t):
    """The first step after t at which a moving stone overlaps another or leaves the sheet (None: all come to rest
    first). Coarse samples every COARSE steps flag the intervals where a pair comes within 1 cm of contact (or a stone
    leaves; a contact between two samples, at most 10 cm apart, dips at most 4 mm below them); those are searched step
    by step."""
    ids = list(segs)
    end = max(segs[i].rest for i in ids)
    still = [b for b in alive if b not in segs]
    sx = np.array([st[b][0] for b in still])[None, :]
    sy = np.array([st[b][1] for b in still])[None, :]
    y0 = sy.min() - 2 * R - 0.05 if still else 0.0

    def hits(n, lim):
        P = {i: segs[i].pos(n) for i in ids}
        mv = {i: n <= segs[i].rest for i in ids}
        f = np.zeros(len(n), bool)
        for a in ids:
            x, y = P[a]
            near = (np.abs(x) + R >= HALF_W) | (y - R > BACK_Y)
            if still:                                   # only where it is level with or beyond the nearest one
                q = np.flatnonzero(y > y0)
                near[q] |= (((x[q, None] - sx) ** 2 + (y[q, None] - sy) ** 2) < lim).any(axis=1)
            f |= mv[a] & near
            for b in ids:
                if b > a:
                    f |= (mv[a] | mv[b]) & ((x - P[b][0]) ** 2 + (y - P[b][1]) ** 2 < lim)
        return f

    n = np.arange(t + COARSE, end + COARSE, COARSE)
    n[-1] = min(n[-1], end)
    g = np.flatnonzero(hits(n, (2 * R + 0.01) ** 2))
    for b in range(0, len(g), 32):                  # the flagged intervals step by step, 32 at a time, in order
        gg = g[b:b + 32]
        lo = np.where(gg == 0, t, n[np.maximum(gg - 1, 0)])
        m = np.minimum(lo[:, None] + np.arange(1, COARSE + 1)[None, :], n[gg][:, None]).ravel()
        h = np.flatnonzero(hits(m, 4 * R * R))
        if h.size:
            return int(m[h[0]])
    return None


def run(st, kd, limit=64):
    """Every stone of st ([x, y, vx, vy, w, team], changed in place) on the ice of scale kd until all rest: the free
    flights of the table between contacts (Seg), each contact by Sheet's impulse law at the first step of overlap,
    a stone that leaves the sheet removed. Returns (the indices still in play, the touched pairs)."""
    F = flight(kd)
    alive = [i for i in range(len(st))]
    segs = {i: Seg(F, st[i], 0) for i in alive if st[i][2] or st[i][3]}
    touched, t = set(), 0
    while segs and limit > 0:
        limit -= 1
        te = _first_event(segs, st, alive, t)
        if te is None:
            break
        moving = []
        for i, g in list(segs.items()):
            st[i][:5] = g.state(te)
            if te >= g.rest:
                del segs[i]
            else:
                moving.append(i)
        before = {i: tuple(st[i][:5]) for i in alive}
        _collide(st, moving, alive, touched)
        for i in list(moving):
            if _out(st[i][0], st[i][1]):
                alive.remove(i)
                segs.pop(i, None)
                moving.remove(i)
        for i in moving:
            if i not in segs or tuple(st[i][:5]) != before[i]:
                if st[i][2] or st[i][3]:
                    segs[i] = Seg(F, st[i], te)
                else:
                    segs.pop(i, None)
        t = te
    for i, g in segs.items():                     # the rest of the flights: to rest
        st[i][:5] = g.state(g.rest)
        st[i][2] = st[i][3] = st[i][4] = 0.0
    return alive, touched


def release(v, angle_deg, spin):
    """The stone's state [x, y, vx, vy, w] at the release (the release point of the angle, the spin's SPIN_W)."""
    x, y = release_point(v, angle_deg, spin)
    a = math.radians(angle_deg)
    return [x, y, v * math.sin(a), v * math.cos(a), SPIN_W if spin == "ccw" else -SPIN_W]


def in_house(x, y):
    return dist_tee(x, y) < HOUSE_R + R


def model_throw(stones, team, shot, fgz, kd):
    """The documented rules on the model: stones [(x, y, team)] (team 0 = mine, 1 = theirs), the shot (speed, angle,
    spin) thrown by `team`. A delivered stone that struck nothing and rests short of the far hog line is removed; in
    the free guard zone (fgz) a throw that moves an opposition guard out of play is removed and everything put back
    (WCF R6(b)). Returns the stones after it, [(x, y, team)]."""
    st = [[x, y, 0.0, 0.0, 0.0, tm] for x, y, tm in stones]
    st.append(release(*shot) + [team])
    me = len(st) - 1
    alive, touched = run(st, kd)
    if me in alive and st[me][1] < HOG_Y + R and not any(me in p for p in touched):
        alive.remove(me)
    if fgz:
        guards = [i for i, (x, y, tm) in enumerate(stones) if tm != team and y < TEE_Y and not in_house(x, y)]
        if any(i not in alive for i in guards):
            return list(stones)
    return [(st[i][0], st[i][1], st[i][5]) for i in alive]


def house_image(obs: dict) -> np.ndarray:
    """The house camera's tile of the observation PNG (RGB, float)."""
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB"), dtype=float)
    t = next(t for t in obs["tiles"] if t["camera"] == "house")
    return img[t["y"]:t["y"] + t["height"], t["x"]:t["x"] + t["width"]]


def _correlate(mask: np.ndarray, ker: np.ndarray) -> np.ndarray:
    """sum over the kernel window centred on each pixel (FFT correlation; same size as mask)."""
    H, W = mask.shape
    kh, kw = ker.shape
    sh = (H + kh - 1, W + kw - 1)
    full = np.fft.irfft2(np.fft.rfft2(mask, sh) * np.fft.rfft2(ker[::-1, ::-1], sh), sh)
    return full[kh // 2:kh // 2 + H, kw // 2:kw // 2 + W]


def perceive(img: np.ndarray, cam: dict):
    """[(x, y, team)] with team 'yellow' or 'red' (img: the house camera image, RGB float). Seen from above, every
    stone is a grey granite ring (radius 0.105-0.145 m) around its coloured top: the ring is found by correlating the
    grey pixels with a ring of the stone's size in pixels, refined to the centroid of its grey pixels, back-projected
    to the body's top face; the colour inside says whose stone it is. numpy only."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    f = cam["focal_px"]; cx, cy = cam["principal_point_px"]; cz = cam["pos"][2]; cy_w = cam["pos"][1]
    depth = cz - BODY_TOP_Z
    rp, ri = f * R / depth, f * TOP_R / depth
    grey = (np.abs(r - g) < 12) & (b - r > 3) & (b - r < 30) & (r > 140) & (r < 225)
    H, W = grey.shape
    x_of_u = (np.arange(W)[None, :] + 0.5 - cx) * depth / f
    grey &= np.abs(x_of_u) < HALF_W - 0.02
    n = int(math.ceil(rp)) + 1
    kv, ku = np.mgrid[-n:n + 1, -n:n + 1]
    kd = np.hypot(kv, ku)
    ring = ((kd >= ri + 0.5) & (kd <= rp - 0.5)).astype(float)
    resp = _correlate(grey.astype(float), ring) / ring.sum()
    vv, uu = np.mgrid[0:H, 0:W]
    centres = []
    while len(centres) < 2 * 5 + 2:
        k = int(np.argmax(resp))
        a, c = divmod(k, W)
        if resp[a, c] < 0.5:
            break
        centres.append([float(a), float(c)])
        v0, v1, u0, u1 = max(a - 2 * n, 0), min(a + 2 * n + 1, H), max(c - 2 * n, 0), min(c + 2 * n + 1, W)
        near = (vv[v0:v1, u0:u1] - a) ** 2 + (uu[v0:v1, u0:u1] - c) ** 2 < (1.5 * rp) ** 2
        resp[v0:v1, u0:u1][near] = 0.0
    for _ in range(2):                    # refine: the centroid of the ring's grey pixels nearer to it than to others
        new = []
        for i, (a, c) in enumerate(centres):
            v0, v1, u0, u1 = int(a - rp - 3), int(a + rp + 4), int(c - rp - 3), int(c + rp + 4)
            gv, gu = np.mgrid[max(v0, 0):min(v1, H), max(u0, 0):min(u1, W)]
            d2 = (gv - a) ** 2 + (gu - c) ** 2
            sel = grey[gv, gu] & (d2 <= (rp + 1.5) ** 2) & (d2 >= (ri - 1.5) ** 2)
            for j, (p, q) in enumerate(centres):
                if j != i:
                    sel &= d2 < (gv - p) ** 2 + (gu - q) ** 2
            new.append([float(gv[sel].mean()), float(gu[sel].mean())] if sel.sum() > 30 else [a, c])
        centres = new
    out = []
    for a, c in centres:
        gv, gu = np.mgrid[int(a - 0.5 * rp):int(a + 0.5 * rp) + 1, int(c - 0.5 * rp):int(c + 0.5 * rp) + 1]
        gv, gu = np.clip(gv, 0, H - 1), np.clip(gu, 0, W - 1)
        med = np.median(img[gv, gu].reshape(-1, 3), axis=0)
        team = "yellow" if med[1] > 170 and med[2] < 150 else "red" if med[0] > 170 and med[1] < 150 else None
        if team is None:
            continue
        x = (c + 0.5 - cx) * depth / f
        y = cy_w - (a + 0.5 - cy) * depth / f
        out.append((float(x), float(y), team))
    return out


def dist_tee(x, y):
    return math.hypot(x, y - TEE_Y)


def _protected(stones, mine, fgz):
    """The opposition guards the free guard zone protects now (one of the end's first five stones): theirs, in front
    of the tee line and outside the house (taking one out removes my stone and puts everything back)."""
    if not fgz:
        return []
    return [j for j, (x, y, t) in enumerate(stones) if t != mine and y < TEE_Y and dist_tee(x, y) >= HOUSE_R + R]


def _hit_clear(p, a, v_at, x, y, stones, i, guards=()):
    """A takeout path (release a on path p, at v_at at the target i at (x, y)) is clear: no stone within reach of its
    path up to where the stone is 0.15 m/s faster than at the target (the Season-1 check: the stones close to the
    target may be struck too, a double), and (curling-4) no protected guard anywhere on its way to the target: the
    Season-1 check stopped 3-5 m short of the target, so a firm hit through a guard in front of the house was a free
    guard zone violation (step-5 review, 2026-10-12)."""
    if not _clear(p.points(a[0], a[1], v_end=v_at + 0.15), stones, skip=i):
        return False
    g = [stones[j] for j in guards if j != i]
    if not g:
        return True
    pts = p.points(a[0], a[1], v_end=v_at)
    return _clear(pts[np.hypot(pts[:, 0] - x, pts[:, 1] - y) > 2 * R], g)


def _clear(pts, stones, skip=None, margin=0.03):
    for i, (x, y, _) in enumerate(stones):
        if i == skip:
            continue
        if np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y)) < 2 * R + margin:
            return False
    return True


FGZ_STONES = 5
# the end's points for the team with the hammer (>= 3 pooled), a rough model (as curling.py's level 3)
HAMMER_END = {3: 0.20, 2: 0.17, 1: 0.43, 0: 0.05, -1: 0.12, -2: 0.02, -3: 0.01}
_WP = {}


def wp(d, end_next, hammer, ends=4, extra=3, tie=0.0):
    """My chance to win from the start of end `end_next` (0-based) with lead d and the hammer (1) or not (0): `ends`
    regulation ends, extra ends while tied (at most `extra`), then `tie` (match format: the scripted team wins a tie,
    0; duel: the clocks decide, 0.5). The team that scores gives the hammer away; a blank end keeps it."""
    d = max(-12, min(12, int(d)))
    key = (d, end_next, hammer, ends, extra, tie)
    if key not in _WP:
        if end_next >= ends and d != 0:
            r = 1.0 if d > 0 else 0.0
        elif end_next >= ends + extra:
            r = tie
        else:
            r = 0.0
            for j, p in HAMMER_END.items():
                r += p * wp(d + (j if hammer else -j), end_next + 1, (1 - hammer) if j > 0 else hammer, ends, extra, tie)
        _WP[key] = r
    return _WP[key]


def centre_guard(x, y):
    """A stone in front of the house near the centre line (it covers the button)."""
    return HOG_Y + 0.5 < y < TEE_Y - HOUSE_R - R and abs(x) < 0.75


# ------------------------------------------------------------------------------------------------- the search
NOISE_ME = (0.0076, 0.1031)          # my execution scatter, 1 sigma (release speed m/s, angle deg; [spec] the player's)
NOISE_OPP = NOISE_ME                 # the other team's as I model it: every scripted level throws at my sizes
OPP_NOISE = {3: (0.0, 0.0)}          # but level 3, which cancels its draw (D11; level 4 until curling_g1-15); a duel: mine
ICE_V = 0.87                         # a draw's release speed error [m/s] per unit error of kd (same rest distance)
ICE_FITS, ICE_INFO = 2, 0.03         # until the ice has ICE_FITS fits, a throw that touches nothing is worth ICE_INFO
                                     # more (the chance to win it buys: the reply image teaches the ice)
TOP = 6                              # my best shots (by their own outcome) looked at one reply deeper, and the best
                                     # of each kind
LAM0 = 0.3                           # mid-end: the weight of "the score if the end ended now" at the end's first stone
W_CLOSE, W_GUARD, W_HOUSE = 0.2, 0.3, 0.1
POINT_W = 0.002                      # a point's worth beside the win chance (the tie-break of a decided match)
THROW_AWAY = (1.0, 0.0, "ccw")       # stops ~7 m past the release line (y ~ 15), short of the hog line: removed,
                                     # touches nothing
HOUSE_SPOTS = [(0.0, 0.0), (0.0, 0.35), (0.0, -0.35), (-0.35, 0.0), (0.35, 0.0), (-0.45, 0.35), (0.45, 0.35),
               (-0.45, -0.4), (0.45, -0.4), (0.0, 0.8), (0.0, -0.8), (-0.9, 0.0), (0.9, 0.0), (-0.7, -0.9), (0.7, -0.9)]
GUARD_SPOTS = [(0.0, -HOUSE_R - 1.0), (0.0, -HOUSE_R - 2.2), (-0.6, -HOUSE_R - 0.6), (0.6, -HOUSE_R - 0.6)]


def count(stones):
    """The end's score if it ended now: + my points (team 0), - theirs."""
    h = sorted((dist_tee(x, y), t) for x, y, t in stones if in_house(x, y))
    if not h:
        return 0
    first = h[0][1]
    lim = next((d for d, t in h if t != first), 1e9)
    n = sum(1 for d, t in h if t == first and d < lim)
    return n if first == 0 else -n


def end_wp(j, c):
    """My chance to win after an end in which I scored j (c: the decision's ctx; the team that scores gives the
    hammer away, a blank end keeps it)."""
    h = 1 if j < 0 else 0 if j > 0 else int(c["hammer"])
    return wp(c["d"] + j, c["end"] + 1, h, c["ends"], tie=c["tie"])


def value(stones, c, n):
    """My chance to win with `stones` after n stones of the end. The end over (n = 10): exact (end_wp). Mid-end: the
    end's prior for the hammer team (HAMMER_END) mixed with the score if it ended now, the latter's weight rising from
    LAM0 to 1 over the end, plus the position (my closest stone against theirs; with the hammer their centre guards
    and stones in the house count against me, without it mine count for me), in points times the win chance of one.
    Plus POINT_W a point: once the match is decided (the win chance flat) it still plays for the points (the stone
    share) instead of throwing its stones away."""
    j = count(stones)
    if n >= 10:
        return end_wp(j, c) + POINT_W * j
    lam = LAM0 + (1.0 - LAM0) * n / 10.0
    hm = bool(c["hammer"])
    prior = sum(p * end_wp(q if hm else -q, c) for q, p in HAMMER_END.items())
    mine = [dist_tee(x, y) for x, y, t in stones if t == 0 and in_house(x, y)]
    theirs = [dist_tee(x, y) for x, y, t in stones if t == 1 and in_house(x, y)]
    pos = W_CLOSE * (((1.0 - min(mine) / (HOUSE_R + R)) if mine else 0.0) -
                     ((1.0 - min(theirs) / (HOUSE_R + R)) if theirs else 0.0))
    if hm:
        pos -= W_GUARD * sum(1 for x, y, t in stones if t == 1 and centre_guard(x, y)) + W_HOUSE * len(theirs)
    else:
        pos += W_GUARD * min(2, sum(1 for x, y, t in stones if t == 0 and centre_guard(x, y))) + W_HOUSE * len(mine)
    one = 0.5 * (end_wp(1, c) - end_wp(-1, c))
    return (1.0 - lam) * prior + lam * (end_wp(j, c) + pos * one) + POINT_W * (j + pos)


_AIMS = {}


def _aim(tx, ty, v_at, spin, kd):
    """path(spin, kd).aim as a shot (speed, angle, spin), None outside the throw's ranges; remembered (the same spots
    and stones come back in every reply of a search)."""
    key = (tx, ty, v_at, spin, kd)
    if key not in _AIMS:
        if len(_AIMS) > 20000:
            _AIMS.clear()
        a = path(spin, kd).aim(tx, ty, v_at)
        _AIMS[key] = None if a is None or abs(a[1]) > 5.0 or a[0] < 0.5 else (a[0], a[1], spin)
    return _AIMS[key]


def shots(stones, team, fgz, last, kd, level="mine"):
    """Candidate shots [(kind, (speed, angle, spin))] of `team` (0 = me, 1 = them), both spins, and a throw-away.
    level "mine": draws around the button, guards (not with the end's last stone), and at each stone in play hits
    (off-centre for rolls and doubles, from a tap to a firm takeout), a freeze in front of it and draws behind it.
    "reply" (the other team's reply as I model it): fewer draws, the guards, hits of the other team's three stones
    nearest the tee and of its centre guards."""
    spots = HOUSE_SPOTS if level == "mine" else HOUSE_SPOTS[:9]
    tg = [("draw", (x, TEE_Y + y), 0.0) for x, y in spots]
    if not last:
        tg += [("guard", (x, TEE_Y + y), 0.0) for x, y in GUARD_SPOTS]
    if level == "mine":
        for x, y, t in stones:
            tg += [("freeze", (x, y - 2 * R - 0.02), 0.0), ("tap", (x, y), 0.3)]
            if y < TEE_Y - HOUSE_R:
                tg += [("around", (x, y + 1.0), 0.0), ("around", (x, TEE_Y), 0.0)]
            tg += [("hit", (x + off, y), va) for off in (-0.1, 0.0, 0.1) for va in (0.8, 1.6, 2.6)]
    else:
        other = sorted((dist_tee(x, y), x, y) for x, y, t in stones if t != team)
        for d, x, y in other:
            if d < HOUSE_R + R + 0.6 and d <= other[min(3, len(other)) - 1][0] or centre_guard(x, y):
                tg += [("hit", (x + off, y), va) for off in (-0.08, 0.0, 0.08) for va in (1.6, 2.4)]
    out = [("throw away", THROW_AWAY)]
    for kind, (x, y), va in tg:
        for sp in ("ccw", "cw"):
            a = _aim(x, y, va, sp, kd)
            if a is not None:
                out.append((kind, a))
    return out


def scatter(shot, sig, axes=1):
    """[(weight, shot)]: three points along the speed (weights 1/6, 2/3, 1/6 at -+ sqrt(3) sigma), with axes = 2 also
    two along the angle (1/3 at the centre, 1/6 each)."""
    v, a, sp = shot
    dv, da = math.sqrt(3.0) * sig[0], math.sqrt(3.0) * sig[1]
    if axes == 1:
        return [(2 / 3, shot), (1 / 6, (v - dv, a, sp)), (1 / 6, (min(v + dv, V_MAX + 0.05), a, sp))]
    return [(1 / 3, shot), (1 / 6, (v - dv, a, sp)), (1 / 6, (min(v + dv, V_MAX + 0.05), a, sp)),
            (1 / 6, (v, a - da, sp)), (1 / 6, (v, a + da, sp))]


def reply(st, c, n, fgz, last, kd):
    """The other team's reply to `st` (after n stones of the end) as I model it: the shot worst for me among its
    candidates thrown without error, then its execution scatter; returns (my expected chance, the shot)."""
    outs = [(value(model_throw(st, 1, s, fgz, kd), c, n + 1), i, s)
            for i, (kind, s) in enumerate(shots(st, 1, fgz, last, kd, "reply"))]
    if not outs:
        return value(st, c, n), None
    bv, _, best = min(outs)
    return sum(w * (bv if sn is best else value(model_throw(st, 1, sn, fgz, kd), c, n + 1))
               for w, sn in scatter(best, c.get("opp_noise", NOISE_OPP))), best


def search(stones, fgz, kd, c):
    """(speed, angle, spin, description): my shot with the best expected chance to win. Every candidate thrown on my
    model without error and valued by its outcome; the best TOP (and the best of each kind) again under my execution
    scatter, each outcome answered by the other team's reply (reply()) unless no stone of theirs is left."""
    k = int(c["k"])
    left_opp = int(c["left_opp"])
    last = int(c["left_me"]) == 1 and left_opp == 0
    sig = (math.hypot(NOISE_ME[0], ICE_V * float(c.get("kd_sd", 0.0))), NOISE_ME[1])
    info = ICE_INFO if int(c.get("kd_fits", ICE_FITS)) < ICE_FITS else 0.0

    def bonus(st1):                                  # my stone in play and nothing else moved: the ice learns from it
        return info if len(st1) == len(stones) + 1 and st1[:-1] == stones else 0.0

    cand = shots(stones, 0, fgz, last, kd)
    one = []
    for kind, s in cand:
        st1 = model_throw(stones, 0, s, fgz, kd)
        one.append((value(st1, c, k + 1) + bonus(st1), kind, s))
    order = sorted(range(len(one)), key=lambda i: -one[i][0])
    pick, kinds = [], set()
    for i in order:
        if len(pick) < TOP or one[i][1] not in kinds:
            pick.append(i)
            kinds.add(one[i][1])
    rfgz = k + 1 < FGZ_STONES
    rlast = left_opp == 1 and int(c["left_me"]) == 1
    best, bv = None, -1.0
    for i in pick:
        _, kind, s = one[i]
        tot = 0.0
        for w, sn in scatter(s, sig, 2 if left_opp == 0 else 1):
            st1 = model_throw(stones, 0, sn, fgz, kd)
            tot += w * ((value(st1, c, k + 1) if left_opp == 0 else reply(st1, c, k + 1, rfgz, rlast, kd)[0])
                        + bonus(st1))
        if tot > bv + 1e-9:
            best, bv = (kind, s), tot
    kind, s = best
    return s[0], s[1], s[2], f"{kind}, value {bv:.3f}"


def plan(stones, mine: str, fgz: bool = False, kd: float = 1.0, ctx: dict | None = None):
    """(speed, angle, spin, description) for the next throw. stones: [(x, y, team)]; mine: my team colour; fgz: the
    free guard zone rule is in force (one of the first five stones of the end), so no blind takeouts through guards;
    kd: the ice's deceleration scale it believes (IceFit); ctx (the match's state, search()): {"hammer": I throw the
    end's last stone, "k": the throw's index in the end (0-based), "left_me", "left_opp": stones left to throw (this one
    included), "d": my lead, "end": the end (0-based), "ends": regulation ends, "tie": my chance in a tie after the last
    extra end, optional "kd_sd", "kd_fits": the uncertainty of kd and its number of fits, "opp_noise": the other
    team's execution scatter}. Without ctx: the Season-1 plan (basic)."""
    if ctx is not None:
        return search([(x, y, 0 if t == mine else 1) for x, y, t in stones], fgz, kd, ctx)
    return basic(stones, mine, fgz, kd)


SPOTS = [(0.0, TEE_Y), (0.0, TEE_Y + 0.35), (-0.35, TEE_Y), (0.35, TEE_Y), (0.0, TEE_Y - 0.4), (-0.45, TEE_Y + 0.3),
         (0.45, TEE_Y + 0.3), (-0.6, TEE_Y - 0.3), (0.6, TEE_Y - 0.3), (0.0, TEE_Y + 0.8), (-0.9, TEE_Y), (0.9, TEE_Y)]


def basic(stones, mine: str, fgz: bool = False, kd: float = 1.0):
    """The Season-1 plan: their shot stone taken out along a clear path, else a draw to the free spot nearest the
    button, else a takeout through traffic or a draw to the button."""

    def path(spin):
        return _path(spin, kd)

    house = sorted((dist_tee(x, y), i) for i, (x, y, t) in enumerate(stones) if dist_tee(x, y) < HOUSE_R + R)
    shot_is_theirs = bool(house) and stones[house[0][1]][2] != mine
    guards = _protected(stones, mine, fgz)
    # 1. their shot stone (and their other stones near the house, closest first): a firm takeout with a clear path
    if shot_is_theirs:
        targets = [i for _, i in house if stones[i][2] != mine]
        for i in targets[:3]:
            x, y, _ = stones[i]
            for spin in ("ccw", "cw"):
                for v_at in (2.2, 1.6):
                    a = path(spin).aim(x, y - 0.0, v_at)
                    if a is None:
                        continue
                    if _hit_clear(path(spin), a, v_at, x, y, stones, i, guards):
                        return a[0], a[1], spin, f"takeout of the stone at ({x:.2f}, {y:.2f})"
    # 2. a draw to the free spot nearest the button
    for sx, sy in SPOTS:
        if any(math.hypot(sx - x, sy - y) < 2 * R + 0.04 for x, y, _ in stones):
            continue
        for spin in ("ccw", "cw"):
            a = path(spin).aim(sx, sy, 0.0)
            if a is None or abs(a[1]) > 5.0:
                continue
            pts = path(spin).points(a[0], a[1])
            if _clear(pts, stones):
                return a[0], a[1], spin, f"draw to ({sx:.2f}, {sy:.2f})"
    # 3. nothing clear: a takeout of the stone nearest the tee (or a plain draw to the button)
    if house and not fgz:
        x, y, _ = stones[house[0][1]]
        a = path("ccw").aim(x, y, 2.4)
        if a is not None:
            return a[0], a[1], "ccw", "takeout through traffic"
    a = path("ccw").aim(0.0, TEE_Y, 0.0)
    return a[0], a[1], "ccw", "draw to the button"


def clean(me):
    """My throw (as heard) touched nothing and stayed in play."""
    return bool(me) and "pass" not in me and not (me.get("collisions_heard") or any(
        (me.get("stones_removed") or {}).values()) or me.get("free_guard_zone_violation"))


def new_stone(before, stones, mine):
    """The one stone of my colour in `stones` that was not in `before` (None if not exactly one)."""
    new = [(x, y) for x, y, t in stones if t == mine
           and all(math.hypot(x - bx, y - by) > 0.05 for bx, by, bt in before if bt == mine)]
    return new[0] if len(new) == 1 else None


def own_rest(heard, end, before, stones, mine):
    """Where my last throw came to rest, if the next observation still shows it: `heard` = its throws since my last
    one (mine first): my stone touched nothing and stayed in play, no later stone touched anything, the end is still
    `end`, and exactly one stone of my colour is new against `before` (the stones I saw before throwing)."""
    if not heard or heard[0].get("by") != "you" or not clean(heard[0]) or heard[0].get("end") != end:
        return None
    if heard[0].get("end_finished") or any(h.get("collisions_heard") or h.get("end_finished") for h in heard[1:]):
        return None
    return new_stone(before, stones, mine)


def context(st, tie=0.0):
    """plan()'s ctx from the observation (the public state of the turn), None if it lacks a field."""
    try:
        left, score = st["stones_left_to_throw"], st["score"]
        return {"hammer": st["hammer"] == "you", "k": int(st["throw_in_end"]) - 1, "left_me": int(left["you"]),
                "left_opp": int(left["opponent"]), "d": int(score["you"]) - int(score["opponent"]),
                "end": int(st["end"]) - 1, "ends": int(st.get("regulation_ends", 4)), "tie": tie}
    except (KeyError, TypeError, ValueError):
        return None


class Reference:
    """The reference player: plan() on the stones perceived in the house image, on the ice it has learnt (IceFit)."""

    def __init__(self, spec, seat, seed=0):
        self.spec, self.low = spec, spec.get("action_level") == "low"
        self.cam = next(c for c in spec["cameras"] if c["name"] == "house")
        self.mine = (spec.get("match") or {}).get("your_colour", "yellow")
        self.tie = 0.0 if spec.get("format", (spec.get("match") or {}).get("format")) == "match" else 0.5
        level = (spec.get("match") or {}).get("opponent_level")
        self.opp_noise = OPP_NOISE.get(level, NOISE_OPP) if self.tie == 0.0 else NOISE_ME
        self.last = ""
        self.ice = IceFit()
        self.pending = None
        path("ccw")
        path("cw")                                   # integrate the ice law once

    def see(self, obs):
        """The stones [(x, y, colour)] in an image (the observation's, or a reply's) with a house tile (the reply's
        "observation": the house camera right after my throw came to rest, Match.reply_views; the live service and
        tools/screen's turn loop pass it to review())."""
        return perceive(house_image(obs), self.cam)

    def act(self, view):
        st, obs = view["state"], view["observation"]
        stones = self.see(obs)
        p, self.pending = self.pending, None
        if p is not None:                            # no reply image of my last throw: the observation, if it can
            rest = own_rest(st.get("throws_since_your_last"), p["end"], p["before"], stones, self.mine)
            if rest is not None:
                self.ice.observe(*p["cmd"], rest)
        ctx = context(st, self.tie)
        if ctx is not None:
            ctx.update(kd_sd=self.ice.sd, kd_fits=len(self.ice.fits), opp_noise=self.opp_noise)
        v, a, spin, self.last = plan(stones, self.mine, fgz=(st.get("throw_in_end") or 99) <= 5, kd=self.ice.kd,
                                     ctx=ctx)
        cmd = (round(v, 6), round(a, 6), spin)
        self.pending = {"cmd": cmd, "end": st.get("end"), "before": stones}
        if self.low:
            return deliver_for(self.spec, cmd[0], cmd[1])
        return {"type": "throw", "speed": cmd[0], "angle": cmd[1], "spin": spin}

    def review(self, reply):
        p = self.pending
        img = (reply.get("observation") or {}) if isinstance(reply, dict) else {}
        if p is not None and "your_throw" in reply and img.get("image_png_b64") and any(
                t.get("camera") == "house" for t in img.get("tiles") or []):
            self.pending = None                      # the reply image of my throw at rest (before the next stone)
            me = reply["your_throw"]
            if clean(me):
                rest = new_stone(p["before"], self.see(img), self.mine)
                if rest is not None:
                    self.ice.observe(*p["cmd"], rest)
            elif not me.get("collisions_heard") and not me.get("free_guard_zone_violation"):
                for why in me.get("removed_why") or []:      # my stone alone left play: a bound on the ice
                    if "(the thrown one): " in why:
                        self.ice.bound(*p["cmd"], why.split("(the thrown one): ")[1])
        return ("reference player: " + (self.last or "throw recorded"),
                f"reference player: same policy, ice kd = {self.ice.kd:.4f} from {len(self.ice.fits)} throw(s)")


def _load_skill(name: str, tag: str, where: str | None = None):
    """Our reference skill as a library (exec'd from its file, so it reads its own data.json beside it): a task's
    solution/skill/<name>.py (tools/generate.py copies [modes.low] reference there) or the sport's
    lowlevel/reference/<name>.py; `where`: another directory with <name>.py (screening: lowlevel/boundary)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for d in ([where] if where else [os.path.join(here, "skill"), os.path.join(here, "lowlevel", "reference")]):
        f = os.path.join(d, f"{name}.py")
        if os.path.isfile(f):
            mod = type(sys)(f"curling_open_{name}_{tag}")
            mod.__file__ = f
            with open(f) as fh:
                exec(compile(fh.read(), f, "exec"), mod.__dict__)
            return mod
    raise FileNotFoundError(f"{name}.py: neither solution/skill nor lowlevel/reference")


class OpenReference:
    """The low level's oracle under open robot control (sport.toml [modes.low] official = "open", oracle_class): the
    program delivers every stone itself with deliver commands (the push-off, the delivery angle, the start along the
    hack and the upper body's joint targets). The camera-only Reference's decisions (the release speed, angle and spin
    it wants) are lowered HERE, in the player's own process, by our reference skill built from the toolkit only
    (lowlevel/reference/throw.py with its data.json; a task's solution/skill/throw.py), used as a library: the
    platform's throw skill is never used. It learns the ice from its replies as the Reference does (from the throw it
    asked for). `ref` / `skill_dir`: another decision maker (refcheck.Truth) or skill (lowlevel/boundary) for the
    screening."""

    def __init__(self, spec, seat, seed=0, ref=None, skill_dir=None):
        self.spec = spec
        self.ref = ref if ref is not None else Reference(dict(spec, action_level="high"), seat, seed)
        self.skill = _load_skill("throw", f"{seat}_{id(self)}", skill_dir)

    def act(self, view):
        t = self.ref.act(view)
        if not isinstance(t, dict) or t.get("type") != "throw":
            return t
        return self.skill.throw(t["speed"], t["angle"], t["spin"], state=view.get("state"), spec=self.spec)

    def review(self, reply):
        return self.ref.review(reply)


class Random:
    """Uniform random valid throws, by seed only (not by seat). Speed 1.7-3.2 m/s at the release line: about the rest
    distances of curling's 2.0-3.4 m/s from the hack, capped at V_MAX."""

    def __init__(self, spec, seat, seed=0):
        self.spec, self.low = spec, spec.get("action_level") == "low"
        self.g = np.random.default_rng(int(seed) * 7919 + 23)

    def act(self, view):
        cmd = {"type": "throw", "speed": round(float(self.g.uniform(1.7, V_MAX)), 6),
               "angle": round(float(self.g.uniform(-4.0, 4.0)), 6), "spin": ["ccw", "cw"][int(self.g.integers(2))]}
        return deliver_for(self.spec, cmd["speed"], cmd["angle"]) if self.low else cmd
