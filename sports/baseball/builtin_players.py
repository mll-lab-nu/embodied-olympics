"""baseball's built-in players (the same action interface as a model's program; core/client.py plays them over HTTP).

  Reference  the camera-only reference player: the ball from the broadcast and centre-field cameras (their documented
             poses and intrinsics: /spec cameras), the rules' field (/spec bases) and strike zone, the referee's
             information and its own robots' poses. No simulator, no hidden state.
             batting   from the pitch's release (the stage turns to "pitch") it triangulates the ball in every view,
                       fits its flight under gravity and swings when the crossing it predicts is in the zone, at the
                       last view that still leaves the swing its time; with no fit by then it swings at a guess only
                       with two strikes; a crossing out of the zone that would meet its body it bails from; after
                       a contact the batter runs through first base
             fielding  the pitcher pitches at the zone's middle (away), the elevation and heading solved from where its
                       pitches were seen to leave the hand and corrected by where they were seen to cross; after a hit
                       the robot nearest the ball goes where the ball (rolling slowly) lies by its glove side
                       (/spec geometry scoop_reach), facing it, and scoops it crouching, the fielder nearest first
                       waits off the bag (cover_wait) until a teammate holds the ball, then covers it (cover_spot;
                       on either walk waiting off the way of a runner leaving first until it is guessed past: from
                       the referee's bases and the time), the others step out of runners' ways (clear_spots), and
                       the holder (stood up) runs the ball there when it is close, else turns to the bag and throws
                       it there, the coverer's glove waiting on the throw's path
  OpenReference  the low level's oracle under open robot control (sport.toml [modes.low] oracle_class): the
             Reference's decisions as raw commands from its own program, its pitches and swings made in its own
             process by our toolkit-only reference skills (lowlevel/reference/pitch.py; in a task solution/skill)
  SkillReference  the skill in the loop's oracle (a diagnostic): the Reference's pitches and swings sent as skill
             calls, lowered by the seat's own pitch.py in the simulator (framework/skilleval/inloop.py).
  Random     random moves, swings and pitches (a check policy).
No simulator import: this file runs in the player's container (numpy + Pillow; the open reference's skills: numpy,
mujoco and the toolkit).
"""
from __future__ import annotations

import base64
import io
import json
import math
import os

import numpy as np
from PIL import Image

# the control step as simplify.py reads it (this file ships alone in a seat's solution and imports no sport module):
# 20 ms at 2 ms physics, 10 ms at 1 ms
_PHYS_MS = int((os.environ.get("RCB_BB_PHYS_MS") or "2").strip())
CTRL_S = int((os.environ.get("RCB_BB_CTRL_MS") or ("10" if _PHYS_MS == 1 else "20")).strip()) / 1000.0

# ------------------------------------------------------------------------------------------- the rules' facts (/spec)
G = 9.81
R_BALL = 0.0368
ZONE_X = 0.2155                         # the strike zone's plane (the plate's middle)
ZONE_Y = 0.216 + R_BALL                 # |y| within it
ZONE_Z = (0.356 - R_BALL, 0.706 + R_BALL)
RUBBER_X = 6.5                          # the pitcher's plate's front edge
LINE, FAIR = np.array([1.0, -1.0]) / math.sqrt(2), np.array([1.0, 1.0]) / math.sqrt(2)   # along the first-base line
FIELDERS = ("pitcher", "first", "short", "centre")   # the catcher stays in its box

# ------------------------------------------------------------------------------------------- the player's own choices
CONTACT_X = 0.28                        # m: where a swing's sweet spot meets the pitch's line, on average (the swings'
                                        # contacts lie 0.17-0.36 m in front of the plate's apex: its t is that time)
SWING_S = (0.40, 0.46)                  # s from a swing's start to its contact, at the least and the most (the
                                        # skill refuses a later one and says by how much)
VIEW_S = 0.05                           # s between views (measured from the views' times when there are two)
DT = CTRL_S                             # s: the control step (an image's time from its frame's step)
MARGIN = (-0.08, 0.05)                  # m outside the zone it still swings at (two strikes: the second); before two
                                        # strikes it takes all but the zone's core (wild pitchers walk or hit it)
PITCH_SPEEDS = (8.5,)                   # m/s (from the 6.5 m rubber; the slower, the less D9 scatter: at 9-10 m/s a
                                        # third of its pitches were strikes, a fifth of its batters walked or were hit;
                                        # the platform's pitch table starts at 8). Not 8.0: aimed under gravity it is a
                                        # lob of about 40 deg at the hand table's edge, refused by the plan (TOLERANCE)
                                        # 31 of 59 times in a row of 120 of its pitches (b9's world, its learning), and
                                        # a refused pitch is not sent again (the pitch timer runs out: a ball)
PITCH_AIM = (-0.15, 0.53)               # (y, z) at the zone's plane: its middle, 0.15 m away from the batter (who
                                        # stands close to the plate: 5 cm away hit it in 3-5 of 8 plate appearances)
BODY_X = 0.14                           # m: the batter's pelvis's x in the box (a pitch's plane there)
BODY_Y, BODY_Z = (0.25, 0.68), (0.0, 1.35)   # m: a pitch through it within these meets the batter's body: out of
                                        # the strike zone it bails (a pitch touching a batter that did not try to
                                        # avoid it is a ball, not a hit by pitch)
DEEP_M = 34.7                           # m from home: a fair ball seen beyond (past second base) sends every runner on
                                        # (19 m on the 10 m diamond, x the base path's 1.83 on Little League's)
RELEASE0 = np.array([-0.2, 0.25, 0.7])  # the release from the pitcher's pelvis before any pitch was seen
GAIN = 0.5                              # of a pitch's seen miss corrected in the next aim
SEEN_MIN = 6                            # points: a pitch seen at fewer teaches nothing (a flight glimpsed at 4 fitted a
                                        # crossing metres off, and its correction sent every later pitch high)
SLOW = 1.0                              # m/s: a ball rolling slower is scooped
SPOT_TOL = 0.12                         # m: the chaser this near its spot scoops
SCOOP_AT = (0.40, 0.30)                 # m: crouched, the ball the glove takes (forward, left of the pelvis: the scoop
                                        # skill's contract)
RELEASE_AT = (0.07, -0.25, 0.72)        # m: a throw's release (forward, left of the pelvis, up: the throw's contract)
THROW_S = 2.06                          # s from a fielder's throw's command to its release (the set, the throw)
THROW_AZ = 15.5                         # deg: a 9 m/s throw's heading left of the facing (the throw's contract)
if (os.environ.get("RCB_BB_PHYS_MS") or "2").strip() == "2":   # the platform's 2 ms physics step (default): its tables'
    RELEASE_AT, THROW_AZ = (0.05, -0.28, 0.73), 19.1            # contract (fielding.py)
RUN_BAG = 2.5                           # m: a holder this near first runs the ball there
THROW_SPEED, CATCH_Z = 9.0, 1.0         # m/s; the coverer's glove's height on a throw
THROW_FACE = 0.25                       # rad: the holder faces the coverer within this before it throws
RESEND = 0.3                            # m: a move or scoop target that moved this much is sent again
WALK = 0.8                              # m/s: its moves' speed (the players' walker's top speed)

# ------------------------------------------------------------------------------------------- the coverer on first
# Shared with the opponents' programs (scripted.py): cover_spot, yield_spot and runner_guess, and these.
COVER_FOOT, FOOT_Y = 0.10, 0.13         # m: the coverer's foul-side foot inside first base's middle (the bag's inner
                                        # half: 0 to 0.19; the referee's touch reaches 0.25), the feet aside of the
                                        # pelvis on the walker (measured 0.11-0.17)
CLEAR_M = 1.6                           # m: a fielder with nothing to do this near a runner's way ahead of it steps out
                                        # to CLEAR_M + CLEAR_OUT (the shortstop's station is 1 m beside the
                                        # second-third path; the players' runner rounding second swung 0.6 m out and
                                        # ran into it: obstruction, 6.01(h))
CLEAR_OUT = 0.3                         # m
YIELD_LANE = 0.8                        # m: a coverer's walk this near a runner's way ahead of it (or across it) waits
                                        # for the runner (yield_spot; round 6's obstructing coverer stood 0.05-0.6 m
                                        # from the first-second path; the reference's, 11-02, 0-0.59 m: median 0.16)
YIELD_S = 1.0                           # s: unless across CLEAR_M past it this long before the runner
COVER_WAIT = 1.3                        # m: inside first base (towards the mound's side, between the paths to home
                                        # and to second: 0.9 m from each), the coverer waits there
WAIT_FACE = math.pi * 3 / 4             # rad: the waiting coverer faces the infield
RUNNER_GUESS = 0.8                      # m/s: the other side's runners' speed assumed (the players' walker's top speed)

# ------------------------------------------------------------------------------------------- perception
WHITE = 200                             # a white pixel: every channel above this
BRIGHT = 210                            # a ball's spot: its pixels' darkest channel on average
BLOB_PX = (1, 160)                      # a ball's spot in the fixed cameras, in pixels (BRIGHT and BLOB_PX for the
                                        # broadcast at half size, sport.toml broadcast_scale: 232 and 2 px lost the
                                        # ground balls there, one pixel over WHITE)
NEAR_PX = 40                            # px: a white spot this near the ball's last spot is the ball (rolling slowly)
PAIR_M = 0.15                           # m: two rays that pass this close see the same ball
PAIR_FLIGHT = 0.05                      # m: the same for a pitch in flight (its rays pass within about 2 cm; within
                                        # 0.15 m other white spots paired into points metres off)
PITCH_V = ((-12.0, -5.0), (-2.0, 2.0), (-3.0, 4.0))   # m/s: a pitch's velocity between its first two points
GATE = 0.6                              # m: a point this near the flight's prediction continues it
OUTLIER = 0.1                           # m: a point this far from a flight's fit under gravity is left out of it
FIXED = ("broadcast", "centrefield")


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Cam:
    """A fixed camera from /spec (pos, lookat, focal and principal point; up +z)."""

    def __init__(self, c: dict):
        self.pos = np.array(c["pos"], float)
        self.fw = unit(np.subtract(c["lookat"], c["pos"]))
        self.rt = unit(np.cross(self.fw, (0.0, 0.0, 1.0)))
        self.up = np.cross(self.rt, self.fw)
        self.f = float(c["focal_px"])
        self.cx, self.cy = (float(x) for x in c["principal_point_px"])

    def ray(self, u, v):
        return unit(self.fw + (u - self.cx) / self.f * self.rt - (v - self.cy) / self.f * self.up)

    def project(self, p):
        d = np.asarray(p, float) - self.pos
        z = d @ self.fw
        return None if z <= 0 else (self.cx + self.f * (d @ self.rt) / z, self.cy - self.f * (d @ self.up) / z)


def tiles(view) -> dict:
    """camera -> its image (H x W x 3 uint8) from the observation's sheet."""
    ob = view.get("observation") or {}
    if not ob.get("image_png_b64"):
        return {}
    sheet = np.asarray(Image.open(io.BytesIO(base64.b64decode(ob["image_png_b64"]))).convert("RGB"))
    return {t["camera"]: sheet[t["y"]:t["y"] + t["height"], t["x"]:t["x"] + t["width"]] for t in ob.get("tiles", [])}


def spots(mask, img) -> list:
    """Centroids (u, v) of the mask's small clusters (pixels within 3 px of each other), BLOB_PX in size and as bright
    as the ball (its pixels' darkest channel BRIGHT on average: the robots' white parts are greyer)."""
    ys, xs = np.nonzero(mask)
    if len(xs) > 4000:                  # a changed scene (a new pitch's placing): nothing to find
        return []
    dark = img.min(axis=2)
    out, left = [], np.ones(len(xs), bool)
    for i in range(len(xs)):
        if not left[i]:
            continue
        grp = np.zeros(len(xs), bool)
        grp[i] = True
        while True:
            near = left & ~grp & (np.abs(xs[:, None] - xs[grp][None]) <= 3).any(1) & \
                (np.abs(ys[:, None] - ys[grp][None]) <= 3).any(1)
            if not near.any():
                break
            grp |= near
        left &= ~grp
        if BLOB_PX[0] <= grp.sum() <= BLOB_PX[1] and dark[ys[grp], xs[grp]].mean() >= BRIGHT:
            out.append((float(xs[grp].mean()) + 0.5, float(ys[grp].mean()) + 0.5))
    return out


def candidates(img, prev, last_uv=None) -> list:
    """The ball's possible spots: small white spots new since the previous view, and (a ball rolling slowly or still)
    the white spots near its last spot."""
    white = img.min(axis=2) > WHITE
    found = spots(white & ~(prev.min(axis=2) > WHITE), img) if prev is not None else []
    if last_uv is not None:
        u, v = int(last_uv[0]), int(last_uv[1])
        y0, x0 = max(0, v - NEAR_PX), max(0, u - NEAR_PX)
        sub = (slice(y0, v + NEAR_PX), slice(x0, u + NEAR_PX))
        found += [(a + x0, b + y0) for a, b in spots(white[sub], img[sub])]
    return found


def closest(o1, d1, o2, d2):
    """The midpoint of two rays' closest points and their distance."""
    w = o1 - o2
    b, d, e = d1 @ d2, d1 @ w, d2 @ w
    den = 1.0 - b * b
    if den < 1e-9:
        return None, np.inf
    s, t = (b * e - d) / den, (e - b * d) / den
    p, q = o1 + s * d1, o2 + t * d2
    return 0.5 * (p + q), float(np.linalg.norm(p - q))


class Eye:
    """The ball in 3-D from the fixed cameras: two rays that meet, else (on the ground; not for a ball in flight,
    ground=False) the broadcast ray's point on it. see() picks the point nearest a guess (within GATE of it), else the
    first that `ok` accepts. Its points are about 1.5 cm off (EXACT: False, see Flight); a pitch's first point is
    taken nearer the plate than FIRST_X, clear of the pitcher's hand and past D9's scatter (at the release the ball's
    spot and the hand's paired into points 0.3-0.5 m off)."""
    EXACT = False
    FIRST_X = 6.3

    def __init__(self, spec):
        self.cams = {c["name"]: Cam(c) for c in spec.get("cameras", []) if c.get("name") in FIXED}
        self.prev = {}
        self.last = None                # the last position seen
        self.slow = False               # the ball rolls slowly: look near its last spot too

    def forget(self):
        self.last, self.slow = None, False

    def points(self, view, ground: bool = True, pair: float = PAIR_M) -> list:
        imgs = tiles(view)
        cands = {}
        for name, cam in self.cams.items():
            img = imgs.get(name)
            if img is None:
                continue
            uv = cam.project(self.last) if self.last is not None and self.slow else None
            if uv is not None and not (0 <= uv[0] < img.shape[1] and 0 <= uv[1] < img.shape[0]):
                uv = None
            cands[name] = candidates(img, self.prev.get(name), uv)
            self.prev[name] = img
        out = []
        if len(cands) == 2:
            a, b = (self.cams[n] for n in FIXED)
            pairs = []
            for ua in cands["broadcast"]:
                for ub in cands["centrefield"]:
                    p, gap = closest(a.pos, a.ray(*ua), b.pos, b.ray(*ub))
                    if p is not None and gap < pair and -0.1 < p[2] < 6.0:
                        pairs.append((gap, p))
            out = [p for _, p in sorted(pairs, key=lambda x: x[0])]          # the closest pair first
        if ground and not out and "broadcast" in self.cams:   # one camera: the ball on the ground
            cam = self.cams["broadcast"]
            for uv in cands.get("broadcast", []):
                d = cam.ray(*uv)
                if d[2] < -1e-6:
                    out.append(cam.pos + d * (R_BALL - cam.pos[2]) / d[2])
        return out

    def see(self, view, guess=None, ok=None, gate=GATE, ground=True, pair=PAIR_M):
        pts = self.points(view, ground, pair)
        if guess is not None:
            pts = [p for p in pts if np.linalg.norm(p - guess) < gate]
            best = min(pts, key=lambda p: np.linalg.norm(p - guess), default=None)
        else:
            best = next((p for p in pts if ok is None or ok(p)), None)
        if best is not None:
            self.last = best
        return best


class Flight:
    """Points (t, p) of one flight, p(t) = p0 + v (t - t0) + a/2 (t - t0)^2: exact points (accel) fitted with a constant
    acceleration from three points on (gravity, and the drag and the spin's lift as they act over a pitch's half
    second), else under gravity alone: from the cameras' points (about 1.5 cm off, 0.05 s apart) a fitted acceleration
    is 10 m/s^2 and more off over a pitch's first 0.1 s, while drag and lift move a pitch's crossing by centimetres."""

    def __init__(self, accel: bool = False):
        self.pts, self.accel = [], accel

    def add(self, t, p):
        if p is not None and (not self.pts or t > self.pts[-1][0]):
            self.pts.append((t, np.asarray(p, float)))

    def fit(self):
        if len(self.pts) < 2:
            return None
        t0 = self.pts[0][0]
        T = np.array([t - t0 for t, _ in self.pts])
        P = np.array([p for _, p in self.pts])
        if self.accel and len(self.pts) >= 3:
            A = np.stack([np.ones_like(T), T, 0.5 * T * T], 1)
            (p0, v, a), *_ = np.linalg.lstsq(A, P, rcond=None)
        else:
            P[:, 2] += 0.5 * G * T * T
            A = np.stack([np.ones_like(T), T], 1)
            (p0, v), *_ = np.linalg.lstsq(A, P, rcond=None)
            r = np.linalg.norm(A @ np.stack([p0, v]) - P, axis=1)
            if len(T) >= 3 and r.max() > OUTLIER:                  # one point off the flight: fitted without it
                (p0, v), *_ = np.linalg.lstsq(A[r < r.max()], P[r < r.max()], rcond=None)
            a = np.array([0.0, 0.0, -G])
        return t0, p0, v, a

    def at(self, t, fit=None):
        t0, p0, v, a = fit or self.fit()
        s = t - t0
        return p0 + v * s + 0.5 * a * s * s

    def cross_x(self, x, fit=None):
        """(time, point) where the fitted flight reaches x (its first time there), or None."""
        fit = fit or self.fit()
        if fit is None or abs(fit[2][0]) < 0.5:
            return None
        t0, p0, v, a = fit
        if abs(a[0]) < 1e-6:
            s = (x - p0[0]) / v[0]
        else:
            disc = v[0] * v[0] + 2.0 * a[0] * (x - p0[0])
            if disc < 0:
                return None
            roots = [(-v[0] + sg * math.sqrt(disc)) / a[0] for sg in (1.0, -1.0)]
            s = min((r for r in roots if r >= 0), default=None)
            if s is None:
                return None
        return t0 + s, self.at(t0 + s, fit)


def aim(p0, target, speed):
    """(elevation, azimuth) in degrees of a throw at `speed` from p0 through target (x, y, z) under gravity: the lower
    arc, or None when it cannot reach."""
    d = np.subtract(target[:2], p0[:2])
    D, dz = float(np.hypot(*d)), float(target[2] - p0[2])
    az = math.degrees(math.atan2(d[1], d[0]))
    lo, hi = math.radians(-20.0), math.radians(45.0)

    def miss(e):
        c = math.cos(e)
        return D * math.tan(e) - G * D * D / (2 * speed * speed * c * c) - dz
    if miss(lo) > 0 or max(miss(lo + (hi - lo) * i / 40) for i in range(41)) < 0:
        return None
    for _ in range(50):                 # the lower root: miss rises from lo
        mid = 0.5 * (lo + hi)
        if miss(mid) < 0:
            lo = mid
        else:
            hi = mid
    return math.degrees(lo), az


def move(role, xy, face=None) -> dict:
    """The move act: role to xy at full speed (turned to `face` there, if given)."""
    cmd = {"type": "move", "entity": role, "x": float(xy[0]), "y": float(xy[1]), "speed": WALK}
    return cmd if face is None else {**cmd, "face": float(face)}


def path(p0, speed, el, az, t):
    e, a = math.radians(el), math.radians(az)
    v = speed * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    return np.asarray(p0, float) + v * t - np.array([0.0, 0.0, 0.5 * G * t * t])


def cover_spot(bag, frm) -> tuple[tuple[float, float], float]:
    """Where the coverer stands on first base (its middle: bag) facing a thrower (or the ball's holder) at frm: ((x, y),
    facing). Its pelvis inside the bag's middle towards fair territory, so far that its foot on the foul side (FOOT_Y
    aside of the pelvis: the more so the more its side is to the foul line) is COVER_FOOT inside the middle, on the
    bag's fair (inner) half: its body as far off the foul half as a foot on the bag allows (the batter-runner runs to
    the foul half, base_path; a coverer with its pelvis 0.1-0.15 m inside the middle and its side to the line was run
    into: obstruction)."""
    bx, by = bag
    x, y = bx, by
    for _ in range(3):                                   # the facing from the spot, the spot from the facing
        face = math.atan2(frm[1] - y, frm[0] - x)
        across = abs(math.cos(face) - math.sin(face)) / math.sqrt(2)     # |the fair direction (1, 1)/sqrt 2 . left|
        off = (COVER_FOOT + FOOT_Y * across) / math.sqrt(2)
        x, y = bx + off, by + off
    return (x, y), math.atan2(frm[1] - y, frm[0] - x)


def yield_spot(p, q, ways, walk):
    """Where a fielder walking from p to q (at walk m/s) waits for a runner whose way (ways: (where the runner is,
    its next base) each) that walk crosses or comes YIELD_LANE near, ahead of the runner, the runner (at RUNNER_GUESS)
    there before the fielder is CLEAR_M past it plus YIELD_S: on its own side, CLEAR_M + CLEAR_OUT off the way (or
    farther, where it stands); None if no runner is in the way. (A fielder gives a runner the base path unless it holds
    the ball or fields it: OBR Definitions, Obstruction; 6.01(h).)"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    for a, b in ways:
        a = np.asarray(a, float)
        u = np.asarray(b, float) - a
        L = float(np.hypot(*u))
        if L < 1e-6:
            continue
        u /= L
        op, oq = (float(u[0] * (z - a)[1] - u[1] * (z - a)[0]) for z in (p, q))   # left of the way
        if op * oq <= 0.0 and abs(op - oq) > 1e-9:
            x = p + (q - p) * (op / (op - oq))           # the walk crosses the way at x
            t_cov = (float(np.hypot(*(x - p))) + CLEAR_M) / walk
        elif min(abs(op), abs(oq)) < YIELD_LANE:
            x = p if abs(op) < abs(oq) else q            # it comes near it there (and may stay)
            t_cov = math.inf
        else:
            continue
        tx = float((x - a) @ u)
        if not -CLEAR_OUT < tx <= L + CLEAR_M or tx / RUNNER_GUESS >= t_cov + YIELD_S:
            continue                                     # behind the runner, or across well before it
        side = (1.0 if op >= 0.0 else -1.0) if abs(op) > 1e-3 else (-1.0 if oq >= 0.0 else 1.0)
        t = min(max(float((p - a) @ u), 0.0), L)
        off = side * max(abs(op), CLEAR_M + CLEAR_OUT)
        to = a + t * u + off * np.array([-u[1], u[0]])
        return float(to[0]), float(to[1])
    return None


def cover_wait(bag, outside=False) -> tuple[float, float]:
    """Where the coverer waits off the runners' ways (home to first, first to second) until a teammate has the ball to
    throw there (a fielder on the bag or the path without the ball obstructs a runner: 6.01(h)): COVER_WAIT from first
    base (its middle: bag) on the bisector of its inside angle (+y); outside: of the angle outside the first-second
    path, between it and the foul line beyond first (+x), for a coverer on that side with a runner bound for second
    (it waits there, not crossing that runner's way: the reference's)."""
    bx, by = bag
    return (bx + COVER_WAIT, by) if outside else (bx, by + COVER_WAIT)


def clear_spots(pos, idle, ways) -> dict:
    """Where fielders with nothing to do (idle; pos: role -> (x, y)) step out of runners' ways (ways: (where the runner
    is, its next base) each, of runners off their bases): one within CLEAR_M of a way, ahead of the runner, square to
    it to CLEAR_M + CLEAR_OUT on its own side; one in two ways, out of the nearer runner's. role -> (x, y). (A fielder
    neither holding nor fielding the ball that impedes a runner obstructs it: OBR 6.01(h), Definitions: Obstruction.)"""
    out = {}
    for a, b in ways:
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        u = b - a
        L = float(np.hypot(*u))
        if L < 1e-6:
            continue
        u /= L
        for role in idle:
            q = np.asarray(pos[role], float) - a
            t = float(q @ u)
            off = float(u[0] * q[1] - u[1] * q[0])        # left of the way
            if 0.0 < t <= L + CLEAR_M and abs(off) < CLEAR_M and float(np.hypot(*q)) < out.get(role, (np.inf,))[0]:
                side = 1.0 if off >= 0.0 else -1.0
                out[role] = (float(np.hypot(*q)), a + t * u + side * (CLEAR_M + CLEAR_OUT) * np.array([-u[1], u[0]]))
    return {role: (float(to[0]), float(to[1])) for role, (_, to) in out.items()}


def runner_guess(a, b, s) -> tuple[float, float]:
    """Where a runner off base a towards base b is guessed s seconds after it was first seen off a in the play (the
    referee's on_base; one off it as the play starts: from the play's start), RUNNER_GUESS along its way, at b at the
    most: a program that sees no robot of the other side's. (From the play's start until 11-02: a runner leaving late
    was guessed past at once, and the coverer walked onto the bag in its way: 28 of the reference's 36 obstruction
    awards of 20 matches.)"""
    (x0, y0), (x1, y1) = a, b
    run = RUNNER_GUESS * max(0.0, s)
    f = min(1.0, run / max(1e-6, math.dist((x0, y0), (x1, y1))))
    return x0 + f * (x1 - x0), y0 + f * (y1 - y0)


# ------------------------------------------------------------------------------------------- the reference player
def base_path(spec):
    """/spec bases -> first base, the base after each (a forced runner's: 1 second, 2 third, 3 home: the plate's
    middle), the coverer's spot facing home (cover_spot: on the bag's inner half; it picks the coverer, which then faces
    the holder) and the batter-runner's (on the bag's foul half: it stops there; a spot past the bag led the platform's
    walk round a coverer standing by it, so the runner missed the bag). (The coverer stood 0.6 m inside the bag until
    11-02: on the first-second path, where 47 of 52 obstruction awards of a 20-match ladder had it.)"""
    b = spec["bases"]
    first = np.array(b["first"], float)
    after = {1: tuple(b["second"]), 2: tuple(b["third"]), 3: (ZONE_X, 0.0)}
    return first, after, np.array(cover_spot(first, (ZONE_X, 0.0))[0]), first - 0.12 * FAIR


def image_time(view, t: float) -> float:
    """The time of the view's images: their frames' own step (observation.frames, eo-seat/1: in real time an image
    is older than the reply that delivers it, by the declared camera latency), else t (the state's time: an image
    drawn in-process at that step)."""
    steps = [f["step"] for f in (view.get("observation") or {}).get("frames") or [] if f.get("step") is not None]
    return max(steps) * DT if steps else t


class Reference:
    def __init__(self, spec, seat, seed=0, eye=None):
        self.high = spec.get("action_level", "high") == "high"
        self.eye = eye or Eye(spec)     # another eye: tools/check's truth perception (reference_check.py)
        self.first, self.bases, self.cover, self.run_to = base_path(spec)
        self.rng = np.random.default_rng(int(seed) * 7919 + 3)
        self.flights = []               # seen flight times of the opponent's pitches (s)
        self.release = RELEASE0.copy()  # the pitcher's release from its pelvis, as seen
        self.fix = {}                   # speed -> (elevation, heading) corrections (deg)
        self.stage = None
        self.fresh()
        self.view_s = VIEW_S
        self.swing_s = SWING_S          # its swing's time from start to contact (the open reference's: its own)
        self.t_prev = None

    def fresh(self):
        """A new pitch: nothing seen, sent or under way."""
        exact = self.eye.EXACT
        self.t_rel, self.pitch_fl, self.ball_fl = None, Flight(exact), Flight(exact)  # the pitch's; the ball's in play
        self.sent, self.swung, self.pitched, self.roles, self.throw = {}, False, None, {}, None
        self.t_off = {}                 # (runner, base) -> when it was first seen off that base in the play
        self.down = set()               # the fielders it crouched to scoop
        self.eye.forget()

    def review(self, reply):
        return "reference player: scripted", "reference player: same policy"

    # ------------------------------------------------------------------ each view
    def act(self, view):
        st = view.get("state") or {}
        g = st.get("game") or {}
        if st.get("world") != "running" or not self.high or not g:
            return None
        t = float(st.get("t_sim", 0.0))
        if self.t_prev is not None and 0 < t - self.t_prev < 0.5:
            self.view_s = t - self.t_prev
        self.t_prev = t
        stage = g.get("stage")
        if stage == "ready" and self.stage != "ready":          # a new pitch: the last one's lessons, then afresh
            self.learn()
            self.fresh()
        self.stage = stage
        if stage == "play":             # the runners' clocks (runner_guess): from leaving their bases
            for r in g.get("runners") or []:
                if r.get("on_base"):
                    self.t_off.pop((r.get("name"), r.get("base")), None)
                else:
                    self.t_off.setdefault((r.get("name"), r.get("base")), t)
        robots = st.get("robots") or {}
        p = self.look(view, image_time(view, t), stage) if stage in ("pitch", "play") else None
        if stage == "pitch" and self.t_rel is None:
            self.t_rel = t - 0.5 * self.view_s
        if g.get("batting") == "you":
            return self.bat(g, t, stage)
        if stage == "ready" and self.pitched is None:
            return self.pitch(robots.get("pitcher"), g)
        if stage == "play" and g.get("batted") in ("air", "fair"):
            return self.field(robots, p, t, g)
        return None

    def look(self, view, t, stage):
        """The ball this view's images show (t: the images' time, image_time): a pitch's first point where the pitcher
        releases it, then the points its fitted flight predicts; after a contact the points near the last one (by its
        speed), the ground near it once it rolls slowly."""
        fl, eye = (self.pitch_fl if stage == "pitch" else self.ball_fl), self.eye
        if stage == "pitch":            # in flight: closely paired points of the two cameras only (a ground point
            pitch = {"ground": False, "pair": PAIR_FLIGHT}   # from one camera, the centre-field view hidden behind
            if len(fl.pts) >= 2:                             # the pitcher, was metres off)
                p = eye.see(view, guess=fl.at(t), **pitch)
            elif fl.pts:                # the second point: a pitch's velocity from the first, else the first was not it
                t0, q = fl.pts[0]
                p = eye.see(view, ok=lambda p: all(lo < x < hi for x, (lo, hi) in zip((p - q) / (t - t0), PITCH_V)),
                            **pitch)
                if p is None and t - t0 > 2.5 * self.view_s:
                    fl.pts.clear()
            else:
                p = eye.see(view, ok=lambda p: 2.5 < p[0] < eye.FIRST_X and abs(p[1]) < 1.2 and 0.3 < p[2] < 2.2,
                            **pitch)
        else:
            v = self.ball_velocity()
            eye.slow = eye.last is not None and np.linalg.norm(v) < 2.0
            if eye.last is None:
                p = eye.see(view)
            else:
                guess = eye.last + v * (t - fl.pts[-1][0]) if fl.pts else eye.last
                p = eye.see(view, guess=guess, gate=GATE + 0.05 * np.linalg.norm(v)) if np.linalg.norm(v) > 0 else \
                    eye.see(view, ok=lambda p: np.linalg.norm(p - eye.last) < 3.0)
        fl.add(t, p)
        return p

    # ------------------------------------------------------------------ batting
    def bat(self, g, t, stage):
        if stage == "pitch" and not self.swung:
            fit = self.pitch_fl.fit()
            hit = self.pitch_fl.cross_x(ZONE_X, fit) if fit is not None else None      # the call
            meet = self.pitch_fl.cross_x(CONTACT_X, fit) if hit is not None else None  # the swing's contact
            hit = hit if meet is not None else None
            if hit is not None:
                t_c = meet[0]
                if t_c - t - self.swing_s[1] > 1.5 * self.view_s and len(self.pitch_fl.pts) < 4:
                    return None         # another view still leaves the swing its time
            else:                       # not seen enough yet: the pitch's time to the plate as before
                t_c = self.t_rel + (float(np.mean(self.flights)) if self.flights else (RUBBER_X - ZONE_X) / 7.25)
                if t_c - t > self.swing_s[0]:
                    return None
            self.swung = True
            if hit is None:
                if g.get("strikes", 0) < 2:
                    return None
                y, z = 0.0, 0.5 * sum(ZONE_Z)
            else:
                y, z = float(hit[1][1]), float(hit[1][2])
                body = None if abs(y) <= ZONE_Y and ZONE_Z[0] <= z <= ZONE_Z[1] else \
                    self.pitch_fl.cross_x(BODY_X, fit)
                if body is not None and BODY_Y[0] < body[1][1] < BODY_Y[1] and BODY_Z[0] < body[1][2] < BODY_Z[1]:
                    return {"type": "bail"}
                m = MARGIN[1] if g.get("strikes", 0) >= 2 else MARGIN[0]
                if abs(y) > ZONE_Y + m or not ZONE_Z[0] - m <= z <= ZONE_Z[1] + m:
                    return None         # a ball: taken
                y, z = float(meet[1][1]), float(meet[1][2])
            return {"type": "swing", "t": round(float(t_c), 3), "height": float(np.clip(z, 0.3, 0.8)),
                    "y": float(np.clip(y, -0.4, 0.4))}
        if stage == "play":                 # the runners: the batter-runner to first, a forced runner on, every
            ball = self.eye.last            # runner on a fair ball seen deep (beyond DEEP_M from home)
            deep = g.get("batted") == "fair" and ball is not None and float(np.hypot(ball[0], ball[1])) > DEEP_M
            for r in g.get("runners") or []:
                if r["base"] == 0 and not self.sent.get(("run", r["name"])):
                    self.sent[("run", r["name"])] = True
                    return move(r["name"], self.run_to, -math.pi / 4)
                if (r["forced"] or deep and r["on_base"]) and 1 <= r["base"] <= 3 and \
                        not self.sent.get(("run", r["name"])):
                    self.sent[("run", r["name"])] = True
                    return move(r["name"], self.bases[r["base"]])
        return None

    # ------------------------------------------------------------------ pitching
    def pitch(self, me, g):
        if not me or me.get("holding") != "hand" or (g.get("pitch_clock_s") or 15.0) > 13.5:
            return None
        speed = float(PITCH_SPEEDS[int(self.rng.integers(len(PITCH_SPEEDS)))])
        h = float(me["yaw"])
        c, s = math.cos(h), math.sin(h)
        r = self.release
        at = np.array([me["x"] + c * r[0] - s * r[1], me["y"] + s * r[0] + c * r[1], r[2]])
        got = aim(at, (ZONE_X, *PITCH_AIM), speed)
        if got is None:
            return None
        de, da = self.fix.get(speed, (0.0, 0.0))
        el, az = float(np.clip(got[0] + de, -20.0, 45.0)), got[1] + da
        self.pitched = {"speed": speed, "at": at, "pelvis": (me["x"], me["y"], h)}
        return {"type": "pitch", "speed": speed, "elevation": el, "azimuth": (az + 180.0) % 360.0 - 180.0}

    def learn(self):
        """The last pitch as seen: batting, what it took to the plate (the next guess); pitching, where it left the
        hand and crossed the zone's plane (the next pitch's release and corrections); none from a pitch seen at fewer
        than SEEN_MIN points."""
        if self.t_rel is None or len(self.pitch_fl.pts) < SEEN_MIN:
            return
        fl = self.pitch_fl
        fit = fl.fit()
        hit = fl.cross_x(ZONE_X, fit)
        if hit is None:
            return
        if self.pitched is None:
            if 0.2 < hit[0] - self.t_rel < 1.0:
                self.flights = (self.flights + [hit[0] - self.t_rel])[-10:]
            return
        x, y, h = self.pitched["pelvis"]
        rel = fl.at(self.t_rel, fit) - np.array([x, y, 0.0])     # the release: the fitted flight back at its moment
                                                                 # (the first point was 0.4-2 m on: the truth eye's
                                                                 # first is at x < 4.8, the aim then 18 deg off)
        c, s = math.cos(h), math.sin(h)
        local = np.array([c * rel[0] + s * rel[1], -s * rel[0] + c * rel[1], rel[2]])
        self.release = 0.7 * self.release + 0.3 * local
        D = max(1.0, self.pitched["at"][0] - ZONE_X)
        de, da = self.fix.get(self.pitched["speed"], (0.0, 0.0))
        self.fix[self.pitched["speed"]] = (de + GAIN * math.degrees((PITCH_AIM[1] - hit[1][2]) / D),
                                           da - GAIN * math.degrees((PITCH_AIM[0] - hit[1][1]) / D))

    # ------------------------------------------------------------------ fielding
    def field(self, robots, p, t, g):
        ball = self.eye.last
        holder = next((r for r in FIELDERS if (robots.get(r) or {}).get("holding")), None)
        want = {}
        if not self.roles:              # the coverer: the fielder nearest first; the chaser: the nearest the ball
            near = sorted((r for r in FIELDERS[1:] if r in robots),
                          key=lambda r: np.hypot(robots[r]["x"] - self.cover[0], robots[r]["y"] - self.cover[1]))
            self.roles["cover"] = near[0] if near else None
        cover = self.roles["cover"]
        chase = None
        if cover:
            want[cover] = None          # below, facing the holder or the chaser
        if holder:
            want.update(self.holder_cmds(holder, cover, robots, t))
        elif ball is not None:
            vel = self.ball_velocity()
            stop = ball[:2] + vel[:2] * 0.6
            chase = min((r for r in FIELDERS if r in robots and r != cover),
                        key=lambda r: np.hypot(robots[r]["x"] - stop[0], robots[r]["y"] - stop[1]))
            me = robots[chase]
            face = math.atan2(stop[1] - me["y"], stop[0] - me["x"])
            c, s = math.cos(face), math.sin(face)
            fwd, left = SCOOP_AT
            spot = stop - np.array([fwd * c - left * s, fwd * s + left * c])      # the ball by its glove side
            if ball[2] < 0.15 and np.linalg.norm(vel[:2]) < SLOW and \
                    np.hypot(me["x"] - spot[0], me["y"] - spot[1]) < SPOT_TOL:
                want[chase] = {"type": "scoop", "entity": chase, "x": float(ball[0]), "y": float(ball[1])}
                self.down.add(chase)
            else:
                want[chase] = move(chase, spot, face)
        if cover and want[cover] is None:
            want[cover] = self.catch_cmd(cover, robots[cover], t) if self.throw is not None and not holder else \
                self.cover_cmd(cover, robots, holder, g, t)
        idle = [r for r in FIELDERS if r in robots and r not in want and r not in self.down]
        for role, to in clear_spots({r: (robots[r]["x"], robots[r]["y"]) for r in idle}, idle,
                                    self.runner_ways(g, t, on_base=False)).items():
            want[role] = move(role, to)         # out of a runner's way (the others' clear_paths)
        return self.next_cmd(want)

    def cover_cmd(self, cover, robots, holder, g, t):
        """The coverer off the bag at cover_wait until a teammate holds the ball to throw it there (not running it to
        the bag itself: RUN_BAG), then on first base's cover_spot facing it; on either walk, waiting off the way of an
        opponent runner bound for second or beyond (runner_ways) ahead of it, on its own side (yield_spot), until
        the runner is guessed past. (Standing on the bag or the path without the ball it was run into: 6.01(h).)"""
        h, me, ways = robots.get(holder) if holder else None, robots[cover], self.runner_ways(g, t)
        if h is not None and np.hypot(h["x"] - self.first[0], h["y"] - self.first[1]) >= RUN_BAG:
            xy, face = cover_spot(self.first, (h["x"], h["y"]))
        else:                           # outside the first-second path with a runner bound for second: it waits there
            u = np.subtract(self.bases[1], self.first)
            out = float(u[0] * (me["y"] - self.first[1]) - u[1] * (me["x"] - self.first[0])) < 0.0 and \
                any(np.allclose(b, self.bases[1]) for _, b in ways)
            xy, face = cover_wait(self.first, out), WAIT_FACE
        wait = yield_spot((me["x"], me["y"]), xy, ways, WALK)
        return move(cover, xy, face) if wait is None else move(cover, wait)

    def runner_ways(self, g, t, on_base=True) -> list:
        """The opponent's runners' ways, each (where it is guessed, its next base): on its base while the referee has
        it there, else runner_guess from when it was seen leaving it (it sees no robot of theirs). on_base: those bound
        for second or beyond, off their bases, forced off them or on first, forced or not (forced only once the ball
        is fair: at the contact the coverer set off for the inside spot, across the way of the runner leaving first;
        26 obstruction awards in 20 matches, 11-02) (the coverer's yield_spot and its waiting side); not on_base: all
        off their bases, the batter-runner's too (clear_spots, as the others' clear_paths)."""
        at = {0: self.bases[3], 1: self.first, 2: self.bases[1], 3: self.bases[2]}
        to = {0: self.first, **self.bases}
        ways = []
        for r in g.get("runners") or []:
            b = r.get("base")
            if b not in at or on_base and b == 0 or r["on_base"] and not (on_base and (r["forced"] or b == 1)):
                continue
            s = 0.0 if r["on_base"] else t - self.t_off.get((r["name"], b), t)
            ways.append((runner_guess(at[b], to[b], s), to[b]))
        return ways

    def ball_velocity(self):
        pts = self.ball_fl.pts[-3:]
        if len(pts) < 2 or pts[-1][0] - pts[0][0] <= 0:
            return np.zeros(3)
        return (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])

    def holder_cmds(self, holder, cover, robots, t):
        me = robots[holder]
        if holder in self.down:         # up first, the ball in its glove
            self.down.discard(holder)
            return {holder: {"type": "stand", "entity": holder}}
        d = float(np.hypot(me["x"] - self.first[0], me["y"] - self.first[1]))
        if d < RUN_BAG or not cover or holder == cover:
            return {holder: move(holder, self.first)}
        if self.throw is not None and self.throw["by"] == holder:
            return {}
        (cx, cy), _ = cover_spot(self.first, (me["x"], me["y"]))      # where the coverer takes it (cover_cmd)
        to = math.atan2(cy - me["y"], cx - me["x"])
        face = to - math.radians(THROW_AZ)  # the throw heads THROW_AZ left of the facing
        fx, fy, fz = RELEASE_AT
        frm = np.array([me["x"] + fx * math.cos(to) - fy * math.sin(to), me["y"] + fx * math.sin(to) +
                        fy * math.cos(to), fz])
        got = aim(frm, (cx, cy, CATCH_Z), THROW_SPEED)
        if got is None:                 # out of the throw's reach (the mound is 14 m from first): it walks the ball
            return {holder: move(holder, self.first)}       # nearer first (the opponents' too, scripted.py)
        if abs((face - me["yaw"] + math.pi) % (2 * math.pi) - math.pi) > THROW_FACE:
            return {holder: move(holder, (me["x"], me["y"]), face)}            # turned for the throw first
        cmd = {"type": "throw", "entity": holder, "speed": THROW_SPEED, "elevation": float(got[0]),
               "azimuth": float(got[1])}
        self.throw = {"by": holder, "from": frm, "el": got[0], "az": got[1], "t": t + THROW_S, "cmd": cmd}
        self.ball_fl = Flight(self.eye.EXACT)
        return {holder: cmd}

    def catch_cmd(self, cover, me, t):
        """The glove's pocket on the throw's path where it passes nearest the coverer (seen when it flies, else
        predicted), within the standing glove's heights."""
        th = self.throw
        fit = self.ball_fl.fit() if len(self.ball_fl.pts) >= 3 else None
        ts = np.linspace(0.0, 2.0, 81)
        pts = [self.ball_fl.at(th["t"] + s, fit) if fit is not None else
               path(th["from"], THROW_SPEED, th["el"], th["az"], s) for s in ts]
        pelvis = np.array([me["x"], me["y"], 0.9])
        q = min((p for p in pts if 0.45 < p[2] < 1.4), key=lambda p: np.linalg.norm(p - pelvis), default=None)
        if q is None:
            return {"type": "stand", "entity": cover}
        face = np.asarray(th["from"], float) - q                     # the opening towards the throw's release
        return {"type": "glove", "entity": cover, "x": float(q[0]), "y": float(q[1]), "z": float(q[2]),
                "face": [round(float(x), 4) for x in face / max(float(np.linalg.norm(face)), 1e-9)]}

    def next_cmd(self, want):
        """One command per view: the first wanted one not sent yet (a move or a pocket that moved RESEND)."""
        for role, cmd in want.items():
            old = self.sent.get(role)
            if old is not None and old["type"] == cmd["type"] and \
                    np.hypot(old.get("x", 0) - cmd.get("x", 0), old.get("y", 0) - cmd.get("y", 0)) < RESEND and \
                    abs(old.get("z", 0) - cmd.get("z", 0)) < RESEND:
                continue
            self.sent[role] = cmd
            return cmd
        return None


class SkillReference:
    """The low level's in-loop oracle (sport.toml [modes.low.inloop] reference_class): the Reference's decisions, its
    pitches and swings sent as skill calls, which the simulator lowers with the seat's own pitch.py (solution/skill =
    lowlevel/reference), its moves as walk_plan goals; its scoops, gloves, stands, throws and bails are dropped (no
    low-level command does them for it: its fielders go to the ball and cover first, its holder never gets one)."""

    def __init__(self, spec, seat, seed=0):
        self.ref = Reference(dict(spec, action_level="high"), seat, seed)

    def review(self, reply):
        return self.ref.review(reply)

    def act(self, view):
        a = self.ref.act(view)
        if a is None or a["type"] in ("pitch", "swing"):
            return a
        if a["type"] == "move":
            return {"type": "walk_plan", "entity": a["entity"], "goal": [a["x"], a["y"], a["speed"]],
                    **({"face": a["face"]} if "face" in a else {})}
        return None


class LocalSkill:
    """Our reference skills (the toolkit-only pitch and swing: lowlevel/reference/pitch.py; in a task solution/skill/
    pitch.py) called in the player's own process: a library of the open reference's program, not a skill of the
    platform's."""

    def __init__(self, spec, tag="ref"):
        import os
        import sys
        here = os.path.dirname(os.path.abspath(__file__))
        for d in (os.path.join(here, "skill"), os.path.join(here, "lowlevel", "reference")):
            f = os.path.join(d, "pitch.py")
            if os.path.isfile(f):
                break
        else:
            raise FileNotFoundError("pitch.py: neither solution/skill nor lowlevel/reference")
        self.mod = type(sys)(f"bb_open_pitch_{tag}")      # a fresh module per player (its memory is its own)
        self.mod.__file__ = f
        with open(f) as fh:
            exec(compile(fh.read(), f, "exec"), self.mod.__dict__)
        self.spec = spec

    def call(self, fn, *args, state):
        f = getattr(self.mod, fn, None)
        return None if f is None else f(*args, state=state, spec=self.spec)


def entity_of(body, role):
    """A skill's command (or batch) for robot `role`."""
    if body is None:
        return None
    if body.get("type") == "batch":
        return {**body, "cmds": [{**c, "entity": role} for c in body["cmds"]]}
    return {**body, "entity": role}


REQUEST_BYTES = 60000                   # one act's JSON at most (the service refuses a request over 64 KiB, core/http.py;
                                        # the rest for its request id)


def _size(x) -> int:
    return len(json.dumps(x))           # as core/client.py sends it


def split_plan(cmd, budget: int = REQUEST_BYTES) -> list:
    """A plan too large for one act (a pitch's 241 rows of all 29 joints: 139 kB) as consecutive plans of its rows, the
    row 0 of each at its own control step (k0, k0 + n, ...): each waits for its step and takes over there (waiting.py:
    a command sent later for a later step leaves the earlier ones), so the robot runs the same rows; each keeps the
    groups and gains, the open (the ball's release, timed from the first plan's row 0, D9) stays with the first. A plan
    within budget, or one without k0, as it is."""
    if cmd.get("type") != "plan" or cmd.get("k0") is None or _size(cmd) <= budget:
        return [cmd]
    rows = len(cmd["q"])
    head = {k: v for k, v in cmd.items() if k not in ("q", "qd", "tau")}
    per = (_size(cmd) - _size(head)) // rows + 1            # bytes a row takes (q, qd and tau)
    n = max(2, (budget - _size(head)) // per)               # >= 2 rows: [lowlevel] min_plan_interval_steps
    return [{**{k: v for k, v in head.items() if k != "open" or a == 0}, "k0": cmd["k0"] + a,
             **{k: cmd[k][a:a + n] for k in ("q", "qd", "tau") if k in cmd}} for a in range(0, rows, n)]


def acts_of(cmds, budget: int = REQUEST_BYTES) -> list:
    """Commands as the acts that carry them, in their order: plans too large split (split_plan), then as many to a
    batch as fit in budget (at most 9, lowcmd.MAX_BATCH)."""
    out, cur = [], []
    for c in (c for cmd in cmds for c in split_plan(cmd, budget)):
        if cur and (len(cur) == 9 or _size({"type": "batch", "cmds": cur + [c]}) > budget):
            out.append(cur)
            cur = []
        cur.append(c)
    if cur:
        out.append(cur)
    return [b[0] if len(b) == 1 else {"type": "batch", "cmds": b} for b in out]


OPEN_SWING_LEAD = 0.1                   # s: the open reference's swing before its table's contact time: its rows joining
                                        # from the arms' targets, and its command's way to the world
PITCH_AHEAD = int(round(0.5 / DT))      # control steps: in real time (OpenReference.play) its pitch's plan starts this
                                        # much later than the skill's own k0 (the view's step + the table's still, 30):
                                        # at x1 the plan's first part reached the world 4-34 steps after the view, 0.3 s
                                        # at most before its k0, and a part later than its k0 is refused (11-02, ro-bb-x1)
REPITCH_MIN_S = 2.0                     # s on the pitch clock: a refused pitch is pitched again only with this much
                                        # left (a pitch is 1.2-1.6 s from its command to the release)
HOLD_KP, HOLD_KD = 1000.0, 20.0         # its legs held still once a run ends (the platform's own stance gains)


def refused_pitch(body, rep) -> bool:
    """Whether the world refused at its effect (the reply's took_effect has `rejected`) a pitcher's plan this act
    carried; rep is the act's reply (core/realtime.py: a batch's per command in `results`)."""
    batch = body.get("type") == "batch"
    cmds, res = (body["cmds"], rep.get("results") or []) if batch else ([body], [rep])
    return any(c.get("entity") == "pitcher" and c.get("type") == "plan" and
               ((r or {}).get("took_effect") or {}).get("rejected") for c, r in zip(cmds, res))


def steer(st, gx, gy, speed, there=False):
    """The velocity command (vx forward, vy left, wz) that takes a robot at st towards (gx, gy): turn towards it, then
    straight on, slowing within a metre; None once there (RunLegs.ARRIVE; one that was there: until LEAVE)."""
    dx, dy = gx - st["x"], gy - st["y"]
    dist = math.hypot(dx, dy)
    if dist < (RunLegs.LEAVE if there else RunLegs.ARRIVE):
        return None
    err = (math.atan2(dy, dx) - st["yaw"] + math.pi) % (2 * math.pi) - math.pi
    if abs(err) > 0.6:
        return [0.1, 0.0, max(-1.2, min(1.2, 2.0 * err))]
    return [min(speed, 0.15 + 0.8 * dist), 0.0, max(-0.8, min(0.8, 1.5 * err))]


class RunLegs:
    """The open reference's own running legs (the Engineer seat is given no walking policy: sport.toml [seat.low]
    policies = []): the platform's runner v2 (runner/runner.py, runner_g1.npz: the reference's library, in its task
    solution, never in a seat), evaluated in this program every second control step (its 50 Hz) from each robot's
    proprioception in the state (the pelvis's quaternion and gyro, the 29 joints and their speeds), its 12 leg targets
    sent with `joints` (the waist and arms at their targets, the platform's gains: the runner's training PD). There it
    runs at a zero command STOP_S, then its legs are held still where they are (HOLD_KP / HOLD_KD)."""
    SPEED = 2.0                         # m/s forwards (within the runner's tested cap, runner/README)
    STOP_S = 0.5
    ARRIVE, LEAVE = 0.3, 0.6            # m

    def __init__(self, spec):
        import os
        import sys
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        import importlib  # noqa: PLC0415
        # runner/runner.py is the reference's own trained policy (numpy only; no simulator or framework: the user's
        # 10-31 decision lets a reference bring its own walking), loaded as the toolkit's libraries are
        self.Runner = importlib.import_module("runner.runner").Runner
        pd = (spec.get("open_control") or {}).get("pd") or {}
        up_kp, up_kd = list(pd.get("kp") or [])[12:], list(pd.get("kd") or [])[12:]
        self.kp = [HOLD_KP] * 12 + up_kp if len(up_kp) == 17 else None
        self.kd = [HOLD_KD] * 12 + up_kd if len(up_kd) == 17 else None
        self.pol: dict = {}             # robot -> its Runner (its own memory)
        self.state: dict = {}           # robot -> "run" | ("stop", k) | "held"
        self.due: dict = {}             # robot -> the control step of its next leg row

    def go(self, name, st, gx, gy, k) -> dict | None:
        """Robot `name` (state st at control step k) towards (gx, gy): a joints command, or None (nothing due)."""
        if st.get("fallen"):
            self.forget(name)
            return None
        if k < self.due.get(name, k):
            return None
        now = self.state.get(name)
        if now == "held":
            return None
        v = steer(st, gx, gy, self.SPEED, now is not None and now != "run")
        if v is None and now == "run":
            now = self.state[name] = ("stop", k)
        if v is None and isinstance(now, tuple) and (k - now[1]) * DT >= self.STOP_S:
            return self.hold(name, st)
        pol = self.pol.get(name)
        if pol is None:
            pol = self.pol[name] = self.Runner(cap=(self.SPEED, 0.5, 0.5, 1.57))
            pol.reset()
        if v is not None:
            self.state[name] = "run"
        legs = pol.step(st["pelvis_quat"], st["pelvis_gyro"], st["joints"], st["joint_speeds"],
                        v if v is not None else [0.0, 0.0, 0.0])
        self.due[name] = k + 2
        upper = (st.get("targets") or st["joints"])[12:]
        return {"type": "joints", "entity": name, "q": [round(float(a), 5) for a in [*legs, *upper]]}

    def hold(self, name, st) -> dict:
        """Robot `name`'s legs held still where they are (HOLD_KP / HOLD_KD; the waist and arms at their targets)."""
        self.state[name] = "held"
        q = [round(float(a), 5) for a in [*st["joints"][:12], *(st.get("targets") or st["joints"])[12:]]]
        if self.kp is None:
            return {"type": "joints", "entity": name, "q": q}
        return {"type": "joints", "entity": name, "q": q, "kp": self.kp, "kd": self.kd}

    def forget(self, name=None):
        for d in (self.pol, self.state, self.due):
            d.clear() if name is None else d.pop(name, None)


class OpenReference:
    """The low level's oracle under open robot control (sport.toml [modes.low] oracle_class): the Reference's decisions
    as raw commands from its own program: its pitches, swings and bails made in its own process by our reference
    skills (LocalSkill: joint plans from the toolkit, at the platform's gains, the hand's opening) and sent as plan
    commands from their control step (k0); its runs (the batter-runner through first, forced and sent runners to the
    next base) on its own running legs (RunLegs: the seat has no walking policy), the batter dropping the bat first; its
    fielders stay where they are placed (their scoops, gloves, stands, throws and moves dropped, as the skill in the
    loop's oracle did). play(c) is its real-time loop (a control thread for the legs, a camera thread for the
    decisions); in-process loops (core/local.py) call act(view), which returns both."""

    def __init__(self, spec, seat, seed=0):
        import threading
        self.ref = Reference(dict(spec, action_level="high"), seat, seed)
        self.skill = LocalSkill(spec, f"{seat}_{id(self)}")
        ts = [s["contact"]["t"] for row in self.skill.mod.T["swing"] for s in row]
        self.ref.swing_s = (min(ts) + OPEN_SWING_LEAD, max(ts) + OPEN_SWING_LEAD)   # our swings' own times
        self.spec = spec
        self.legs = None                # RunLegs, built at the first run
        self.goals: dict = {}           # robot -> (x, y) it runs to (this pitch's)
        self.outbox: list = []          # in-process play: the acts still to send, one a call (acts_of)
        self.lock = threading.Lock()
        self.ahead = 0                  # steps its pitch's plan starts after the skill's k0 (play: PITCH_AHEAD; in
                                        # process none: its acts take effect at once)

    def review(self, reply):
        return self.ref.review(reply)

    def decide(self, view) -> list:
        """The Reference's decision for this view as raw commands ([] or one command, a skill's batch flattened)."""
        st = view.get("state") or {}
        if ((st.get("game") or {}).get("stage")) == "ready" and self.goals:
            self.goals.clear()          # a new pitch: every robot placed again
            if self.legs is not None:
                self.legs.forget()
        a = self.ref.act(view)
        if a is None:
            return []
        if a["type"] in ("pitch", "swing", "bail"):
            role = "pitcher" if a["type"] == "pitch" else (st.get("game") or {}).get("batter")   # the batter: b1-b5
            me = (st.get("robots") or {}).get(role)
            if me is None or "step" not in st:
                return []
            state = {**me, "t": round(float(st.get("t_sim", 0.0)), 3),
                     "k": int(st["step"]) + (self.ahead if a["type"] == "pitch" else 0)}
            args = (a["speed"], a["elevation"], a["azimuth"]) if a["type"] == "pitch" else () if a["type"] == "bail" \
                else (a["t"], a["height"], a["y"])
            body = entity_of(self.skill.call(a["type"], *args, state=state), role)
            if body is None:
                return []
            return list(body["cmds"]) if body.get("type") == "batch" else [body]
        if a["type"] == "move" and (st.get("game") or {}).get("batting") == "you":
            name = a["entity"]
            first = name not in self.goals and name == (st.get("game") or {}).get("batter")
            self.goals[name] = (a["x"], a["y"])
            if self.legs is None:
                self.legs = RunLegs(self.spec)
            return [{"type": "drop_bat", "entity": name}] if first else []
        return []

    def leg_cmds(self, st) -> list:
        """The running robots' leg rows due at this state's control step."""
        if not self.goals or self.legs is None or "step" not in st:
            return []
        robots, k, out = st.get("robots") or {}, int(st["step"]), []
        for name, (x, y) in list(self.goals.items()):
            me = robots.get(name)
            if me is None:              # out, scored or off the field
                self.goals.pop(name)
                self.legs.forget(name)
                continue
            cmd = self.legs.go(name, me, x, y, k)
            if cmd is not None:
                out.append(cmd)
        return out

    def send(self, call, acts) -> None:
        """The acts in their order (call: core/client.py Seat.call). A pitch's plan the world refused at its effect (a
        part that came after its k0: the rows of passed steps skipped, the jump refused; 11-02, ro-bb-x1: 6 parts
        127-603 steps late, two pitches lost to the pitch timer) drops the parts after it, and the pitch is made again
        from the next view (Reference.pitched cleared) while the pitch clock has REPITCH_MIN_S left."""
        for body in acts:
            rep = call("act", body)
            if refused_pitch(body, rep):
                clock = ((rep.get("now") or {}).get("game") or {}).get("pitch_clock_s")
                if clock is None or clock >= REPITCH_MIN_S:
                    with self.lock:
                        self.ref.pitched = None
                return

    def act(self, view):
        """In-process play (core/local.py): this view's commands after the acts still to send, one act a call."""
        st = view.get("state") or {}
        if st.get("world") != "running":
            self.outbox.clear()
            return None
        with self.lock:
            self.outbox += acts_of(self.decide(view) + self.leg_cmds(st))
            return self.outbox.pop(0) if self.outbox else None

    def play(self, c):
        """The real-time loop (core/client.py main calls it after start; the platform's x1 pattern, as soccer_hsl's
        reference): the control thread sends the running robots' leg rows every second control step and takes the
        next state from its act's reply (status when there is nothing to send); the camera thread, with its own client
        of the seat, observes each new frame and makes the Reference's decisions."""
        import threading
        import time as _time
        stop = threading.Event()
        eye = type(c)(c.base, c.seat)
        self.ahead = PITCH_AHEAD

        def see():
            last = None
            while not stop.is_set():
                try:
                    v = eye.call("observe", {})
                except Exception:  # noqa: BLE001  (a dropped connection: try again)
                    _time.sleep(0.2)
                    continue
                now = v.get("now") or {}
                if now.get("done"):
                    return
                if now.get("world") != "running" or now.get("step") == last:
                    _time.sleep(0.005)
                    continue
                last = now.get("step")
                with self.lock:
                    acts = acts_of(self.decide({"state": now, "observation": v.get("observation") or {}}))
                self.send(eye.call, acts)       # in order: a split plan's later parts wait for their steps

        th = threading.Thread(target=see, name="ref-camera", daemon=True)
        th.start()
        nxt, last_k = None, None
        try:
            while True:
                now = nxt if nxt is not None else c.call("status")
                nxt = None
                if now.get("done"):
                    return now
                if now.get("http_status") or now.get("world") is None:
                    _time.sleep(0.05)
                    continue
                if now.get("world") == "frozen":
                    if now.get("phase") == "review" and not (now.get("ready") or {}).get(c.seat):
                        why, plan = self.review(now)
                        c.call("ready", {"why": why, "plan": plan})
                    _time.sleep(0.1)
                    continue
                if now.get("step") == last_k:
                    _time.sleep(0.004)
                    continue
                last_k = now.get("step")
                with self.lock:
                    acts = acts_of(self.leg_cmds(now))
                if not acts:
                    _time.sleep(0.004)
                    continue
                for body in acts:
                    rep = c.call("act", body)
                if not rep.get("http_status") and isinstance(rep.get("now"), dict):
                    nxt = rep["now"]
        finally:
            stop.set()


class Random:
    """Random moves, swings and pitches (a check policy; seeded by the seed, not the seat)."""

    def __init__(self, spec, seat, seed=0):
        self.g = np.random.default_rng(int(seed) * 7919 + 17)

    def act(self, view):
        st = view.get("state") or {}
        g = st.get("game") or {}
        if st.get("world") != "running" or self.g.uniform() > 0.2:
            return None
        t = float(st.get("t_sim", 0.0))
        if g.get("batting") == "you":
            if g.get("stage") == "pitch":
                return {"type": "swing", "t": t + float(self.g.uniform(0.45, 0.7)),
                        "height": float(self.g.uniform(0.35, 0.7)), "y": float(self.g.uniform(-0.2, 0.2))}
            return None
        if g.get("stage") == "ready":
            return {"type": "pitch", "speed": float(self.g.uniform(8.0, 10.5)),
                    "elevation": float(self.g.uniform(2.0, 14.0)),
                    "azimuth": float((self.g.uniform(-4, 4) + 360.0) % 360.0 - 180.0)}
        role = ("first", "short", "centre")[int(self.g.integers(0, 3))]
        return move(role, (self.g.uniform(8, 20), self.g.uniform(-8, 8)))
