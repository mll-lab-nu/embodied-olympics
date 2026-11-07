"""Baseball's practice partner: the black-box practice player (sport.toml [devworld.practice_player]; core/practice_player.py serves it).

A player program of its own, written for practice only: none of the scripted team's levels (scripted.py, tactics.py,
the top level); it imports none of the sport's modules. It runs in its own container next to a seat's practice service and
plays the other side of a practice world through the player's interface only: its side's observation (the
whitelisted state: the game, its robots' bodies, its stations; the camera images: its robots' head cameras, the
broadcast and the centre-field camera) and /spec; in mode strong also its own side's ground truth of the ball
(observation game.practice_truth: the ball's position, velocity and holder; sport.toml truth_state, plugin.py: given to the
practice player's seat only, never to yours). Its acts are the low level's commands (plan, joints, drop_bat, batch),
as a player's. numpy + Pillow only; its motions are its own joint plans (motions.json, made by fit.py offline in the
public world).

  modes       /spec practice_player.mode (the practice world's scene {"practice_player": "strong" | "l1"}, plugin.py):
              strong (the default): the ball's truth, the swing table recorded at 2 ms (motions.json swing), its
              pitches at four spots of the zone (AIMS); l1 (about level 1): the cameras only, the older swing table
              (motions.json swing_l1), its pitches at the zone's middle
  perception  (l1, and strong without the truth) the white ball in each tile (bright, unsaturated, compact; on the
              fixed cameras not white in the last frames: the chalk, the bases and the plate stay), a ray per detection
              from the camera's pinhole model (/spec cameras), triangulated when two cameras see it at once
  tracking    a flight model of its own (gravity, quadratic drag), the start state fitted to the rays by
              Gauss-Newton (strong: the start state is the ball's true state at each observation)
  pitcher     an underhand pitch from the rubber (motions.json pitch: its table of release timings and waist turns
              against where the ball crosses the plate), about a second after each placing; it corrects its aim by
              where it saw its pitches cross
  catcher     crouched behind the plate as placed, its glove kept where the placing puts it (moved up to a pitch, it
              met the batter's bat: catcher's interference)
  legs        a robot that runs (a runner, a fielder stepping off a base path) is on the partner's own legs-only
              policy (LegPolicy: legs_v1.npz, every observation, 50 Hz), forward and turning only (no sideways or
              backward steps: the power meter's caps)
  fielders    they hold their stations and step off the base paths a runner may take; it does not field the ball
  batter      the bat to a loaded slot at each placing (motions.json swing: slot), on a pitch it predicts to cross
              the zone it picks the recorded swing (variant and start step) whose barrel meets the predicted flight,
              else takes the pitch; after contact it drops the bat and runs through first
  runners     forced runners run to the next base, others while the batted ball is far from it (mode strong: only
              forced runners: a tie goes to more hits)
  timing      it observes every 20 ms (its legs' 50 Hz) and reads the images every 40 ms

    Partner(spec, seat, seed=0).act(view) -> an act body or None     (core/local.py's player interface)
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PLAN_GAP_S = 0.02                 # s: the least time between two plans of a robot (/spec lowlevel: 20 ms)
G = 9.81
DRAG = 0.0061                     # 1/m: the ball's deceleration ~ DRAG |v| v in the air (its own estimate)
HEAD = (0.0576235, 0.01753, 0.41987, 42.5, 320, 180)   # a head camera: the D435i forward, left, up on the trunk,
                                                       # level on it, 42.5 deg, 320 x 180 (match.py)
LINEUP = ("b1", "b2", "b3", "b4", "b5")
MODES = ("strong", "l1")          # its modes (/spec practice_player.mode; plugin.py practice_config): strong the default
FIELDERS = ("pitcher", "catcher", "first", "short", "centre")
WHITE = 205                       # a ball pixel: every channel at least this, the channels within SAT
SAT = 40
NUM = r"(-?[0-9]+(?:\.[0-9]+)?)"


class Field:
    """The field's dimensions as /spec states them (field: the bases, the plate's middle plane, the pitcher's place;
    zone: the strike zone and the ball's radius): the partner keeps no field constant of its own."""

    def __init__(self, spec):
        f, z = str(spec.get("field") or ""), str(spec.get("zone") or "")

        def grab(pat, text, what):
            m = re.search(pat, text)
            if m is None:
                raise ValueError(f"/spec {what}: no match for {pat!r}")
            return [float(x) for x in m.groups()]
        b = grab(rf"first \({NUM}, {NUM}\), second \({NUM}, {NUM}\), third \({NUM}, {NUM}\)", f, "field (the bases)")
        self.base = grab(rf"bases {NUM} m apart", f, "field (the base path)")[0]
        self.zone_x = grab(rf"strike zone's plane\) at x = {NUM}", f, "field (the plate's middle)")[0]
        self.mound = (grab(rf"pitcher placed at x = {NUM}", f, "field (the pitcher)")[0], 0.0)
        self.fence = grab(rf"the fence 1 m high at {NUM} m", f, "field (the fence)")[0]
        self.backstop = grab(rf"the backstop net at x = {NUM}", f, "field (the backstop)")[0]
        half, self.r_ball, lo, hi = grab(rf"\|y\| <= {NUM} \+ the ball's radius {NUM}, {NUM} <= z <= {NUM}", z,
                                         "zone")
        self.zone = (lo, hi, half)
        self.home = (self.zone_x, 0.0)
        self.bases = {1: (b[0], b[1]), 2: (b[2], b[3]), 3: (b[4], b[5]), 4: self.home}

    def x_in(self, x) -> bool:
        """Is x on the field (a metre behind the backstop net to the fence: a ball seen there may be the ball)?"""
        return self.backstop - 1.0 < x < self.fence


# =========================================================================================== perception
class Lens:
    """A pinhole camera (position, look-at point, vertical field of view, size; up = +z)."""

    def __init__(self, pos, lookat, fovy_deg, width, height):
        self.o = np.asarray(pos, float)
        f = np.asarray(lookat, float) - self.o
        self.f = f / np.linalg.norm(f)
        r = np.cross(self.f, (0.0, 0.0, 1.0))
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)
        self.w, self.h = int(width), int(height)
        self.k = (self.h / 2) / math.tan(math.radians(fovy_deg) / 2)

    def ray(self, px, py):
        d = self.k * self.f + (px - self.w / 2) * self.r - (py - self.h / 2) * self.u
        return self.o, d / np.linalg.norm(d)

    def project(self, p):
        d = np.asarray(p, float) - self.o
        z = float(d @ self.f)
        if z <= 1e-6:
            return None
        return self.w / 2 + self.k * float(d @ self.r) / z, self.h / 2 - self.k * float(d @ self.u) / z


def head_lens(st: dict, view=(HEAD[3], HEAD[4], HEAD[5]), waist_yaw_index: int = 12) -> Lens:
    """A robot's head camera from its observed pose (match.py's: on the trunk, turned by its heading, leaning with its
    pitch; its roll left out); its field of view and size as /spec's cameras give them."""
    h, a = st["yaw"] + st["joints"][waist_yaw_index], st["pitch"]
    f = np.array([math.cos(h) * math.cos(a), math.sin(h) * math.cos(a), -math.sin(a)])
    u = np.array([math.cos(h) * math.sin(a), math.sin(h) * math.sin(a), math.cos(a)])
    p = np.array([st["x"], st["y"], st["z"]]) + HEAD[0] * f + HEAD[1] * np.cross(u, f) + HEAD[2] * u
    return Lens(p, p + f, *view)


def blobs(img: np.ndarray, static: np.ndarray | None = None, max_area: int = 120) -> list[tuple]:
    """Compact white blobs of a tile: [(cx, cy, area)], the pixels of `static` left out."""
    mn = img.min(axis=2)
    mask = (mn >= WHITE) & (img.max(axis=2).astype(np.int16) - mn <= SAT)
    if static is not None:
        mask &= ~static
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or len(xs) > 4000:
        return []
    out = []
    order = np.lexsort((xs, ys))
    xs, ys = xs[order], ys[order]
    used = np.zeros(len(xs), bool)
    for i in range(len(xs)):
        if used[i]:
            continue
        near = (~used) & (np.abs(xs - xs[i]) <= 3) & (np.abs(ys - ys[i]) <= 3)
        grow = near.copy()
        for _ in range(4):                               # grow the cluster a few rings
            sel = np.nonzero(grow)[0]
            x0, x1, y0, y1 = xs[sel].min() - 2, xs[sel].max() + 2, ys[sel].min() - 2, ys[sel].max() + 2
            g2 = (~used) & (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
            if g2.sum() == grow.sum():
                break
            grow = g2
        sel = np.nonzero(grow)[0]
        used[sel] = True
        w = xs[sel].max() - xs[sel].min() + 1
        h = ys[sel].max() - ys[sel].min() + 1
        a = len(sel)
        if a > max_area or max(w, h) > 3 * min(w, h) + 2 or a < 0.35 * w * h:
            continue
        out.append((float(xs[sel].mean()) + 0.5, float(ys[sel].mean()) + 0.5, a))
    return out


def ray_gap(o, d, p) -> float:
    """The distance of point p from the ray (o, d)."""
    v = np.asarray(p, float) - o
    t = max(0.0, float(v @ d))
    return float(np.linalg.norm(v - t * d))


def meet(o1, d1, o2, d2):
    """The midpoint of the shortest segment between two rays, and its length."""
    w = o1 - o2
    b = float(d1 @ d2)
    den = 1.0 - b * b
    if den < 1e-9:
        return None, 1e9
    t1 = (b * float(d2 @ w) - float(d1 @ w)) / den
    t2 = (float(d2 @ w) - b * float(d1 @ w)) / den
    if t1 < 0 or t2 < 0:
        return None, 1e9
    p1, p2 = o1 + t1 * d1, o2 + t2 * d2
    return (p1 + p2) / 2, float(np.linalg.norm(p1 - p2))


class Eyes:
    """The partner's cameras: the fixed ones from /spec, the head cameras from its robots' poses; each frame's white
    blobs as rays."""

    def __init__(self, spec):
        self.fixed = {}
        self.head = (HEAD[3], HEAD[4], HEAD[5])
        for c in spec.get("cameras") or []:
            if c.get("name") in ("broadcast", "centrefield"):
                self.fixed[c["name"]] = Lens(c["pos"], c["lookat"], c.get("fovy_deg", 45.0), c["width"], c["height"])
            elif c.get("name") in LINEUP + FIELDERS:
                self.head = (float(c.get("fovy_deg", HEAD[3])), int(c["width"]), int(c["height"]))
        self.hist: dict = {}                             # camera -> its last white masks

    def rays(self, view) -> list[dict]:
        obs = view.get("observation") or {}
        b64 = obs.get("image_png_b64")
        if not b64:
            return []
        sheet = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
        robots = (view.get("state") or {}).get("robots") or {}
        out = []
        for t in obs.get("tiles") or []:
            name = t["camera"]
            img = sheet[t["y"]:t["y"] + t["height"], t["x"]:t["x"] + t["width"]]
            if name in self.fixed:
                lens = self.fixed[name]
            elif name in robots:
                lens = head_lens(robots[name], self.head)
            else:
                continue
            mn = img.min(axis=2)
            white = (mn >= WHITE) & (img.max(axis=2).astype(np.int16) - mn <= SAT)
            h = self.hist.setdefault(name, [])               # pixels white in the last two frames: the scenery
            static = None                                    # (a head camera that moved: some scenery stays in)
            if len(h) >= 2 and h[-1].shape == white.shape:
                static = h[-1] & h[-2]
                static = static | np.roll(static, 1, 0) | np.roll(static, -1, 0) | np.roll(static, 1, 1) | \
                    np.roll(static, -1, 1)
            h.append(white)
            del h[:-3]
            found = blobs(img, static, 150 if name in self.fixed else 400)
            for cx, cy, a in found:
                o, d = lens.ray(cx, cy)
                out.append({"cam": name, "o": o, "d": d, "area": a, "fixed": name in self.fixed})
        return out


# =========================================================================================== tracking
def fly(p, v, t, h=0.005, acc=None):
    """The flight from p at v for t s (gravity, drag; acc: a constant extra acceleration, the spin's lift as mode
    strong fits it from the true states): position and velocity."""
    p, v = np.array(p, float), np.array(v, float)
    g = np.array([0.0, 0.0, -G]) + (0.0 if acc is None else np.asarray(acc, float))
    n = max(1, int(abs(t) / h))
    hh = t / n
    for _ in range(n):
        a = g - DRAG * np.linalg.norm(v) * v
        vm = v + 0.5 * hh * a
        am = g - DRAG * np.linalg.norm(vm) * vm
        p = p + hh * vm
        v = v + hh * am
    return p, v


def lift(samples):
    """The extra acceleration (the spin's lift, the drag's misfit) of a flight from its true states [(t, velocity)]:
    the mean over consecutive pairs of the velocity's change over the time less gravity and drag (None: under two)."""
    out = []
    for (t1, v1), (t2, v2) in zip(samples, samples[1:]):
        if t2 - t1 > 1e-6:
            vm = 0.5 * (v1 + v2)
            out.append((v2 - v1) / (t2 - t1) - (np.array([0.0, 0.0, -G]) - DRAG * np.linalg.norm(vm) * vm))
    return np.mean(out, axis=0) if out else None


def path(p, v, ts, acc=None):
    """Positions at the times ts (sorted, from 0) of the flight from p at v."""
    out, t0 = [], 0.0
    for t in ts:
        p, v = fly(p, v, t - t0, acc=acc)
        t0 = t
        out.append(p)
    return np.asarray(out)


class Track:
    """A ball's flight since its start (a pitch's release, a contact): observations (t, ray) and points; the start
    state fitted."""

    def __init__(self, t0, p0=None, v0=None):
        self.t0 = t0
        self.obs: list = []                              # (t, o, d)
        self.p0 = None if p0 is None else np.asarray(p0, float)
        self.v0 = None if v0 is None else np.asarray(v0, float)
        self.err = None
        self.acc = None                                  # mode strong: the fitted extra acceleration (lift)
        self.ground = []                                 # (t, x, y) of the ball on the ground

    def add(self, t, o, d):
        self.obs.append((t, np.asarray(o, float), np.asarray(d, float)))

    def predict(self, t):
        if self.p0 is None:
            return None
        return fly(self.p0, self.v0, t - self.t0, acc=self.acc)[0]

    def fit(self, iters=8):
        """Gauss-Newton on (p0, v0): each ray's distance from the predicted point at its time."""
        if self.p0 is None or len(self.obs) < 3:
            return False
        ts = np.array([o[0] - self.t0 for o in self.obs])
        order = np.argsort(ts)
        O = np.array([self.obs[i][1] for i in order])
        D = np.array([self.obs[i][2] for i in order])
        ts = ts[order]

        def res(x):
            P = path(x[:3], x[3:], ts)
            v = P - O
            proj = (v * D).sum(axis=1, keepdims=True)
            return (v - proj * D).ravel()
        x = np.r_[self.p0, self.v0]
        for _ in range(iters):
            r = res(x)
            J = np.zeros((len(r), 6))
            for j in range(6):
                dx = np.zeros(6)
                dx[j] = 1e-4
                J[:, j] = (res(x + dx) - r) / 1e-4
            step = np.linalg.lstsq(J.T @ J + 1e-3 * np.eye(6), -J.T @ r, rcond=None)[0]
            x = x + step
            if np.linalg.norm(step) < 1e-4:
                break
        r = res(x)
        self.p0, self.v0 = x[:3], x[3:]
        self.err = float(np.sqrt((r ** 2).sum() / max(1, len(r) // 3)))
        return True


def control_dt(spec) -> float:
    """The control step (s): one plan row per step. As /spec states it (open_control.control_dt_s), else (a practice world
    for a high-level seat: no open_control in its /spec) as the world reads it: RCB_BB_CTRL_MS, by default 20 ms at 2 ms
    physics and 10 ms at 1 ms (RCB_BB_PHYS_MS; simplify.py)."""
    dt = (spec.get("open_control") or {}).get("control_dt_s")
    if dt:
        return float(dt)
    phys = int((os.environ.get("RCB_BB_PHYS_MS") or "2").strip())
    return int((os.environ.get("RCB_BB_CTRL_MS") or ("10" if phys == 1 else "20")).strip()) / 1000.0


def motions_file(dt: float) -> str:
    """Its motions' file for control steps of dt s (fit.py writes it): motions.json at 10 ms, motions_20ms.json at
    20 ms."""
    return "motions.json" if round(dt * 1000) == 10 else f"motions_{round(dt * 1000)}ms.json"


def minjerk(q0, q1, sec, dt):
    """Rows (one per control step of dt s) of a minimum-jerk move from q0 to q1 over sec s."""
    n = max(1, int(math.ceil(sec / dt - 1e-9)))
    s = np.minimum(1.0, np.arange(1, n + 1) * dt / sec)[:, None]
    f = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    return np.asarray(q0, float) + (np.asarray(q1, float) - np.asarray(q0, float)) * f


def keyrows(start, keys, dt) -> np.ndarray:
    """Rows from `start` through keyframes [(q, seconds), ...]."""
    out, q = [], np.asarray(start, float)
    for qk, sec in keys:
        out.append(minjerk(q, qk, sec, dt))
        q = np.asarray(qk, float)
    return np.vstack(out)


def seg_dist(p, a, u, s0, s1):
    """Distances of points p (n x 3) from the segments a + s u, s in [s0, s1] (a, u: n x 3 each), and the s."""
    s = np.clip(((p - a) * u).sum(axis=1), s0, s1)
    return np.linalg.norm(p - a - s[:, None] * u, axis=1), s


# =========================================================================================== the team
def mode_of(spec) -> str:
    m = str(((spec or {}).get("practice_player") or {}).get("mode") or "strong")
    return m if m in MODES else "strong"


class Partner:
    """The practice partner's whole side (one seat): its batting lineup or its five fielders, by the game's state."""

    SWING_MARGIN = 0.03                  # m: it swings at pitches predicted this far outside the zone (2 strikes: 0.07)
    REACH = 0.15                         # m: mode strong's margin (a ball taken is no hit; a tie goes to more hits)
    BAT_S = (0.43, 0.686)                # the barrel along the bat from the knob (m)
    BEHIND = 0.1                         # m: the latest contact behind the plate's middle plane (the catcher behind)
    HIT_MPS = 8.0                        # m/s: mode strong's least sweet-spot speed at contact (the swing's middle: the
    # ball's impulse takes some 3-5 m/s off it, and a contact slower than 3 m/s is a bunt, a two-strike foul bunt out)
    LIFT_N = 20                          # mode strong: the latest true states (20 ms apart) its lift is fitted from
    LOOK_S = 0.04                        # s between the images it reads (it observes every 20 ms: its legs)
    PITCH_AFTER_S = 0.8                  # s: its pitch's row 0 after the placing's plan was sent
    AIM_LATE_S = 0.02                    # s: a swing sent is re-aimed only while it starts later than this
    HOLD_WAIT_S = 4.0                    # s: how long after a placing it waits for a robot to settle before holding it
    CLEAR_PATH = 1.8                     # m: its fielders' least distance off a base path a runner may take
    GO_BASES = 0.6                       # base paths (/spec): a runner takes the next base when the batted ball is
                                         # this far from it (6 m on the 10 m diamond: the runner's way as long)
    LEAD_M = 0.8                         # m: the batter-runner's goal this far ahead of it along the line to first
    OVERRUN = 1.5                        # m: the batter-runner's goal past first along the line (the lane: 2.5 m)
    LANE = 0.2                           # m: mode strong's way to first this far off the line to the foul side: on
    # the line its run drifts some 0.1 m inside (a bench: 72 of 72 runs on the bag, the pelvis 0.03-0.06 m from its
    # centre), and in a match 0.3 m inside into the first baseman covering 0.9 m inside: bumped off the bag, out at time
    CLEAR, AHEAD_S = 1.5, 1.5            # m, s: mode strong's runner keeps this far off the free batted ball's way
    # (detour; interference, a runner touching the fielder fielding it, was the most of its outs: 0.71 a match)
    PAST = 0.5                           # m: mode strong's batter-runner this far past first's bag stops where it is
    # (chasing a goal past the bag it circled it 0.3-0.5 m off for seconds at its turning speed, never there)
    AIMS = ((-0.17, 0.60, 0.3), (-0.24, 0.50, 0.25), (-0.23, 0.42, 0.25), (-0.20, 0.70, 0.2))
    # its spots (y, z at the zone's plane, m; the batter stands at +y) and their shares: along the away edge, middle
    # height, low, lower, high
    AIM_GAIN, AIM_MAX = 0.4, 0.5         # its pitch's aim: the share of each miss it corrects, the largest bias (m)
    LEARN_S = 0.5                        # s: the part of its pitch's flight it learns from (the flight about 0.8 s)

    def __init__(self, spec, seat, seed=0, lead=None):
        self.seat = seat
        self.mode = mode_of(spec)
        self.field = Field(spec)
        self.rng = np.random.default_rng([int(seed), 4127])
        self.eyes = Eyes(spec)
        self.dt = control_dt(spec)
        self.look = max(1, int(round(self.LOOK_S / self.dt)))      # control steps between the images it reads
        self.plan_gap = max(1, int(round(PLAN_GAP_S / self.dt)))   # control steps between a robot's plans
        mot = json.loads((HERE / motions_file(self.dt)).read_text())
        self.pitch = mot["pitch"]
        self.ptab = np.asarray(self.pitch["table"]["rows"], float)
        self.swing = mot["swing" if self.mode == "strong" else "swing_l1"]
        self.variants = [{**v, "traj": np.asarray(v["traj"], float), "rows": np.asarray(v["rows"], float)}
                         for v in self.swing["variants"]]
        cells = (mot.get("catch") or {}).get("cells") or []
        self.catch_q = np.asarray([c["q"] for c in cells], float) if cells else None    # the catcher's table:
        self.catch_p = np.asarray([c["pocket"] for c in cells], float) if cells else None   # targets, settled pockets
        self.legs = RunLegs(spec)
        self.aim_bias = np.zeros(2)      # m (y, z): where its pitches have crossed off its aim, learned (learn_pitch)
        self.pitched = None              # (y, z): the aim of the pitch it sent last, until it has learned from it
        self.key = None
        self.k = 0
        self.to_hold: dict = {}
        self.place_at = None
        self.log: list = []
        self.reset()

    # ------------------------------------------------------------------ per pitch
    def reset(self):
        self.track = None                # the pitch's flight (Track)
        self.batted = None               # the batted ball: [(t, point)] estimates
        self.btrack = None
        self.swung = None                # (variant index, k0) of the swing sent
        self.goals: dict = {}            # robot -> (x, y, what): where it walks (steer)
        self.cleared = set()             # its fielders already stepped off the base paths this play (fielding)
        self.t_cross = None
        self.crossing = None
        self.truth = []                  # mode strong: the pitch's true states (t, velocity) so far
        self.glove = None                # mode strong: the catcher's pocket sent this pitch (world x, y, z)
        self.contact_k = None            # the control step of the swing's planned contact
        self.ball_now = None             # mode strong: the ball's truth while its side bats (detour)

    def context(self, g) -> tuple:
        return (g.get("inning"), g.get("half"), g.get("outs"), g.get("balls"), g.get("strikes"), g.get("batter"),
                json.dumps(g.get("bases"), sort_keys=True), json.dumps(g.get("runs"), sort_keys=True),
                len(g.get("last") or []), (g.get("last") or [{}])[-1].get("t"))

    def act(self, view):
        st = view.get("state") or {}
        g = st.get("game") or {}
        robots = st.get("robots") or {}
        k, t = int(st.get("step") or 0), float(st.get("t_sim") or 0.0)
        self.k = k
        cmds = []
        if g.get("stage") == "over" or not robots:
            return None
        key = self.context(g)
        if g.get("stage") == "ready" and key != self.key:
            self.key = key
            self.learn_pitch()
            self.reset()
            self.legs.state.clear()
            self.legs.policy.mem.clear()
            self.place_at = k + self.plan_gap             # (the placing's own plan: one plan per 20 ms)
        if self.place_at is not None and k >= self.place_at and g.get("stage") == "ready":
            self.place_at = None
            cmds += self.placed(g, robots, k)
        look = k % self.look == 0                         # the images every LOOK_S (its legs every observation)
        ball = (g.get("practice_truth") or {}).get("ball") if self.mode == "strong" else None
        if g.get("stage") in ("pitch", "play"):
            if ball is not None:                          # mode strong: the ball's truth at every observation
                self.see_truth(g, ball, t)
                if g.get("batting") == "you":
                    self.run_on_contact(g, ball, robots)
                if g.get("stage") == "pitch" and g.get("batting") != "you":
                    cmds += self.catching(robots, t)
            if look:
                if ball is None:
                    self.see(g, robots, self.eyes.rays(view), t)
                cmds += (self.batting(g, robots, k, t) if g.get("batting") == "you" else
                         self.fielding(g, robots, k, t))
            self.ball_now = ball if g.get("batting") == "you" and g.get("batted") != "foul" else None
            cmds += self.steer(robots)
        cmds += self.settle(robots, k)
        if g.get("stage") == "ready" and look and ball is None:
            self.eyes.rays(view)                         # the fixed cameras' history (the static whites)
        cmds = [c for c in cmds if c is not None][:9]
        if not cmds:
            return None
        return cmds[0] if len(cmds) == 1 else {"type": "batch", "cmds": cmds}

    def placed(self, g, robots, k) -> list:
        """A new pitch: the batter to its loaded slot, or the pitch on its way; every robot of its own but those the
        placing holds (the batter, the pitcher, the catcher) held still as placed (on the walking service it sways: a
        runner drifting off its bag, a fielder off its station; a hold from before the placing would pull it to where
        it was)."""
        placed_held = {g.get("batter"), "pitcher", "catcher"}
        self.to_hold = {e: k for e, st in robots.items() if e not in placed_held}
        out = []
        if g.get("batting") == "you":
            b = g.get("batter")
            if b in robots:                               # the bat to the slot from where the arms are
                T = self.swing["times"]
                start = (robots[b].get("targets") or robots[b]["joints"])[12:]    # (a plan continues its targets)
                q = keyrows(start, [(self.swing["slot"], T["load_s"] + 0.15), (self.swing["slot"], 1.0)], self.dt)
                out.append({"type": "plan", "entity": b, "groups": ["waist", "arms"], "q": np.round(q, 4).tolist()})
            return out
        if "pitcher" in robots:
            out.append(self.pitch_cmd(g, robots["pitcher"], k))
        return out

    def settle(self, robots, k) -> list:
        """The robots placed on the walking service held still once it has settled them (both feet planted: the
        legs alike, the pelvis still), at most HOLD_WAIT_S after the placing; one that runs is not waited for."""
        out = []
        for e, k0 in list(self.to_hold.items()):
            st = robots.get(e)
            if st is None or st.get("fallen") or e in self.goals or (k - k0) * self.dt > self.HOLD_WAIT_S:
                self.to_hold.pop(e)
                continue
            q = st["joints"]
            alike = abs(q[3] - q[9]) < 0.06 and abs(q[0] - q[6]) < 0.06 and abs(q[4] - q[10]) < 0.06
            if (k - k0) * self.dt >= 0.5 and alike and math.hypot(st["vx"], st["vy"]) < 0.05:
                self.to_hold.pop(e)
                out.append(self.legs.hold(e, st))
        return out

    # ------------------------------------------------------------------ pitching
    def pitch_aim(self, g) -> tuple[float, float]:
        """Where its next pitch is aimed at the zone's plane (y, z; m). Mode strong: one of its spots (AIMS, all in the
        zone, drawn by their shares from its own stream), a little off it (its spot study, 4 half-innings a spot, 12
        spots, against the reference: along the away edge 0.5-1.25 runs a half-inning, low and away 1.75, the rest
        2.0-4.0; against the top level (L3) every spot about its 4-run cap). Mode l1: the zone's middle (with no balls a little
        off it)."""
        if self.mode == "strong":
            w = np.array([a[2] for a in self.AIMS])
            y, z, _ = self.AIMS[int(self.rng.choice(len(w), p=w / w.sum()))]
            return y + float(self.rng.uniform(-0.03, 0.03)), z + float(self.rng.uniform(-0.03, 0.03))
        y, z = 0.0, 0.53
        if g.get("balls", 0) == 0 and g.get("strikes", 0) < 2:
            y += float(self.rng.uniform(-0.05, 0.08))
            z += float(self.rng.uniform(-0.06, 0.06))
        return y, z

    def pitch_cmd(self, g, st, k) -> dict:
        """The underhand pitch about a second after the placing, at its aim (pitch_aim): the table's entry nearest the
        aim less its learned bias."""
        y, z = self.pitch_aim(g)
        tab = self.ptab
        ay, az = y - self.aim_bias[0], z - self.aim_bias[1]
        i = int(np.argmin(np.hypot(tab[:, 4] - ay, tab[:, 5] - az)))
        self.pitched = (y, z)
        waist, swing_s, t_open = tab[i, 0], tab[i, 1], tab[i, 2]
        P = self.pitch
        start = np.asarray((st.get("targets") or st["joints"])[12:], float)

        def arm(sp):
            q = start.copy()
            q[0] = waist
            a = P["arm"]
            q[10:17] = [sp, a["sr"], a["sy"], a["el"], a["wr"], 0.0, 0.0]
            return q
        T = P["times"]
        q = keyrows(start, [(arm(P["back"]), T[0]), (arm(P["fwd"]), swing_s), (arm(P["fwd"]), T[2])], self.dt)
        self.log.append({"k": k, "pitch": [round(y, 3), round(z, 3)], "entry": tab[i].round(3).tolist(),
                         "bias": self.aim_bias.round(3).tolist()})
        return {"type": "plan", "entity": "pitcher", "groups": ["waist", "arms"], "q": np.round(q, 4).tolist(),
                "k0": k + int(round(self.PITCH_AFTER_S / self.dt)), "open": round(float(t_open), 3)}

    def learn_pitch(self):
        """After its pitch: where its eyes saw it cross the plate's middle plane (its fitted flight, before any bounce)
        against the aim; the aim's bias moves by AIM_GAIN of the miss (each pitch's release scatter averaged out over
        a few pitches), at most AIM_MAX. A pitcher's own correction: the table was fitted once, the world may differ."""
        if self.pitched is None:
            return
        aim, self.pitched = self.pitched, None
        tr = self.track
        if tr is not None and getattr(tr, "true", False) and self.crossing is not None:   # mode strong: the true
            miss = np.asarray(self.crossing[1][1:3], float) - np.asarray(aim, float)        # flight's crossing
            if np.abs(miss).max() <= 1.0:
                self.aim_bias = np.clip(self.aim_bias + self.AIM_GAIN * miss, -self.AIM_MAX, self.AIM_MAX)
                self.log.append({"k": self.k, "crossed": np.round(self.crossing[1][1:3], 3).tolist(),
                                 "bias": self.aim_bias.round(3).tolist()})
            return
        if tr is None or tr.p0 is None or not hasattr(tr, "first"):
            return
        early = Track(tr.t0, tr.p0, tr.v0)                # its rays of the flight's first LEARN_S only (later ones
        early.obs = [o for o in tr.obs if o[0] <= tr.first[0] + self.LEARN_S]   # may be the glove's, the bounce's)
        if len(early.obs) < 6 or not early.fit():
            return
        c = self.plane_crossing(early)
        if c is None:
            return
        miss = np.asarray(c[1][1:3], float) - np.asarray(aim, float)
        if np.abs(miss).max() > 1.0 or early.err > 0.05:  # not its pitch's flight (a bad fit): nothing learned
            return
        self.aim_bias = np.clip(self.aim_bias + self.AIM_GAIN * miss, -self.AIM_MAX, self.AIM_MAX)
        self.log.append({"k": self.k, "crossed": np.round(c[1][1:3], 3).tolist(), "fit_err": round(early.err, 4),
                         "bias": self.aim_bias.round(3).tolist()})

    # ------------------------------------------------------------------ seeing the ball
    def see_truth(self, g, ball, t):
        """Mode strong: the ball's true state (game.practice_truth). The pitch in flight before the plate: its track starts
        at the true state (re-set at every observation), and where it crosses the plate's middle plane; afterwards a
        batted ball's points."""
        p, v = np.asarray(ball["pos"], float), np.asarray(ball["vel"], float)
        free = ball.get("held_by") is None
        before = self.t_cross is None or t < self.t_cross - 0.02
        if g.get("stage") == "pitch" and free and before and v[0] < -1.0 and p[0] > self.field.zone_x + 0.05:
            self.truth.append((t, v))
            self.track = Track(t, p, v)
            self.track.true = True
            self.track.acc = lift(self.truth[-self.LIFT_N:])
            self.cross()
            return
        if free and self.track is not None and not before and (g.get("batted") is not None or g.get("phase") == "live"):
            if self.batted is None:
                self.batted = []
            self.batted.append((t, p))

    def see(self, g, robots, rays, t):
        """This frame's rays into the pitch's flight (until it reaches the plate) or the batted ball's estimates."""
        if not rays:
            return
        if self.track is None or self.t_cross is None or t < self.t_cross - 0.02:
            self.see_pitch(rays, t)
            return
        if g.get("batted") is not None or g.get("phase") == "live":
            self.see_batted(rays, t)

    def see_pitch(self, rays, t):
        """The pitch: the fixed cameras' rays near the corridor from the rubber to the plate (or near the fitted
        flight), the start state from the first triangulated points, then fitted. The head cameras' rays are left out:
        their poses from the robots' sensed joints miss by a few degrees (0.2-0.5 m at the pitch; the two fixed
        cameras alone fit it within 1 cm)."""
        rays = [r for r in rays if r["fixed"]]
        tr = self.track
        if tr is None or tr.p0 is None:
            near = [r for r in rays if corridor(r, self.field)]
            pts = triangulate(near, self.field)
            if not pts:
                return
            if tr is None:
                self.track = tr = Track(t)
                tr.first = (t, pts[0])
            for r in near:
                if ray_gap(r["o"], r["d"], pts[0]) < 0.15:
                    tr.add(t, r["o"], r["d"])
            if t > tr.first[0] + 1e-6:                   # a second point: the start state
                p1 = tr.first[1]
                v = (pts[0] - p1) / (t - tr.first[0])
                tr.t0, tr.p0, tr.v0 = tr.first[0], p1, v
                tr.fit()
                self.cross()
            return
        pred = tr.predict(t)
        for r in rays:
            if ray_gap(r["o"], r["d"], pred) < 0.35:
                tr.add(t, r["o"], r["d"])
        tr.fit()
        self.cross()

    def cross(self):
        """Where and when the fitted pitch crosses the plate's middle plane."""
        c = self.plane_crossing(self.track)
        if c is not None:
            self.crossing = c
        self.t_cross = None if c is None else c[0]

    def plane_crossing(self, tr):
        """(t, point) where a fitted flight crosses the plate's middle plane, or None."""
        p, v, t = tr.p0.copy(), tr.v0.copy(), tr.t0
        if v[0] >= -1.0:
            return None
        for _ in range(300):
            p2, v2 = fly(p, v, 0.005, 0.005, tr.acc)
            if p2[0] <= self.field.zone_x:
                f = (p[0] - self.field.zone_x) / max(1e-9, p[0] - p2[0])
                return t + 0.005 * f, p + f * (p2 - p)
            p, v, t = p2, v2, t + 0.005
        return None

    def see_batted(self, rays, t):
        """The batted ball: a 3D point where two cameras see it at once (near its last estimate), else a fixed
        camera's or the nearest head camera's ray on the ground."""
        last = self.batted[-1][1] if self.batted else np.array([0.5, 0.0, 0.5])
        gate = 3.0 if not self.batted else 1.5 + 25.0 * (t - self.batted[-1][0])
        pts = [p for p in triangulate(rays, self.field) if np.linalg.norm(p - last) < gate]
        if not pts:
            gp = []
            for r in rays:
                if r["d"][2] < -0.02:
                    s = (self.field.r_ball - r["o"][2]) / r["d"][2]
                    p = r["o"] + s * r["d"]
                    if np.linalg.norm(p[:2] - last[:2]) < gate and self.field.x_in(p[0]) and \
                            abs(p[1]) < self.field.fence:
                        gp.append((s, p))
            if gp:
                pts = [min(gp, key=lambda x: x[0])[1]]
        if pts:
            p = min(pts, key=lambda p: np.linalg.norm(p - last))
            if self.batted is None:
                self.batted = []
            self.batted.append((t, p))

    # ------------------------------------------------------------------ batting
    def batting(self, g, robots, k, t) -> list:
        out = []
        b = g.get("batter")
        if (b in robots and robots[b].get("bat") and self.track is not None and self.track.p0 is not None
                and self.t_cross is not None and g.get("stage") == "pitch"
                and (self.swung is None or self.swung[1] > k + int(round(self.AIM_LATE_S / self.dt)))):  # (re-aimed
                                                                  # while it has not started)
            out.append(self.swing_cmd(g, robots[b], k, t))
        out += self.running(g, robots)
        return out

    def swing_cmd(self, g, st, k, t):
        """A swing at a pitch it predicts in the zone (with its margin): the recorded variant and start step whose
        barrel passes nearest the predicted flight; None to take the pitch (or when no swing meets it)."""
        _, p = self.crossing
        m = (self.REACH if self.mode == "strong" else self.SWING_MARGIN) + (0.04 if g.get("strikes", 0) >= 2 else 0.0)
        lo, hi, half = self.field.zone
        r = self.field.r_ball
        if abs(p[1]) > half + r + m or not lo - r - m <= p[2] <= hi + r + m:
            return None
        if len(self.track.obs) < 4 and not getattr(self.track, "true", False):
            return None
        if np.abs(np.asarray((st.get("targets") or st["joints"])[12:]) - self.swing["slot"]).max() > 0.2:
            return None                                   # not in the slot (a swing's first row would jump)
        tr = self.track
        ts = np.arange(self.t_cross - 0.12, self.t_cross + 0.06, 0.002)
        P = path(tr.p0, tr.v0, ts - tr.t0, tr.acc) if ts[0] >= tr.t0 else None
        if P is None:
            return None
        front = P[:, 0] >= self.field.zone_x - self.BEHIND  # a contact over the plate, not behind it (the catcher)
        ts, P = ts[front], P[front]
        if not len(ts):
            return None
        c, s = math.cos(st["yaw"]), math.sin(st["yaw"])
        best = None
        for vi, v in enumerate(self.variants):
            tj = v["traj"]
            kn = np.c_[st["x"] + c * tj[:, 0] - s * tj[:, 1], st["y"] + s * tj[:, 0] + c * tj[:, 1], tj[:, 2]]
            ax = np.c_[c * tj[:, 3] - s * tj[:, 4], s * tj[:, 3] + c * tj[:, 4], tj[:, 5]]
            sw = kn + 0.536 * ax
            spd = np.r_[0.0, np.linalg.norm(np.diff(sw, axis=0), axis=1) / self.dt]   # the sweet spot's speed per row
            last = len(tj) - 1                            # mode strong: a contact within the turn (run_on_contact)
            if self.mode == "strong":
                last = min(last, int(round(v["turn_s"] / self.dt)))
            K0 = np.arange(k + 1, k + int(round(0.6 / self.dt)))
            F = ts[None, :] / self.dt - (K0[:, None] + 1)      # the bat's row (fraction) per start step and time
            ok = (F >= 0) & (F < last)
            if not ok.any():
                continue
            rr, cc = np.nonzero(ok)
            f = F[rr, cc]
            j = np.floor(f).astype(int)
            w = (f - j)[:, None]
            a = kn[j] * (1 - w) + kn[j + 1] * w
            u = ax[j] * (1 - w) + ax[j + 1] * w
            u = u / np.linalg.norm(u, axis=1, keepdims=True)
            d, sv = seg_dist(P[cc], a, u, *self.BAT_S)
            D = np.full(F.shape, np.inf)
            D[rr, cc] = d
            i = np.argmin(D, axis=1)                      # per start step: its time nearest the flight
            n = np.arange(len(K0))
            dmin = D[n, i]
            SV, J = np.zeros(F.shape), np.zeros(F.shape, int)
            SV[rr, cc], J[rr, cc] = sv, j
            speed = spd[np.minimum(J[n, i] + 1, len(spd) - 1)]
            score = dmin + 0.1 * np.abs(SV[n, i] - 0.536) - 0.004 * speed
            if self.swung is not None and self.swung[0] == vi:
                score[K0 == self.swung[1]] -= 0.02        # keep the swing sent unless another is clearly better
            score[~np.isfinite(dmin) | (speed < (self.HIT_MPS if self.mode == "strong" else 5.0))] = np.inf
            b = int(np.argmin(score))
            if np.isfinite(score[b]) and (best is None or score[b] < best[0]):
                best = (float(score[b]), float(dmin[b]), vi, int(K0[b]), int(K0[b]) + 1 + int(J[b, i[b]]))
        if best is None or best[1] > 0.045:
            return None
        _, dist, vi, k0, kc = best
        if self.swung == (vi, k0):
            return None                                   # the same swing: nothing to send
        if self.swung is not None and k0 <= k + 1:
            return None
        self.swung, self.contact_k = (vi, k0), kc
        self.log.append({"k": k, "swing": vi, "k0": k0, "miss": round(float(dist), 3),
                         "cross": [round(float(x), 3) for x in p[1:]], "t_cross": round(self.t_cross, 3)})
        return {"type": "plan", "entity": g["batter"], "groups": ["waist", "arms"],
                "q": self.variants[vi]["rows"].tolist(), "k0": int(k0)}

    def run_on_contact(self, g, ball, robots):
        """Mode strong: the batter off for first as soon as its true ball leaves the bat out to the field (its swing
        sent, the planned contact step at most 2 ahead), not when the game reports the batted ball: the legs take over
        within a few rows of the turn's end (the contact is within the turn, swing_cmd). Later, from the
        follow-through's twist, the batter falls or goes over the power cap (bench: _out/runstart.py). A foul: it
        stops where it is (its goal there: the legs stop)."""
        b = g.get("batter")
        if g.get("batted") == "foul" and self.goals.get(b, (None,))[-1] == 1 and b in robots:
            self.goals[b] = (robots[b]["x"], robots[b]["y"], "stop")
            return
        if self.swung is None or self.contact_k is None or b in self.goals or self.k < self.contact_k - self.plan_gap:
            return
        if ball.get("held_by") is None and float(ball["vel"][0]) > 1.0:
            x, y = self.field.bases[1]
            self.goals[b] = (x, y, 1)

    def running(self, g, robots) -> list:
        """The runners, the lead runner first: the batter-runner to first, a forced runner to the next base, one that
        must retouch back, another to the next base while the ball is far from it and the runners ahead leave it;
        each goal once (the navigator stands it there)."""
        out = []
        runners = sorted(g.get("runners") or [], key=lambda r: -int(r["base"]))
        live = g.get("phase") == "live" and (g.get("batted") is not None   # a batted ball, or a batter-runner
                                             or any(int(r["base"]) == 0 for r in runners))   # (a dropped third strike)
        ends: set = set()                                 # the bases the runners ahead will hold
        for r in runners:
            name = r["name"]
            base = int(r["base"])
            if name not in robots or robots[name].get("fallen"):
                ends.add(base)
                continue
            goal = None
            if r.get("must_retouch") and base >= 1:
                goal = base
            elif live and (r.get("forced") or base == 0) and g.get("batted") != "caught" and base < 4:
                goal = base + 1
            elif self.mode != "strong" and (
                    live and g.get("batted") == "fair" and 1 <= base < 3 and self.ball_far(base + 1) and
                    base + 1 not in ends or live and g.get("batted") == "fair" and base == 3 and self.ball_far(4)):
                goal = base + 1                           # the next base while the ball is far from it and no runner
                                                          # ahead holds it (at time a runner off its base goes back,
                                                          # D6, and the following of two on one base is out); mode
                                                          # strong takes no base it is not forced to: a tie at the run
                                                          # cap goes to more hits (D3), and each base taken without a
                                                          # hit is a hit fewer to the cap
            held = self.goals.get(name, (None,))[-1]
            ends.add(goal if goal is not None else held if held is not None else base)
            if goal is None or held == goal:
                continue
            x, y = self.field.bases[goal]
            self.goals[name] = (x, y, goal)               # (the batter-runner: on through first, steer)
        return out

    def ball_far(self, b) -> bool:
        """Is the batted ball (its latest estimate) at least GO_BASES base paths from base b (the fielder holding it
        would have to carry or throw it there)?"""
        if not self.batted:
            return False
        p = self.batted[-1][1]
        x, y = self.field.bases[b]
        return math.hypot(p[0] - x, p[1] - y) >= self.GO_BASES * self.field.base

    # ------------------------------------------------------------------ fielding
    CATCH_LEAD = 0.06                    # s: the catcher's glove there this long before the pitch
    CATCH_MOVE = (0.12, 0.35)            # s: the glove's move, its shortest and longest
    CATCH_RESEND = 0.04                  # m: a new pocket this far from the one sent: sent again

    def catching(self, robots, t) -> list:
        """Mode strong: the catcher's waist and glove arm to the table's cell (fit.py catch: targets and where its
        pocket settles, from the crouch) whose pocket the pitch's true flight passes nearest, arriving CATCH_LEAD
        before the ball (a minimum-jerk move, then held); again when the flight's estimate moves the best pocket
        CATCH_RESEND. A pitch it holds is a strike caught (a third strike: out) and no passed ball."""
        tr, st = self.track, robots.get("catcher")
        if self.catch_q is None or tr is None or not getattr(tr, "true", False) or st is None or st.get("fallen"):
            return []
        W = self.catch_p + (st["x"], st["y"], 0.0)          # the cells' pockets in the world
        p, v, tt, pts = tr.p0.copy(), tr.v0.copy(), tr.t0, []
        x_end = float(W[:, 0].min()) - 0.1
        while p[0] > x_end and tt < tr.t0 + 1.5 and p[2] > 0.0:
            p, v = fly(p, v, 0.005, 0.005, tr.acc)
            tt += 0.005
            pts.append((tt, p))
        if not pts:
            return []
        T = np.array([q for q, _ in pts])
        P = np.array([q for _, q in pts])
        d = np.linalg.norm(W[:, None, :] - P[None, :, :], axis=2)         # cell x flight point
        j = int(np.argmin(d.min(axis=1)))
        t_at = float(T[int(np.argmin(d[j]))])
        if t_at - t < self.CATCH_MOVE[0] or (self.glove is not None and
                                              np.linalg.norm(W[j] - self.glove) < self.CATCH_RESEND):
            return []
        self.glove = W[j]
        sec = float(np.clip(t_at - t - self.CATCH_LEAD, *self.CATCH_MOVE))
        start = np.asarray((st.get("targets") or st["joints"])[12:], float)
        q = keyrows(start, [(self.catch_q[j], sec), (self.catch_q[j], 0.5)], self.dt)
        return [{"type": "plan", "entity": "catcher", "groups": ["waist", "arms"], "q": np.round(q, 4).tolist()}]

    def fielding(self, g, robots, k, t) -> list:
        """While a batted ball is live its fielders keep off the base paths a runner may still take: a fielder nearer
        than CLEAR_PATH to one steps straight away from it, once a play (it never fields the ball, so a fielder there
        would only obstruct a runner, OBR 6.01(h); the catcher stays crouched)."""
        if g.get("batted") is None or g.get("phase") != "live":
            return []
        runners = g.get("runners") or []
        first = min((int(r["base"]) for r in runners), default=4)
        corner = {0: self.field.home, **self.field.bases}
        segs = [(np.asarray(corner[b], float), np.asarray(corner[b + 1], float)) for b in range(first, 4)]
        for e in ("pitcher", "first", "short", "centre"):
            st = robots.get(e)
            if st is None or st.get("fallen") or e in self.goals or e in self.cleared:
                continue
            self.cleared.add(e)
            p = np.array([st["x"], st["y"]], float)
            push = np.zeros(2)
            for a, b in segs:
                u = b - a
                foot = a + np.clip((p - a) @ u / (u @ u), 0.0, 1.0) * u
                d = float(np.linalg.norm(p - foot))
                if d < self.CLEAR_PATH:
                    push += (self.CLEAR_PATH - d) * (p - foot) / max(d, 1e-6)
            if push.any():
                gx, gy = p + push
                self.goals[e] = (float(gx), float(gy), "clear")
        return []

    def steer(self, robots) -> list:
        """Every robot with a goal goes there by its legs (self.legs), and stops there."""
        out = []
        for name, (gx, gy, what) in list(self.goals.items()):
            st = robots.get(name)
            if st is not None and not st.get("fallen"):
                brake = what != 1
                if what == 1:                             # the batter-runner: at the bag, then on through it
                    gx, gy = self.through_first(name, st, gx, gy)
                elif what in (2, 3, 4) and self.mode == "strong":
                    w = self.detour(st, gx, gy)
                    if w is not None:
                        (gx, gy), brake = w, False
                out.append(self.legs.go(name, st, gx, gy, self.k, brake=brake))
        return out

    def detour(self, st, gx, gy):
        """Mode strong: a runner's waypoint CLEAR off the free batted ball's way (where it is to where it would be
        AHEAD_S on at its speed; the fielder fielding it has its glove within 1 m of that way, and a runner touching
        that fielder is out: interference) where its straight way to its base (gx, gy) passes nearer, short of the
        base; None if it does not (or the ball is held)."""
        b = self.ball_now
        if b is None or b.get("held_by") is not None:
            return None
        p = np.asarray(b["pos"][:2], float)
        q = p + np.asarray(b["vel"][:2], float) * self.AHEAD_S
        r, g = np.array([st["x"], st["y"]]), np.array([gx, gy])
        s = np.linspace(0.0, 1.0, 21)[:, None]
        R, B = r + s * (g - r), p + s * (q - p)
        d = np.linalg.norm(R[:, None] - B[None], axis=2)
        i, j = np.unravel_index(int(np.argmin(d)), d.shape)
        L = float(np.linalg.norm(g - r))
        if d[i, j] >= self.CLEAR or L < 1e-6 or (1.0 - s[i, 0]) * L < self.CLEAR:
            return None                                   # clear, or where it passes is at the base itself
        u = (g - r) / L
        n = np.array([-u[1], u[0]])
        if (B[j] - R[i]) @ n > 0:
            n = -n                                        # the side away from the ball's way
        return tuple(R[i] + n * self.CLEAR)

    def through_first(self, name, st, x, y) -> tuple[float, float]:
        """The batter-runner's goal: the point of the line from home through first's bag (x, y) LEAD_M ahead of where
        it is along it, at most OVERRUN past the bag (it may overrun first): it comes onto the line (mode strong: a way
        LANE to its foul side) and runs over the bag (a goal at the bag or past it, its way from the box curving, led
        it beside the bag or round it)."""
        hx, hy = self.field.home
        L = math.hypot(x - hx, y - hy)
        ux, uy = (x - hx) / L, (y - hy) / L
        s = (st["x"] - hx) * ux + (st["y"] - hy) * uy
        a = min(max(s, 0.0) + self.LEAD_M, L + self.OVERRUN)
        if self.mode != "strong":
            return hx + a * ux, hy + a * uy
        if s > L + self.PAST:                             # past the bag: there (it stops where it is)
            return st["x"], st["y"]
        nx, ny = uy, -ux                                  # mode strong: LANE to the line's foul side
        return hx + a * ux + self.LANE * nx, hy + a * uy + self.LANE * ny


ARRIVE, LEAVE = 0.12, 0.6                # m: a robot is there this near its goal, and walks again only this far off


TURN, TURN_V = 2.0, 0.4                  # rad/s: its largest turn; m/s: its speed while turning more than a radian


def steer(st, gx, gy, speed, there=False, brake=True):
    """The velocity command (vx forward, vy left, wz) that takes a robot at st towards (gx, gy): turning on the move
    (in place, at TURN_V, beyond a radian off), its speed by the cosine of its heading's error, slowing within the
    last metres (brake False: through the goal at speed, a batter-runner past first); None once there (ARRIVE; one
    that was there: until LEAVE)."""
    dx, dy = gx - st["x"], gy - st["y"]
    dist = math.hypot(dx, dy)
    if dist < (LEAVE if there else ARRIVE):
        return None
    err = (math.atan2(dy, dx) - st["yaw"] + math.pi) % (2 * math.pi) - math.pi
    wz = max(-TURN, min(TURN, 2.5 * err))
    if abs(err) > 1.0:
        return [TURN_V, 0.0, wz]
    v = min(speed, 0.15 + 0.8 * dist) if brake else speed
    return [v * max(0.35, math.cos(err)), 0.0, wz]


class LegPolicy:
    """The partner's own running legs: a legs-only policy (legs_v1.npz: the weights of beach volleyball's first G1
    runner, read here by this code) evaluated every observation (every 20 ms, its 50 Hz) from the robot's
    proprioception in the observation (the pelvis's quaternion and gyro, the 29 joints and their speeds), its 12 leg
    targets sent with `joints` (the waist and arms kept at their targets; the platform's gains). Per robot it keeps its
    last action and the 5 latest frames (gyro, gravity, command, joints - default, joint speeds, last action)."""

    def __init__(self, path=HERE / "legs_v1.npz"):
        z = np.load(path)
        self.W = [(z[f"w{k}"].astype(np.float64), z[f"b{k}"].astype(np.float64)) for k in range(int(z["n_layers"]))]
        self.mu, self.sd = z["obs_mean"].astype(np.float64), z["obs_std"].astype(np.float64) + float(z["obs_eps"])
        self.q0 = z["default_q"].astype(np.float64)
        self.gain = float(z["action_scale"])
        self.depth = int(z["history"])
        self.lo, self.hi = z["command_min"].astype(np.float64), z["command_max"].astype(np.float64)
        self.check = (z["parity_obs"].astype(np.float64), z["parity_action"].astype(np.float64))
        self.mem: dict = {}                              # robot -> (frames (depth x 79), last action)

    def act(self, x):
        for k, (w, b) in enumerate(self.W):
            x = w @ x + b
            if k + 1 < len(self.W):
                x = np.where(x > 0.0, x, np.exp(np.minimum(x, 0.0)) - 1.0)
        return x

    def parity(self) -> float:
        """Its largest difference from the actions stored with the weights (their own check)."""
        obs, ref = self.check
        return float(max(np.abs(self.act((o - self.mu) / self.sd) - r).max() for o, r in zip(obs, ref)))

    def legs(self, name, st, cmd) -> np.ndarray:
        """The 12 leg targets for this observation of robot `name` commanded cmd (vx, vy, wz)."""
        w, x, y, z = st["pelvis_quat"]
        grav = np.array([2 * (w * y - z * x), -2 * (w * x + z * y), 1 - 2 * (w * w + z * z)])
        last = self.mem.get(name, (None, np.zeros(12)))[1]
        frame = np.concatenate([np.asarray(st["pelvis_gyro"], float), grav,
                                np.clip(np.asarray(cmd, float), self.lo, self.hi),
                                np.asarray(st["joints"], float) - self.q0, np.asarray(st["joint_speeds"], float), last])
        frames = self.mem.get(name, (None,))[0]
        frames = np.tile(frame, (self.depth, 1)) if frames is None else np.vstack([frames[1:], frame])
        sizes = (3, 3, 3, 29, 29, 12)                    # the observation: each term's frames, oldest first
        cuts = np.cumsum((0,) + sizes)
        obs = np.concatenate([frames[:, a:b].ravel() for a, b in zip(cuts[:-1], cuts[1:])])
        action = self.act((obs - self.mu) / self.sd)
        self.mem[name] = (frames, action)
        return self.q0[:12] + self.gain * action

    def forget(self, name):
        self.mem.pop(name, None)


class RunLegs:
    """The partner's locomotion on its own leg policy (LegPolicy) while a robot runs to a goal; there, the walking
    policy runs a zero command STOP_S and then its legs are held where they are at 1000 / 20 (the platform's own stance
    gains, robots.HOLD_KP: a swaying runner keeps a play alive; there is no walking policy to stand on; mode strong:
    they stay on the zero command): go(name, state, x, y, k) -> one act body or None. Its commands: forward at most
    SPEED, no sideways or backward steps (where the policy's power runs over the meter's caps), turns at most 1.2
    rad/s."""
    SPEED = 3.0                          # m/s (2 ms: home to first in 5.4 s, no fall; its power at most 1.2 kW over a
    STOP_S = 1.0                         # control step and 0.51 kW over 1 s, the caps 2.7 and 1.0)
    # mode strong never holds: its legs stay on the policy's zero command (held in the policy's stepping pose a robot
    # tipped over slowly, off its goal past LEAVE, and ran again from the tipping pose over the power cap: a runner
    # out; a bench past first, 8 runs of 15 s: held 3 fell, on the zero command none, drifting at most 0.15 m in 1 s,
    # under the referee's moving runner, 0.3 m)
    LEG_SPEED = np.tile([32.0, 20.0, 32.0, 20.0, 37.0, 37.0], 2)
    # rad/s: the G1's leg speeds; mode strong's largest leg target change per control step is 0.9 of one step's worth
    # (self.step), under the arbiter's continuity limit (a joint's speed limit x the control step): beyond it the
    # whole command is refused
    LO = np.array([-2.5307, -0.5236, -2.7576, -0.0873, -0.8727, -0.2618,
                   -2.5307, -2.9671, -2.7576, -0.0873, -0.8727, -0.2618]) + 0.005
    HI = np.array([2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
                   2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618]) - 0.005
    # rad: the G1's leg joint ranges (left leg, right leg; the arbiter refuses a row outside them)

    def __init__(self, spec):
        self.policy = LegPolicy()
        self.dt = control_dt(spec)
        self.step = 0.9 * self.dt * self.LEG_SPEED
        self.rows = max(1, int(round(PLAN_GAP_S / self.dt)))   # rows per command: one per control step to the next
        self.kp, self.kd = [1000.0] * 12, [20.0] * 12
        self.smooth = mode_of(spec) == "strong"
        self.state: dict = {}                            # robot -> "run" | ("stop", k) | "held"

    def go(self, name, st, gx, gy, k=0, brake=True) -> dict | None:
        now = self.state.get(name)
        v = steer(st, gx, gy, self.SPEED, now is not None and now != "run", brake)
        if v is not None:
            self.state[name] = "run"
            return self.command(name, st, now, self.policy.legs(name, st, v))
        if now == "run":                                 # there: its legs run a zero command STOP_S
            now = self.state[name] = ("stop", k)
        if isinstance(now, tuple) and (k - now[1]) * self.dt >= self.STOP_S and not self.smooth:
            self.policy.forget(name)
            return self.hold(name, st)                   # then its legs held still where they are
        if isinstance(now, tuple):
            return self.command(name, st, now, self.policy.legs(name, st, [0.0, 0.0, 0.0]))
        return None

    def command(self, name, st, now, legs) -> dict:
        """The legs' targets, the waist and arms kept at theirs: a joints command; mode strong, of two rows (one a
        control step, as many as control steps to its next command, 20 ms on) each within a step's change of the one before from the arbiter's reference (its own
        latest targets once it commands the legs, else where they are), in the joints' ranges: beyond that or a range
        the whole command is refused."""
        upper = list((st.get("targets") or st["joints"])[12:])
        if not self.smooth:
            return {"type": "joints", "entity": name, "q": [round(float(a), 5) for a in [*legs, *upper]]}
        ref = np.asarray((st["joints"] if now is None or not st.get("targets") else st["targets"])[:12], float)
        legs = np.clip(legs, self.LO, self.HI)
        rows, r = [], ref
        for j in range(self.rows, 0, -1):
            r = np.clip(r + np.clip((legs - r) / j, -self.step, self.step), self.LO, self.HI)
            rows.append(r)
        return {"type": "joints", "entity": name, "q": [[round(float(x), 5) for x in [*r, *upper]] for r in rows]}

    def hold(self, name, st) -> dict:
        """Robot `name`'s legs held still where they are (the caps' gains); mode strong, from its own latest targets:
        rows to there within a step's change each."""
        now = self.state.get(name)
        self.state[name] = "held"
        q = np.asarray(st["joints"][:12], float)
        rows = [q]
        if self.smooth:
            q = rows[0] = np.clip(q, self.LO, self.HI)
        if self.smooth and now is not None and st.get("targets"):
            ref = np.asarray(st["targets"][:12], float)
            n = int(np.ceil(np.max(np.abs(q - ref) / self.step))) + 1
            rows = [ref + (q - ref) * (j / n) for j in range(1, n + 1)]
        return {"type": "plan", "entity": name, "groups": ["legs"],
                "q": [[round(float(a), 5) for a in r] for r in rows], "kp": self.kp, "kd": self.kd}

    def forget(self, name):
        self.state.pop(name, None)
        self.policy.forget(name)


def corridor(r, field) -> bool:
    """Does a ray pass near the pitch's corridor (from the pitcher's place to just behind the plate, 0.5-1 m up)?"""
    a = np.array([field.mound[0], 0.0, 1.0])
    b = np.array([field.zone_x - 0.5, 0.0, 0.5])
    u = b - a
    L = np.linalg.norm(u)
    u = u / L
    best = 1e9
    for s in np.linspace(0, L, 15):
        best = min(best, ray_gap(r["o"], r["d"], a + s * u))
    return best < 0.7


def triangulate(rays, field) -> list:
    """3D points on the field (field.x_in) where rays of two different cameras meet within 0.12 m."""
    out = []
    for i in range(len(rays)):
        for j in range(i + 1, len(rays)):
            if rays[i]["cam"] == rays[j]["cam"]:
                continue
            p, gap = meet(rays[i]["o"], rays[i]["d"], rays[j]["o"], rays[j]["d"])
            if p is not None and gap < 0.12 and field.x_in(p[0]) and p[2] > 0.0:
                out.append(p)
    return out
