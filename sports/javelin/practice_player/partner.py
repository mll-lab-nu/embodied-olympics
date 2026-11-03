"""Javelin's practice player: the black-box practice player (decided 10-21; sport.toml [devworld.practice_player]).

Two modes (MODES; /new scene {"practice_player": ...}, /spec practice_player.mode, mode_of):
  strong   (the default; Strong) reads its own side's truth, which only its robot's state carries (declared: sport.toml
           [devworld.practice_player] truth_state; the player's seat never does): the round's wind and its own gripper
           timing error of this trial (state body.practice_truth). It sends its release that much earlier (the gripper
           then opens at the technique's time) and throws the technique that adds most to its best mark in that wind
           (strong.json: its techniques' valid and mark by the wind along and across the runway, without timing error)
  l1       (Windsock) about level 1: reads the wind off the windsocks in its head camera and throws far or safe
           (technique.json), as below. Strong without its truth does the same with its own techniques

A player program of its own, written for practice only: none of the official field's levels (the scripted robots of
the single format) and not the reference player (builtin_players.py); it shares no code or data with either. It runs
in its own container next to a seat's practice service (core/practice_player.py serves it) and throws for the second seat of a
practice final (opponent "practice_player": a final of two, sports/_kit/throwing/sport.py practice_config) through the player's
interface only: its seat's observation (the whitelisted state fields and the camera tiles) and /spec; it acts at the
low action level (stance, plan). No simulator import.

  wind     each trial it first stands ready on its far technique's mark facing down the runway (LOOK_FACING: both
           windsocks in view; its techniques face 30 deg or more aside, where neither is), and once the image shows
           it there (LOOK control steps on: the camera's latency) reads the windsocks in its robot's head camera tile
           (VIEW; the venue has no camera since 2026-10-29): the orange pixels near each sock's mouth (/spec windsocks,
           projected by the head camera's pinhole model: its mount on torso_link and intrinsics from /spec cameras,
           torso_link where a robot standing ready has it, TORSO_READY) and their centroid, fitted by the centroid a
           sock would show in each wind (along and across the runway by GRID_M_S up to /spec wind_max_m_s; /spec
           windsocks: it points downwind and droops 90 deg x (1 - speed / full speed)), each sock's centroid less
           its measured offset and weighted by its measured scatter (SEEN)
  choice   the technique whose trial adds most to its best mark so far (its standings row): over its techniques
           (technique.json: each one's share of valid trials and mean valid mark over the gripper's timing errors, by
           the wind down the runway; found and measured offline), p x max(best, mark) + (1 - p) x best in the wind it
           read; so it throws a sure one while it has no mark and a bolder, farther one once it has (as an athlete
           behind in a final takes a risk); without a read, its far one. Then the technique's stance (the robot not
           moved yet: placed again)
  aim      each technique's facing, turned after each of its trials by GAIN x the heading its robot measured
           (observation body.last_release), so that the next one leaves towards the middle of the sector
  motion   the technique (technique.json: key poses, their times, the release time and the stance; found offline by a
           search of its own, sports/javelin/screen/practice_player.py) as 100 Hz joint targets along a smooth curve through the
           stand (/spec robot.stand) and the key poses, within the joints' ranges and speed limits (/spec robot.joints),
           with their speeds; sent after the stance as plans of PART rows, each at the control step where the one
           before ends (k0)

    Partner(spec, seat, seed=0).act(view) -> an act body or None     (core/local.py's player interface: the mode's
                                                                      class)

numpy + Pillow only."""
from __future__ import annotations

import base64
import io
import json
import math
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RATE = 100                        # control steps per second (/spec robot.servo control_dt_s)
PART = 120                        # rows per plan (with their speeds, a request well under 64 KiB)
LEAD = 12                         # the first plan starts this many control steps after the step it answers
READ_SD = 0.3                     # m/s: how far its read of the wind down the runway is off (SEEN's check: 0.22 on
                                  # average, 0.47 in 9 of 10)
FACING_MAX = 90.0                 # deg: the stance's facing (/spec stance facing; TR 38.3)
GAIN = 0.8                        # the share of its measured release heading it turns its stance by
SOCK_M, STRIPES = 1.8, 5          # /spec windsocks: 1.8 m long, 5 stripes, orange at the mouth (0, 2, 4)
MIN_PX = 4                        # orange pixels a view of a sock needs to count
GRID_M_S = 0.1                    # the winds it fits: (along, across) the runway by this, up to /spec wind_max_m_s
SEEN = (((-0.55, -1.05), (0.20, 1.37)),          # per windsock (/spec order): how far its orange pixels' centroid
        ((-0.32, -1.44), (0.29, 1.36)))          # sits from the model's (px, x and y: the lower stripes show less
                                                 # orange) and its scatter; measured offline in 720 of its own looks
                                                 # (official finals' seeds 5000-5119, the true winds known; 2026-11-02:
                                                 # the wind down the runway within 0.22 m/s on average, 0.47 in 9 of
                                                 # 10, against 0.75 and 2.3 without)
VIEW = "head"                     # the tile it reads the windsocks from (/spec cameras: its robot's head camera)
LOOK = 30                         # control steps after its stance before it reads them (the camera's latency: 20)
LOOK_FACING = 0.0                 # deg: the way it faces to read them (down the runway: /spec images, both in view)
MODES = ("strong", "l1")          # sport.toml [devworld.practice_player]; plugin.py PP_MODES
TORSO_READY = ((0.005644, -0.000163, 0.827132),                 # m: torso_link's origin and orientation (rows) in
               ((0.999943, -0.000521, 0.010694),                # the stance's frame (x along its facing, z up, over
                (0.000552, 0.999996, -0.002869),                # its x, y) while the robot stands ready: the same at
                (-0.010693, 0.002875, 0.999939)))               # every stance (the robot is put there; measured with
                                                                # the match's world, 2026-10-30)


# ============================================================================================ the wind, from the images
class Lens:
    """A camera: its pose (pos, forward, the image's up) and pinhole intrinsics (/spec cameras)."""

    def __init__(self, pos, forward, up, c: dict):
        self.o = np.asarray(pos, float)
        self.f = np.asarray(forward, float) / np.linalg.norm(forward)
        r = np.cross(self.f, up)
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)
        self.k = float(c["focal_px"])
        self.c = np.asarray(c["principal_point_px"], float)

    @classmethod
    def head(cls, c: dict, x: float, y: float, facing_deg: float) -> "Lens":
        """The head camera (/spec cameras: its mount on torso_link) of a robot standing ready at stance (x, y,
        facing): torso_link at TORSO_READY in the stance's frame."""
        a = math.radians(facing_deg)
        turn = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
        p, rot = turn @ np.asarray(TORSO_READY[0]) + [x, y, 0.0], turn @ np.asarray(TORSO_READY[1])
        mount = c["mount"]
        return cls(p + rot @ mount["pos_m"], rot @ mount["forward"], rot @ mount["up"], c)

    def pixel(self, p):
        """Pixel (x, y) of world point(s) p (..., 3)."""
        d = np.asarray(p, float) - self.o
        z = d @ self.f
        return np.stack([self.c[0] + self.k * (d @ self.r) / z, self.c[1] - self.k * (d @ self.u) / z], axis=-1)

    def depth(self, p) -> float:
        return float((np.asarray(p, float) - self.o) @ self.f)


def orange(px: np.ndarray) -> np.ndarray:
    """The windsocks' orange, lit or in shade (little blue; the track's red-orange has about a third of its red in
    blue, the grass more green than red)."""
    r, g, b = px[..., 0], px[..., 1], px[..., 2]
    return (r > 50) & (b < 0.25 * r) & (g > 0.3 * r) & (g < 0.8 * r)


class Wind:
    """The wind read off the windsocks: fit() -> (speed m/s, direction rad: where it blows to, 0 = +x) or None."""

    def __init__(self, spec: dict):
        self.cam = next((c for c in spec.get("cameras") or [] if c.get("name") == VIEW), None)
        self.mouths = [np.asarray(m, float) for m in spec.get("windsocks") or []]
        self.full = float(spec.get("windsock_full_speed_m_s") or 10.0)
        top = float(spec.get("wind_max_m_s") or 5.0)
        g = np.arange(-top, top + 1e-9, GRID_M_S)
        wx, wy = (a.ravel() for a in np.meshgrid(g, g, indexing="ij"))
        keep = np.hypot(wx, wy) <= top + 1e-9
        self.grid = np.stack([np.hypot(wx[keep], wy[keep]), np.arctan2(wy[keep], wx[keep])], axis=1)
        droop = np.radians(90.0) * (1.0 - np.minimum(1.0, self.grid[:, 0] / self.full))
        self.axis = np.stack([np.cos(droop) * np.cos(self.grid[:, 1]), np.cos(droop) * np.sin(self.grid[:, 1]),
                              -np.sin(droop)], axis=1)                      # each candidate's sock axis (downwind)
        seg = SOCK_M / STRIPES
        t = np.concatenate([np.linspace(i * seg, (i + 1) * seg, 5) for i in range(0, STRIPES, 2)])
        self.t = t                                                          # points along the orange stripes
        self.w = 1.0 - 0.45 * t / SOCK_M                                    # their tapering radius (weight)

    def fit(self, observation: dict | None, stance: dict):
        """The wind from the head camera's tile of a robot standing ready at `stance` (x, y, facing deg)."""
        tile = {t.get("camera"): t for t in (observation or {}).get("tiles") or []}.get(VIEW)
        b64 = (observation or {}).get("image_png_b64")
        if tile is None or not b64 or not self.mouths or self.cam is None:
            return None
        img = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")).astype(np.int32)
        lens = Lens.head(self.cam, stance["x"], stance["y"], stance["facing"])
        x0, y0, w, h = (int(tile[k]) for k in ("x", "y", "width", "height"))
        sub = img[y0:y0 + h, x0:x0 + w]
        cost, used = np.zeros(len(self.grid)), 0
        for m, (off, sd) in zip(self.mouths, SEEN):
            z = lens.depth(m)
            if z <= 1.0:
                continue
            mx, my = lens.pixel(m)
            rad = lens.k * SOCK_M / z + 3.0                                 # the sock's reach in pixels
            xa, xb = int(max(0, mx - rad)), int(min(w, mx + rad + 1))
            ya, yb = int(max(0, my - rad)), int(min(h, my + rad + 1))
            if xa >= xb or ya >= yb:
                continue
            ys, xs = np.nonzero(orange(sub[ya:yb, xa:xb]))
            if len(xs) < MIN_PX:
                continue
            seen = np.array([xs.mean() + xa, ys.mean() + ya]) - off
            pts = m + self.axis[:, None, :] * self.t[None, :, None]       # (candidates, points, 3)
            pred = (lens.pixel(pts) * self.w[None, :, None]).sum(axis=1) / self.w.sum()
            cost += (((pred - seen) / sd) ** 2).sum(axis=1)
            used += 1
        if not used:
            return None
        s, d = self.grid[int(np.argmin(cost))]
        return float(s), float(d)


# ======================================================================================================== the throw
def expand(tech: dict, robot: dict) -> tuple[list, list, float]:
    """(rows, speeds, release s) of a technique on /spec's robot: a cubic Hermite curve from the stand (t = 0, still)
    through the key poses (tangents from the neighbouring poses, still at the last), sampled every control step up to
    the last key; inside the joints' ranges, each row at most a joint's speed limit (less the 4-digit rounding) from
    the one before; rows to 4 digits, speeds (row differences x RATE) to 3."""
    joints = robot["joints"]
    lo = np.array([j["range"][0] for j in joints])
    hi = np.array([j["range"][1] for j in joints])
    stand = np.asarray(robot["stand"], float)
    pose = np.vstack([stand, np.asarray(tech["keys"], float)])
    at = np.concatenate([[0.0], np.asarray(tech["times"], float)])
    slope = np.zeros_like(pose)
    slope[1:-1] = (pose[2:] - pose[:-2]) / (at[2:] - at[:-2])[:, None]
    n = int(math.ceil(at[-1] * RATE - 1e-9))
    s = np.minimum(np.arange(1, n + 1) / RATE, at[-1])
    k = np.clip(np.searchsorted(at, s, side="right") - 1, 0, len(at) - 2)
    span = (at[k + 1] - at[k])[:, None]
    u = (s - at[k])[:, None] / span
    h = np.hstack([2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2])
    q = (h[:, :1] * pose[k] + h[:, 1:2] * span * slope[k] + h[:, 2:3] * pose[k + 1] + h[:, 3:] * span * slope[k + 1])
    q = np.clip(q, lo, hi)
    step = np.array([j["max_speed"] for j in joints]) / RATE - 2e-4
    prev = stand
    for i in range(len(q)):
        prev = q[i] = prev + np.clip(q[i] - prev, -step, step)
    rows = np.clip(np.round(q, 4), lo, hi)
    speeds = np.round(np.diff(np.vstack([stand, rows]), axis=0) * RATE, 3)
    return rows.tolist(), speeds.tolist(), round(float(tech["release_s"]), 4)


def plans(rows, speeds, release_s, k0) -> list[dict]:
    """The motion as plans of PART rows from control step k0 on, each at the step where the one before ends; the
    release in the part whose time it falls in."""
    at = release_s * RATE
    return [{"type": "plan", "groups": "legs,waist,arms", "rows": rows[i:i + PART], "qd": speeds[i:i + PART],
             "k0": k0 + i, "release_s": round(release_s - i / RATE, 4) if i <= at < i + PART else -1.0}
            for i in range(0, len(rows), PART)]


def mode_of(spec) -> str:
    m = str((spec.get("practice_player") or {}).get("mode") or "strong")
    return m if m in MODES else "strong"


class Windsock:
    """Mode l1: on each of its trials (one per round) a look down the runway from its far technique's mark, the wind
    read there, then the stance and the plans of the technique that wind and its best mark so far call for (choose);
    nothing on another athlete's trial."""

    def __init__(self, spec, seat, seed=0, path=None):
        with open(path or os.path.join(HERE, "technique.json")) as f:
            data = json.load(f)
        self.spec, self.seat, self.seed = spec, seat, int(seed)
        self.tech = {k: t for k, t in data.items() if isinstance(t, dict) and "keys" in t}
        self.tables(data)
        self.facing = {k: float(t["facing"]) for k, t in self.tech.items()}
        self.motion = {k: expand(t, spec["robot"]) for k, t in self.tech.items()}
        self.wind = Wind(spec)
        self.round = self.pick = self.queue = self.seen = self.stood = None
        self.log: list = []

    def act(self, view):
        st = view.get("state") or {}
        if not (st.get("trial") or {}).get("yours"):
            return None
        step = int(st.get("step", 0))
        if st.get("round") != self.round:                     # a new trial: aim, stand where it reads the wind
            self.round, self.queue = st.get("round"), None
            self.learn((st.get("body") or {}).get("last_release"))
            self.pick, self.stood = None, step
            return self.look()
        if self.pick is None:                                 # standing ready there: the wind, once the image shows it
            if step < self.stood + LOOK:
                return None
            w = self.wind.fit(view.get("observation"), self.look())
            tail = None if w is None else w[0] * math.cos(w[1])
            best = next((r.get("best") for r in st.get("standings") or [] if r.get("you")), None) or 0.0
            self.pick = self.choose(tail, float(best))
            self.log.append({"round": self.round, "wind": None if w is None else [round(w[0], 2),
                             round(math.degrees(w[1]), 1)], "pick": self.pick})
            return self.stance(self.pick)
        if self.queue is None:
            self.queue = plans(*self.motion[self.pick], int(st.get("step", 0)) + LEAD)
        return self.queue.pop(0) if self.queue else None

    def tables(self, data: dict):
        self.winds = np.asarray(data["winds"], float)

    def choose(self, tail, best: float) -> str:
        """The technique whose trial adds most to its best mark: p x max(best, mark) + (1 - p) x best, with p its share
        of valid trials and mark its mean valid mark in the wind down the runway it read (technique.json: over the
        gripper's timing errors, by wind; p averaged over READ_SD of read error). Without a read: the far one."""
        if tail is None:
            return "far"
        wgt = np.exp(-0.5 * ((self.winds - tail) / READ_SD) ** 2)

        def gain(k):
            t = self.tech[k]
            p = float(wgt @ np.asarray(t["valid"], float) / wgt.sum())
            m = float(np.interp(tail, self.winds, np.asarray(t["mark"], float)))
            return p * max(best, m) + (1.0 - p) * best, p
        return max(self.tech, key=gain)

    def stance(self, pick: str) -> dict:
        t = self.tech[pick]
        return {"type": "stance", "x": t["x"], "y": t["y"], "facing": round(self.facing[pick], 3)}

    def look(self) -> dict:
        """Where it reads the wind: its far technique's mark (SEEN was measured at x -1.503 m, y 0: within a few cm of
        every technique's), facing down the runway."""
        return {**self.stance("far"), "facing": LOOK_FACING}

    def learn(self, got):
        """Turn the facing of the technique thrown last by GAIN x the heading its release measured (0 = the middle of
        the sector), once per release; within FACING_MAX (TR 38.3: never its back towards the arc)."""
        if got and self.pick and got != self.seen:
            self.facing[self.pick] = max(-FACING_MAX, min(FACING_MAX, self.facing[self.pick] - GAIN * float(got["heading"])))
        self.seen = got


def cell(axis, v) -> tuple[int, float]:
    """The grid cell (its lower index) of value v on an ascending axis, and v's share of the way across it."""
    i = int(np.clip(np.searchsorted(axis, v, side="right") - 1, 0, len(axis) - 2))
    return i, float(np.clip((v - axis[i]) / (axis[i + 1] - axis[i]), 0.0, 1.0))


class Strong(Windsock):
    """Mode strong: its own side's truth (state body.practice_truth: the round's wind, its own gripper timing error)
    on each of its trials; then the stance and the plans of the technique that wind and its best mark call for,
    the release sent its timing error earlier. Without its truth (a world that gives none): Windsock's way, with its
    own techniques."""

    def __init__(self, spec, seat, seed=0, path=None):
        super().__init__(spec, seat, seed, path or os.path.join(HERE, "strong.json"))
        self.jitter = 0.0

    def tables(self, data: dict):
        self.wx, self.wy = (np.asarray(data[k], float) for k in ("wx", "wy"))

    def learn(self, got):
        """No turn: its tables were measured at each technique's own facing, in the wind across the runway too."""
        self.seen = got

    def choose(self, tail, best: float) -> str:
        """Without its truth: the wind it read, as if across the runway calm."""
        return "far" if tail is None else self.choose_at(tail, 0.0, best)

    def act(self, view):
        st = view.get("state") or {}
        truth = (st.get("body") or {}).get("practice_truth")
        if not (st.get("trial") or {}).get("yours") or truth is None:
            return super().act(view)
        if st.get("round") != self.round:                     # a new trial: aim, its truth, the stance
            self.round, self.queue = st.get("round"), None
            self.learn((st.get("body") or {}).get("last_release"))
            best = next((r.get("best") for r in st.get("standings") or [] if r.get("you")), None) or 0.0
            self.jitter = float(truth.get("jitter_s") or 0.0)
            self.pick = self.choose_at(*map(float, truth["wind"][:2]), float(best))
            self.log.append({"round": self.round, "wind": [round(float(w), 2) for w in truth["wind"][:2]],
                             "jitter_s": self.jitter, "pick": self.pick})
            return self.stance(self.pick)
        if self.queue is None:
            rows, speeds, release_s = self.motion[self.pick]
            self.queue = plans(rows, speeds, round(release_s - self.jitter, 4), int(st.get("step", 0)) + LEAD)
        return self.queue.pop(0) if self.queue else None

    def at(self, k: str, wx: float, wy: float) -> tuple[float, float]:
        """(p, mark) of technique k in wind (wx, wy): p the least valid share of the four grid points around it (a
        margin for the grid), mark the mean valid mark there (bilinear)."""
        t = self.tech[k]
        (i, u), (j, v) = cell(self.wx, wx), cell(self.wy, wy)
        val, mk = np.asarray(t["valid"], float), np.asarray(t["mark"], float)
        p = float(val[i:i + 2, j:j + 2].min())
        m = float((1 - u) * (1 - v) * mk[i, j] + u * (1 - v) * mk[i + 1, j] + (1 - u) * v * mk[i, j + 1]
                  + u * v * mk[i + 1, j + 1])
        return p, m

    def choose_at(self, wx: float, wy: float, best: float) -> str:
        """The technique whose trial adds most to its best mark: p x max(best, mark) + (1 - p) x best (at)."""
        def gain(k):
            p, m = self.at(k, wx, wy)
            return p * max(best, m) + (1.0 - p) * best, p, m
        return max(self.tech, key=gain)


class Partner:
    """The practice player of the mode its /spec names (mode_of; default strong)."""

    def __new__(cls, spec, seat, seed=0):
        return (Strong if mode_of(spec) == "strong" else Windsock)(spec, seat, seed)
