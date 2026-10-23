"""Javelin's practice partner: the black-box practice NPC (decided 10-21; sport.toml [devworld.npc]).

A player program of its own, written for practice only: none of the official field's levels (the scripted robots of
the single format) and not the reference player (builtin_players.py); it shares no code or data with either. It runs
in its own container next to a seat's practice service (core/npc.py serves it) and throws for the second seat of a
practice final (opponent "npc": a final of two, sports/_kit/throwing/sport.py practice_config) through the player's
interface only: its seat's observation (the whitelisted state fields and the camera tiles) and /spec; it acts at the
low action level (stance, plan). No ground truth, no simulator import.

  wind     on its first look of each trial (its robot standing ready), the windsocks in the venue's two camera tiles
           (taken by name, VIEWS; the robot's head camera looks down at the runway): the orange pixels near each
           sock's mouth (/spec windsocks, projected by /spec cameras' pinhole model) and their centroid, fitted by
           the centroid a sock would show in each wind (speed 0 to /spec wind_max_m_s by 0.25 m/s, direction by
           4 deg; /spec windsocks: it points downwind and droops 90 deg x (1 - speed / full speed))
  choice   its far technique, or its safe one when it reads a wind down the runway of technique.json tail_m_s or
           more (a standing throw's javelin turns its nose down too little in a tail wind and lands tail first)
  aim      each technique's facing, turned after each of its trials by GAIN x the heading its robot measured
           (observation body.last_release), so that the next one leaves towards the middle of the sector
  motion   the technique (technique.json: key poses, their times, the release time and the stance; found offline by a
           search of its own, sports/javelin/screen/npc.py) as 100 Hz joint targets along a smooth curve through the
           stand (/spec robot.stand) and the key poses, within the joints' ranges and speed limits (/spec robot.joints),
           with their speeds; sent after the stance as plans of PART rows, each at the control step where the one
           before ends (k0)

    Partner(spec, seat, seed=0).act(view) -> an act body or None     (core/local.py's player interface)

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
TAIL = 0.3                        # m/s of wind down the runway, as it reads it, from which it throws its safe
                                  # technique (default; technique.json tail_m_s, written with the techniques)
GAIN = 0.8                        # the share of its measured release heading it turns its stance by
SOCK_M, STRIPES = 1.8, 5          # /spec windsocks: 1.8 m long, 5 stripes, orange at the mouth (0, 2, 4)
MIN_PX = 4                        # orange pixels a view of a sock needs to count
VIEWS = ("behind", "side")        # the tiles it reads the windsocks from (/spec cameras: the venue's, fixed)


# ============================================================================================ the wind, from the images
class Lens:
    """A camera of /spec cameras: its pose (pos, lookat, world z up) and pinhole intrinsics."""

    def __init__(self, c: dict):
        self.o = np.asarray(c["pos"], float)
        f = np.asarray(c["lookat"], float) - self.o
        self.f = f / np.linalg.norm(f)
        r = np.cross(self.f, [0.0, 0.0, 1.0])
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)
        self.k = float(c["focal_px"])
        self.c = np.asarray(c["principal_point_px"], float)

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
        self.lens = {c["name"]: Lens(c) for c in spec.get("cameras") or [] if c.get("name") in VIEWS}
        self.mouths = [np.asarray(m, float) for m in spec.get("windsocks") or []]
        self.full = float(spec.get("windsock_full_speed_m_s") or 10.0)
        top = float(spec.get("wind_max_m_s") or 5.0)
        sp, dr = np.meshgrid(np.arange(0.0, top + 1e-9, 0.25), np.radians(np.arange(0.0, 360.0, 4.0)), indexing="ij")
        self.grid = np.stack([sp.ravel(), dr.ravel()], axis=1)
        droop = np.radians(90.0) * (1.0 - np.minimum(1.0, self.grid[:, 0] / self.full))
        self.axis = np.stack([np.cos(droop) * np.cos(self.grid[:, 1]), np.cos(droop) * np.sin(self.grid[:, 1]),
                              -np.sin(droop)], axis=1)                      # each candidate's sock axis (downwind)
        seg = SOCK_M / STRIPES
        t = np.concatenate([np.linspace(i * seg, (i + 1) * seg, 5) for i in range(0, STRIPES, 2)])
        self.t = t                                                          # points along the orange stripes
        self.w = 1.0 - 0.45 * t / SOCK_M                                    # their tapering radius (weight)

    def fit(self, observation: dict | None):
        tiles = {t.get("camera"): t for t in (observation or {}).get("tiles") or []}
        b64 = (observation or {}).get("image_png_b64")
        if not tiles or not b64 or not self.mouths:
            return None
        img = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")).astype(np.int32)
        cost, used = np.zeros(len(self.grid)), 0
        for name, lens in self.lens.items():
            tile = tiles.get(name)
            if tile is None:
                continue
            x0, y0, w, h = (int(tile[k]) for k in ("x", "y", "width", "height"))
            sub = img[y0:y0 + h, x0:x0 + w]
            for m in self.mouths:
                z = lens.depth(m)
                if z <= 1.0:
                    continue
                mx, my = lens.pixel(m)
                rad = lens.k * SOCK_M / z + 3.0                             # the sock's reach in pixels
                xa, xb = int(max(0, mx - rad)), int(min(w, mx + rad + 1))
                ya, yb = int(max(0, my - rad)), int(min(h, my + rad + 1))
                if xa >= xb or ya >= yb:
                    continue
                ys, xs = np.nonzero(orange(sub[ya:yb, xa:xb]))
                if len(xs) < MIN_PX:
                    continue
                seen = np.array([xs.mean() + xa, ys.mean() + ya])
                pts = m + self.axis[:, None, :] * self.t[None, :, None]   # (candidates, points, 3)
                pred = (lens.pixel(pts) * self.w[None, :, None]).sum(axis=1) / self.w.sum()
                cost += ((pred - seen) ** 2).sum(axis=1)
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


class Partner:
    """The practice partner: on each of its trials (one per round) the stance of the technique the wind calls for,
    then that technique's plans; nothing on another athlete's trial."""

    def __init__(self, spec, seat, seed=0, path=None):
        with open(path or os.path.join(HERE, "technique.json")) as f:
            data = json.load(f)
        self.spec, self.seat, self.seed = spec, seat, int(seed)
        self.tech = {k: data[k] for k in ("far", "safe")}
        self.tail = float(data.get("tail_m_s", TAIL))
        self.facing = {k: float(t["facing"]) for k, t in self.tech.items()}
        self.motion = {k: expand(t, spec["robot"]) for k, t in self.tech.items()}
        self.wind = Wind(spec)
        self.round = self.pick = self.queue = self.seen = None
        self.log: list = []

    def act(self, view):
        st = view.get("state") or {}
        if not (st.get("trial") or {}).get("yours"):
            return None
        if st.get("round") != self.round:                     # a new trial: aim, read the wind, stand
            self.round, self.queue = st.get("round"), None
            self.learn((st.get("body") or {}).get("last_release"))
            w = self.wind.fit(view.get("observation"))
            tail = None if w is None else w[0] * math.cos(w[1])
            self.pick = "safe" if tail is not None and tail >= self.tail else "far"
            self.log.append({"round": self.round, "wind": None if w is None else [round(w[0], 2),
                             round(math.degrees(w[1]), 1)], "pick": self.pick})
            t = self.tech[self.pick]
            return {"type": "stance", "x": t["x"], "y": t["y"], "facing": round(self.facing[self.pick], 3)}
        if self.queue is None:
            self.queue = plans(*self.motion[self.pick], int(st.get("step", 0)) + LEAD)
        return self.queue.pop(0) if self.queue else None

    def learn(self, got):
        """Turn the facing of the technique thrown last by GAIN x the heading its release measured (0 = the middle of
        the sector), once per release."""
        if got and self.pick and got != self.seen:
            self.facing[self.pick] = max(-180.0, min(180.0, self.facing[self.pick] - GAIN * float(got["heading"])))
        self.seen = got
