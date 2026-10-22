"""javelin's built-in players (same action interface as a model's program; core/client.py plays them over HTTP).

  Reference  /spec and its own body only: on its trial it sends its stance, then its own standing technique as plans
             of PART rows with their joint speeds (a request stays under the server's 64 KiB; a plan with the rows
             still to come before it, under 300), the first one LEAD steps ahead and each one at the control step
             where the one before ends (k0: they join exactly, whenever they arrive) (TECHNIQUE, key
             poses found offline for this robot by sports/_kit/throwing/optimize.py; the same as techniques.json "standing"),
             and turns its stance by the heading of the release its robot measured last
             time (observation body.last_release), so the next one leaves towards the middle of the sector. A small
             personal variation of the tempo, drawn from the seed and its bib (never the seat), keeps two references
             from tying and the mirror match identical. At the high level it asks for the release of its standing
             technique (/spec throws) towards the middle of the sector, corrected the same way (the planner places
             the robot).
  Random     the same technique at a random tempo and facing (high level: a random library entry and facing)
             (generic tests: no draw, mirror symmetry, whitelist, determinism).
No simulator import: this file runs in the player's container (numpy only)."""
from __future__ import annotations

import math

import numpy as np

RATE = 100
PART = 140                        # rows per plan
LEAD = 10                         # the first plan starts this many control steps after the step it is sent at
TEMPO_SPREAD = 0.02                # the reference's tempo: 1 to 1 + this times as slow, by seed
TECHNIQUE = {"times": [0.9095, 1.2434, 1.4383, 1.8027, 2.9212], "release_s": 1.3751, "x": -1.598, "y": 0.0,
             "facing": -17.209, "keys": [
        [0.0088, 0.0949, 0.1658, 0.3057, -0.3009, -0.0659, -0.0937, 0.106, 0.1568, 0.3899, -0.2826, -0.0603, -2.2326,
         0.2196, 0.2186, -0.614, 1.9518, 0.3236, 1.2037, 0, 0, 0, 1.9503, -0.8766, -0.4678, 0.3952,
         1.2906, 0.4037, -0.563],
        [-0.4143, -0.3307, -0.2823, 1.1383, -0.6547, 0.1107, -0.2024, -0.2988, -0.3292, 1.0527, -0.7708, 0.1464, -0.964,
         0.2426, 0.3489, 1.2728, 0.5939, 0.1022, 0.9911, 0, 0, 0, 0.6964, -0.1273, -0.2011, 1.2779,
         -0.2369, -2.0662, -0.03],
        [-0.1837, -0.1491, -0.0377, 0.5562, -0.3668, 0.1338, -0.1619, -0.1493, -0.0405, 0.5458, -0.3778, 0.135, 2.6367,
         -0.5085, -0.2573, 1.2339, 0.1274, 1.2253, 0.649, 0, 0, 0, 0.8522, -2.724, -0.3402, 0.2445,
         1.4623, 0.1359, -0.3791],
        [-0.3621, -0.277, -0.412, 0.8285, -0.4058, 0.0067, -0.1343, -0.2185, -0.4474, 0.7601, -0.5624, 0.0508, 2.1662,
         0.1598, 0.0987, 0.1422, 0.791, 0.2516, 1.8626, 0, 0, 0, 0.0859, -1.1837, -1.4322, -0.9891,
         1.2715, 0.1501, 1.55],
        [0.0975, -0.0253, -0.0748, -0.1198, 0.024, 0.0194, 0.0902, -0.0269, -0.0746, -0.0455, -0.0429, 0.0205, -0.626,
         -0.0706, -0.3406, -0.2541, 0.4826, 0.1402, 1.8193, 0, 0, 0, 0.0453, -0.6715, -0.2957, 0.4571,
         0.1022, 0.0073, -0.7375]]}


def curve(home, keys, times):
    """Rows every 1 / RATE s along the cubic Hermite curve through home (t = 0) and the keys (Catmull-Rom tangents,
    still at both ends), up to the last key (the robot holds a plan's last row)."""
    p, t = np.vstack([home, keys]), np.concatenate([[0.0], times])
    v = np.zeros_like(p)
    v[1:-1] = (p[2:] - p[:-2]) / (t[2:] - t[:-2])[:, None]
    s = np.minimum(np.arange(1, int(math.ceil(t[-1] * RATE - 1e-9)) + 1) / RATE, t[-1])
    i = np.clip(np.searchsorted(t, s, side="right") - 1, 0, len(t) - 2)
    h = (t[i + 1] - t[i])[:, None]
    u = (s - t[i])[:, None] / h
    return ((2 * u ** 3 - 3 * u ** 2 + 1) * p[i] + (u ** 3 - 2 * u ** 2 + u) * h * v[i]
            + (-2 * u ** 3 + 3 * u ** 2) * p[i + 1] + (u ** 3 - u ** 2) * h * v[i + 1])


def within_speed(q, start, speed):
    """Each row at most a joint's speed limit (less the 4-digit rounding) from the one before."""
    step, out, prev = speed / RATE - 2e-4, np.empty_like(q), np.asarray(start, float)
    for i, row in enumerate(q):
        prev = out[i] = prev + np.clip(row - prev, -step, step)
    return out


def plans(spec, tempo, k0):
    """The technique at `tempo` (times as slow) as plans of PART rows (and their joint speeds) from control step k0
    on, the release in the plan whose time it falls in."""
    robot, T = spec["robot"], TECHNIQUE
    lo = np.ceil(np.array([j["range"][0] for j in robot["joints"]]) * 1e4) / 1e4      # the range on the 4-digit grid
    hi = np.floor(np.array([j["range"][1] for j in robot["joints"]]) * 1e4) / 1e4
    stand = np.asarray(robot["stand"], float)
    q = curve(stand, np.asarray(T["keys"], float), np.asarray(T["times"], float) * tempo)
    q = np.clip(np.round(within_speed(np.clip(q, lo, hi), stand, np.array([j["max_speed"] for j in robot["joints"]])),
                         4), lo, hi)
    qd = np.round(np.diff(np.vstack([stand, q]), axis=0) * RATE, 3).tolist()
    q, release = q.tolist(), round(T["release_s"] * tempo, 4)
    return [{"type": "plan", "rows": q[i:i + PART], "qd": qd[i:i + PART], "k0": k0 + i,
             "release_s": round(release - i / RATE, 4) if i <= release * RATE < i + PART else -1.0}
            for i in range(0, len(q), PART)]


def stance(facing, circle=True):
    """The technique's stance turned to `facing` (deg): about the circle's centre, so the feet stay as far from the rim
    (as the planner turns it: kit.throwing.library.placed); on a runway in place."""
    t = math.radians(facing - TECHNIQUE["facing"]) if circle else 0.0
    x, y = TECHNIQUE["x"], TECHNIQUE["y"]
    return {"type": "stance", "x": round(math.cos(t) * x - math.sin(t) * y, 4),
            "y": round(math.sin(t) * x + math.cos(t) * y, 4), "facing": round(facing, 3)}


def standing(spec):
    """The high level's library entry of the standing technique (/spec throws), its release unshifted."""
    throws = spec.get("throws") or []
    return min([e for e in throws if e["technique"] == "standing"] or throws, key=lambda e: abs(e["shift_ms"]))


def throw(entry, facing):
    """The high-level request for a library entry thrown from `facing` (deg)."""
    heading = (facing + entry["heading"] + 180.0) % 360.0 - 180.0
    return {"type": "throw", "speed": entry["speed"], "angle": entry["angle"], "heading": round(heading, 3)}


class Thrower:
    """On each of its trials (one per round): the stance, then the plan (low level), or the throw alone (high level:
    the planner places the robot); nothing else (choose() picks the tempo, the facing (the aim at the high level) and,
    at the high level, the library entry). A new round is a
    new trial: its trials can follow one another with no other athlete's in between (the scripted athletes throw while
    the world is frozen; a duel's round 3 can end with the athlete who opens round 4)."""

    def __init__(self, spec, seat, seed=0):
        self.spec, self.seed, self.sent, self.round, self.trial, self.parts = spec, int(seed), 0, None, None, []
        self.high = spec.get("action_level") == "high"

    def act(self, view):
        st = view["state"]
        if not (st.get("trial") or {}).get("yours"):
            return None
        if st.get("round") != self.round:
            self.round, self.sent = st.get("round"), 0
        self.sent += 1
        if self.sent == 1:
            self.trial = self.choose(st)
            return throw(self.trial[2], self.trial[1]) if self.high else stance(
                self.trial[1], self.spec["venue"]["kind"] == "circle")
        tempo, facing, entry = self.trial
        if self.high:
            return None
        if self.sent == 2:
            self.parts = plans(self.spec, tempo, int(st["step"]) + LEAD)
        return self.parts[self.sent - 2] if self.sent - 2 < len(self.parts) else None


class Reference(Thrower):
    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.entry = standing(spec) if self.high else None
        self.facing, self.n = -self.entry["heading"] if self.high else TECHNIQUE["facing"], 0

    def choose(self, st):
        got = (st.get("body") or {}).get("last_release")
        if got and self.n:
            self.facing = max(-180.0, min(180.0, self.facing - got["heading"]))
        g = np.random.default_rng([self.seed, int(st.get("you", 1)), self.n])
        self.n += 1
        return 1.0 + TEMPO_SPREAD * float(g.uniform()), self.facing, self.entry

    def review(self, reply):
        return "reference: trial recorded", "turn the stance by the measured release heading and throw again"


class Random(Thrower):
    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.g = np.random.default_rng(int(seed) * 7919 + 17)        # by seed, not by seat: mirror runs match

    def choose(self, st):
        tempo, turn = float(self.g.uniform(1.0, 1.1)), float(self.g.uniform(-15.0, 15.0))
        if not self.high:
            return tempo, TECHNIQUE["facing"] + turn, None
        throws = self.spec.get("throws") or []
        entry = throws[int(self.g.integers(len(throws)))]
        return tempo, -entry["heading"] + turn, entry
