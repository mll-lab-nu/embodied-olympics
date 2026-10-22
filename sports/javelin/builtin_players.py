"""javelin's built-in players (same action interface as a model's program; core/client.py plays them over HTTP).

  Reference  /spec and its own body only: on its trial it sends its stance, then its own standing technique as plans
             of PART rows with their joint speeds (a request stays under the server's 64 KiB; a plan with the rows
             still to come before it, under 300), the first one LEAD steps ahead and each one at the control step
             where the one before ends (k0: they join exactly, whenever they arrive) (TECHNIQUE, key
             poses found offline for this robot by sports/_kit_offline/throwing/optimize.py; the same as techniques.json "standing"),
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
TECHNIQUE = {"times": [0.8935, 1.2259, 1.4193, 1.7839, 2.9212], "release_s": 1.3604, "x": -1.631, "y": 0.0,
             "facing": -14.602, "keys": [
        [0.0032, 0.0755, 0.133, 0.3102, -0.3048, -0.0517, -0.0812, 0.083, 0.1271, 0.3817, -0.2919, -0.0481, -2.198,
         0.2055, 0.2252, -0.5886, 1.9956, 0.4009, 1.2984, 0, 0, 0, 1.9972, -0.8674, -0.434, 0.2647,
         1.1099, 0.4379, -0.5147],
        [-0.4301, -0.3286, -0.2661, 1.1816, -0.6856, 0.1135, -0.2236, -0.3002, -0.3115, 1.0995, -0.7998, 0.1477, -0.9683,
         0.2405, 0.3645, 1.335, 0.5882, 0.087, 0.9526, 0, 0, 0, 0.7202, -0.1984, -0.1843, 1.2538,
         -0.1731, -2.1055, -0.0033],
        [-0.2315, -0.1416, -0.0315, 0.6376, -0.4015, 0.1271, -0.2138, -0.142, -0.0336, 0.6307, -0.4122, 0.1281, 2.5682,
         -0.5152, -0.2529, 1.2431, 0.166, 1.2984, 0.6013, 0, 0, 0, 0.8078, -2.7368, -0.3234, 0.2246,
         1.4566, 0.1479, -0.3954],
        [-0.374, -0.2767, -0.3917, 0.8623, -0.4293, 0.013, -0.1521, -0.2231, -0.4268, 0.7961, -0.5816, 0.0545, 2.1548,
         0.1259, 0.0998, 0.1244, 0.7672, 0.2091, 1.8741, 0, 0, 0, 0.0775, -1.099, -1.3625, -0.9424,
         1.259, 0.1638, 1.5818],
        [0.1201, -0.027, -0.0978, -0.1699, 0.0522, 0.0215, 0.1279, -0.028, -0.098, -0.1096, -0.0158, 0.0233, -0.6321,
         -0.0947, -0.3344, -0.2671, 0.5065, 0.1519, 1.8987, 0, 0, 0, 0.0768, -0.5606, -0.2932, 0.46,
         0.0753, 0.0202, -0.7258]]}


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
