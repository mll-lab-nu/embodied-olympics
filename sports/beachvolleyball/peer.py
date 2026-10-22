"""The peer levels' sight (scripted.py levels 1-3: information-equivalent to a player's): no image is drawn; the
level gets the ball's true position plus noise whose statistics were fitted to the camera reference's measured
perception, at the camera reference's look rate, as late as a player's frames, and filters it with its own
least-squares fit of the ball's flight (the camera reference's Tracker, on points instead of rays) in its own reading
of the wind (the windsocks', then the ball's flights'); it is never told the wind or where the other side's robots
are. Precedent: sports/tabletennis/sim/opponent.py (truth plus Gaussian noise per axis, no camera).

The noise model (sport.toml [formats.single] peer_text; fitted by fit_eyes.py on screen/settle.py log=1: the camera
reference's estimate at every look of 240 legal services into its half, 50 Hz, any wind up to 5 m/s): each look a
point p + N(0, sigma) per axis, sigma = scale * C[axis] * (d / 10 m) ** Q[axis], d the ball's distance to the end
camera behind the level's half; a look is missed with the probability 1 - SEEN(t), t the time since the ball was last
touched (the reference's share of looks that saw it); the windsocks read with an error N(0, scale * SOCK) per axis."""
from __future__ import annotations

import math

import numpy as np

from court import HALF_L

C = np.array([0.03, 0.01, 0.03])                       # m at 10 m from the end camera: x (along the court), y, z
Q = np.array([2.0, 1.0, 1.0])                          # how sigma grows with the distance
SEEN = ((0.8, 1.0), (1.0, 0.92), (1.7, 0.81), (math.inf, 0.96))   # (up to t s since the last touch, share seen)
SOCK = np.array([0.15, 0.25])                          # m/s: the windsocks' reading error per axis (x, y)
EVERY = 2                                              # control steps between looks (50 Hz)
END = (HALF_L + 5.5, 7.0)                              # the end camera behind a half (plugin END: back, up)
RESET, RECENT, WINDOW, SPAN = 0.4, 0.7, 1.5, 0.6       # m off its flight: a new one (a touch); s fit; s kept; s of a
                                                       # flight that measures the wind (the reference's Tracker)
G = np.array([0.0, 0.0, -9.81])


def seen(t: float) -> float:
    return next(s for upto, s in SEEN if t <= upto)


def sigma(scale: float, d: float) -> np.ndarray:
    return scale * C * (max(d, 1.0) / 10.0) ** Q


def fit(flight, obs, t_end: float):
    """The least-squares flight through obs [(t, point, sigma)] (each axis weighted by 1 / sigma; the drag's bend of
    the last fit's path, until its speed settles: the reference's Tracker.solve on points): its path from the first
    look's time to t_end ([(s from then, position, velocity)]), or None (fewer than 3 looks or 0.06 s)."""
    if len(obs) < 3 or obs[-1][0] - obs[0][0] < 0.06:
        return None
    t0 = obs[0][0]
    T = np.array([o[0] - t0 for o in obs])
    P, W = np.array([o[1] for o in obs]), 1.0 / np.array([o[2] for o in obs])
    path = None
    for _ in range(6):
        if path is None:
            B = 0.5 * G * T[:, None] ** 2
        else:
            k = np.minimum(np.round(T / 0.01).astype(int), len(path) - 1)
            B = np.array([path[j][1] for j in k]) - path[0][1] - path[0][2] * T[:, None]
        sol = [np.linalg.lstsq(np.c_[W[:, a], W[:, a] * T], W[:, a] * (P[:, a] - B[:, a]), rcond=None)[0]
               for a in range(3)]
        p0, v0 = np.array([s[0] for s in sol]), np.array([s[1] for s in sol])
        settled = path is not None and np.linalg.norm(v0 - path[0][2]) < 0.01
        path = flight.path(p0, v0, t_max=max(t_end - t0, 0.0) + 1e-9, floor=-1e9)
        if settled:
            break
    return path


class Eyes:
    """A level's sight of the ball: looks (look: the world's thread, every EVERY control steps) into flights (a look
    RESET off the last ones' parabola starts a new one: a touch), each look usable `latency` steps later (state)."""

    def __init__(self, flight, scale: float, rng, wind, latency: int):
        self.flight, self.scale, self.g, self.latency = flight, float(scale), rng, int(latency)
        self.obs: list = []                             # (t, point, sigma, flight number)
        self.n = 0                                      # the flight under way
        self.winds = [np.asarray(wind, float)[:2] + self.g.normal(0.0, 1.0, 2) * self.scale * SOCK]   # windsocks
        self.flight.wind = np.r_[self.winds[0], 0.0]

    def look(self, t: float, p, h: int, since: float):
        """A look at the ball truly at p (the level defends half h), `since` s after its last touch."""
        if self.g.random() > seen(since):
            return
        s = sigma(self.scale, math.dist(p, (h * END[0], 0.0, END[1])))
        q = np.asarray(p, float) + self.g.normal(0.0, 1.0, 3) * s
        cur = [o for o in self.obs if o[3] == self.n][-8:]
        if len(cur) >= 3:                               # off the parabola through the last looks: a new flight
            T = np.array([o[0] for o in cur]) - t
            A = np.c_[np.ones(len(T)), T]
            guess = [np.linalg.lstsq(A, np.array([o[1][a] - 0.5 * G[a] * dt * dt for o, dt in zip(cur, T)]),
                                     rcond=None)[0][0] for a in range(3)]
            if np.linalg.norm(q - guess) > RESET + 4.0 * float(np.max(s)):
                self.wind_of([o for o in self.obs if o[3] == self.n])
                self.n += 1
        self.obs = [o for o in self.obs if t - o[0] < WINDOW] + [(t, q, s, self.n)]

    def wind_of(self, obs):
        """A finished flight seen SPAN s or more: the wind it measured (its least-squares flight with the wind free,
        Gauss-Newton on the position, velocity and wind), averaged into the level's reading."""
        if len(obs) < 10 or obs[-1][0] - obs[0][0] < SPAN:
            return
        f = object.__new__(type(self.flight))
        f.__dict__.update(self.flight.__dict__)
        t0, T = obs[0][0], np.array([o[0] - obs[0][0] for o in obs])
        P, W = np.array([o[1] for o in obs]), 1.0 / np.array([o[2] for o in obs])
        path = fit(self.flight, obs, obs[-1][0])
        if path is None:
            return
        x = np.r_[path[0][1], path[0][2], self.flight.wind[:2]]

        def res(x):
            f.wind = np.r_[x[6:8], 0.0]
            pa = f.path(x[:3], x[3:6], t_max=T[-1] + 1e-9, floor=-1e9)
            k = np.minimum(np.round(T / 0.01).astype(int), len(pa) - 1)
            return ((np.array([pa[j][1] for j in k]) - P) * W).ravel()
        for _ in range(3):
            r = res(x)
            J = np.stack([(res(x + e) - r) / 1e-4 for e in np.eye(8) * 1e-4], 1)
            x = x + np.linalg.lstsq(J, -r, rcond=None)[0]
        if np.all(np.isfinite(x)) and np.linalg.norm(x[6:8]) < 8.0:
            self.winds.append(x[6:8])
            self.flight.wind = np.r_[np.mean(self.winds, axis=0), 0.0]

    def state(self, now: float):
        """(position, velocity) of the ball now by the fit of the flight's looks usable now (the latency), or None."""
        ok = [o for o in self.obs if o[0] <= now - self.latency * 0.01 + 1e-9]
        if not ok:
            return None
        cur = [o for o in ok if o[3] == ok[-1][3] and o[0] >= ok[-1][0] - RECENT]
        path = fit(self.flight, cur, now)
        return None if path is None else (path[-1][1].copy(), path[-1][2].copy())
