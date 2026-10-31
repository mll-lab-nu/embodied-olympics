"""The peer levels' sight (scripted.py levels 1-3: information-equivalent to a player's): no image is drawn; the
level gets the ball's true position plus noise whose statistics were fitted to the camera reference's measured
perception, at the camera reference's look rate, as late as a player's frames, and filters it with its own
least-squares fit of the ball's flight (the camera reference's Tracker, on points instead of rays) in its own reading
of the wind (the windsocks', then the ball's flights'); it is never told the wind or where the other side's robots
are. A touch of the ball starts a new flight (its reading: none until the new flight's looks come, as a player's
tracker sees the path break); a level plays a flight only once its reading is steady (scripted.STEADY, the camera
reference's). Precedent: sports/tabletennis/sim/opponent.py (truth plus Gaussian noise per axis, no camera).

The noise model (sport.toml [formats.single] peer_text; fitted by fit_eyes.py on screen/settle.py log=1: the camera
reference's estimate at every look of 240 legal services into its half, 50 Hz, any wind up to 5 m/s): each look a
point p + N(0, sigma) per axis, sigma = scale * C[axis] * (d / 10 m) ** Q[axis], d the ball's distance to the end
camera behind the level's half; a look is missed with the probability 1 - SEEN(t), t the time since the ball was last
touched (the reference's share of looks that saw it); a share scale * OUT of the looks off by N(0, OUT_M) more (its
misdetections); the windsocks read with an error N(0, scale * SOCK) per axis. Fitted (a grid of C x OUT, Q fixed;
score: the squared log-ratios of the two curves per span of 0.2-0.4 s after the hit, the landing's median weighted 3):
C = (0.010, 0.004, 0.022) m, Q = (2, 1, 1), OUT = 0.02; the reference vs the model, its estimate's median error x / z
(cm) and its landing prediction's median / p90 (m) at 0-0.2 s 0.9 / 2.2, 0.33 / 1.36 vs 1.6 / 1.9, 0.49 / 1.35; at
0.4-0.6 s 1.5 / 0.6, 0.15 / 0.99 vs 0.8 / 1.1, 0.12 / 0.61; at 1.0-1.3 s 0.9 / 1.5, 0.13 / 0.40 vs 0.6 / 0.9,
0.07 / 0.43; at 1.3-1.7 s 0.4 / 1.8, 0.04 / 0.37 vs 0.5 / 0.8, 0.04 / 0.29 (the reference's tails come from its
misdetections and occlusions: a Gaussian model with OUT matches them only roughly)."""
from __future__ import annotations

import math

import numpy as np

C = np.array([0.010, 0.004, 0.022])                    # m at 10 m from the end camera: x (along the court), y, z
Q = np.array([2.0, 1.0, 1.0])                          # how sigma grows with the distance
SEEN = ((0.8, 0.9), (1.0, 0.9), (1.7, 0.72), (math.inf, 0.85))    # (up to t s since the last touch, share seen)
OUT, OUT_M = 0.02, 0.5                                 # a look's share that is a gross error (a misdetection), its sd
                                                       # per axis (m): the reference's estimate is off by > 0.1 m in 3-5 %
                                                       # of its looks (median 0.4-0.6 m)
SOCK = np.array([0.10, 0.13])                          # m/s: the windsocks' reading error per axis (x, y)
EVERY = 2                                              # control steps between looks (50 Hz)
END = (6.0 + 5.5, 7.0)                                 # the end camera behind a half before revision 16 (back, up:
                                                       # 5.5 m behind the 12 m court's end line; the sight model's
                                                       # fit and task 27's levels were measured from there)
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
        path = flight.path(p0, v0, t_max=max(round((t_end - t0) / 0.01) * 0.01 - 0.005, 0.0), floor=-1e9)
        if settled:
            break
    return path


class Eyes:
    """A level's sight of the ball: looks (look: the world's thread, every EVERY control steps) into flights (a look
    RESET off the last ones' parabola starts a new one: a touch), each look usable `latency` steps later (state); the
    flights seen SPAN s or more kept for the wind (done: the level measures it in its plays, wind)."""

    def __init__(self, scale: float, rng, latency: int):
        self.scale, self.g, self.latency = float(scale), rng, int(latency)
        self.obs: list = []                             # (t, point, sigma, flight number)
        self.n = 0                                      # the flight under way
        self.done: list = []                            # (flight number, its looks): the last 4 finished flights
        self.touch = None                               # when the ball was last touched (as of the last look)

    def socks(self, wind) -> np.ndarray:
        """The windsocks read (x, y)."""
        return np.asarray(wind, float)[:2] + self.g.normal(0.0, 1.0, 2) * self.scale * SOCK

    def look(self, t: float, p, h: int, since: float):
        """A look at the ball truly at p (the level defends half h), `since` s after its last touch (a touch since the
        last look: a new flight, as a player's tracker sees the ball's path break; else a look off the last ones'
        parabola starts one, a net's touch)."""
        if self.touch is not None and t - since > self.touch + 1e-6:
            self.next_flight()
        self.touch = t - since
        if self.g.random() > seen(since):
            return
        s = sigma(self.scale, math.dist(p, (h * END[0], 0.0, END[1])))
        q = np.asarray(p, float) + self.g.normal(0.0, 1.0, 3) * s
        if self.g.random() < OUT * self.scale:          # (a misdetection)
            q = q + self.g.normal(0.0, OUT_M, 3)
        cur = [o for o in self.obs if o[3] == self.n][-8:]
        if len(cur) >= 3:                               # off the parabola through the last looks: a new flight
            T = np.array([o[0] for o in cur]) - t
            A = np.c_[np.ones(len(T)), T]
            guess = [np.linalg.lstsq(A, np.array([o[1][a] - 0.5 * G[a] * dt * dt for o, dt in zip(cur, T)]),
                                     rcond=None)[0][0] for a in range(3)]
            if np.linalg.norm(q - guess) > RESET + 4.0 * float(np.max(s)):
                self.next_flight()
        self.obs = [o for o in self.obs if t - o[0] < WINDOW] + [(t, q, s, self.n)]

    def next_flight(self):
        """A new flight; the last one kept for the wind if seen SPAN s or more."""
        old = [o for o in self.obs if o[3] == self.n]
        if len(old) >= 10 and old[-1][0] - old[0][0] >= SPAN:
            self.done = (self.done + [(self.n, old)])[-4:]
        self.n += 1

    def state(self, flight, now: float, steady=None):
        """(position, velocity) of the ball now by the fit (in `flight`, the level's model) of the flight's looks
        usable now (the latency), or None (steady: (looks, s) the flight has been seen at least, else None too). The
        flight is the one under way (a touch since its last usable look: none until the new one's looks come)."""
        ok = [o for o in self.obs if o[0] <= now - self.latency * 0.01 + 1e-9 and o[3] == self.n]
        if not ok:
            return None
        cur = [o for o in ok if o[0] >= ok[-1][0] - RECENT]
        if steady and (len(cur) < steady[0] or cur[-1][0] - cur[0][0] < steady[1]):
            return None
        path = fit(flight, cur, now)
        return None if path is None else (path[-1][1].copy(), path[-1][2].copy())


def wind(flight, obs):
    """The wind (x, y) a flight's looks measured: its least-squares flight with the wind free (Gauss-Newton on the
    position, velocity and wind from the fit in `flight`'s wind), or None."""
    path = fit(flight, obs, obs[-1][0])
    if path is None:
        return None
    f = object.__new__(type(flight))
    f.__dict__.update(flight.__dict__)
    T = np.array([o[0] - obs[0][0] for o in obs])
    P, W = np.array([o[1] for o in obs]), 1.0 / np.array([o[2] for o in obs])
    x = np.r_[path[0][1], path[0][2], flight.wind[:2]]

    def res(x):
        f.wind = np.r_[x[6:8], 0.0]
        pa = f.path(x[:3], x[3:6], t_max=T[-1] - 0.005, floor=-1e9)
        k = np.minimum(np.round(T / 0.01).astype(int), len(pa) - 1)
        return ((np.array([pa[j][1] for j in k]) - P) * W).ravel()
    for _ in range(3):
        r = res(x)
        J = np.stack([(res(x + e) - r) / 1e-4 for e in np.eye(8) * 1e-4], 1)
        x = x + np.linalg.lstsq(J, -r, rcond=None)[0]
    return x[6:8] if np.all(np.isfinite(x)) and np.linalg.norm(x[6:8]) < 8.0 else None
