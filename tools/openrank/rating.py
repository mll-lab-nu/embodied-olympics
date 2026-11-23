"""Bradley-Terry ratings of one board, with intervals.

Model (the convention of the published Episodic ratings): P(i beats j) = s_i / (s_i + s_j); a draw counts half a win
to each side; every entrant gets a prior of half a win and half a loss against a virtual mean entrant of strength 1,
so a perfect record still has a finite rating. Here the prior is exact: the fit is the unique maximum of the
penalised log-likelihood (Newton's method, strictly concave), with theta_i = log s_i. An implementation that re-centres the
strengths inside its iteration differs from this fit by under 1 Elo; the tests check this fit against the published
values.

Display: Elo = 1000 + 400 log10(s) after centring (geometric mean of the board's strengths = 1, mean entrant = 1000;
+400 Elo = 10:1 odds).

Intervals:
  analytic   the inverse of the penalised observed information (the prior makes it invertible), centred; normal
             95 % interval; P(i above j) = Phi((theta_i - theta_j) / sd(theta_i - theta_j)). No random numbers.
  bootstrap  matches resampled with replacement inside the board, B replicates from numpy's PCG64 with the given
             seed (same seed, same data -> same interval); 2.5 / 97.5 % percentiles of the centred Elo.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .records import Match

K = 400.0 / math.log(10.0)
BASE = 1000.0
PRIOR = 0.5            # half a win and half a loss against the virtual mean entrant
Z95 = 1.959963984540054


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@dataclass
class Fit:
    entrants: list                      # sorted names
    theta: np.ndarray                   # centred log strengths
    cov: np.ndarray                     # covariance of the centred theta (analytic)
    played: dict                        # name -> matches played on this board
    points: dict                        # name -> wins + half draws
    n_matches: int
    prior: float = PRIOR
    boot: dict = field(default_factory=dict)   # name -> [lo, hi] Elo (bootstrap), when computed

    def index(self, name: str) -> int:
        return self.entrants.index(name)

    def elo(self, name: str) -> float:
        return BASE + K * float(self.theta[self.index(name)])

    def sd_elo(self, name: str) -> float:
        i = self.index(name)
        return K * math.sqrt(max(float(self.cov[i, i]), 0.0))

    def interval(self, name: str, how: str = "analytic") -> list:
        if how == "bootstrap":
            return list(self.boot[name])
        e, h = self.elo(name), Z95 * self.sd_elo(name)
        return [e - h, e + h]

    def halfwidth(self, name: str, how: str = "analytic") -> float:
        lo, hi = self.interval(name, how)
        return (hi - lo) / 2.0

    def p_above(self, i: str, j: str) -> float:
        """P(theta_i > theta_j) under the analytic normal approximation."""
        a, b = self.index(i), self.index(j)
        d = float(self.theta[a] - self.theta[b])
        v = float(self.cov[a, a] + self.cov[b, b] - 2 * self.cov[a, b])
        if v <= 0:
            return 0.5 if d == 0 else float(d > 0)
        return phi(d / math.sqrt(v))

    def ratings(self) -> dict:
        return {n: self.elo(n) for n in self.entrants}

    def order(self) -> list:
        """Entrants strongest first (equal ratings: by name)."""
        return sorted(self.entrants, key=lambda n: (-round(self.elo(n), 9), n))

    def rank(self, name: str) -> int:
        """1 + number of entrants with a higher point rating (equal ratings share a rank)."""
        e = round(self.elo(name), 9)
        return 1 + sum(1 for n in self.entrants if round(self.elo(n), 9) > e)

    def rank_range(self, name: str, p_sep: float = 0.975) -> tuple:
        """(best, worst) rank that the data cannot rule out: best = 1 + entrants that are above with P >= p_sep,
        worst = N - entrants that are below with P >= p_sep (LMArena's rule, applied in both directions)."""
        others = [n for n in self.entrants if n != name]
        above = sum(1 for n in others if self.p_above(n, name) >= p_sep)
        below = sum(1 for n in others if self.p_above(name, n) >= p_sep)
        return 1 + above, len(self.entrants) - below

    def table(self, how: str = "analytic", p_sep: float = 0.975) -> list:
        rows = []
        for n in self.order():
            lo, hi = self.interval(n, how) if (how == "analytic" or n in self.boot) else (None, None)
            rows.append({"entrant": n, "elo": round(self.elo(n), 1),
                         "interval": [None if lo is None else round(lo, 1), None if hi is None else round(hi, 1)],
                         "rank": self.rank(n), "rank_range": list(self.rank_range(n, p_sep)),
                         "played": self.played.get(n, 0), "points": self.points.get(n, 0.0)})
        return rows


def _aggregate(matches, names):
    idx = {n: i for i, n in enumerate(names)}
    n = len(names)
    W = np.zeros(n)                     # points (wins + half draws)
    N = np.zeros((n, n))                # games between i and j
    for m in matches:
        i, j = idx[m.a], idx[m.b]
        W[i] += m.score_a
        W[j] += 1.0 - m.score_a
        N[i, j] += 1.0
        N[j, i] += 1.0
    return W, N


def _solve(W, N, prior, tol=1e-12, max_iter=200):
    """Newton on the penalised log-likelihood; returns (theta uncentred, information matrix)."""
    n = len(W)
    th = np.zeros(n)
    for _ in range(max_iter):
        P = 1.0 / (1.0 + np.exp(-(th[:, None] - th[None, :])))          # P[i, j] = P(i beats j)
        p0 = 1.0 / (1.0 + np.exp(-th))                                     # vs the virtual entrant
        grad = W - (N * P).sum(axis=1) + prior - 2 * prior * p0
        Wt = N * P * (1.0 - P)
        H = -Wt                                                            # information matrix (negative Hessian)
        H[np.diag_indices(n)] = Wt.sum(axis=1) + 2 * prior * p0 * (1.0 - p0)
        step = np.linalg.solve(H, grad)
        # damped Newton: the objective is concave, halve the step while it does not improve
        f0 = _loglik(th, W, N, prior)
        t = 1.0
        while t > 1e-8:
            cand = th + t * step
            if _loglik(cand, W, N, prior) >= f0 - 1e-15:
                break
            t *= 0.5
        th = th + t * step
        if np.max(np.abs(t * step)) < tol:
            break
    P = 1.0 / (1.0 + np.exp(-(th[:, None] - th[None, :])))
    p0 = 1.0 / (1.0 + np.exp(-th))
    Wt = N * P * (1.0 - P)
    H = -Wt
    H[np.diag_indices(n)] = Wt.sum(axis=1) + 2 * prior * p0 * (1.0 - p0)
    return th, H


def _loglik(th, W, N, prior):
    """sum_i W_i th_i - sum_{i<j} N_ij log(e^th_i + e^th_j) + the prior's half win and half loss vs theta = 0."""
    iu = np.triu_indices(len(th), 1)
    lse = np.logaddexp(th[:, None], th[None, :])[iu]
    ll = float(W @ th - (N[iu] * lse).sum())
    ll += float(prior * th.sum() - 2 * prior * np.logaddexp(0.0, th).sum())
    return ll


def fit_comparisons(comps: list, entrants: list | None = None, prior: float = PRIOR) -> Fit:
    """Bradley-Terry fit of weighted, fractional comparisons (a, b, s, w): a scored s in [0, 1] against b, and the
    comparison carries the information of w matches (the Continual board: one series = one comparison). With s in
    {0, 0.5, 1} and w = 1 this is `fit`."""
    names = sorted(set(entrants or []) | {x for c in comps for x in (c[0], c[1])})
    if not names:
        return Fit([], np.zeros(0), np.zeros((0, 0)), {}, {}, 0, prior)
    idx = {n: i for i, n in enumerate(names)}
    n = len(names)
    W = np.zeros(n)
    N = np.zeros((n, n))
    played = {nm: 0 for nm in names}
    for a, b, s, w in comps:
        if not 0.0 <= s <= 1.0 or w <= 0:
            raise ValueError(f"comparison {a} v {b}: score {s} must be in [0, 1] and weight {w} positive")
        i, j = idx[a], idx[b]
        W[i] += w * s
        W[j] += w * (1.0 - s)
        N[i, j] += w
        N[j, i] += w
        played[a] += 1
        played[b] += 1
    th, H = _solve(W, N, prior)
    cov_raw = np.linalg.inv(H)
    C = np.eye(n) - np.ones((n, n)) / n if n > 1 else np.eye(1)
    return Fit(names, C @ th, C @ cov_raw @ C.T, played, {nm: float(W[i]) for i, nm in enumerate(names)},
               len(comps), prior)


def rate_vs_fixed(results: list, center: float, prior: float = PRIOR, tol: float = 1e-12) -> tuple:
    """One entrant rated against opponents whose ratings are held fixed (Elo): results = [(opponent_elo, s, w)].
    The prior is half a win and half a loss against a virtual opponent at `center`. Returns (elo, sd_elo).
    A strictly concave one-dimensional problem: Newton's method from `center`."""
    x = 0.0                                           # natural units, relative to the centre
    pts = [((r - center) / K, s, w) for r, s, w in results]
    for _ in range(200):
        g = prior - 2 * prior / (1 + np.exp(-x))
        h = 2 * prior * (1 / (1 + np.exp(-x))) * (1 - 1 / (1 + np.exp(-x)))
        for o, s, w in pts:
            p = 1.0 / (1.0 + np.exp(-(x - o)))
            g += w * (s - p)
            h += w * p * (1 - p)
        step = g / h
        x += float(np.clip(step, -3.0, 3.0))
        if abs(step) < tol:
            break
    h = 2 * prior * (1 / (1 + np.exp(-x))) * (1 - 1 / (1 + np.exp(-x)))
    for o, s, w in pts:
        p = 1.0 / (1.0 + np.exp(-(x - o)))
        h += w * p * (1 - p)
    return center + K * x, K / float(np.sqrt(h))


def fit(matches: list, entrants: list | None = None, prior: float = PRIOR) -> Fit:
    """Bradley-Terry fit of one board's matches. `entrants`: names to include even without a match (they sit at the
    prior: Elo of the mean entrant, a wide interval); default = everyone who played."""
    names = sorted(set(entrants or []) | {e for m in matches for e in (m.a, m.b)})
    if not names:
        return Fit([], np.zeros(0), np.zeros((0, 0)), {}, {}, 0, prior)
    W, N = _aggregate(matches, names)
    th, H = _solve(W, N, prior)
    cov_raw = np.linalg.inv(H)
    n = len(names)
    # centre (geometric mean of the strengths = 1); a lone entrant keeps the prior's anchor
    C = np.eye(n) - np.ones((n, n)) / n if n > 1 else np.eye(1)
    th_c = C @ th
    cov = C @ cov_raw @ C.T
    played = {nm: int(N[i].sum()) for i, nm in enumerate(names)}
    points = {nm: float(W[i]) for i, nm in enumerate(names)}
    return Fit(names, th_c, cov, played, points, len(matches), prior)


def bootstrap(matches: list, seed: int, reps: int = 1000, entrants: list | None = None, prior: float = PRIOR,
              base: Fit | None = None) -> Fit:
    """The fit with percentile bootstrap intervals (matches resampled with replacement inside the board)."""
    f = base or fit(matches, entrants, prior)
    rng = np.random.default_rng(seed)
    names = f.entrants
    draws = np.zeros((reps, len(names)))
    ms = list(matches)
    for r in range(reps):
        sample = [ms[k] for k in rng.integers(0, len(ms), len(ms))] if ms else []
        W, N = _aggregate(sample, names)
        th, _ = _solve(W, N, prior)
        draws[r] = th - th.mean() if len(names) > 1 else th
    lo = np.percentile(draws, 2.5, axis=0)   # linear interpolation (numpy default)
    hi = np.percentile(draws, 97.5, axis=0)
    f.boot = {n: [BASE + K * float(lo[i]), BASE + K * float(hi[i])] for i, n in enumerate(names)}
    return f


def predict(fit_: Fit, i: str, j: str) -> float:
    """Model probability that i beats j."""
    d = (fit_.elo(i) - fit_.elo(j)) / K
    return 1.0 / (1.0 + math.exp(-d))


# ------------------------------------------------------------------------------------------------ solo boards
def solo_table(solos: list, round_: int = 1, higher_is_better: bool = True) -> list:
    """A one-entrant event ranked by its score in the given round (Episodic: round 1, the fresh-workspace round).
    Equal scores share a rank. Each entrant needs one round, so a new entrant is placed after a single run."""
    rows = [s for s in solos if s.round == round_]
    seen = {}
    for s in rows:
        if s.entrant in seen:
            raise ValueError(f"two round-{round_} results for {s.entrant} on {s.board}")
        seen[s.entrant] = s.score
    sign = -1.0 if higher_is_better else 1.0
    order = sorted(seen, key=lambda e: (sign * seen[e], e))
    return [{"entrant": e, "score": seen[e], "rank": 1 + sum(1 for o in seen if sign * seen[o] < sign * seen[e]),
             "status": "established"} for e in order]
