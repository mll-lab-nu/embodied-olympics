"""racing_full circuits: seeded full-size road circuits of our own (not digitised real tracks; no track-database licence).

A circuit is a list of pieces (straights and constant-radius arcs joined by clothoid ramps), integrated from its
curvature profile kappa(s). The seed perturbs a template in the style of Yas Marina North (about 3 km, the A2RL
2025 circuit): straight lengths x U(0.8, 1.2), arc radii x U(0.85, 1.2), arc angles x U(0.9, 1.1); closure scales the
arc angles so the heading turns 2*pi, then solves two straights so the loop closes. A circuit is kept only if every
straight stays >= 60 m and no two parts of the lap come closer than the barriers allow (sub-seeds are tried in order).
Geometry: 14 m of asphalt between white lines, 1.2 m red/white kerbs, 12 m of run-off, a barrier. Counter-clockwise.

Raceline: a minimum-curvature line (numpy only, it runs in the simulator image): least squares on the lateral offset
of points 4 m apart, re-weighted by the point spacing (the plain problem favours the inside), with the bounds held by
a small active set.
"""
from __future__ import annotations

import functools
import math

import numpy as np

DS = 2.0                       # centre-line sampling [m]
WIDTH = 14.0                   # asphalt between the white lines [m] (FIA: 12 m minimum)
KERB = 1.2                     # kerb outside the white line [m]
RUNOFF = 12.0                  # run-off between the kerb and the barrier [m]
BARRIER = WIDTH / 2 + KERB + RUNOFF          # lateral offset of the barrier face from the centre line [m]

# (kind, length [m] | angle [deg], radius [m]); CLOSE: the two straights solved for closure
TEMPLATE = [
    ('S', 300, None),          # 0  the start / finish line at s = 0
    ('L', 90, 45),             # T1
    ('S', 180, None),          # 2  (closure)
    ('R', 45, 130),            # T2
    ('L', 45, 130),            # T3
    ('S', 140, None),
    ('L', 90, 40),             # T4
    ('S', 550, None),          # 7  back straight (closure)
    ('L', 120, 30),            # T5
    ('S', 120, None),
    ('R', 60, 70),             # T6
    ('S', 200, None),
    ('L', 90, 60),             # T7
    ('S', 150, None),
    ('L', 30, 200),            # T8 kink onto the main straight
    ('S', 250, None),
]
CLOSE = (2, 7)
RAMP = 40.0


def _profile(pieces):
    return [(float(a), 0.0) if kind == 'S' else (math.radians(a) * r, (1.0 if kind == 'L' else -1.0) / r)
            for kind, a, r in pieces]


def _integrate(prof, ds=DS):
    edges = np.cumsum([0.0] + [L for L, _ in prof])
    total = edges[-1]
    n = int(round(total / ds))
    ds = total / n
    s = np.arange(n) * ds
    k_level = np.array([k for _, k in prof])
    idx = np.clip(np.searchsorted(edges, s, side='right') - 1, 0, len(prof) - 1)
    kap = k_level[idx].copy()
    for j in range(len(prof)):
        half = min(RAMP / 2, prof[j - 1][0] / 2, prof[j][0] / 2)
        d = (s - edges[j] + total / 2) % total - total / 2
        m = np.abs(d) < half
        kap[m] = k_level[j - 1] + (k_level[j] - k_level[j - 1]) * (d[m] + half) / (2 * half)
    psi = np.concatenate([[0.0], np.cumsum(0.5 * (kap[1:] + kap[:-1]) * ds)])
    mid = psi + 0.5 * kap * ds
    x = np.concatenate([[0.0], np.cumsum(np.cos(mid[:-1]) * ds)])
    y = np.concatenate([[0.0], np.cumsum(np.sin(mid[:-1]) * ds)])
    end = np.array([x[-1] + math.cos(mid[-1]) * ds, y[-1] + math.sin(mid[-1]) * ds])
    return s, kap, psi, np.c_[x, y], end, edges


def _close(pieces):
    pieces = [list(p) for p in pieces]
    for _ in range(40):
        prof = _profile(pieces)
        turn = sum(L * k for L, k in prof)
        if abs(turn - 2 * math.pi) > 1e-12:
            for p in pieces:
                if p[0] != 'S': p[1] *= 2 * math.pi / turn
            continue
        s, kap, psi, xy, end, edges = _integrate(prof)
        if np.linalg.norm(end - xy[0]) < 1e-7:
            break
        J = []
        for i in CLOSE:
            h = psi[int(0.5 * (edges[i] + edges[i + 1]) / (edges[-1] / len(s))) % len(s)]
            J.append([math.cos(h), math.sin(h)])
        dL = np.linalg.solve(np.array(J).T, xy[0] - end)
        for i, d in zip(CLOSE, dL):
            pieces[i][1] += d
    return [tuple(p) for p in pieces]


def _ok(tr):
    if min(p[1] for p in tr.pieces if p[0] == 'S') < 60:
        return False
    # parts of the lap more than 120 m apart along the road keep 2 * BARRIER + 2 m between their centre lines
    P = tr.xy[::4]; n = len(P); gap = 120.0 / (4 * tr.ds)
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    i, j = np.indices(D.shape); far = np.minimum(np.abs(i - j), n - np.abs(i - j)) > gap
    return bool(D[far].min() > 2 * BARRIER + 2.0)


@functools.lru_cache(maxsize=16)
def circuit(seed):
    """The circuit of a match seed (deterministic; cached)."""
    for sub in range(500):
        rng = np.random.Generator(np.random.PCG64([int(seed), sub, 0xC12C]))
        pieces = []
        for kind, a, r in TEMPLATE:
            if kind == 'S':
                pieces.append((kind, a * rng.uniform(0.8, 1.2), None))
            else:
                pieces.append((kind, a * rng.uniform(0.9, 1.1), r * rng.uniform(0.85, 1.2)))
        try:
            pieces = _close(pieces)
        except np.linalg.LinAlgError:
            continue
        s, kap, psi, xy, end, edges = _integrate(_profile(pieces))
        tr = Track(s, kap, psi, xy, pieces, edges, seed, sub)
        if np.linalg.norm(end - xy[0]) < 1e-3 and _ok(tr):
            return tr
    raise RuntimeError(f'no valid circuit for seed {seed}')


class Track:
    def __init__(self, s, kap, psi, xy, pieces, piece_edges, seed=0, sub=0):
        self.s, self.kappa, self.psi, self.xy = s, kap, psi, xy
        self.pieces, self.piece_edges, self.seed, self.sub = pieces, piece_edges, seed, sub
        self.n = len(s)
        self.length = float(piece_edges[-1])
        self.ds = self.length / self.n
        self.width = WIDTH
        self.normal = np.c_[-np.sin(psi), np.cos(psi)]          # left
        self.tangent = np.c_[np.cos(psi), np.sin(psi)]
        self._rl = None

    def edges(self, off):
        return self.xy + off * self.normal

    def project(self, p, hint=None, window=60):
        """(index, along-track s [m], lateral offset [m], left positive) of a point near the road."""
        p = np.asarray(p, float)[:2]
        if hint is None:
            i = int(np.argmin(np.sum((self.xy - p) ** 2, axis=1)))
        else:
            idx = (hint + np.arange(-window // 3, window)) % self.n
            i = int(idx[np.argmin(np.sum((self.xy[idx] - p) ** 2, axis=1))])
        d = p - self.xy[i]
        return i, (i * self.ds + float(d @ self.tangent[i])) % self.length, float(d @ self.normal[i])

    def corners(self):
        """[(name, s_start, s_end, direction, radius)] of the arcs."""
        out, k = [], 0
        for j, (kind, a, r) in enumerate(self.pieces):
            if kind != 'S':
                k += 1
                out.append((f'T{k}', float(self.piece_edges[j]), float(self.piece_edges[j + 1]), kind, float(r)))
        return out

    def raceline(self, margin=1.8):
        """The minimum-curvature line (a Path, 2 m spacing) within the white lines less `margin`."""
        if self._rl is None:
            idx = np.arange(0, self.n, 2)
            off = min_curvature_offsets(self.xy[idx], self.normal[idx], WIDTH / 2 - margin)
            self._rl = Path(self.xy[idx] + off[:, None] * self.normal[idx])
        return self._rl

    def summary(self, every=2):
        return dict(length_m=round(self.length, 2), width_m=WIDTH, kerb_m=KERB, runoff_m=RUNOFF, barrier_offset_m=BARRIER,
                    direction='counter-clockwise', start_line='centreline[0], across the road',
                    centreline=[[round(float(x), 3), round(float(y), 3)] for x, y in self.xy[::every]],
                    centreline_spacing_m=round(self.ds * every, 6),
                    corners=[dict(name=n, s_start_m=round(a, 1), s_end_m=round(b, 1), direction=d, radius_m=round(r, 1))
                             for n, a, b, d, r in self.corners()])


def min_curvature_offsets(c, nrm, lim, reweight=4, iters=60, smooth=1e-3):
    """Offsets n (|n| <= lim) of the closed points c + n * nrm that minimise sum |second difference|^2 / spacing^4
    (+ smooth * sum (n_i - n_i+1)^2). Dense normal equations (N ~ 800) with a small active set; numpy only."""
    N = len(c)
    I = np.eye(N)
    Dm = np.roll(I, -1, axis=1) - 2 * I + np.roll(I, 1, axis=1)
    A0 = [Dm * nrm[:, d][None, :] for d in range(2)]
    b0 = [-(Dm @ c[:, d]) for d in range(2)]
    R = I - np.roll(I, 1, axis=1)
    n = np.zeros(N)
    base = np.mean(np.linalg.norm(np.roll(c, -1, 0) - c, axis=1))
    for _ in range(reweight):
        p = c + n[:, None] * nrm
        seg = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1)
        w = (base / (0.5 * (seg + np.roll(seg, 1)))) ** 2
        H = smooth * R.T @ R
        g = np.zeros(N)
        for d in range(2):
            Aw = A0[d] * w[:, None]
            H += Aw.T @ Aw; g += Aw.T @ (w * b0[d])
        fixed = np.zeros(N, bool); val = np.zeros(N); x = np.zeros(N)
        for _ in range(iters):
            free = ~fixed
            x = val.copy()
            x[free] = np.linalg.solve(H[np.ix_(free, free)], g[free] - H[np.ix_(free, fixed)] @ val[fixed])
            viol = free & (np.abs(x) > lim + 1e-9)
            release = fixed & (np.sign(val) * (H @ x - g) > 0)
            if not viol.any() and not release.any():
                break
            fixed[viol] = True; val[viol] = np.sign(x[viol]) * lim
            fixed[release] = False
            val = np.where(fixed, val, x)
        n = np.clip(x, -lim, lim)
    return n


class Path:
    """A closed 2D path resampled by arc length, with heading and curvature (lightly smoothed)."""

    def __init__(self, p, ds=DS):
        seg = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
        sc = np.concatenate([[0], np.cumsum(seg)])
        L = sc[-1]
        n = int(round(L / ds))
        s = np.linspace(0, L, n, endpoint=False)
        pp = np.vstack([p, p[:1]])
        x = np.interp(s, sc, pp[:, 0]); y = np.interp(s, sc, pp[:, 1])
        self.xy = np.c_[x, y]; self.s = s; self.length = L; self.ds = L / n
        dx = (np.roll(x, -1) - np.roll(x, 1)) / (2 * self.ds); dy = (np.roll(y, -1) - np.roll(y, 1)) / (2 * self.ds)
        ddx = (np.roll(x, -1) - 2 * x + np.roll(x, 1)) / self.ds ** 2; ddy = (np.roll(y, -1) - 2 * y + np.roll(y, 1)) / self.ds ** 2
        k = (dx * ddy - dy * ddx) / np.maximum((dx ** 2 + dy ** 2) ** 1.5, 1e-9)
        self.kappa = np.convolve(np.concatenate([k[-2:], k, k[:2]]), np.ones(5) / 5, mode='valid')
        self.psi = np.unwrap(np.arctan2(dy, dx))

    def nearest(self, p, hint=None, window=60):
        if hint is None:
            return int(np.argmin(np.sum((self.xy - p) ** 2, axis=1)))
        idx = (hint + np.arange(-window // 4, window)) % len(self.s)
        return int(idx[np.argmin(np.sum((self.xy[idx] - p) ** 2, axis=1))])
