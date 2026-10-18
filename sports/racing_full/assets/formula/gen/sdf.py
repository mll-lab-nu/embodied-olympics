"""Small signed-distance-field toolkit for procedural 1:10 car bodies (numpy only).

Coordinates: metres, x forward, y left, z up, z = 0 is the road (the generator converts to the chassis frame at export).
SDF convention: negative inside.
"""
import numpy as np
from scipy.ndimage import map_coordinates


def catmull(points, n=8, closed=True):
    """Centripetal-free uniform Catmull-Rom through `points` (repeat a point to get a sharp corner)."""
    P = np.asarray(points, float)
    m = len(P)
    out = []
    rng = range(m) if closed else range(m - 1)
    for i in rng:
        p0 = P[(i - 1) % m] if closed or i > 0 else P[i]
        p1 = P[i]; p2 = P[(i + 1) % m]
        p3 = P[(i + 2) % m] if closed or i + 2 < m else P[(i + 1) % m]
        if np.allclose(p1, p2):
            continue
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed:
        out.append(P[-1])
    return np.array(out)


def sdpoly(px, py, V):
    """Signed distance of points (px, py) (any equal shapes) to the closed polygon V (N, 2)."""
    V = np.asarray(V, float)
    d = (px - V[0, 0]) ** 2 + (py - V[0, 1]) ** 2
    s = np.ones_like(px)
    j = len(V) - 1
    for i in range(len(V)):
        ex, ey = V[j, 0] - V[i, 0], V[j, 1] - V[i, 1]
        wx, wy = px - V[i, 0], py - V[i, 1]
        h = np.clip((wx * ex + wy * ey) / max(ex * ex + ey * ey, 1e-18), 0, 1)
        bx, by = wx - ex * h, wy - ey * h
        d = np.minimum(d, bx * bx + by * by)
        c1 = py >= V[i, 1]; c2 = py < V[j, 1]; c3 = ex * wy > ey * wx
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s = np.where(flip, -s, s)
        j = i
    return s * np.sqrt(d)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


class Grid:
    def __init__(self, lo, hi, step):
        self.lo = np.array(lo, float); self.step = step
        self.n = np.ceil((np.array(hi) - self.lo) / step).astype(int) + 1
        self.x = (self.lo[0] + step * np.arange(self.n[0])).astype(np.float32)
        self.y = (self.lo[1] + step * np.arange(self.n[1])).astype(np.float32)
        self.z = (self.lo[2] + step * np.arange(self.n[2])).astype(np.float32)
        self.X = self.x[:, None, None]; self.Y = self.y[None, :, None]; self.Z = self.z[None, None, :]

    # 2D sections, broadcast to 3D
    def side(self, poly):         # profile in the x-z plane (extruded along y)
        X, Z = np.meshgrid(self.x, self.z, indexing='ij')
        return sdpoly(X, Z, poly).astype(np.float32)[:, None, :]

    def top(self, poly, mirror=True):   # plan in the x-y plane (extruded along z); poly given for y >= 0 if mirror
        X, Y = np.meshgrid(self.x, self.y, indexing='ij')
        P = np.asarray(poly, float)
        if mirror:
            Y = np.abs(Y)
        return sdpoly(X, Y, P).astype(np.float32)[:, :, None]

    def front(self, poly):        # section in the y-z plane (extruded along x); poly over both signs of y
        Y, Z = np.meshgrid(self.y, self.z, indexing='ij')
        return sdpoly(Y, Z, poly).astype(np.float32)[None, :, :]

    def cyl_y(self, cx, cz, r, ylo=None, yhi=None):
        d = np.sqrt((self.X - cx) ** 2 + (self.Z - cz) ** 2) - r
        d = np.broadcast_to(d, (self.n[0], self.n[1], self.n[2]))
        if ylo is not None:
            d = np.maximum(d, ylo - np.abs(self.Y))
        if yhi is not None:
            d = np.maximum(d, np.abs(self.Y) - yhi)
        return d.astype(np.float32)

    def ellipsoid(self, c, r):
        q = np.sqrt(((self.X - c[0]) / r[0]) ** 2 + ((self.Y - c[1]) / r[1]) ** 2 + ((self.Z - c[2]) / r[2]) ** 2)
        return ((q - 1) * min(r)).astype(np.float32)

    def box(self, lo, hi, rad=0.0):
        c = (np.array(lo) + np.array(hi)) / 2; h = (np.array(hi) - np.array(lo)) / 2 - rad
        qx = np.abs(self.X - c[0]) - h[0]; qy = np.abs(self.Y - c[1]) - h[1]; qz = np.abs(self.Z - c[2]) - h[2]
        out = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2) + \
            np.minimum(np.maximum(np.maximum(qx, qy), qz), 0) - rad
        return out.astype(np.float32)

    def sample(self, vol, pts):
        idx = ((np.asarray(pts) - self.lo) / self.step).T
        return map_coordinates(vol, idx, order=1, mode='nearest')

    def grad(self, vol, pts, h=None):
        h = h or self.step
        g = np.zeros((len(pts), 3))
        for a in range(3):
            e = np.zeros(3); e[a] = h
            g[:, a] = (self.sample(vol, pts + e) - self.sample(vol, pts - e)) / (2 * h)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)

    def project(self, vol, pts, it=6):
        p = np.array(pts, float)
        for _ in range(it):
            p = p - self.sample(vol, p)[:, None] * self.grad(vol, p)
        return p


def mesh_from_sdf(grid, vol, target=None):
    from skimage.measure import marching_cubes
    v, f, _, _ = marching_cubes(vol, 0.0, spacing=(grid.step,) * 3, gradient_direction='descent')
    v = v + grid.lo
    if target and len(f) > target:
        import fast_simplification
        v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), 1 - target / len(f))
    return np.asarray(v, float), np.asarray(f, np.int64)


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def face_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)


# ---- explicit meshes ------------------------------------------------------------------------------------------------
def extrude_y(prof_xz, y0, y1, cap=True):
    """Prism: closed x-z profile (N, 2) extruded from y0 to y1. Flat shaded by duplicated vertices on the caps."""
    P = np.asarray(prof_xz, float); n = len(P)
    V = [(p[0], y, p[1]) for y in (y0, y1) for p in P]
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i)]
    V = np.array(V)
    if cap:
        base = len(V)
        c0 = np.array([P[:, 0].mean(), y0, P[:, 1].mean()]); c1 = np.array([P[:, 0].mean(), y1, P[:, 1].mean()])
        V = np.vstack([V, V[:n], V[n:], [c0], [c1]])
        a0, a1, ic0, ic1 = base, base + n, base + 2 * n, base + 2 * n + 1
        for i in range(n):
            j = (i + 1) % n
            F += [(ic0, a0 + j, a0 + i), (ic1, a1 + i, a1 + j)]
    F = np.array(F)
    # orientation: make the side normals point outward (profile may be cw or ccw)
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    if (area > 0) == (y1 > y0):
        F = F[:, ::-1]
    return V, F


def airfoil(chord, thick, n=14, camber=0.04):
    """NACA-like closed profile in local (u along chord 0..1 forward->back, w up), scaled; returns (N, 2) in (dx, dz)
    with dx pointing backwards (negative x)."""
    t = np.linspace(0, np.pi, n)
    u = (1 - np.cos(t)) / 2
    yt = 5 * thick * (0.2969 * np.sqrt(u) - 0.126 * u - 0.3516 * u ** 2 + 0.2843 * u ** 3 - 0.1036 * u ** 4)
    yc = camber * 4 * u * (1 - u)
    up = np.c_[u, yc + yt / 1.0]; lo = np.c_[u, yc - yt / 1.0]
    P = np.vstack([up, lo[::-1][1:-1]])
    return np.c_[-P[:, 0] * chord, P[:, 1] * chord]


def rot2(P, ang):
    c, s = np.cos(ang), np.sin(ang)
    return P @ np.array([[c, s], [-s, c]])


def tube(path, r, n=10, cap=True):
    """Round tube along a polyline (M, 3)."""
    path = np.asarray(path, float); M = len(path)
    T = np.gradient(path, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    ref = np.array([0, 0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    V = []
    for i in range(M):
        a = np.cross(T[i], ref); a /= np.linalg.norm(a); b = np.cross(T[i], a)
        for k in range(n):
            th = 2 * np.pi * k / n
            V.append(path[i] + r * (np.cos(th) * a + np.sin(th) * b))
    F = []
    for i in range(M - 1):
        for k in range(n):
            a0 = i * n + k; a1 = i * n + (k + 1) % n
            F += [(a0, a1, a1 + n), (a0, a1 + n, a0 + n)]
    V = np.array(V)
    if cap:
        c0 = len(V); c1 = c0 + 1
        V = np.vstack([V, path[0], path[-1]])
        for k in range(n):
            F += [(c0, (k + 1) % n, k), (c1, (M - 1) * n + k, (M - 1) * n + (k + 1) % n)]
    return V, np.array(F)


def lathe(prof_ry, n=48):
    """Surface of revolution about the y axis: profile (r, y) open polyline. Returns V, F, (u, v) per vertex."""
    P = np.asarray(prof_ry, float); m = len(P)
    V = []
    for k in range(n):
        th = 2 * np.pi * k / n
        for r, y in P:
            V.append((r * np.cos(th), y, r * np.sin(th)))
    F = []
    for k in range(n):
        k2 = (k + 1) % n
        for i in range(m - 1):
            a, b, c, d = k * m + i, k * m + i + 1, k2 * m + i + 1, k2 * m + i
            F += [(a, b, c), (a, c, d)]
    return np.array(V), np.array(F)


def box_mesh(lo, hi):
    lo = np.array(lo, float); hi = np.array(hi, float)
    V = []; F = []
    for ax in range(3):
        for sgn in (0, 1):
            o = len(V)
            u, w = [a for a in range(3) if a != ax]
            for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                p = lo.copy(); p[ax] = hi[ax] if sgn else lo[ax]
                p[u] = hi[u] if a else lo[u]; p[w] = hi[w] if b else lo[w]
                V.append(p)
            f = [(o, o + 1, o + 2), (o, o + 2, o + 3)]
            n = np.zeros(3); n[ax] = 1 if sgn else -1
            fn = np.cross(V[o + 1] - V[o], V[o + 2] - V[o])
            if fn @ n < 0:
                f = [t[::-1] for t in f]
            F += f
    return np.array(V), np.array(F)


def transform(V, R=None, t=(0, 0, 0)):
    V = np.asarray(V, float)
    if R is not None:
        V = V @ np.asarray(R).T
    return V + np.asarray(t)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def merge(parts):
    V, F, off = [], [], 0
    for v, f in parts:
        V.append(v); F.append(f + off); off += len(v)
    return np.vstack(V), np.vstack(F)
