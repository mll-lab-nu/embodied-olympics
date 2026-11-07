"""The practice partner's eyes (practice_player/partner.py): the ball in its own camera tiles, one ray per camera, and its own
flight estimate. numpy + Pillow only.

  ball       the yellow ball (the venue has no other yellow, /spec scenery): saturated yellow pixels (green close to
             red, little blue), grouped into blobs on a 4-pixel grid; in the fixed sideline tile the pixels lit in most
             frames so far are scenery and are dropped; the roundest large blob near the expected ball wins
  rays       a pinhole ray per tile: the sideline camera from /spec cameras, a head camera from its robot's trunk
             (the observation's pose, /spec head_camera)
  flight     gravity and drag on the ball relative to the wind (/spec ball, air density); the state at the newest
             frame fitted to the rays of the frames since the flight began: a linear least squares without drag, then
             Gauss-Newton with drag; frames that no longer fit (the ball was hit) start a new flight; the wind from the
             flights that fit well and long, averaged, until the windsocks give it
  wind       the windsocks (/spec windsocks: their mouths; sport.toml windsocks: 1.8 m, 5 stripes from the mouth,
             orange and white, drooping by 90 deg x (1 - speed / full)): the heading and droop whose drawn stripes fit
             the orange pixels in the head tiles best; the median of its reads
"""
from __future__ import annotations

import base64
import io
import math

import numpy as np
from PIL import Image

import partner_body as body

G = np.array([0.0, 0.0, -9.81])
DT = 0.01
ANGLE_TOL = 0.012                               # rad: a ray farther than this from the fitted flight does not fit
SOCK_POINTS, SOCK_AGREE = 12, 0.6               # a windsock read: axis points in view at least, its score
MOUTH_PX = 10                                   # px: a sock is read only with its mouth this far inside a tile


def yellow(img: np.ndarray) -> np.ndarray:
    r, g, b = (img[..., i].astype(np.int32) for i in range(3))
    return (r >= 55) & (100 * g >= 66 * r) & (100 * g <= 106 * r) & (100 * b <= 42 * r)


def orange(img: np.ndarray) -> np.ndarray:
    """The windsocks' orange stripes (not the robots' red shirts: less green, more blue)."""
    r, g, b = (img[..., i].astype(np.int32) for i in range(3))
    return (r >= 90) & (100 * g >= 33 * r) & (100 * g <= 58 * r) & (100 * b <= 12 * r)


def blobs(mask: np.ndarray, cell: int = 4) -> list:
    """Connected groups of mask pixels (cells of cell x cell pixels touching): [(pixels, cx, cy, width, height)]."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    cy, cx = ys // cell, xs // cell
    keys = cy * 10000 + cx
    cells, inv = np.unique(keys, return_inverse=True)
    parent = list(range(len(cells)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    index = {int(k): i for i, k in enumerate(cells)}
    for i, k in enumerate(cells):
        y, x = divmod(int(k), 10000)
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
            j = index.get((y + dy) * 10000 + x + dx)
            if j is not None:
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b
    roots = np.array([find(i) for i in range(len(cells))])[inv]
    out = []
    for r in np.unique(roots):
        sel = roots == r
        x, y = xs[sel], ys[sel]
        out.append((int(sel.sum()), float(x.mean()) + 0.5, float(y.mean()) + 0.5, int(x.max() - x.min() + 1),
                    int(y.max() - y.min() + 1)))
    return out


class Camera:
    """A pinhole camera: position, forward, image up, focal length and principal point in pixels."""

    def __init__(self, pos, forward, up, focal, centre):
        f = np.asarray(forward, float)
        self.o, self.f = np.asarray(pos, float), f / np.linalg.norm(f)
        u = np.asarray(up, float)
        u = u - (u @ self.f) * self.f
        self.u = u / np.linalg.norm(u)
        self.r = np.cross(self.f, self.u)
        self.k, self.c = float(focal), np.asarray(centre, float)

    def ray(self, px, py):
        d = self.k * self.f + (px - self.c[0]) * self.r - (py - self.c[1]) * self.u
        return self.o, d / np.linalg.norm(d)

    def pixel(self, X):
        v = np.asarray(X, float) - self.o
        z = v @ self.f
        if z <= 0.05:
            return None
        return self.c[0] + self.k * (v @ self.r) / z, self.c[1] - self.k * (v @ self.u) / z


class Eyes:
    def __init__(self, spec: dict):
        side = next((c for c in spec["cameras"] if c["name"] == "sideline"), None)    # (none: heads only)
        self.side = side and Camera(side["pos"], np.subtract(side["lookat"], side["pos"]), side["up"] if "up" in side
                                    else [0, 0, 1], side["focal_px"], side["principal_point_px"])
        hc = spec["head_camera"]
        self.head = (np.asarray(hc["pos_in_trunk_m"], float), np.asarray(hc["forward_in_trunk"], float),
                     np.asarray(hc["up_in_trunk"], float),
                     0.5 * hc["height"] / math.tan(math.radians(hc["fovy_deg"]) / 2),
                     (hc["width"] / 2, hc["height"] / 2))
        self.lit, self.frames = None, 0          # the sideline tile's yellow counts (scenery)
        self.heads: list = []                     # the last view's head cameras and their tiles
        self.r = spec["ball"]["diameter_m"] / 2

    def head_camera(self, rob):
        tp, tR = body.trunk(rob)
        pos, fwd, up, k, c = self.head
        return Camera(tp + tR @ pos, tR @ fwd, tR @ up, k, c)

    def decode(self, view):
        """This view's image (RGB) or None; self.heads: its head cameras and their tiles [(robot, Camera, tile)]."""
        st, ob = view.get("state") or {}, view.get("observation") or {}
        png = ob.get("image_png_b64")
        self.heads = []
        if not png:
            return None
        img = np.asarray(Image.open(io.BytesIO(base64.b64decode(png))).convert("RGB"))
        for t in ob.get("tiles") or []:
            rob = (st.get("robots") or {}).get(t["camera"][4:]) if t["camera"].startswith("head") else None
            if rob is not None:
                self.heads.append((t["camera"][4:], self.head_camera(rob),
                                   img[t["y"]:t["y"] + t["height"], t["x"]:t["x"] + t["width"]]))
        return img

    def look(self, view, near=None):
        """The rays [(origin, direction, camera)] at the ball in this view's tiles; near: where the ball is expected
        (a blob whose ray passes within 1.5 m of it is preferred)."""
        st, ob = view.get("state") or {}, view.get("observation") or {}
        img = self.decode(view)
        if img is None:
            return []
        out = []
        for t in ob.get("tiles") or []:
            name = t["camera"]
            tile = img[t["y"]:t["y"] + t["height"], t["x"]:t["x"] + t["width"]]
            mask = yellow(tile)
            if name == "sideline":
                cam = self.side
                if self.lit is None or self.lit.shape != mask.shape:
                    self.lit, self.frames = np.zeros(mask.shape, np.int32), 0
                self.lit += mask
                self.frames += 1
                if self.frames >= 8:
                    mask = mask & (self.lit < 0.6 * self.frames)
                least = 2
            else:
                rob = (st.get("robots") or {}).get(name[4:])
                if rob is None:
                    continue
                cam, least = self.head_camera(rob), 3
            best = None
            for n, cx, cy, w, h in blobs(mask):
                if n < least or max(w, h) > 2.5 * min(w, h) + 3:
                    continue
                o, d = cam.ray(cx, cy)
                miss = 0.0
                if near is not None:
                    v = np.asarray(near, float) - o
                    miss = float(np.linalg.norm(v - (v @ d) * d))
                    if miss > 1.5:
                        continue
                key = (miss < 0.5, n)
                if best is None or key > best[0]:
                    best = (key, o, d)
            if best is not None:
                out.append((best[1], best[2], name))
        return out


# ------------------------------------------------------------------------------------------------ the wind
SOCK_LENGTH, STRIPES = 1.8, 5                   # m: a windsock (sport.toml windsocks: orange, white, orange, white,
                                                # orange from its mouth), drooping by 90 deg x (1 - speed / full)


class Socks:
    """The wind read off the windsocks in its head cameras' tiles: of the socks' headings and droops (every 6 and 3
    deg, then every 1.5 and 0.75 deg about the best), the one drawn best from the mouths (/spec windsocks) in each
    camera that sees them: its stripes' axes on orange (the orange stripes) and off it (the white ones), and the
    orange pixels near the mouth inside its drawn outline (each stripe's radius), its mouth in view (MOUTH_PX inside
    the tile's edges); a read counts when SOCK_POINTS axis points or more are in view and the product of the two
    shares is SOCK_AGREE or more."""

    def __init__(self, spec: dict):
        self.mouths = np.asarray(spec.get("windsocks") or [], float).reshape(-1, 3)
        self.full = float(spec.get("windsock_full_speed_m_s") or 10.0)
        n = 5 * STRIPES
        self.at = (np.arange(n) + 0.5) / n * SOCK_LENGTH    # (axis samples along the sock)
        stripe = np.arange(n) // 5
        self.lit = stripe % 2 == 0                          # (the samples on orange stripes)
        self.rad = 0.18 * (1 - 0.45 * (stripe + 0.5) / STRIPES)
        self.reads: list = []

    def _score(self, views, yaw, droop):
        d = np.stack([np.cos(yaw) * np.cos(droop), np.sin(yaw) * np.cos(droop), -np.sin(droop)], 1)
        off = d[:, None, :] * self.at[None, :, None]
        agree, seen, inside, near = (np.zeros(len(yaw)) for _ in range(4))
        for cam, m, ys, xs in views:
            h, w = m.shape
            for M in self.mouths:
                mp = cam.pixel(M)                            # its mouth in view, or it is not read here (a sock cut
                if mp is None or not (MOUTH_PX <= mp[0] < w - MOUTH_PX and MOUTH_PX <= mp[1] < h - MOUTH_PX):
                    continue                                 # off at its mouth leaves its heading in depth open)
                v = M + off - cam.o
                z = v @ cam.f
                zs = np.where(z > 0.5, z, 1.0)
                px = cam.c[0] + cam.k * (v @ cam.r) / zs
                py = cam.c[1] - cam.k * (v @ cam.u) / zs
                ok = (z > 0.5) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
                if ok.sum() < SOCK_POINTS:
                    continue
                hit = np.zeros(ok.shape, bool)
                hit[ok] = m[py[ok].astype(int), px[ok].astype(int)]
                agree += (np.where(self.lit[None, :], hit, ~hit) & ok).sum(1)
                seen += ok.sum(1)
                sel = (np.abs(xs - mp[0]) < 250) & (np.abs(ys - mp[1]) < 250)   # the orange pixels near this mouth
                if sel.sum() < 10:
                    continue
                qx, qy = xs[sel][::max(1, sel.sum() // 120)], ys[sel][::max(1, sel.sum() // 120)]
                dist = np.hypot(px[:, :, None] - qx[None, None, :], py[:, :, None] - qy[None, None, :])
                rpx = cam.k * self.rad[None, :, None] / zs[:, :, None] + 2.0
                inside += (dist <= rpx).any(1).sum(1)
                near += len(qx)
        cover = np.where(near > 0, inside / np.maximum(near, 1), 1.0)
        return np.where(seen > 0, agree / np.maximum(seen, 1), 0.0) * cover, seen

    def read(self, views) -> None:
        """views: [(Camera, orange mask)]; a read (the wind, horizontal) joins self.reads."""
        vs = []
        for cam, mask in views:
            m = mask.copy()                                  # (dilated by 2 px)
            for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1), (0, 2), (0, -2), (1, 2), (1, -2)):
                m |= np.roll(mask, sh, axis=ax)
            ys, xs = np.nonzero(mask)
            vs.append((cam, m, ys.astype(float), xs.astype(float)))
        yaw, droop = (g.ravel() for g in np.meshgrid(np.radians(np.arange(0.0, 360.0, 6.0)),
                                                     np.radians(np.arange(0.0, 90.1, 3.0)), indexing="ij"))
        tops = []
        for step in (None, 1.5, 0.75):
            if step is not None:                             # about the 3 best so far, finer
                Y, D = (g.ravel() for g in np.meshgrid(np.radians(np.arange(-4, 5) * step),
                                                       np.radians(np.arange(-4, 5) * step / 2), indexing="ij"))
                yaw = np.concatenate([y0 + Y for y0, _ in tops])
                droop = np.clip(np.concatenate([d0 + D for _, d0 in tops]), 0.0, math.pi / 2)
            sc, seen = self._score(vs, yaw, droop)
            if seen.max() < SOCK_POINTS:
                return
            sc = np.where(seen >= max(SOCK_POINTS, 0.7 * seen.max()), sc, -1.0)
            order = np.argsort(-sc)[:3]
            tops = [(yaw[i], droop[i]) for i in order]
        i = int(order[0])
        if sc[i] < SOCK_AGREE:
            return
        speed = self.full * (1.0 - droop[i] / (math.pi / 2))
        self.reads.append(np.array([speed * math.cos(yaw[i]), speed * math.sin(yaw[i]), 0.0]))

    def wind(self):
        """The median of the reads, or None."""
        return None if not self.reads else np.median(np.array(self.reads), axis=0)


# ------------------------------------------------------------------------------------------------ the flight
class Flight:
    def __init__(self, spec: dict):
        b = spec["ball"]
        self.r = b["diameter_m"] / 2
        self.k = 0.5 * spec["air_density_kg_m3"] * b["cd"] * math.pi * b["diameter_m"] ** 2 / 4 / b["mass_kg"]
        self.wind = np.zeros(3)
        self.read = False                         # the wind read off the windsocks (Socks), not the flights

    def acc(self, v, wind):
        u = v - wind
        return G - self.k * np.linalg.norm(u, axis=-1, keepdims=True) * u

    def run(self, p, v, T, dt=DT, wind=None):
        """Positions and velocities every dt over T s (T < 0: backwards in time); p, v (and wind) may be stacks
        (..., 3); wind: the flight's own (default: the estimate)."""
        n = int(round(abs(T) / dt))
        h = math.copysign(dt, T)
        w = self.wind if wind is None else wind
        P, V = [np.array(p, float)], [np.array(v, float)]
        p, v = P[0], V[0]
        for _ in range(n):
            vm = v + 0.5 * h * self.acc(v, w)
            p = p + h * vm
            v = v + h * self.acc(vm, w)
            P.append(p)
            V.append(v)
        return np.array(P), np.array(V)

    def path(self, p, v, t_max=3.0, floor=None, wind=None):
        """(times, positions, velocities) from now until the ball's centre falls below floor (default: its radius)."""
        P, V = self.run(p, v, t_max, wind=wind)
        z = P[:, 2]
        end = np.flatnonzero(z < (self.r if floor is None else floor))
        n = int(end[0]) + 1 if len(end) else len(P)
        return np.arange(n) * DT, P[:n], V[:n]


class Track:
    """The ball's flight from rays: frames [(t, [(origin, direction)])] since the flight began."""

    def __init__(self, flight: Flight):
        self.fl = flight
        self.frames: list = []
        self.est = None                           # (t, p, v, wind, rms angle, frames used)
        self.winds: list = []                     # (span s, wind) of flights that measured it
        self.measured = None                      # this flight's best measure of the wind (span s, wind)

    def reset(self):
        self.end_flight()
        self.frames, self.est, self.measured = [], None, None

    def add(self, t, rays):
        if rays:
            self.frames = [f for f in self.frames if f[0] < t - 1e-9] + [(t, [(o, d) for o, d, _ in rays])]
            self.frames = self.frames[-40:]

    def _init(self, frames):
        t0 = frames[-1][0]
        A, b = [], []
        for t, rays in frames:
            tau = t - t0
            for o, d in rays:
                P = np.eye(3) - np.outer(d, d)
                A.append(np.hstack([P, tau * P]))
                b.append(P @ (o - 0.5 * G * tau * tau))
        A, b = np.vstack(A), np.concatenate(b)
        if np.linalg.matrix_rank(A, 1e-6) < 6:
            return None
        return np.r_[np.linalg.lstsq(A, b, rcond=None)[0], self.fl.wind[:2]]

    def _resid(self, th, frames):
        """Angular residuals (rays x 3) of states th (k, 8: position, velocity at the newest frame, wind x, y)."""
        t0 = frames[-1][0]
        span = t0 - frames[0][0]
        wind = np.c_[th[:, 6:8], np.zeros(len(th))]
        P, _ = self.fl.run(th[:, :3], th[:, 3:6], -span - 1e-9, wind=wind)
        out = []
        for t, rays in frames:
            i = min(len(P) - 1, int(round((t0 - t) / DT)))
            for o, d in rays:
                w = P[i] - o
                dist = np.linalg.norm(w, axis=-1, keepdims=True)
                out.append((w - (w @ d)[:, None] * d) / np.maximum(dist, 0.5))
        return np.stack(out, 1).reshape(len(th), -1)

    def _fit(self, frames, th, wind: bool):
        """Gauss-Newton on the state (and the wind, held near the estimate: 2 m/s per 0.004 rad of residual); a
        diverging step is no fit (its overflow is not an error)."""
        with np.errstate(all="ignore"):
            return self._gauss_newton(frames, th, wind)

    def _gauss_newton(self, frames, th, wind: bool):
        k = 8 if wind else 6
        prior = self.fl.wind[:2]
        for _ in range(4):
            eps = np.full(k, 1e-3)
            ths = np.vstack([th, th + np.pad(np.diag(eps), ((0, 0), (0, 8 - k)))])
            R = self._resid(ths, frames)
            if wind:
                reg = (ths[:, 6:8] - prior) * 0.002
                R = np.hstack([R, reg])
            J = (R[1:] - R[0]).T / eps
            if not (np.isfinite(J).all() and np.isfinite(R).all()):
                return th, np.full(sum(len(r) for _, r in frames), np.inf)
            step = np.linalg.lstsq(J, -R[0], rcond=None)[0]
            th = th + np.pad(np.clip(step, -2.0, 2.0), (0, 8 - k))
            if np.abs(th[:6]).max() > 60.0:            # a flight no ball flies: no fit
                return th, np.full(sum(len(r) for _, r in frames), np.inf)
            if np.linalg.norm(step) < 1e-4:
                break
        r = self._resid(th[None], frames)[0].reshape(-1, 3)
        return th, np.linalg.norm(r, axis=1)

    def solve(self, least=4):
        """The flight's state at its newest frame from the frames that still fit it (older ones dropped: the ball was
        hit since); a flight seen 0.6 s or longer measures its wind too. (t, p, v, wind) or None."""
        frames = self.frames
        while len(frames) >= least:
            th = self._init(frames[-least:]) if len(frames) > least else self._init(frames)
            if th is None:
                frames = frames[1:]
                continue
            th, res = self._fit(frames, th, False)
            if len(frames) >= 7 and frames[-1][0] - frames[0][0] >= 0.6:
                th, res = self._fit(frames, th, True)
            n_rays = [len(r) for _, r in frames]
            per = np.split(res, np.cumsum(n_rays)[:-1])
            bad = [i for i, x in enumerate(per) if np.max(x) > ANGLE_TOL]
            if not bad:
                if len(frames) < len(self.frames):
                    self.frames = frames
                wind = np.r_[th[6:8], 0.0]
                self.est = (frames[-1][0], th[:3], th[3:6], wind, float(np.sqrt(np.mean(res ** 2))), len(frames))
                span = frames[-1][0] - frames[0][0]
                if span >= 0.7 and self.est[4] < 0.0035 and (self.measured is None or span > self.measured[0]):
                    self.measured = (span, np.clip(wind, -6.0, 6.0))
                return self.est[:4]
            frames = frames[max(bad) + 1:] if max(bad) < len(frames) - least else frames[1:]
        self.est = None
        return None

    def end_flight(self):
        """A flight fitted well over 0.7 s or longer adds its wind to the estimate (weighted by its span); not once the
        windsocks have given it (Flight.read)."""
        if self.measured is None or self.fl.read:
            return
        self.winds.append(self.measured)
        self.measured = None
        span = sum(s for s, _ in self.winds)
        self.fl.wind = sum(s * w for s, w in self.winds) / span
