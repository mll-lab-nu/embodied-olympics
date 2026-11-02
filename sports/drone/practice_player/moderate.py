"""Drone racing's practice player, a black box (decided 10-21; sport.toml [devworld.practice_player]).

A player program of its own, written for practice only: it is none of the official opponent's levels (opponent_pilot.py, the
match's scripted pilot: the true course and every drone's position) and not the reference player
(builtin_players.py: a mapping pilot with a racing line); it shares no code with either. It runs in its own container
next to a seat's practice service (core/practice_player.py serves it) and flies one drone of a practice world (opponent "practice_player")
through the player's interface only: that drone's observation (the telemetry fields + the FPV PNG, the same
whitelist) and /spec, acts at the high action level (fly: a world-frame velocity and a yaw rate). No simulator
import. Revision 14 (declared, sport.toml [devworld.practice_player] truth_state): a player's telemetry has no position
or velocity since then; this practice player's drone reads its true position, velocity and attitude and the per-gate
calls (plugin.Drone.observe gives them to the practice player's seat only), the course still only from its camera.

  perception  the orange gate frames in the FPV image (bright, red over green over blue; connected components of at
              least 25 pixels), each frame's quadrilateral from its convex hull (the farthest pair of hull points and
              the farthest point on either side of that diagonal), a homography to the frame's outer square
              (1.5 m + 2 x 0.09 m, /spec gates) and its decomposition with /spec's pinhole camera at the image's
              time (the telemetry rolled back over the camera's latency): the frame's centre and its plane's normal;
              the normal's sign from the gate's number tag (readable from the front only: 8 cells, 4 bits and their
              complement) or, failing that, from the circuit's direction (counter-clockwise round the hall's centre)
  map         one entry per gate number: the centre and normal, a weighted mean of its sightings (weight = the frame's
              size in pixels); gate 1 exactly from /spec start; a sighting with no readable number goes to the next
              gate when it is the nearest unmapped frame ahead along the circuit
  shutters    the magenta pixels inside the next gate's frame, mapped onto the gate's plane by the inverse
              homography: the shutter's lateral offset and its motion between two looks; it crosses on the free side
              while the shutter moves away from it, else it waits 4 m before the gate
  flight      a pursuit of two points per gate (3 m before it on its axis, then 2.5 m past its centre on the chosen
              lane) at a speed from the distance to the gate (at most VMAX, 4.5 m/s through the frame, braking
              3.5 m/s^2); facing its velocity, or the next gate while it searches; a search (slow, along the circuit's
              direction, the view sweeping) while the next gate is not mapped; it eases off when the other drone's
              LEDs fill the middle of its view

    Partner(spec, seat, seed=0).act(view) -> a fly body or None     (core/local.py's player interface)

numpy + Pillow only."""
from __future__ import annotations

import base64
import io
import math

import numpy as np
from PIL import Image

VMAX = 6.0                        # m/s: its top speed (a moderate partner; the vehicle reaches ~26 m/s)
V_GATE = 3.5                      # m/s through a frame
A_BRAKE = 3.5                     # m/s^2: its speed profile's braking
PRE_M, POST_M = 3.5, 4.0          # its two points per gate: before it on the axis, past it
HOLD_M = 4.0                      # waiting for a shutter: this far before the gate
LANE_M = 0.4                      # crossing beside a shutter: this far off the centre
SEARCH_V = 2.0                    # m/s while the next gate is not mapped
DURATION = 0.3                    # s: each fly command (it sends one every decision)
CENTRE = np.array([20.0, 0.0])    # /spec gates circuit: round the hall's centre (20, 0), counter-clockwise
MIN_PIX = 25                      # a frame component's least pixel count


# ------------------------------------------------------------------------------------------------ geometry
def quat_rot(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def axis_rot(w, t):
    """The rotation of angular velocity w (rad/s) over t seconds."""
    a = np.asarray(w, float) * t
    th = float(np.linalg.norm(a))
    if th < 1e-9:
        return np.eye(3)
    k = a / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Lens:
    """/spec camera: a pinhole on the drone (body_position, camera_to_body_rotation: the camera's x right, y up and z
    back in body axes), fovy over the image height."""

    def __init__(self, cam):
        self.w, self.h = int(cam["width"]), int(cam["height"])
        self.f = (self.h / 2) / math.tan(math.radians(float(cam["fovy_degrees"])) / 2)
        self.r_bc = np.asarray(cam["camera_to_body_rotation"], float)
        self.mount = np.asarray(cam["body_position"], float)
        self.lat = float(cam.get("latency_s") or 0.0)
        self.pose(np.zeros(3), np.eye(3))

    def pose(self, pos, r_wb):
        self.r_wc = r_wb @ self.r_bc
        self.o = np.asarray(pos, float) + r_wb @ self.mount

    def ray(self, u, v):
        d = self.r_wc @ np.array([(u - self.w / 2) / self.f, -(v - self.h / 2) / self.f, -1.0])
        return d / np.linalg.norm(d)

    def norm_xy(self, u, v):
        return (u - self.w / 2) / self.f, -(v - self.h / 2) / self.f

    def project(self, p):
        c = self.r_wc.T @ (np.asarray(p, float) - self.o)
        if c[2] > -0.05:
            return None
        return self.w / 2 + self.f * c[0] / -c[2], self.h / 2 - self.f * c[1] / -c[2]


# ------------------------------------------------------------------------------------------------ image
def decode(view):
    obs = view.get("observation") or {}
    if not obs.get("image_png_b64"):
        return None
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB"))
    tile = next((t for t in obs.get("tiles") or [] if t.get("camera") == "fpv"), None)
    if tile:
        img = img[tile["y"]:tile["y"] + tile["height"], tile["x"]:tile["x"] + tile["width"]]
    return img.astype(np.int32)


def orange_mask(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return (r >= 110) & (r >= 13 * g // 10) & (g >= r // 8) & (b * 3 <= r) & (r - b >= 80)


def magenta_mask(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return (r >= 60) & (b >= 45) & (g * 3 <= b) & (b * 10 >= r * 5) & (b * 10 <= r * 12)


def led_mask(img, rgb):
    """The other drone's LEDs: pixels near its seat colour (/spec other_drones colours), bright."""
    c = np.asarray(rgb, float)
    x = img.astype(float)
    v = x.max(axis=2)
    lum = np.maximum(v, 1.0)[..., None]
    d = np.abs(x / lum - c / max(c.max(), 1e-6)).sum(axis=2)
    return (v >= 120) & (d <= 0.35)


def label(mask):
    """8-connected components: (labels image, count) by a two-pass union-find over the row runs."""
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    parent = [0]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    prev = []
    for y in range(h):
        row = mask[y]
        if not row.any():
            prev = []
            continue
        d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1
        cur = []
        for a, b in zip(starts.tolist(), ends.tolist()):
            ids = [lid for (pa, pb, lid) in prev if pa <= b + 1 and pb >= a - 1]
            if ids:
                root = min(find(i) for i in ids)
                for i in ids:
                    parent[find(i)] = root
                lid = root
            else:
                lid = len(parent)
                parent.append(lid)
            lab[y, a:b + 1] = lid
            cur.append((a, b, lid))
        prev = cur
    roots = np.array([find(i) for i in range(len(parent))], np.int32)
    return roots[lab], len(parent)


def hull(pts):
    """The convex hull of integer points (Andrew's monotone chain), counter-clockwise."""
    pts = sorted(set(map(tuple, pts)))
    if len(pts) < 3:
        return np.asarray(pts, float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.asarray(lo[:-1] + up[:-1], float)


def quad_of(h):
    """Four corners of a convex hull: its farthest pair (a diagonal) and the farthest point on either side of it, in
    hull order."""
    if len(h) < 4:
        return None
    d = ((h[:, None, :] - h[None, :, :]) ** 2).sum(axis=2)
    i, j = np.unravel_index(int(np.argmax(d)), d.shape)
    a, b = h[i], h[j]
    n = np.array([-(b - a)[1], (b - a)[0]])
    s = (h - a) @ n
    k, m = int(np.argmax(s)), int(np.argmin(s))
    if s[k] <= 1.0 or s[m] >= -1.0:
        return None
    idx = sorted({int(i), int(j), k, m})
    return h[idx] if len(idx) == 4 else None


def ring_like(q, pts, n=10, split=False):
    """A whole frame: the component's pixels run along all four sides of its quadrilateral (a frame cut by a panel or
    the image's border is not used for its pose); split (two pieces of one frame cut by its shutter): the near-vertical
    sides whole, the near-horizontal ones at least 30 %."""
    size = float(np.max(np.ptp(q, axis=0)))
    tol = max(2.0, 0.08 * size)
    sub = pts[:: max(1, len(pts) // 1500)].astype(float)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        t = (np.arange(n) + 0.5) / n
        smp = a[None, :] + t[:, None] * (b - a)[None, :]
        d = np.sqrt(((smp[:, None, :] - sub[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        need = 0.3 if split and abs(b[0] - a[0]) > abs(b[1] - a[1]) else 0.8
        if np.mean(d <= tol) < need:
            return False
    return True


def refine(q, pts):
    """The frame's centre-line quadrilateral: a line fitted (principal axis) to the pixels of each side of the
    bar (within a band round the hull's side, half the way to the opposite side at most), the corners where adjacent
    lines meet; None when a side has too few pixels or two sides are near parallel."""
    size = float(np.max(np.ptp(q, axis=0)))
    band = max(2.0, 0.12 * size)
    P = pts.astype(float) + 0.5
    lines = []
    for i in range(4):
        a, b = q[i] + 0.5, q[(i + 1) % 4] + 0.5
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 4:
            return None
        u = d / L
        nrm = np.array([-u[1], u[0]])
        rel = P - a
        t, h = rel @ u, rel @ nrm
        sel = (t > 0.15 * L) & (t < 0.85 * L) & (np.abs(h) <= band)
        if sel.sum() < 6:
            return None
        X = P[sel]
        m = X.mean(axis=0)
        _, _, vt = np.linalg.svd(X - m, full_matrices=False)
        lines.append((m, vt[0]))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-3:
            return None
        s_, _ = np.linalg.solve(A, p2 - p1)
        out.append(p1 + s_ * d1 - 0.5)
    return np.asarray(out)


def homography(src, dst):
    """3x3 H with dst ~ H src (4 point pairs, DLT)."""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(A, float))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H


# ------------------------------------------------------------------------------------------------ the partner
class Partner:
    def __init__(self, spec, seat, seed=0):
        self.spec, self.seat = spec, seat
        self.lens = Lens(spec["camera"])
        gt = spec["gates"]
        self.n = int(gt["count"])
        self.lap = float(gt.get("lap_min_m") or 84.0)
        mo = spec.get("moving_obstacles") or {}
        self.shutter_gates = {int(x) for x in mo.get("gate_numbers") or []}
        self.shutter_hw = float(mo.get("width_m") or 0.9) / 2
        self.shutter_hh = float(mo.get("height_m") or 1.68) / 2
        self.shutter_off = -float(mo.get("gate_normal_offset_m") or -0.12)   # m in front of the gate's plane
        self.half = float(gt["opening_width_m"]) / 2 + float(gt["border_m"])     # the frame's outer half size
        self.half_mid = float(gt["opening_width_m"]) / 2 + float(gt["border_m"]) / 2   # its bars' centre lines
        tag = gt["tag"]
        self.tag = (float(tag["cell_pitch_m"]), self.half + float(tag["centre_above_outer_frame_m"]),
                    float(tag["front_offset_m"]) - 0.045)
        b = spec["arena_bounds_m"]
        self.lo = np.array([b["x"][0], b["y"][0], b["z"][0]]) + 1.0
        self.hi = np.array([b["x"][1], b["y"][1], b["z"][1]]) - 1.0
        others = (spec.get("other_drones") or {}).get("colours") or {}
        names = {"green": (0.15, 0.95, 0.25), "yellow": (0.95, 0.85, 0.1), "teal": (0.1, 0.9, 0.7),
                 "lime": (0.6, 0.95, 0.1)}
        self.led = [names[c] for c in others.values() if c in names]
        self.offs = (spec.get("start") or {}).get("gate1_offset_m_by_slot") or [[5.0, 0.0, 0.0]]
        self.dt = float((spec.get("race_timing") or {}).get("control_dt_s") or 0.01)
        self.rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0xD0])
        self.gates: dict = {}        # number -> {"c", "n", "w", "exact"}
        self.heat = None
        self.start_lane = 0.0
        self.log: list = []

    # ---------------------------------------------------------------- per heat
    def _new_heat(self, st, heat):
        self.heat = heat
        self.passed = 0
        self.shutter_obs = []        # (t, offset or None) of the next gate's shutter at the last looks
        self.commit = None           # (gate, lane): going through it
        self.hold_t0 = None          # when it reached the decision zone of the next gate
        self.lane = 0.0
        self.search_t0 = None
        pos = np.asarray(st["robot"]["position"], float)
        if 1 not in self.gates or not self.gates[1].get("exact"):
            slot = int(st.get("start_slot") or 0)
            off = np.asarray(self.offs[min(slot, len(self.offs) - 1)], float)
            self.start_lane = 0.0 if abs(off[1]) < 0.1 else -math.copysign(0.25, off[1])
            self.gates[1] = {"c": pos + off, "n": np.array([1.0, 0.0, 0.0]), "w": 1e9, "exact": True}

    # ---------------------------------------------------------------- perception
    def _camera_at_image(self, st, obs):
        """The camera's pose when the image was taken: the telemetry rolled back over the camera's latency (/spec)
        and the delivery delay the observation stamps (frames[].step = the request step, delivered_step)."""
        r = st["robot"]
        age = self.lens.lat
        fr = ((obs.get("frames") or [{}])[0] or {}).get("step")
        if fr is not None and obs.get("delivered_step") is not None:
            age += max(0, int(obs["delivered_step"]) - int(fr)) * self.dt
        pos = np.asarray(r["position"], float) - age * np.asarray(r["velocity"], float)
        r_wb = quat_rot(r["quaternion_wxyz"]) @ axis_rot(r.get("angular_velocity_body") or [0, 0, 0], -age)
        self.lens.pose(pos, r_wb)
        return float(st["time_s"]) - age

    def _frames(self, img):
        """The whole gate frames in the image: a component that runs along all four sides of its quadrilateral, or two
        that do so together (a frame cut in two by its shutter: the left and right bars whole, the top and bottom bars
        in part)."""
        m = orange_mask(img)
        lab, n = label(m)
        out = []
        if n <= 1:
            return out
        counts = np.bincount(lab.ravel(), minlength=n)
        comps, rest = [], []
        for i in np.nonzero(counts >= MIN_PIX)[0].tolist():
            if i == 0:
                continue
            ys, xs = np.nonzero(lab == i)
            if xs.max() - xs.min() < 4 or ys.max() - ys.min() < 6:
                continue
            comps.append(np.stack([xs, ys], axis=1))
        for pts in comps:
            f = self._frame_of(img, pts)
            if f is not None:
                out.append(f)
            else:
                rest.append(pts)
        used = set()
        for i in range(len(rest)):                   # two halves of one frame side by side
            for j in range(i + 1, len(rest)):
                if i in used or j in used:
                    continue
                a, b = rest[i], rest[j]
                ya, yb = (a[:, 1].min(), a[:, 1].max()), (b[:, 1].min(), b[:, 1].max())
                h = max(ya[1] - ya[0], yb[1] - yb[0])
                if min(ya[1], yb[1]) - max(ya[0], yb[0]) < 0.7 * h:
                    continue
                gap = max(b[:, 0].min() - a[:, 0].max(), a[:, 0].min() - b[:, 0].max())
                if gap > 1.3 * h:
                    continue
                f = self._frame_of(img, np.vstack([a, b]), split=True)
                if f is not None:
                    out.append(f)
                    used |= {i, j}
        return out

    def _frame_of(self, img, pts, split=False):
        xs, ys = pts[:, 0], pts[:, 1]
        q = quad_of(hull(pts))
        if q is None or not ring_like(q, pts, split=split):
            return None
        qr = refine(q, pts)
        half = self.half
        if qr is not None and float(np.max(np.abs(qr - q))) < 0.25 * float(np.max(np.ptp(q, axis=0))):
            q, half = qr, self.half_mid              # (corner i of qr: between sides i - 1 and i, as q)
        edge = bool((xs.min() <= 0) or (ys.min() <= 0) or (xs.max() >= img.shape[1] - 1)
                    or (ys.max() >= img.shape[0] - 1))
        return {"q": q, "half": half, "pix": int(len(pts)), "edge": edge,
                "size": float(max(xs.max() - xs.min(), ys.max() - ys.min()))}

    def _pose(self, q, half=None, half_h=None):
        """The frame's centre and plane normal (world) from its image quadrilateral, or None. The model's top corners
        are the two image corners whose rays point highest; seen from the front, +y (the frame's left) is the image's
        left."""
        rays = [self.lens.ray(u + 0.5, v + 0.5) for u, v in q]
        up = np.array([r[2] for r in rays])
        top = set(np.argsort(-up)[:2].tolist())
        order = []
        cen = q.mean(axis=0)
        for i in range(4):
            u, v = q[i] - cen
            order.append((i in top, u))
        h = self.half if half is None else half
        hz = h if half_h is None else half_h
        model = []
        for i in range(4):
            is_top, u = order[i]
            same = [j for j in range(4) if order[j][0] == is_top and j != i][0]
            left = u < order[same][1]
            model.append((h if left else -h, hz if is_top else -hz))
        img = [self.lens.norm_xy(u + 0.5, v + 0.5) for u, v in q]
        H = homography(model, img)
        h1, h2, h3 = H[:, 0], H[:, 1], H[:, 2]
        lam = 2.0 / (np.linalg.norm(h1) + np.linalg.norm(h2))
        if h3[2] * lam < 0:
            lam = -lam
        ey, ez, o = lam * h1, lam * h2, lam * h3
        flip = np.array([1.0, 1.0, -1.0])           # (x, y, depth) -> the camera's (x, y, z back)
        ey, ez, o = ey * flip, ez * flip, o * flip
        u_, _, vt = np.linalg.svd(np.stack([ey, ez], axis=1), full_matrices=False)
        ey, ez = (u_ @ vt)[:, 0], (u_ @ vt)[:, 1]
        nx = np.cross(ey, ez)
        c = self.lens.o + self.lens.r_wc @ o
        n = self.lens.r_wc @ nx
        n[2] = 0.0
        if np.linalg.norm(n) < 1e-6 or not 0.3 < c[2] < 8.0:
            return None
        n /= np.linalg.norm(n)
        if float((c - self.lens.o) @ n) < 0:        # the front hypothesis: the camera on the -n side
            n = -n
        return c, n, H

    def _number(self, img, c, n):
        """The gate's number from its tag seen from the front (None: not readable or not the front)."""
        pitch, z, x = self.tag
        lat = np.array([-n[1], n[0], 0.0])           # the frame's +y (left seen from the front)
        vals = []
        for j in range(8):
            p = c + x * n + (0.42 - pitch * j) * lat + np.array([0.0, 0.0, z])
            uv = self.lens.project(p)
            if uv is None:
                return None
            u, v = int(round(uv[0] - 0.5)), int(round(uv[1] - 0.5))
            if not (1 <= u < img.shape[1] - 1 and 1 <= v < img.shape[0] - 1):
                return None
            vals.append(float(img[v - 1:v + 2, u - 1:u + 2].mean()))
        lo, hi = min(vals), max(vals)
        if hi - lo < 60:
            return None
        bits = [int(x_ > (lo + hi) / 2) for x_ in vals]
        if any(bits[i] == bits[i + 4] for i in range(4)):
            return None
        num = bits[0] * 8 + bits[1] * 4 + bits[2] * 2 + bits[3]
        return num if 1 <= num <= self.n else None

    def _see(self, img, st, obs):
        t_img = self._camera_at_image(st, obs)
        nxt = int(st["next_gate"])
        target = None
        matched = False
        for fr in self._frames(img):
            if fr["edge"] or fr["size"] < 20:
                continue
            p = self._pose(fr["q"], fr["half"])
            if p is None:
                continue
            c, n, H = p
            if np.linalg.norm(c - self.lens.o) > 30.0:
                continue
            num = self._number(img, c, n) if fr["size"] >= 24 else None
            sure = num is not None
            if sure and any(k != num and (gg.get("sure") or gg.get("exact")) and np.linalg.norm(gg["c"] - c) < 2.5
                            for k, gg in self.gates.items()):
                continue                             # a misread: another gate's number is known there
            if sure:                                 # a guess of another number here was wrong
                for k in [k for k, gg in self.gates.items() if k != num and not gg.get("sure")
                          and not gg.get("exact") and np.linalg.norm(gg["c"] - c) < 2.5]:
                    del self.gates[k]
            if num is None:
                tang = np.array([-(c[1] - CENTRE[1]), c[0] - CENTRE[0], 0.0])     # counter-clockwise
                if float(n @ tang) < 0:
                    n = -n
                num = self._assign(c)
            if num is None:
                continue
            self._add(num, c, n, fr["size"], sure)
            if num == nxt:
                target = (fr, H)
                matched = True
        if nxt in self.shutter_gates and not (self.gates.get(nxt) or {}).get("sure"):
            self._gate_by_shutter(img, nxt)
        g = self.gates.get(nxt)
        if g is not None and not g.get("exact"):     # a mapped gate it should see now but does not: a phantom?
            uv = self.lens.project(g["c"])
            near = 4.0 < float(np.linalg.norm(g["c"] - self.lens.o)) < 9.0
            inside = uv is not None and 0.1 * self.lens.w < uv[0] < 0.9 * self.lens.w and \
                0.1 * self.lens.h < uv[1] < 0.9 * self.lens.h
            if matched:
                g["miss"] = 0
            elif near and inside:
                g["miss"] = g.get("miss", 0) + 1
                if g["miss"] >= 8:
                    del self.gates[nxt]
                    g = None
        if g is not None and nxt in self.shutter_gates and np.linalg.norm(g["c"] - self.lens.o) < 14.0:
            self._shutter(img, g, t_img)

    def _gate_by_shutter(self, img, nxt):
        """A gate whose frame its shutter keeps cutting (a shutter gate is seldom seen whole): the shutter's own
        rectangle (/spec moving_obstacles width x height) gives the gate's plane; the frame's vertical bars on that
        plane (orange pixels met with it, within the frame's height) give the gate's centre: midway between two bars,
        or one bar's half width towards the shutter when the shutter hides the other. A guess (not sure) for the next
        gate, when it lies ahead along the circuit."""
        m = magenta_mask(img)
        lab, n_lab = label(m)
        if n_lab <= 1:
            return
        counts = np.bincount(lab.ravel(), minlength=n_lab)
        i = int(np.argmax(counts[1:])) + 1
        if counts[i] < 40:
            return
        ys, xs = np.nonzero(lab == i)
        if xs.min() <= 0 or ys.min() <= 0 or xs.max() >= img.shape[1] - 1 or ys.max() >= img.shape[0] - 1:
            return
        q = quad_of(hull(np.stack([xs, ys], axis=1)))
        if q is None:
            return
        p = self._pose(q, self.shutter_hw, self.shutter_hh)
        if p is None:
            return
        cs, n, _ = p
        tang = np.array([-(cs[1] - CENTRE[1]), cs[0] - CENTRE[0], 0.0])
        if float(n @ tang) < 0:
            n = -n
        plane_c = cs + self.shutter_off * n             # the shutter hangs in front of the gate's plane
        lat = np.array([-n[1], n[0], 0.0])
        oy, ox = np.nonzero(orange_mask(img))
        if len(ox) < 10:
            return
        step = max(1, len(ox) // 600)
        d = np.stack([self.lens.ray(u + 0.5, v + 0.5) for u, v in zip(ox[::step], oy[::step])])
        den = d @ n
        ok = np.abs(den) > 1e-3
        t = np.where(ok, ((plane_c - self.lens.o) @ n) / np.where(ok, den, 1.0), -1.0)
        P = self.lens.o[None, :] + t[:, None] * d
        sv, zv = (P - plane_c) @ lat, (P - plane_c)[:, 2]
        keep = ok & (t > 0) & (np.abs(zv) < 0.6) & (np.abs(sv) < 2.6)
        if keep.sum() < 6:
            return
        sv = np.sort(sv[keep])
        groups, cur = [], [sv[0]]                    # the bars: clusters of lateral positions
        for x in sv[1:]:
            if x - cur[-1] > 0.2:
                groups.append(cur)
                cur = []
            cur.append(x)
        groups.append(cur)
        bars = [float(np.median(g)) for g in groups if len(g) >= 3]
        s_sh = float((cs - plane_c) @ lat)              # 0: the shutter's own centre is the plane's origin here
        pair = [(a, b) for a in bars for b in bars if a < b and abs((b - a) - 2 * self.half_mid) < 0.25]
        if pair:
            a, b = min(pair, key=lambda ab: abs((ab[1] - ab[0]) - 2 * self.half_mid))
            centre = (a + b) / 2
        elif len(bars) == 1:
            centre = bars[0] + math.copysign(self.half_mid, s_sh - bars[0])
        else:
            return
        c = plane_c + centre * lat
        c[2] = cs[2]
        if np.linalg.norm(c - self.lens.o) > 20.0:
            return
        if self.gates.get(nxt) is None and self._assign(c) != nxt:
            return
        size = float(max(xs.max() - xs.min(), ys.max() - ys.min()))
        self._add(nxt, c, n, 0.5 * size, False)

    def _assign(self, c):
        """A sighting with no readable number: an already mapped gate within 2 m, else the next gate when it is the
        first unmapped one and this frame lies ahead of the last gate along the circuit."""
        for k, g in self.gates.items():
            if np.linalg.norm(g["c"] - c) < 2.5:
                return k
        nxt = self.passed % self.n + 1
        if nxt in self.gates:
            return None
        prev = self.gates.get((nxt - 2) % self.n + 1)
        if prev is None:
            return None
        d = c - prev["c"]
        leg = self.lap / self.n                      # a typical leg: one lap over N gates
        if not 4.0 < float(np.linalg.norm(d[:2])) < 1.7 * leg + 4.0 or float(d @ prev["n"]) <= 1.0:
            return None
        a0 = math.atan2(prev["c"][1] - CENTRE[1], prev["c"][0] - CENTRE[0])
        a1 = math.atan2(c[1] - CENTRE[1], c[0] - CENTRE[0])
        return nxt if 0.05 < (a1 - a0) % (2 * math.pi) < 1.7 * 2 * math.pi / self.n + 0.2 else None

    def _add(self, k, c, n, size, sure):
        """A sighting of gate k (sure: its number read from its tag, so seen from the front and n is right; else a
        guess whose n points along the circuit). The centre is a mean weighted by the frame's size squared; the
        normal's by the size squared times how squarely the frame was seen (an oblique view's normal is poor); a sure
        normal fixes the sign, and one far off the mean replaces a guessed mean."""
        g = self.gates.get(k)
        if g is not None and g.get("exact"):
            return
        w = size * size
        view = c - self.lens.o
        cos = abs(float(view[:2] @ n[:2])) / max(float(np.linalg.norm(view[:2])), 1e-6)
        wn = w * cos * cos
        if g is None or (sure and not g.get("sure") and np.linalg.norm(g["c"] - c) > 2.5):
            self.gates[k] = {"c": c.copy(), "n": n.copy(), "w": w, "wn": wn, "sure": sure}
            return
        if np.linalg.norm(g["c"] - c) > 4.0:         # far from the mapped one: a misread; keep the heavier
            if w > 2.0 * g["w"] and sure >= bool(g.get("sure")):
                self.gates[k] = {"c": c.copy(), "n": n.copy(), "w": w, "wn": wn, "sure": sure}
            return
        tot = g["w"] + w
        g["c"] = (g["w"] * g["c"] + w * c) / tot
        g["w"] = min(tot, 4e4)
        if sure and not g.get("sure") and float(n @ g["n"]) < 0.5:
            g["n"], g["wn"] = n.copy(), wn               # the first front view: its normal, not the guesses'
        else:
            m = n if (sure or float(n @ g["n"]) >= 0) else -n
            if sure and float(m @ g["n"]) < 0:
                g["n"] = -g["n"]
            nn = g.get("wn", 0.0) * g["n"] + wn * m
            if float(np.linalg.norm(nn)) > 1e-9:
                g["n"] = nn / float(np.linalg.norm(nn))
            g["wn"] = min(g.get("wn", 0.0) + wn, 4e4)
        g["sure"] = bool(g.get("sure")) or sure

    def _shutter(self, img, g, t):
        """The next gate's shutter: its magenta pixels' rays met with the gate's plane (from the map): their lateral
        offset (+ = the frame's left seen from the front), kept when they span at least 0.8 m of height there (a
        shutter of another gate further away maps to a small patch); the offset and its motion since the last look."""
        del self.shutter_obs[:-40]
        m = magenta_mask(img)
        ys, xs = np.nonzero(m)
        if len(xs) < 6:
            self.shutter_obs.append((t, None))
            return
        step = max(1, len(xs) // 400)
        c, n = g["c"], g["n"]
        lat = np.array([-n[1], n[0], 0.0])
        d = np.stack([self.lens.ray(u + 0.5, v + 0.5) for u, v in zip(xs[::step], ys[::step])])
        den = d @ n
        ok = np.abs(den) > 1e-3
        tt = np.where(ok, ((c - self.lens.o) @ n) / np.where(ok, den, 1.0), -1.0)
        P = self.lens.o[None, :] + tt[:, None] * d
        sv, zv = (P - c) @ lat, (P - c)[:, 2]
        keep = ok & (tt > 0) & (np.abs(zv) <= 1.1) & (np.abs(sv) <= 2.3)
        if keep.sum() < 5 or float(np.ptp(zv[keep])) < 0.8:
            self.shutter_obs.append((t, None))
            return
        self.shutter_obs.append((t, float(np.median(sv[keep]))))

    # ---------------------------------------------------------------- flight
    def act(self, view):
        st = dict(view.get("state") or {})
        if st.get("flight_over") or not st.get("robot") or st.get("world") not in (None, "running"):
            return None
        heat = int(st.get("heat") or 1)
        if heat != self.heat:
            self._new_heat(st, heat)
        passed = int(st.get("gates_passed") or 0)
        if passed != self.passed:
            self.passed, self.shutter_obs, self.search_t0, self.lane, self.commit = passed, [], None, 0.0, None
            self.hold_t0 = None
        img = decode(view)
        if img is not None:
            try:
                self._see(img, st, view.get("observation") or {})
            except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
                pass
        self.mode = "fly"
        v, yaw_to = self._plan(st, img)
        r = st["robot"]
        if len(self.log) < 4000:
            self.log.append([round(float(st["time_s"]), 2), passed, int(st["next_gate"]), self.mode,
                             [round(float(x), 2) for x in r["position"]], [round(float(x), 2) for x in v],
                             sorted(self.gates), [round(float(x), 2) for x in
                                                  (self.gates.get(int(st["next_gate"])) or {}).get("c", [])]])
        R_ = quat_rot(r["quaternion_wxyz"])
        yaw = math.atan2(R_[1, 0], R_[0, 0])
        yr = float(np.clip(2.5 * wrap(yaw_to - yaw), -5.0, 5.0))
        v = np.asarray(v, float)
        h = float(np.linalg.norm(v[:2]))
        if h > VMAX:
            v[:2] *= VMAX / h
        return {"type": "fly", "vx": round(float(v[0]), 4), "vy": round(float(v[1]), 4),
                "vz": round(float(np.clip(v[2], -3.0, 3.0)), 4), "yaw_rate": round(yr, 4), "duration": DURATION}

    def _plan(self, st, img):
        r = st["robot"]
        pos, vel = np.asarray(r["position"], float), np.asarray(r["velocity"], float)
        t = float(st["time_s"])
        nxt = int(st["next_gate"])
        g = self.gates.get(nxt)
        if g is None:
            return self._search(pos, t)
        self.search_t0 = None
        c, n = g["c"], g["n"]
        lat = np.array([-n[1], n[0], 0.0])
        rel = pos - c
        along = float(rel @ n)                       # < 0: in front of the gate
        side = float(rel @ lat)
        lane = self._lane(t, along, nxt)
        if lane == 0.0 and nxt == 1 and self.passed == 0:
            lane = self.start_lane                   # the start: gate 1 in its own slot's half of the opening
        if lane is None:                             # a shutter in the way: wait before the gate
            self.mode = "wait"
            goal = c - HOLD_M * n
            return self._toward(pos, vel, goal, 0.0, n), math.atan2(n[1], n[0])
        aim = c + lane * lat
        inside = abs(side - lane) < 0.45 and abs(rel[2]) < 0.45
        if (along < -0.5 and abs(side - lane) < 0.08 * (-along) + 0.2 and abs(rel[2]) < 0.08 * (-along) + 0.2) or \
                (-0.5 <= along < 1.5 and inside):
            goal = aim + (max(along, -POST_M) + 1.5) * n   # in the funnel: the axis 1.5 m ahead (pure pursuit)
            if along > -1.0:
                goal = aim + POST_M * n              # and straight on through
            self.mode = "through"
            speed = V_GATE
        elif along < -1.5:
            goal = aim - PRE_M * n                   # line up on the axis first
            speed = V_GATE if np.linalg.norm(goal - pos) < 3.0 else VMAX
        elif along < 0.3:                            # close to the plane but off the opening: back off slowly
            self.mode = "backoff"
            goal = aim - PRE_M * n
            speed = 1.5
        else:                                        # behind the gate's plane: round its side to the front
            self.mode = "round"
            out = 1.5 * (1.0 if side >= 0 else -1.0)
            goal = c + (out + np.sign(out) * self.half) * lat - (PRE_M + 1.0) * n
            speed = SEARCH_V + 1.0
        v = self._toward(pos, vel, goal, speed, n)
        if self.mode in ("backoff", "through") and np.linalg.norm(v) > speed:
            v *= speed / np.linalg.norm(v)
        if not (g.get("sure") or g.get("exact")) and float(np.linalg.norm(c - pos)) < 8.0 and \
                float(np.linalg.norm(v)) > 3.0:      # a guessed gate: slow enough to read its number first
            v *= 3.0 / float(np.linalg.norm(v))
        if self.mode not in ("through",):
            v = self._avoid(pos, v, nxt)
        v *= self._traffic(img)
        heading = v if np.linalg.norm(v[:2]) > 1.0 else c - pos
        return v, math.atan2(heading[1], heading[0])

    def _lane(self, t, along, nxt):
        """The lateral offset to cross at (0 = the centre), or None: wait before the gate. A gate with a shutter
        (/spec moving_obstacles gate_numbers): it decides only near its hold point (HOLD_M before the gate), and goes
        only while the shutter, seen three times in the last 0.5 s, is at least 0.6 m off the centre and moving further out (its
        free side then stays open for well over a second), on the other side; once it goes it is committed."""
        if nxt not in self.shutter_gates or along < -12.0:
            return 0.0
        if self.commit is not None and self.commit[0] == nxt:
            return self.commit[1]
        if along < -HOLD_M - 1.5:
            return None                              # first to the hold point
        seen = [(tt, s) for tt, s in self.shutter_obs if s is not None and t - tt <= 0.5]
        if self.hold_t0 is None:
            self.hold_t0 = t
        if not any(s is not None for tt, s in self.shutter_obs if t - tt <= 8.0) and t - self.hold_t0 > 8.0:
            self.commit = (nxt, 0.0)                 # no shutter in sight for 8 s at the hold point: it is away
            return 0.0
        if len(seen) < 3:
            return None
        (t_, s_), (t0, s0), (t1, s1) = seen[-3], seen[-2], seen[-1]
        if t1 - t_ < 1e-6 or along > -2.0:           # (too close to start a crossing: back to the hold point)
            return None
        if abs(s1) >= 0.6 and (s1 - s0) * s1 > 0 and (s0 - s_) * s1 > 0:
            self.commit = (nxt, -math.copysign(LANE_M, s1))
            return self.commit[1]
        return None

    def _toward(self, pos, vel, goal, speed, n):
        d = goal - pos
        dist = float(np.linalg.norm(d))
        if dist < 1e-6:
            return np.zeros(3)
        v_cap = math.sqrt(max(speed, 0.0) ** 2 + 2 * A_BRAKE * dist)
        s = min(VMAX, v_cap, 2.0 * dist + speed)
        v = d / dist * s
        lo, hi = self.lo, self.hi
        for i in range(3):                           # keep inside the safety line
            if pos[i] < lo[i] and v[i] < 0:
                v[i] = 1.0
            if pos[i] > hi[i] and v[i] > 0:
                v[i] = -1.0
        return v

    def _avoid(self, pos, v, skip):
        """Keep off the frames and stands of the mapped gates it is not flying through: within 2 m of such a gate's
        plane and 1.7 m of its centre line, a sideways push out of the frame's reach."""
        v = np.array(v, float)
        for k, g in self.gates.items():
            if k == skip:
                continue
            c, n = g["c"], g["n"]
            lat = np.array([-n[1], n[0], 0.0])
            rel = pos - c
            along, side = float(rel @ n), float(rel @ lat)
            if abs(along) < 2.0 and abs(side) < 1.7 and float(np.linalg.norm(rel[:2])) < 3.0:
                v += 2.5 * (1.0 if side >= 0 else -1.0) * lat
                if float(v @ n) * along < 0:          # and not towards the plane
                    v -= float(v @ n) * n
        return v

    def _traffic(self, img):
        """Ease off when another drone's LEDs fill the middle of the view (it is close ahead)."""
        if img is None or not self.led:
            return 1.0
        h, w = img.shape[:2]
        mid = img[h // 4:3 * h // 4, w // 4:3 * w // 4]
        n = sum(int(led_mask(mid, c).sum()) for c in self.led)
        return 0.35 if n >= 40 else 0.7 if n >= 12 else 1.0

    def _search(self, pos, t):
        """No next gate mapped: along the circuit (counter-clockwise round the hall's centre) at SEARCH_V, keeping the
        last gate's height, the view sweeping ahead and inwards."""
        if self.search_t0 is None:
            self.search_t0 = t
        self.mode = "search"
        prev = self.gates.get((self.passed - 1) % self.n + 1) if self.passed else None
        z = float(prev["c"][2]) if prev is not None else float(pos[2])
        rad = pos[:2] - CENTRE
        tang = np.array([-rad[1], rad[0]]) / max(float(np.linalg.norm(rad)), 1e-6)
        inward = -rad / max(float(np.linalg.norm(rad)), 1e-6)
        d = tang + 0.35 * inward
        d /= np.linalg.norm(d)
        v = np.r_[SEARCH_V * d, 1.2 * (z - pos[2])]
        for i in range(2):
            if pos[i] < self.lo[i] + 1.0 and v[i] < 0 or pos[i] > self.hi[i] - 1.0 and v[i] > 0:
                v[i] = -0.5 * v[i]
        look = math.atan2(d[1], d[0]) + 0.6 * math.sin(1.0 * (t - self.search_t0))
        return self._avoid(pos, v, None), look
