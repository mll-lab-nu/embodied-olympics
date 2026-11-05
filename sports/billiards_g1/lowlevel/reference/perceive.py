"""The platform's ball detector (billiards_g1-3; private: the peers of levels 1-3 through plugin.perceived, the
built-in players through builtin_players.detector(), our reference program): the balls in the G1's head camera images
(each observation's PNG and its camera's pose and intrinsics, `cameras`; the table from /spec table). numpy, PIL and
scipy only.

LOOKS: the four looks a turn (standing at the middle of each side and each end, STAND_OFF out, facing the table's
centre). One image (detect()): the table's region is where a pixel's ray meets the cloth inside the cushions' outline
(not first a rail's top, not a pocket's hole); there a pixel that is not cloth (its chromaticity against the cloth's,
measured in the image) or is dark on the playing surface belongs to a ball. A distance transform of those pixels peaks
in each ball's disc (at least MIN_PEAK of the radius a ball has there, f R / depth); each disc's pixels (those nearer
to it than to the other discs) give its edges against clean background: the cloth, not another ball, a cushion or
rail in front of it, a pocket or the image's border. The ball's centre on the plane of the ball centres
(table.ball_centre_z) is the one whose outline, the cone of rays tangent to the ball, fits those edges (Gauss-Newton);
`seen` is the share of the outline's directions with such edges, a ball less than SEEN_CLEAR seen is occluded. Its
kind from its own pixels (not a nearer ball's): the cue ball white all over, the 8 black, a stripe white on a good part
(its caps), a solid coloured; its colour the median of its coloured pixels.
Several images (fuse()): the detections grouped by where they lie (the best first; a detection joins a group within
either one's error on the table: a pixel along and across its line of sight); per group the view where the ball is
nearest and not occluded (else the one that shows most of it), groups no view shows MIN_SEEN of dropped; then numbers
by colour (the standard set: 1 / 9 yellow, 2 / 10 blue, 3 / 11 red, 4 / 12 purple, 5 / 13 orange, 6 / 14 green, 7 / 15
maroon) among the numbers the service lists as on the table only (a group no number on the table is left for is
not a ball). A ball no view shows is not in the result.
Measured (docs/screening/billiards_g1/headcam/results.json): random tables 0.4 mm median error; a tight rack hides
about half its balls.
"""
import base64
import io
import math

import numpy as np
from PIL import Image
from scipy import ndimage

W, L, R = 0.9906, 1.9812, 0.028575
STAND_OFF = 0.55                  # m out from the cushion noses: the four looks
LOOKS = {"head": (W / 2, -STAND_OFF), "foot": (W / 2, L + STAND_OFF), "left": (-STAND_OFF, L / 2),
         "right": (W + STAND_OFF, L / 2)}
LOOKS = {k: {"x": x, "y": y, "yaw": round(math.degrees(math.atan2(L / 2 - y, W / 2 - x)) % 360.0, 6)}
         for k, (x, y) in LOOKS.items()}  # standing at the middle of each side and each end, facing the table's centre
TABLE = {"cloth_z": 0.74, "ball_centre_z": 0.74 + R, "cushion_m": 0.0508, "rail_m": 0.14, "rail_top_z": 0.78}
POCKETS = {"lb": ((0.0, 0.0), 0.07), "rb": ((W, 0.0), 0.07), "lt": ((0.0, L), 0.07), "rt": ((W, L), 0.07),
           "lc": ((0.0, L / 2), 0.07), "rc": ((W, L / 2), 0.07)}         # replaced by /spec table (set_table)
PALETTE = {"1": (250, 196, 18), "2": (22, 52, 168), "3": (212, 28, 28), "4": (88, 32, 134), "5": (246, 112, 22),
           "6": (14, 112, 58), "7": (122, 26, 30)}                       # solid n and stripe n + 8 share a colour
NOT_CLOTH = 0.07                  # chromaticity distance from the cloth's (where the colour shows: CHROMA_MIN)
CHROMA_MIN = 0.25                 # a pixel's colour counts from this share of the cloth's brightness up
DARK = 0.45                       # darker than this share of the cloth's brightness on the playing surface: a ball
MIN_PEAK = 0.3                   # a disc's distance-transform peak at least this share of its radius
KIND_MISS = 0.5                   # fuse(): a solid taken for a stripe (or back) costs this much colour distance
MIN_SEEN = 0.25                   # a ball whose outline no view shows a quarter of is not taken (not a ball)
SEEN_CLEAR = 0.4                  # a view showing less of its outline (against the cloth) has it occluded
CUSHION_TOP = 0.0395              # m above the cloth: a cushion's top (its nose 0.0366)


def set_table(spec_table: dict) -> None:
    """The table of /spec (its pockets and heights)."""
    for k, p in spec_table["pockets"].items():
        POCKETS[k] = (tuple(float(v) for v in p["centre_xy"]), float(p["radius"]))
    for k in TABLE:
        if k in spec_table:
            TABLE[k] = float(spec_table[k])


class Camera:
    """A pinhole camera (the observation's `cameras` entry: OpenCV axes)."""

    def __init__(self, info: dict):
        self.pos = np.array(info["position_world"], dtype=float)
        self.Rwc = np.array(info["R_world_to_camera"], dtype=float)
        self.fx, self.fy, self.cx, self.cy = (float(info[k]) for k in ("fx", "fy", "cx", "cy"))

    def project(self, p):
        c = self.Rwc @ (np.asarray(p, dtype=float) - self.pos)
        return np.array([self.fx * c[0] / c[2] + self.cx, self.fy * c[1] / c[2] + self.cy]), c[2]

    def rays(self, h: int, w: int) -> np.ndarray:
        """The world direction of every pixel's centre, (h, w, 3), unit z_cam."""
        v, u = np.mgrid[0:h, 0:w]
        c = np.stack([(u + 0.5 - self.cx) / self.fx, (v + 0.5 - self.cy) / self.fy, np.ones((h, w))], axis=-1)
        return c @ self.Rwc

    def to_plane(self, u, v, z):
        """The point of the plane at height z on the ray of image point (u, v) (continuous pixel coordinates)."""
        d = self.Rwc.T @ np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        t = (z - self.pos[2]) / d[2]
        return (self.pos + t * d)[:2]


def image(obs: dict) -> np.ndarray:
    """The observation's image (RGB)."""
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB"))


def _hits(cam: Camera, rays: np.ndarray, z: float):
    """Where each pixel's ray meets the plane at height z: (x, y) arrays and whether it does (ahead, going down)."""
    dz = rays[..., 2]
    t = np.where(dz < -1e-9, (z - cam.pos[2]) / np.where(dz < -1e-9, dz, -1.0), -1.0)
    return cam.pos[0] + t * rays[..., 0], cam.pos[1] + t * rays[..., 1], t > 0


def regions(img: np.ndarray, cam: Camera) -> dict:
    """Per pixel: `balls` (a ball's pixel), `roi` (the table's region), `hole` (a pocket's), `depth` (of the ball-centre
    plane), `front` (the horizontal distance from the camera at which the ray enters a cushion or a rail: what stands
    in front of a ball farther than that); `b0` the cloth's brightness."""
    h, w = img.shape[:2]
    rays = cam.rays(h, w)
    cz, bz, cu, rw, top = (TABLE[k] for k in ("cloth_z", "ball_centre_z", "cushion_m", "rail_m", "rail_top_z"))
    box = lambda x, y, m: (x > -m) & (x < W + m) & (y > -m) & (y < L + m)
    x, y, ok = _hits(cam, rays, cz)
    roi = ok & box(x, y, cu)
    surface = ok & box(x, y, 0.0)                          # inside the cushions' noses (not their faces)
    front = np.full((h, w), np.inf)
    for z, lo, hi in ((cz + CUSHION_TOP, 0.0, cu), (top, cu, rw)):   # a cushion's top, a rail's top: where the ray
        xt, yt, okt = _hits(cam, rays, z)                            # comes down through it
        band = okt & box(xt, yt, hi) & ~box(xt, yt, lo)
        front = np.where(band, np.minimum(front, np.hypot(xt - cam.pos[0], yt - cam.pos[1])), front)
        if lo > 0.0:
            roi &= ~band                                   # a rail's top first: not the table's region
    hole = np.zeros_like(roi)                              # a pocket's hole, from the rails' top down to the cloth
    for z in (top, (top + cz) / 2, cz):
        xp, yp, okp = (x, y, ok) if z == cz else _hits(cam, rays, z)
        for (px, py), r in POCKETS.values():
            hole |= okp & ((xp - px) ** 2 + (yp - py) ** 2 < (r + 0.005) ** 2)
    pix = img.astype(float)
    bright = pix.max(axis=2)
    chroma = pix / np.maximum(pix.sum(axis=2, keepdims=True), 1.0)
    cloth = roi & ~hole
    ref = np.median(chroma[cloth], axis=0) if cloth.any() else np.array([0.07, 0.34, 0.59])
    b0 = float(np.median(bright[cloth])) if cloth.any() else 128.0
    off = (np.linalg.norm(chroma - ref, axis=2) > NOT_CLOTH) & (bright > CHROMA_MIN * b0)
    dark = (bright < DARK * b0) & surface
    balls = ndimage.binary_opening(roi & (off | dark) & ~(hole & dark), iterations=1)
    xb, yb, okb = _hits(cam, rays, bz)
    depth = np.where(okb, (np.stack([xb, yb, np.full_like(xb, bz)], -1) - cam.pos) @ cam.Rwc[2], np.inf)
    return {"balls": balls, "roi": roi, "hole": hole, "depth": depth, "front": front, "b0": b0}


STEPS = ((0, 1), (0, -1), (1, 0), (-1, 0))


def _centres(mask: np.ndarray, rexp: np.ndarray) -> list:
    """The discs in the ball pixels: [row, column, expected radius] (distance-transform peaks, then each refined to
    the centroid of the pixels nearer to it than to the others)."""
    h, w = mask.shape
    dt = ndimage.distance_transform_edt(mask)
    peaks = mask & (dt >= MIN_PEAK * rexp) & (dt == ndimage.maximum_filter(dt, size=3))
    lab, n = ndimage.label(peaks)
    cands = ndimage.center_of_mass(peaks, lab, range(1, n + 1)) if n else []
    cands = sorted(((dt[int(a), int(b)] / max(rexp[int(a), int(b)], 1e-6), a, b) for a, b in cands), reverse=True)
    centres = []
    for _, a, b in cands:                                  # one per disc: strongest first, apart by ~a radius
        r = rexp[int(a), int(b)]
        if all((a - c[0]) ** 2 + (b - c[1]) ** 2 > (0.75 * max(r, c[2])) ** 2 for c in centres):
            centres.append([a, b, r])
    for _ in range(3):
        new = []
        for i, (a, b, r) in enumerate(centres):
            gv, gu, sel = _own(mask, centres, i, 1.0)
            if sel.sum() > 12:
                a2, b2 = float(gv[sel].mean()), float(gu[sel].mean())
                new.append([a2, b2, rexp[min(max(int(a2), 0), h - 1), min(max(int(b2), 0), w - 1)]])
            else:
                new.append([a, b, r])
        centres = new
    return centres


def _own(mask: np.ndarray, centres: list, i: int, k: float):
    """The window around disc i and its pixels: ball pixels within k radii, nearer to it than to the others."""
    h, w = mask.shape
    a, b, r = centres[i]
    m = int(k * r) + 3
    gv, gu = np.mgrid[max(int(a) - m, 0):min(int(a) + m + 1, h), max(int(b) - m, 0):min(int(b) + m + 1, w)]
    sel = mask[gv, gu] & ((gv - a) ** 2 + (gu - b) ** 2 <= (k * r) ** 2)
    for j, (c, d, _) in enumerate(centres):
        if j != i:
            sel &= (gv - a) ** 2 + (gu - b) ** 2 < (gv - c) ** 2 + (gu - d) ** 2
    return gv, gu, sel


def _outline(cam: Camera, edge: np.ndarray, xy0) -> tuple:
    """The ball centre on its plane whose outline (the cone of rays tangent to the ball) best fits the edge points
    (image points (u, v) on its visible outline): Gauss-Newton on (x, y) from xy0. Returns (x, y), the RMS miss in
    pixels."""
    bz = TABLE["ball_centre_z"]
    d = np.stack([(edge[:, 0] - cam.cx) / cam.fx, (edge[:, 1] - cam.cy) / cam.fy, np.ones(len(edge))], -1) @ cam.Rwc
    d /= np.linalg.norm(d, axis=1, keepdims=True)

    def res(p):
        v = np.array([p[0], p[1], bz]) - cam.pos
        n = float(np.linalg.norm(v))
        ang = np.arctan2(np.linalg.norm(np.cross(d, v), axis=1), d @ v)
        return ang - math.asin(min(R / n, 1.0))
    p = np.array(xy0, float)
    for _ in range(12):
        r0 = res(p)
        J = np.stack([(res(p + e) - r0) / 1e-5 for e in (np.array([1e-5, 0.0]), np.array([0.0, 1e-5]))], 1)
        step = np.linalg.lstsq(J, -r0, rcond=None)[0]
        p = p + step
        if np.linalg.norm(step) < 1e-6:
            break
    return (float(p[0]), float(p[1])), float(np.sqrt(np.mean(res(p) ** 2)) * cam.fy)


def detect(img: np.ndarray, cam_info: dict) -> list:
    """The balls of one image: [{xy, uv, r_px, depth, kind, colour, white, seen, occluded, ...}]: xy the centre on
    the ball-centre plane fitted to the ball's visible outline (its edges against the cloth, not those against another
    ball, a cushion or rail in front, a pocket or the image's border), `seen` the share of its outline that is visible
    so, `occluded` when less than half is."""
    cam = Camera(cam_info)
    h, w = img.shape[:2]
    reg = regions(img, cam)
    mask, roi, depth, b0 = reg["balls"], reg["roi"], reg["depth"], reg["b0"]
    if not mask.any():
        return []
    rexp = np.where(np.isfinite(depth), cam.fy * R / np.maximum(depth, 1e-3), 0.0)
    centres = _centres(mask, rexp)
    pix = img.astype(float)
    bz = TABLE["ball_centre_z"]
    out = []
    for i, (a, b, r) in enumerate(centres):
        xy0 = cam.to_plane(b + 0.5, a + 0.5, bz)
        reach = math.hypot(xy0[0] - cam.pos[0], xy0[1] - cam.pos[1])
        gv, gu, sel = _own(mask, centres, i, 1.35)
        pts = []
        for dv, du in STEPS:                               # inside pixels whose neighbour is clean background
            qv, qu = gv + dv, gu + du
            ok = sel & (qv >= 0) & (qv < h) & (qu >= 0) & (qu < w)
            qv, qu = np.clip(qv, 0, h - 1), np.clip(qu, 0, w - 1)
            ok &= roi[qv, qu] & ~mask[qv, qu] & ~reg["hole"][qv, qu] & (reg["front"][qv, qu] >= reach)
            pts += [(u + 0.5 + 0.5 * du, v + 0.5 + 0.5 * dv) for v, u in zip(gv[ok], gu[ok])]
        if len(pts) >= 10:
            edge = np.array(pts)
            xy, miss = _outline(cam, edge, xy0)
            uv, _ = cam.project([xy[0], xy[1], bz])
            ang = np.arctan2(edge[:, 1] - uv[1], edge[:, 0] - uv[0])
            seen = len(np.unique(((ang + math.pi) / (2 * math.pi) * 24).astype(int) % 24)) / 24
            if miss > 1.5 or math.dist(xy, xy0) > 6 * R:
                xy, seen = (float(xy0[0]), float(xy0[1])), 0.0
        else:
            xy, uv, seen = (float(xy0[0]), float(xy0[1])), (b + 0.5, a + 0.5), 0.0
        dist = float(np.linalg.norm([xy[0] - cam.pos[0], xy[1] - cam.pos[1], bz - cam.pos[2]]))
        sin_e = max((cam.pos[2] - bz) / dist, 0.05)
        out.append({"xy": (float(xy[0]), float(xy[1])), "uv": (float(uv[0]), float(uv[1])), "r_px": float(r),
                    "from": tuple(cam.pos[:2]), "depth": dist, "seen": round(seen, 3), "occluded": seen < SEEN_CLEAR,
                    "px_m": (dist / cam.fy / sin_e, dist / cam.fy), "i": i})   # a pixel on the table: along, across
    for d in out:                                          # its colours: its own pixels, not a nearer ball's
        gv, gu, sel = _own(mask, centres, d.pop("i"), 0.85)
        for e in out:
            if e["depth"] < d["depth"]:
                sel &= (gu + 0.5 - e["uv"][0]) ** 2 + (gv + 0.5 - e["uv"][1]) ** 2 > (1.05 * e["r_px"]) ** 2
        px = pix[gv[sel], gu[sel]]
        d["kind"], d["colour"], d["white"] = classify(px, b0) if len(px) >= 6 else ("solid", None, 0.0)
    return out


def classify(px: np.ndarray, b0: float):
    """A ball's kind (cue, eight, stripe, solid), its colour (the median of its coloured pixels) and its white share."""
    hi, lo = px.max(axis=1), px.min(axis=1)
    sat = (hi - lo) / np.maximum(hi, 1.0)
    dark = hi < 0.2 * b0
    white = (sat < 0.25) & ~dark
    coloured = (sat > 0.4) & ~dark
    wf, df, cf = float(white.mean()), float(dark.mean()), float(coloured.mean())
    colour = tuple(float(v) for v in np.median(px[coloured], axis=0)) if coloured.sum() >= 4 else None
    if wf > 0.75 and cf < 0.05:
        kind = "cue"
    elif df > 0.45:
        kind = "eight"
    elif wf > 0.2:
        kind = "stripe"
    else:
        kind = "solid"
    return kind, colour, wf


def _chroma(c) -> np.ndarray:
    c = np.asarray(c, float)
    return c / max(c.sum(), 1.0)


def _apart(d: dict, xy) -> float:
    """How far xy lies from detection d, in d's own pixels on the table (along and across its line of sight)."""
    a = np.array(d["xy"]) - np.array(d["from"])
    a /= max(float(np.linalg.norm(a)), 1e-9)
    r = np.array(xy) - np.array(d["xy"])
    along, across = abs(float(r @ a)), abs(float(r[0] * a[1] - r[1] * a[0]))
    return max(along / (0.012 + 4 * d["px_m"][0]), across / (0.012 + 4 * d["px_m"][1]))


def _rank(d: dict):
    """The view a ball is taken from: where it is not occluded (half its outline seen), the nearest; else the one
    that shows most of it."""
    return (d["occluded"], d["depth"] if not d["occluded"] else -d["seen"])


def fuse(views: list, on_table=None) -> dict:
    """{'cue': (x, y) or None, 'balls': {number: (x, y)}, 'kind': {number: kind}} from the detections of several
    views (detect()), the numbers among on_table (the service's list; default all)."""
    groups = []
    for d in sorted((d for v in views for d in v), key=_rank):   # the best first: each joins the group it fits
        fit = [(min(_apart(g[0], d["xy"]), _apart(d, g[0]["xy"])), g) for g in groups]   # within either's error
        fit = [f for f in fit if f[0] < 1.0]
        if fit:
            min(fit, key=lambda f: f[0])[1].append(d)
        else:
            groups.append([d])
    best = [min(g, key=_rank) for g in groups if max(d["seen"] for d in g) >= MIN_SEEN]
    cues = [b for b in best if b["kind"] == "cue"]
    cue = max(cues, key=lambda b: b["white"]) if cues else None
    allowed = {str(n) for n in on_table} if on_table else {str(i) for i in range(1, 16)}
    cands = []
    obj = [b for b in best if b is not cue]
    for i, b in enumerate(obj):                            # only numbers on the table: an extra group is no ball
        kind = "stripe" if b["kind"] == "cue" else b["kind"]    # a second all-white ball: a stripe seen on its cap
        if kind == "eight":
            if "8" in allowed:
                cands.append((0.0, i, "8"))
            continue
        for n, rgb in PALETTE.items():
            dist = float(np.linalg.norm(_chroma(b["colour"]) - _chroma(rgb))) if b["colour"] is not None else 1.0
            for num, other in ((n, kind != "solid"), (str(int(n) + 8), kind != "stripe")):
                if num in allowed:                         # the other kind's number too, after its own (KIND_MISS)
                    cands.append((dist + (KIND_MISS if other else 0.0), i, num))
    balls, kinds, used, done = {}, {}, set(), set()
    for dist, i, num in sorted(cands):                     # closest colours first
        if i in done or num in used:
            continue
        done.add(i)
        used.add(num)
        balls[num] = obj[i]["xy"]
        kinds[num] = "eight" if num == "8" else ("solid" if int(num) < 8 else "stripe")
    return {"cue": None if cue is None else cue["xy"], "balls": balls, "kind": kinds}


def perceive(observations: list, on_table=None) -> dict:
    """The table seen in these observations (each with its image and its camera: fuse(detect(...)))."""
    views = [detect(image(o), o["cameras"][0]) for o in observations if o.get("image_png_b64")]
    return fuse(views, on_table)
