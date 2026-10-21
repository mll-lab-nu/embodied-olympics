"""The reference skill's perception: a copy of the built-in players' (builtin_players.py: set_table, TopCamera,
perceive, top_image and their constants; re-copy it if that changes). Ball centres from the overhead camera's tile of
the observation PNG (its pose and intrinsics in the observation's `cameras`, the pockets from /spec table): a distance
transform of the non-cloth pixels finds each ball's disc, the centroid of its pixels refines it, back-projected to the
plane z = R; each ball's number from its colours and the numbers on the table. numpy, PIL and scipy only."""
import base64
import io
import math

import numpy as np
from PIL import Image
from scipy import ndimage

W, L, R = 0.9906, 1.9812, 0.028575
CLOTH = np.array([38, 110, 150], dtype=float)
CUSHION = np.array([28, 88, 122], dtype=float)
PALETTE = {"1": (250, 200, 20), "2": (30, 70, 210), "3": (215, 30, 30), "4": (110, 40, 160), "5": (255, 120, 20),
           "6": (20, 140, 40), "7": (120, 20, 30)}       # solid n and stripe n + 8 share a colour
POCKET_XY = {"lb": (0.0, 0.0), "rb": (W, 0.0), "lt": (0.0, L), "rt": (W, L), "lc": (0.0, L / 2), "rc": (W, L / 2)}
POCKET_R = {k: 0.07 for k in POCKET_XY}          # replaced by the pockets of `game spec` (set_table)
POCKET_C = {k: np.array(v) for k, v in POCKET_XY.items()}


def set_table(spec_table: dict) -> None:
    for k, p in spec_table["pockets"].items():
        POCKET_R[k] = float(p["radius"]); POCKET_C[k] = np.array(p["centre_xy"], dtype=float)


class TopCamera:
    def __init__(self, info: dict):
        self.pos = np.array(info["position_world"], dtype=float)
        self.Rwc = np.array(info["R_world_to_camera"], dtype=float)
        self.fx, self.fy, self.cx, self.cy = info["fx"], info["fy"], info["cx"], info["cy"]

    def project(self, p):
        c = self.Rwc @ (np.asarray(p, dtype=float) - self.pos)
        return np.array([self.fx * c[0] / c[2] + self.cx, self.fy * c[1] / c[2] + self.cy]), c[2]

    def ray_to_plane(self, u, v, z):
        d = self.Rwc.T @ np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        t = (z - self.pos[2]) / d[2]
        return (self.pos + t * d)[:2]


def perceive(png, cam_info: dict, on_table=None):
    """{'cue': (x, y) or None, 'balls': {number: (x, y)}, 'kind': {number: 'solid'|'stripe'|'eight'}}.
    on_table: the numbers the service reports as on the table (used to match colours to numbers)."""
    cam = TopCamera(cam_info)
    im = png if isinstance(png, Image.Image) else Image.open(io.BytesIO(png))       # PNG bytes or an image
    img = np.asarray(im.convert("RGB"), dtype=float)
    H, Wd = img.shape[:2]
    _, depth = cam.project([W / 2, L / 2, R])
    r_px = cam.fx * R / math.sqrt(depth * depth - R * R)
    vv, uu = np.mgrid[0:H, 0:Wd]
    c0, c1 = cam.project([0, 0, 0.0])[0], cam.project([W, L, 0.0])[0]
    umin, umax = sorted([c0[0], c1[0]]); vmin, vmax = sorted([c0[1], c1[1]])
    m = r_px                                     # a ball in the jaws overlaps the cushion nose line
    surf = (uu >= umin - m) & (uu <= umax + m) & (vv >= vmin - m) & (vv <= vmax + m)
    hole = np.zeros_like(surf)
    for k, c in POCKET_C.items():
        (pu, pv), _ = cam.project([c[0], c[1], 0.0])
        rp = cam.fx * POCKET_R[k] / depth
        hole |= (uu - pu) ** 2 + (vv - pv) ** 2 < rp * rp
    diff = np.abs(img - CLOTH).max(axis=2)
    diff_c = np.abs(img - CUSHION).max(axis=2)
    mask = surf & (diff > 45) & (diff_c > 30) & ~(hole & (img.max(axis=2) < 40))   # cloth, cushions, pockets
    mask = ndimage.binary_fill_holes(mask)       # black numbers inside a ball near a pocket
    dt = ndimage.distance_transform_edt(mask)
    peaks = (dt >= 0.7 * r_px) & (dt == ndimage.maximum_filter(dt, size=int(r_px)))
    lab, n = ndimage.label(peaks)
    cands = ndimage.center_of_mass(peaks, lab, range(1, n + 1)) if n else []
    cands = sorted(((dt[int(round(a)), int(round(b))], a, b) for a, b in cands), reverse=True)
    centres = []
    for _, a, b in cands:                        # non-maximum suppression: one per ball
        if all((a - c[0]) ** 2 + (b - c[1]) ** 2 > (1.3 * r_px) ** 2 for c in centres):
            centres.append([a, b])
    for _ in range(3):                           # refine: centroid of the pixels nearer to this centre than to others
        new = []
        for i, (a, b) in enumerate(centres):
            v0, v1, u0, u1 = int(a - r_px - 2), int(a + r_px + 3), int(b - r_px - 2), int(b + r_px + 3)
            gv, gu = np.mgrid[max(v0, 0):min(v1, H), max(u0, 0):min(u1, Wd)]
            sel = mask[gv, gu] & ((gv - a) ** 2 + (gu - b) ** 2 <= r_px ** 2)
            for j, (c, d) in enumerate(centres):
                if j != i:
                    sel &= (gv - a) ** 2 + (gu - b) ** 2 < (gv - c) ** 2 + (gu - d) ** 2
            new.append([float(gv[sel].mean()), float(gu[sel].mean())] if sel.sum() > 20 else [a, b])
        centres = new
    found = []
    for a, b in centres:
        gv, gu = np.mgrid[int(a - r_px):int(a + r_px) + 1, int(b - r_px):int(b + r_px) + 1]
        rr = np.hypot(gv - a, gu - b)
        sel = (rr > 0.55 * r_px) & (rr < 0.88 * r_px)
        ring = img[gv[sel], gu[sel]]
        white = (ring.min(axis=1) > 205) & (ring.max(axis=1) - ring.min(axis=1) < 40)
        dark = ring.max(axis=1) < 60
        disc = img[gv[rr < 0.88 * r_px], gu[rr < 0.88 * r_px]]
        coloured = (disc.max(axis=1) - disc.min(axis=1)) > 70
        col = np.median(ring[(ring.max(axis=1) - ring.min(axis=1)) > 60], axis=0) if (
            ((ring.max(axis=1) - ring.min(axis=1)) > 60).sum() > 5) else np.median(ring, axis=0)
        if white.mean() > 0.85 and coloured.mean() < 0.04:
            kind = "cue"
        elif dark.mean() > 0.5:
            kind = "eight"
        elif white.mean() > 0.25:
            kind = "stripe"
        else:
            kind = "solid"
        xy = cam.ray_to_plane(b + 0.5, a + 0.5, R)
        found.append((kind, (float(xy[0]), float(xy[1])), float(white.mean()), col))
    cues = [f for f in found if f[0] == "cue"]
    cue = max(cues, key=lambda f: f[2])[1] if cues else None
    allowed = set(on_table) if on_table else {str(i) for i in range(1, 16)}
    cands = []                                   # (colour distance, index, number)
    obj = [f for f in found if not (f[0] == "cue" and f[1] == cue)]
    for i, (k, xy, _, col) in enumerate(obj):
        k = "stripe" if k == "cue" else k        # a second all-white ball can only be a stripe seen from its cap
        if k == "eight":
            cands.append((0.0, i, "8"))
            continue
        for n, rgb in PALETTE.items():
            num = n if k == "solid" else str(int(n) + 8)
            cands.append((float(np.linalg.norm(np.asarray(col, float) - np.asarray(rgb, float))) + (0 if num in allowed else 1e4),
                          i, num))
    balls, kind, used, done = {}, {}, set(), set()
    for d, i, num in sorted(cands):              # greedy matching of seen balls to numbers, closest colours first
        if i in done or num in used:
            continue
        done.add(i); used.add(num)
        balls[num] = obj[i][1]
        kind[num] = "eight" if num == "8" else ("solid" if int(num) < 8 else "stripe")
    return {"cue": cue, "balls": balls, "kind": kind}


def top_image(obs: dict):
    """The `top` tile of the observation PNG."""
    img = Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB")
    t = next(t for t in obs["tiles"] if t["camera"] == "top")
    return img.crop((t["x"], t["y"], t["x"] + t["width"], t["y"] + t["height"]))
