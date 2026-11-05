"""The practice player's eyes: the balls on the table from its head camera's looks (an observation's PNG and its
camera: pose and intrinsics, /spec cameras). Written for the practice player; it shares no code with the platform's
detector or the reference.

  blobs     the pixels whose ray meets the plane of the balls' centres inside the table and whose colour is far from
            the cloth's (the cloth's colour: the median of the pixels inside the table), grouped (4-connected, at half
            resolution); a blob the size of k balls is split in k (k-means on its pixels)
  where     each blob's centroid's ray met with the plane of the balls' centres (z = BALL_Z)
  which     each blob's colour: its white, black and coloured shares and the coloured pixels' median colour, matched
            to the balls the state says are on the table (the cue ball white, the 8 black, the solids and stripes by
            colour, a stripe with more white)
  merge     the same ball in several looks (centres within MERGE_M): the look that sees it nearest and whole
"""
from __future__ import annotations

import base64
import io
import math

import numpy as np

R = 0.028575                       # the ball's radius (m)
W, L = 0.9906, 1.9812              # the playing surface
BALL_Z = 0.7686                    # the balls' centres above the floor
BLACK_V, GREY_SAT = 50, 45           # a pixel darker than BLACK_V is black, one less saturated than GREY_SAT white
CLOTH_DIST = 40.0                  # a pixel this far (RGB) from the cloth's colour is not cloth
MIN_SHARE = 0.25                   # a blob smaller than this share of a ball's expected area is noise
EDGE = R - 0.01                    # m: a blob's centre nearer a cushion than this is no ball
MERGE_M = 0.04                     # the same ball seen in two looks: centres this close
POCKET_R = 0.065                   # m: dark pixels this near a pocket's centre are the pocket
POCKETS_XY = ((0.0, 0.0), (0.0, L / 2), (0.0, L), (W, 0.0), (W, L / 2), (W, L))

# the balls' colours as the head camera shows them: the median of a ball's coloured pixels (measured on looks of
# random layouts; screen/practice_player_eyes.py measures them); a stripe's band is lit brighter than a solid
COLOURS = {1: (162, 129, 12), 2: (14, 34, 107), 3: (137, 19, 19), 4: (73, 28, 113), 5: (143, 68, 14),
           6: (12, 99, 52), 7: (103, 23, 26), 9: (232, 186, 18), 10: (18, 44, 131), 11: (191, 28, 28),
           12: (67, 26, 105), 13: (207, 103, 21), 14: (14, 107, 58), 15: (120, 26, 30)}
STRIPE_WHITE = 0.30                # a coloured ball with more white than this share is a stripe
CUE_WHITE = 0.6                    # the cue ball: at least this share white (or grey)
COLOURED = 0.12                    # an object ball (not the 8): at least this share coloured
EIGHT_BLACK = 0.45                 # the 8: at least this share black


def decode(observation: dict) -> tuple[np.ndarray, dict]:
    """(RGB image, camera) of an observation."""
    from PIL import Image
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(observation["image_png_b64"]))).convert("RGB"))
    return img, observation["cameras"][0]


class Camera:
    def __init__(self, cam: dict):
        self.p = np.asarray(cam["position_world"], float)
        self.R = np.asarray(cam["R_world_to_camera"], float)
        self.f = np.array([cam["fx"], cam["fy"]], float)
        self.c = np.array([cam["cx"], cam["cy"]], float)

    def rays(self, uv: np.ndarray) -> np.ndarray:
        """World directions of pixels uv (n x 2)."""
        x = np.column_stack([(uv - self.c) / self.f, np.ones(len(uv))])
        return x @ self.R                              # R^T x, row-wise

    def on_plane(self, uv: np.ndarray, z: float) -> np.ndarray:
        """Where the pixels' rays meet the plane at height z (n x 2; nan where they do not, going up)."""
        d = self.rays(uv)
        t = (z - self.p[2]) / np.where(d[:, 2] < -1e-9, d[:, 2], np.nan)
        return self.p[:2] + t[:, None] * d[:, :2]

    def radius_px(self, xy: np.ndarray) -> np.ndarray:
        """A ball's radius in pixels with its centre at xy (n x 2)."""
        dist = np.linalg.norm(np.column_stack([xy, np.full(len(xy), BALL_Z)]) - self.p, axis=1)
        return self.f[0] * R / dist


def _label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected components of a boolean mask (two passes with union-find over runs)."""
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    parent = [0]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    prev = []                                          # the previous row's runs: (x0, x1, label)
    for y in range(h):
        row = mask[y]
        if not row.any():
            prev = []
            continue
        edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
        runs = []
        j = 0
        for x0, x1 in zip(edges[::2], edges[1::2]):
            lbl = 0
            while j < len(prev) and prev[j][1] <= x0:
                j += 1
            k = j
            while k < len(prev) and prev[k][0] < x1:
                if lbl == 0:
                    lbl = find(prev[k][2])
                else:
                    a, b = find(lbl), find(prev[k][2])
                    if a != b:
                        parent[max(a, b)] = min(a, b)
                        lbl = min(a, b)
                k += 1
            if lbl == 0:
                lbl = len(parent)
                parent.append(lbl)
            lab[y, x0:x1] = lbl
            runs.append((x0, x1, lbl))
        prev = runs
    roots = np.array([find(i) for i in range(len(parent))], np.int32)
    uniq, inv = np.unique(roots, return_inverse=True)
    return inv.astype(np.int32)[lab] if len(parent) > 1 else lab, len(uniq) - 1


def _kmeans(pts: np.ndarray, k: int, iters: int = 12) -> np.ndarray:
    """Labels of pts (n x 2) in k clusters (k-means from the farthest-point start)."""
    c = [pts[np.argmin(pts[:, 0])]]
    for _ in range(k - 1):
        c.append(pts[np.argmax(np.min(np.linalg.norm(pts[:, None] - np.array(c)[None], axis=2), axis=1))])
    c = np.array(c, float)
    for _ in range(iters):
        lab = np.argmin(np.linalg.norm(pts[:, None] - c[None], axis=2), axis=1)
        c = np.array([pts[lab == i].mean(0) if (lab == i).any() else c[i] for i in range(k)])
    return lab


def blobs(img: np.ndarray, cam: dict, step: int = 2) -> list[dict]:
    """The ball-like blobs of one look: [{xy, area_share, dist, white, black, colour}]."""
    C = Camera(cam)
    im = img[::step, ::step].astype(np.int32)
    h, w = im.shape[:2]
    vv, uu = np.mgrid[0:h, 0:w]
    uv = np.column_stack([uu.ravel(), vv.ravel()]).astype(float) * step + step / 2
    xy = C.on_plane(uv, BALL_Z)
    inside = ((xy[:, 0] > -0.005) & (xy[:, 0] < W + 0.005) & (xy[:, 1] > -0.005) & (xy[:, 1] < L + 0.005))
    pix = im.reshape(-1, 3)
    if inside.sum() < 50:
        return []
    cloth = np.median(pix[inside], axis=0)
    far = np.linalg.norm(pix - cloth, axis=1) > CLOTH_DIST
    dark = pix.max(1) < 45
    for px, py in POCKETS_XY:                          # the pockets' holes (dark) are no balls
        near = np.hypot(xy[:, 0] - px, xy[:, 1] - py) < POCKET_R
        far &= ~(near & dark)
    mask = (inside & far).reshape(h, w)
    lab, n = _label(mask)
    out = []
    flat = lab.ravel()
    order = np.argsort(flat, kind="stable")
    bounds = np.searchsorted(flat[order], np.arange(1, n + 2))
    for i in range(n):
        idx = order[bounds[i]:bounds[i + 1]]
        if len(idx) < 4:
            continue
        p_uv = uv[idx]
        c_xy = C.on_plane(p_uv.mean(0)[None], BALL_Z)[0]
        if not np.isfinite(c_xy).all():
            continue
        expect = math.pi * float(C.radius_px(c_xy[None])[0]) ** 2 / step ** 2
        k = max(1, int(round(len(idx) / expect))) if len(idx) > 1.6 * expect else 1
        parts = [idx] if k == 1 else [idx[_kmeans(p_uv, k) == j] for j in range(k)]
        for part in parts:
            if len(part) < MIN_SHARE * expect:
                continue
            cxy = C.on_plane(uv[part].mean(0)[None], BALL_Z)[0]
            if not (EDGE < cxy[0] < W - EDGE and EDGE < cxy[1] < L - EDGE):
                continue                               # the dark pocket jaws and cushion bases (no ball's centre)
            px_ = pix[part]
            val, sat = px_.max(1), px_.max(1) - px_.min(1)
            black = val < BLACK_V
            white = ~black & (sat < GREY_SAT)            # white or its shaded grey
            col = ~black & ~white
            out.append({"xy": cxy, "area_share": len(part) / expect, "dist": float(np.linalg.norm(
                np.array([cxy[0], cxy[1], BALL_Z]) - C.p)), "white": float(white.mean()),
                "black": float(black.mean()), "n_col": int(col.sum()),
                "colour": np.median(px_[col], axis=0) if col.sum() >= 3 else None})
    return out


def merge(views: list[list[dict]]) -> list[dict]:
    """One blob per ball over the looks: the blobs within MERGE_M of each other, the best seen kept (whole: its area
    share near 1, then the nearest)."""
    every = sorted((b for v in views for b in v), key=lambda b: (abs(b["area_share"] - 1.0) > 0.35, b["dist"]))
    kept: list[dict] = []
    for b in every:
        if all(np.linalg.norm(b["xy"] - k["xy"]) > MERGE_M for k in kept):
            kept.append(b)
    return kept


def _colour_cost(c, ref) -> float:
    """How far two colours are: their shades (each over its brightest channel) and their brightness."""
    c, ref = np.asarray(c, float) + 1.0, np.asarray(ref, float) + 1.0
    return float(np.linalg.norm(c / c.max() - ref / ref.max()) * 3.0 + abs(math.log(c.max() / ref.max())) * 2.0)


def _cost(b: dict, ball: str) -> float:
    """How unlike ball (its number, or "cue") the blob b looks (0: alike)."""
    col = max(0.0, 1.0 - b["white"] - b["black"])
    if ball == "cue":                                  # white and grey, almost nothing coloured
        return max(0.0, CUE_WHITE - b["white"]) * 4 + b["black"] * 2 + col * 6
    n = int(ball)
    if n == 8:
        return max(0.0, EIGHT_BLACK - b["black"]) * 4 + b["white"] * 0.5
    if b["colour"] is None:
        return 3.0
    stripe = b["white"] > STRIPE_WHITE
    return _colour_cost(b["colour"], COLOURS[n]) + (0.0 if stripe == (n > 8) else 0.8) + b["black"] * 2 + \
        max(0.0, b["white"] - 0.8) * 4 + max(0.0, COLOURED - col) * 10


def identify(blobs_: list[dict], on_table: list[str]) -> dict:
    """{ball: (x, y)} for the balls the state says are on the table, each matched to the blob it looks most like
    (greedy over all pairs, cheapest first); a ball no blob matches is left out."""
    pairs = sorted((_cost(b, ball), i, ball) for i, b in enumerate(blobs_) for ball in on_table)
    used, out = set(), {}
    for cost, i, ball in pairs:
        if i in used or ball in out or cost > 2.5:
            continue
        used.add(i)
        out[ball] = (float(np.clip(blobs_[i]["xy"][0], R, W - R)), float(np.clip(blobs_[i]["xy"][1], R, L - R)))
    return out


def table(observations: list[dict], on_table: list[str]) -> dict:
    """The balls on the table from the looks' observations: {ball: (x, y)} ("cue" for the cue ball)."""
    views = []
    for o in observations:
        img, cam = decode(o)
        views.append(blobs(img, cam))
    return identify(merge(views), on_table)
