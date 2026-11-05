"""The practice player's eyes: the stones from the house camera tile of an observation (numpy and pillow only).

The house camera looks straight down on the far house (/spec cameras: its position, focal length and principal point;
image up = +y, image right = +x). Every stone has a grey granite ring around its coloured top, so a stone is where the
grey pixels form a full ring of the stone's size: the grey mask is correlated with that ring (FFT), the peaks are the
stone centres (refined to sub-pixel by a parabola), the colour inside the ring says the team, and the centre is
back-projected to the plane of the granite's top face.
"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

STONE_R = 0.145             # m (/spec sheet)
TOP_R = 0.105               # m: the coloured top inside the grey ring (measured on the rendered stone)
RING_Z = 0.107              # m: the granite's top face, the plane of the grey ring
MIN_SCORE = 0.55            # share of the ring's pixels that must be grey


def camera(spec: dict, name: str = "house") -> dict:
    return next(c for c in spec["cameras"] if c["name"] == name)


def tile(obs: dict, name: str = "house") -> np.ndarray:
    """The named camera's tile of the observation's PNG as an (h, w, 3) int array."""
    t = next(t for t in obs["tiles"] if t["camera"] == name)
    img = Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB")
    a = np.asarray(img, dtype=np.int16)
    return a[t["y"]:t["y"] + t["height"], t["x"]:t["x"] + t["width"]]


def grey_mask(a: np.ndarray) -> np.ndarray:
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return ((np.abs(r - g) <= 14) & (b - r >= 2) & (b - r <= 26) & (r >= 140) & (r <= 228)).astype(np.float32)


def ring_kernel(shape, r_in: float, r_out: float) -> np.ndarray:
    """The ring centred at pixel (0, 0) of an array of `shape` (wrapped), normalised to sum 1."""
    h, w = shape
    v = np.minimum(np.arange(h), h - np.arange(h))[:, None]
    u = np.minimum(np.arange(w), w - np.arange(w))[None, :]
    d = np.hypot(u, v)
    k = ((d >= r_in) & (d <= r_out)).astype(np.float32)
    return k / k.sum()


def _sub(f_m, f_0, f_p) -> float:
    den = f_m - 2.0 * f_0 + f_p
    return 0.0 if den >= 0 else 0.5 * (f_m - f_p) / den


def stones(obs: dict, spec: dict) -> list[tuple[float, float, str]]:
    """[(x, y, colour)] of the stones the house camera sees (colour "yellow" or "red")."""
    cam = camera(spec)
    a = tile(obs)
    f = float(cam["focal_px"])
    cx, cy = (float(p) for p in cam["principal_point_px"])
    s = f / (float(cam["pos"][2]) - RING_Z)                      # pixels per metre on the ring's plane
    mask = grey_mask(a)
    k = ring_kernel(mask.shape, TOP_R * s + 0.5, STONE_R * s - 0.5)
    score = np.fft.irfft2(np.fft.rfft2(mask) * np.fft.rfft2(k), s=mask.shape)
    vs, us = np.nonzero(score >= MIN_SCORE)
    order = np.argsort(-score[vs, us])
    min_d = 1.6 * STONE_R * s
    found, out = [], []
    h, w = score.shape
    for i in order:
        v, u = int(vs[i]), int(us[i])
        if any((u - fu) ** 2 + (v - fv) ** 2 < min_d * min_d for fu, fv in found):
            continue
        found.append((u, v))
        if not (0 < u < w - 1 and 0 < v < h - 1):
            continue
        du = _sub(score[v, u - 1], score[v, u], score[v, u + 1])
        dv = _sub(score[v - 1, u], score[v, u], score[v + 1, u])
        uc, vc = u + du, v + dv
        rr = int(round(0.6 * TOP_R * s))
        yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]
        sel = (xx * xx + yy * yy) <= rr * rr
        patch = a[max(0, v - rr):v + rr + 1, max(0, u - rr):u + rr + 1]
        if patch.shape[:2] != sel.shape:
            continue
        r_, g_, b_ = (float(c) for c in patch[sel].mean(axis=0))
        colour = "yellow" if (g_ > 150 and r_ > 150 and b_ < 150) else "red" if (r_ > 150 and g_ < 120) else None
        if colour is None:
            continue
        x = float(cam["pos"][0]) + (uc - cx) / s
        y = float(cam["pos"][1]) - (vc - cy) / s
        out.append((x, y, colour))
    return out
