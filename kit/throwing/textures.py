"""The venue's procedural textures (numpy, deterministic, no files): the grass of the infield and a crowd seated on the
stands, the synthetic surface of the track, the runway and the circles' apron, as PNG bytes for MuJoCo's asset
dictionary (World and the renderers' Scene take them by file name)."""
from __future__ import annotations

import functools
import struct
import zlib

import numpy as np

SEED = 2026


def png(rgb: np.ndarray) -> bytes:
    """An (h, w, 3) uint8 image as PNG bytes (no filtering)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + row.tobytes() for row in np.ascontiguousarray(rgb, np.uint8))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def tileable_noise(n: int, cells: int, g: np.random.Generator) -> np.ndarray:
    """Value noise on an n x n image that tiles: a cells x cells periodic lattice, smoothly interpolated; in [0, 1]."""
    lat = g.random((cells, cells))
    t = np.arange(n) * cells / n
    i0 = t.astype(int)
    f = t - i0
    f = f * f * (3 - 2 * f)
    i1 = (i0 + 1) % cells
    rows = lat[i0][:, i0] * (1 - f)[None, :] + lat[i0][:, i1] * f[None, :]
    rows1 = lat[i1][:, i0] * (1 - f)[None, :] + lat[i1][:, i1] * f[None, :]
    return rows * (1 - f)[:, None] + rows1 * f[:, None]


def grass(base, n: int = 512, seed: int = SEED) -> bytes:
    """Grass that tiles: `base` (rgb in 0-1) mottled at three scales, with fine blades."""
    g = np.random.default_rng(seed)
    m = sum(w * tileable_noise(n, c, g) for c, w in ((4, 0.5), (16, 0.3), (64, 0.2)))
    blades = g.random((n, n))
    lum = 0.9 + 0.2 * m + 0.08 * (blades - 0.5)
    rgb = np.clip(np.asarray(base, float)[None, None, :] * lum[:, :, None], 0, 1)
    return png((rgb * 255).round().astype(np.uint8))


def tartan(base, n: int = 256, seed: int = SEED + 2) -> bytes:
    """A synthetic track surface that tiles: `base` with its rubber granules and a faint mottle."""
    g = np.random.default_rng(seed)
    lum = 0.88 + 0.08 * tileable_noise(n, 8, g) + 0.16 * (g.random((n, n)) - 0.5)
    rgb = np.clip(np.asarray(base, float)[None, None, :] * lum[:, :, None], 0, 1)
    return png((rgb * 255).round().astype(np.uint8))


SHIRTS = [(0.92, 0.92, 0.9), (0.2, 0.3, 0.55), (0.85, 0.75, 0.25), (0.6, 0.75, 0.9), (0.25, 0.45, 0.3),
          (0.35, 0.35, 0.38), (0.75, 0.2, 0.2), (0.15, 0.15, 0.17), (0.5, 0.6, 0.7)]   # no orange, no magenta
SKIN = [(0.93, 0.78, 0.65), (0.82, 0.62, 0.48), (0.6, 0.43, 0.32), (0.4, 0.28, 0.2)]
HAIR = [(0.12, 0.1, 0.08), (0.3, 0.2, 0.12), (0.55, 0.45, 0.3), (0.2, 0.2, 0.2)]


def crowd(variant: int, seat=(0.24, 0.33, 0.5), people: int = 32, w: int = 24, h: int = 48) -> bytes:
    """A row of `people` spectators seated side by side (w x h pixels each, a riser's height), some seats empty:
    shirt, head and hair on the seat's colour; the texture is one row's riser, repeated along it."""
    g = np.random.default_rng(SEED + variant)
    img = np.empty((h, people * w, 3))
    img[:] = np.asarray(seat) * 0.8
    img[int(0.8 * h):] = np.asarray(seat)                                   # the seat's front edge
    yy, xx = np.mgrid[0:h, 0:w]
    for p in range(people):
        if g.random() < 0.12:
            continue                                                         # an empty seat
        x0 = p * w
        shirt, skin, hair = (np.asarray(c[g.integers(len(c))]) for c in (SHIRTS, SKIN, HAIR))
        body = (yy > 0.42 * h) & (yy < 0.82 * h) & (np.abs(xx - w / 2) < 0.38 * w)
        r = 0.2 * w
        cy = 0.28 * h + g.integers(-2, 3)
        head = (xx - w / 2) ** 2 + (yy - cy) ** 2 < r * r
        top = head & (yy < cy - 0.2 * r)
        cell = img[:, x0:x0 + w]
        cell[body] = shirt * (0.85 + 0.15 * g.random())
        cell[head] = skin
        cell[top] = hair
    return png((np.clip(img, 0, 1) * 255).round().astype(np.uint8))


@functools.lru_cache(maxsize=None)
def files() -> dict[str, bytes]:
    """The venue's textures by file name."""
    out = {f"venue_crowd{i}.png": crowd(i) for i in range(3)}
    out["venue_grass.png"] = grass((0.29, 0.47, 0.25))
    out["venue_stripe.png"] = grass((0.32, 0.51, 0.28), seed=SEED + 1)
    out["venue_tartan.png"] = tartan((0.66, 0.29, 0.22))
    out["venue_apron.png"] = tartan((0.52, 0.29, 0.25), seed=SEED + 3)
    return out
