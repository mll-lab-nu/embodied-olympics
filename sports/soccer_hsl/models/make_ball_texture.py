#!/usr/bin/env python3
"""Make ball_texture.png: the classic white football (a truncated icosahedron: 20 white hexagons, 12 black pentagons)
as a MuJoCo cube texture (one PNG, gridsize 3 x 4, gridlayout ".U..LFRB.D.."), soccer-rc-1 (RoboCup HSL Law 2.1: a FIFA
size 5 ball; HSL games use commercial balls, mostly white with a pattern). Deterministic; numpy + zlib only.

    python3 make_ball_texture.py [OUT.png] [--face N]

Each texel's direction is classified: inside one of the 12 spherical pentagons (black), on a panel seam (light grey,
2 mm wide on the 0.11 m ball), else white. Pentagon centres are the icosahedron's vertices; a pentagon's corners lie a
third of the way along the icosahedron's edges from its centre (the truncation)."""
from __future__ import annotations

import itertools
import struct
import sys
import zlib

import numpy as np

FACE = 256
BLACK, WHITE, SEAM = (22, 22, 24), (246, 246, 242), (200, 200, 196)
SEAM_RAD = 0.002 / 0.11 / 2                   # half the seam width, as an angle on the ball


def icosahedron():
    g = (1 + 5 ** 0.5) / 2
    v = []
    for a, b in itertools.product((-1, 1), repeat=2):
        v += [(0, a, b * g), (a, b * g, 0), (b * g, 0, a)]
    v = np.array(v, float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def panels():
    """The 32 panels as spherical polygons (unit corner vectors, counter-clockwise seen from outside): 12 pentagons,
    20 hexagons."""
    V = icosahedron()
    edge = np.min([np.linalg.norm(a - b) for a, b in itertools.combinations(V, 2)])
    nb = {i: [j for j in range(12) if j != i and abs(np.linalg.norm(V[i] - V[j]) - edge) < 1e-6] for i in range(12)}
    pts = {}

    def cut(i, j):                                  # the truncation point on edge i -> j, a third from i
        p = V[i] * 2 / 3 + V[j] / 3
        return p / np.linalg.norm(p)

    pent = []
    for i in range(12):
        c = V[i]
        ref = V[nb[i][0]] - np.dot(V[nb[i][0]], c) * c
        ref /= np.linalg.norm(ref)
        other = np.cross(c, ref)
        order = sorted(nb[i], key=lambda j: np.arctan2(np.dot(V[j], other), np.dot(V[j], ref)))
        pent.append(np.array([cut(i, j) for j in order]))
    faces = []
    for a, b, c in itertools.combinations(range(12), 3):
        if b in nb[a] and c in nb[a] and c in nb[b]:
            faces.append((a, b, c))
    hexes = []
    for a, b, c in faces:
        ring = [cut(a, b), cut(b, a), cut(b, c), cut(c, b), cut(c, a), cut(a, c)]
        cen = V[a] + V[b] + V[c]
        cen /= np.linalg.norm(cen)
        ref = ring[0] - np.dot(ring[0], cen) * cen
        ref /= np.linalg.norm(ref)
        other = np.cross(cen, ref)
        ring.sort(key=lambda p: np.arctan2(np.dot(p, other), np.dot(p, ref)))
        hexes.append(np.array(ring))
    return pent, hexes


def classify(d, pent, hexes):
    """colour of unit directions d (n, 3)."""
    out = np.empty((len(d), 3), np.uint8)
    out[:] = WHITE
    seam = np.zeros(len(d), bool)
    for poly, colour in [(p, BLACK) for p in pent] + [(h, None) for h in hexes]:
        inside = np.ones(len(d), bool)
        mind = np.full(len(d), 9.0)
        for k in range(len(poly)):
            a, b = poly[k], poly[(k + 1) % len(poly)]
            n = np.cross(a, b)
            n /= np.linalg.norm(n)
            s = d @ n                                 # > 0 inside (counter-clockwise from outside)
            inside &= s > 0
            mind = np.minimum(mind, np.abs(s))
        if colour is not None:
            out[inside] = colour
        seam |= inside & (mind < SEAM_RAD)
    out[seam] = SEAM
    return out


def face_dirs(face, n=FACE):
    """OpenGL cube-map directions of a face's texels (row 0 at the top): +X, -X, +Y, -Y, +Z, -Z."""
    s = (np.arange(n) + 0.5) / n * 2 - 1
    sc, tc = np.meshgrid(s, s)                        # sc along the row (u), tc down the image (v)
    one = np.ones_like(sc)
    d = {"+X": (one, -tc, -sc), "-X": (-one, -tc, sc), "+Y": (sc, one, tc), "-Y": (sc, -one, -tc),
         "+Z": (sc, -tc, one), "-Z": (-sc, -tc, -one)}[face]
    d = np.stack(d, -1).reshape(-1, 3)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def png(path, img):
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(t, data):
        c = struct.pack(">I", len(data)) + t + data
        return c + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
                chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


# MuJoCo's cube faces in a grid file: R(ight) L(eft) U(p) D(own) F(ront) B(ack) = +X -X +Y -Y +Z -Z
LAYOUT = ".U..LFRB.D.."
FACE_OF = {"R": "+X", "L": "-X", "U": "+Y", "D": "-Y", "F": "+Z", "B": "-Z"}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "ball_texture.png"
    pent, hexes = panels()
    assert len(pent) == 12 and len(hexes) == 20
    img = np.full((3 * FACE, 4 * FACE, 3), 128, np.uint8)
    for i, ch in enumerate(LAYOUT):
        if ch == ".":
            continue
        r, c = divmod(i, 4)
        img[r * FACE:(r + 1) * FACE, c * FACE:(c + 1) * FACE] = classify(face_dirs(FACE_OF[ch]), pent, hexes).reshape(
            FACE, FACE, 3)
    png(out, img)
    black = float(np.mean(np.all(img == BLACK, -1)))
    print(out, img.shape, "black fraction of the grid", round(black, 3))


if __name__ == "__main__":
    main()
