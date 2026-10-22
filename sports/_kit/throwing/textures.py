"""The venue's procedural textures (numpy, deterministic, no files): the grass of the infield, the synthetic surface of
the track, the runway and the circles' apron, a crowd seated in the stands (rows of spectators with aisles), the
event's name on the scoreboard and on the LED boards (a 5 x 7 font: smooth, or as LED dots), the distances on the
boards, the open stadium's sky (a cube map with clouds) and the windows of the city's towers; as PNG bytes for MuJoCo's
asset dictionary (World and the renderers' Scene take them by file name). Nothing orange or magenta (the windsocks'
and the peg's colours)."""
from __future__ import annotations

import functools
import struct
import zlib

import numpy as np

SEED = 2026


def png(rgb: np.ndarray, level: int = 6) -> bytes:
    """An (h, w, 3) image (uint8, or float in 0-1) as PNG bytes (no filtering)."""
    if rgb.dtype != np.uint8:
        rgb = (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + row.tobytes() for row in np.ascontiguousarray(rgb))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, level)) + chunk(b"IEND", b""))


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


def sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """A periodic image (n x n) at (u, v) in image widths (u across, v down), bilinear."""
    n = img.shape[0]
    x, y = u * n, v * n
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - xi, y - yi
    x0, y0, x1, y1 = xi % n, yi % n, (xi + 1) % n, (yi + 1) % n
    return ((img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy)
            + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy)


def grass(base, n: int = 512, seed: int = SEED) -> bytes:
    """Grass that tiles: `base` (rgb in 0-1) mottled at three scales, with fine blades."""
    g = np.random.default_rng(seed)
    m = sum(w * tileable_noise(n, c, g) for c, w in ((4, 0.5), (16, 0.3), (64, 0.2)))
    blades = g.random((n, n))
    lum = 0.9 + 0.2 * m + 0.1 * (blades - 0.5)
    return png(np.asarray(base, float)[None, None, :] * lum[:, :, None])


def tartan(base, n: int = 256, seed: int = SEED + 2) -> bytes:
    """A synthetic track surface that tiles: `base` with its rubber granules and a faint mottle."""
    g = np.random.default_rng(seed)
    lum = 0.88 + 0.08 * tileable_noise(n, 8, g) + 0.16 * (g.random((n, n)) - 0.5)
    return png(np.asarray(base, float)[None, None, :] * lum[:, :, None])


# ------------------------------------------------------------------------------------------------ the crowd
SHIRTS = [(0.93, 0.93, 0.91), (0.9, 0.9, 0.88), (0.13, 0.14, 0.17), (0.18, 0.24, 0.45), (0.3, 0.45, 0.72),
          (0.62, 0.74, 0.88), (0.72, 0.16, 0.18), (0.55, 0.12, 0.16), (0.2, 0.46, 0.3), (0.85, 0.78, 0.3),
          (0.45, 0.46, 0.5), (0.68, 0.68, 0.66), (0.12, 0.42, 0.48), (0.35, 0.25, 0.45), (0.8, 0.82, 0.86)]
SKIN = [(0.93, 0.78, 0.66), (0.86, 0.68, 0.55), (0.72, 0.53, 0.4), (0.55, 0.38, 0.27), (0.38, 0.26, 0.19)]
HAIR = [(0.1, 0.08, 0.07), (0.22, 0.15, 0.1), (0.42, 0.3, 0.18), (0.68, 0.58, 0.4), (0.55, 0.55, 0.55)]
SEAT = (0.13, 0.26, 0.5)                 # the stands' seats (blue)
CROWD = {"seats": 48, "rows": 8, "w": 20, "h": 22, "aisle_every": 24, "aisle_w": 2}   # one tile: seats x rows; px each
SEAT_M = 0.55                            # a seat's width (m)


def crowd(seed: int, seat=SEAT, full: float = 0.9) -> bytes:
    """A tile of the stands as seen from the field, drawn on their slope: CROWD rows (image top = up the stands), each
    a band of what shows above the row in front: heads and shoulders, or an empty seat's back; an aisle of steps every
    `aisle_every` seats; `full` of the seats taken, some spectators standing or raising their arms. It repeats along the
    stands and up them."""
    g = np.random.default_rng(SEED + 100 + seed)
    c = CROWD
    w, h, n, rows = c["w"], c["h"], c["seats"], c["rows"]
    seat = np.asarray(seat)
    img = np.empty((h * rows, w * n, 3))
    img[:] = seat * 0.4                                                    # between people: the rows behind, in shade
    py, px = np.mgrid[0:h, 0:w] + 0.5
    lit = (1.06 - 0.2 * py / h)[:, :, None]                                # lit from above
    aisle = np.zeros(n, bool)
    for a in range(0, n, c["aisle_every"]):
        aisle[a:a + c["aisle_w"]] = True
    for r in range(rows):
        for k in np.flatnonzero(~aisle):
            cell = img[r * h:(r + 1) * h, k * w:(k + 1) * w]
            if g.random() > full:                                          # an empty seat: its back
                back = (py > 0.42 * h) & (np.abs(px - w / 2) < 0.4 * w)
                cell[back] = (seat * lit)[back]
                continue
            up = 0.17 if g.random() < 0.05 else 0.0                       # standing
            cx, cy = w / 2 + g.uniform(-0.1, 0.1) * w, (0.3 - up + g.uniform(-0.05, 0.05)) * h
            shirt, skin, hair = (np.asarray(p[g.integers(len(p))]) for p in (SHIRTS, SKIN, HAIR))
            body = (py > cy + 0.22 * h) & (np.abs(px - cx) < 0.4 * w)
            body &= ~((py < cy + 0.32 * h) & (np.abs(px - cx) > 0.3 * w))   # round shoulders
            rh = g.uniform(0.17, 0.2) * w
            head = (px - cx) ** 2 + (py - cy) ** 2 < rh ** 2
            cap = head & (py < cy - 0.2 * rh + g.uniform(-0.8, 0.8))
            shirt = 0.75 * shirt + 0.25 * shirt.mean()                     # a little muted in the sun's haze
            cell[body] = (shirt * lit)[body] * g.uniform(0.88, 1.0)
            cell[head] = skin
            cell[cap] = hair if g.random() > 0.12 else shirt * 0.9         # some wear a cap
            if g.random() < 0.07:                                          # arms up
                arms = (py < cy + 0.25 * h) & (np.abs(np.abs(px - cx) - 0.38 * w) < 0.08 * w)
                cell[arms] = skin
    for k in np.flatnonzero(aisle):                                        # the aisles: concrete steps, two a row
        col = img[:, k * w:(k + 1) * w]
        col[:] = 0.58
        col[(np.arange(h * rows) % (h / 2)) > 0.8 * (h / 2)] = 0.38
    noise = np.random.default_rng(SEED + 200 + seed).normal(0, 0.03, (img.shape[0], img.shape[1], 1))
    return png(img * (1 + noise))


# ------------------------------------------------------------------------------------------------ lettering
FONT = {   # 5 x 7
    "A": "01110 10001 10001 11111 10001 10001 10001", "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110", "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111", "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111", "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110", "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001", "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001", "N": "10001 10001 11001 10101 10011 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110", "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101", "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110", "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110", "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 10101 01010", "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100", "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10001 10001 10001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111", "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00010 01100",
    " ": "00000 00000 00000 00000 00000 00000 00000", ".": "00000 00000 00000 00000 00000 01100 01100",
    "-": "00000 00000 00000 11111 00000 00000 00000"}


def glyphs(text: str) -> np.ndarray:
    """The 7-row cell grid of `text` (5 columns a character, 1 between characters)."""
    cols = []
    for i, ch in enumerate(text.upper()):
        if i:
            cols.append(np.zeros((7, 1)))
        cols.append(np.array([[int(b) for b in row] for row in FONT[ch].split()], float))
    return np.concatenate(cols, axis=1)


def _blur(a: np.ndarray, r: int) -> np.ndarray:
    """A box blur of radius r along both axes (edges clamped)."""
    for ax in (0, 1):
        c = np.cumsum(np.pad(a, [(r + 1, r) if k == ax else (0, 0) for k in range(2)], mode="edge"), axis=ax)
        hi, lo = [slice(None)] * 2, [slice(None)] * 2
        hi[ax], lo[ax] = slice(2 * r + 1, None), slice(0, -2 * r - 1)
        a = (c[tuple(hi)] - c[tuple(lo)]) / (2 * r + 1)
    return a


def text_mask(text: str, cell: int) -> np.ndarray:
    """`text` in a bold rounded face, `cell` px a font cell (7 cells high); coverage in [0, 1], anti-aliased."""
    k = 4                                                                  # supersampling
    big = np.kron(glyphs(text), np.ones((cell * k, cell * k)))
    big = np.pad(big, cell * k)
    soft = _blur(_blur(big, int(0.3 * cell * k)), int(0.3 * cell * k))
    sharp = np.clip((soft - 0.42) * 6, 0, 1)
    hh, ww = sharp.shape[0] // k, sharp.shape[1] // k
    return sharp[:hh * k, :ww * k].reshape(hh, k, ww, k).mean(axis=(1, 3))


def led_mask(text: str, pitch: int) -> tuple[np.ndarray, np.ndarray]:
    """`text` as an LED matrix, `pitch` px between dots: (lit dots, every dot) coverage in [0, 1], with a dot's margin
    around the text."""
    grid = np.pad(glyphs(text), 1)
    k = 4
    p = pitch * k
    yy, xx = np.mgrid[0:p, 0:p]
    dot = (((yy - p / 2 + 0.5) ** 2 + (xx - p / 2 + 0.5) ** 2) < (0.4 * p) ** 2).astype(float)
    lit, every = np.kron(grid, dot), np.kron(np.ones_like(grid), dot)
    shrink = lambda a: a.reshape(a.shape[0] // k, k, a.shape[1] // k, k).mean(axis=(1, 3))   # noqa: E731
    return shrink(lit), shrink(every)


def _place(canvas: np.ndarray, mask: np.ndarray, colour, cy: float, cx: float | None = None,
           left: float | None = None) -> None:
    """Paint `mask` (coverage) in `colour` on `canvas`, centred at row cy and column cx (default the middle), or
    starting at column `left`."""
    mh, mw = mask.shape
    y0 = int(round(cy - mh / 2))
    x0 = int(round(left if left is not None else (canvas.shape[1] if cx is None else 2 * cx) / 2 - mw / 2))
    ys, xs = slice(max(0, y0), min(canvas.shape[0], y0 + mh)), slice(max(0, x0), min(canvas.shape[1], x0 + mw))
    m = mask[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0, None]
    canvas[ys, xs] = canvas[ys, xs] * (1 - m) + np.asarray(colour) * m


def scoreboard(title: str, rows: tuple = (), w: int = 1024, h: int = 400) -> bytes:
    """The video board: the event's name (a line a word) in white LED dots on a dark screen, a thin band above and
    below; with `rows` (lines of text: the marks) the name on one line above them."""
    img = np.empty((h, w, 3))
    img[:] = (0.035, 0.045, 0.07)
    img[: h // 14] = img[-h // 14:] = (0.08, 0.2, 0.42)
    if rows:
        lines = [title] + list(rows)
        pitch = int(min(0.92 * w / (6 * max(map(len, lines)) + 1), 0.84 * h / (8 * len(lines) + 1)))
        x0 = (w - (6 * max(map(len, lines)) + 1) * pitch) / 2
        for i, line in enumerate(lines):
            lit, every = led_mask(line, pitch)
            cy = h / 2 + (i - (len(lines) - 1) / 2) * 8.2 * pitch
            _place(img, every, (0.09, 0.1, 0.13), cy, left=x0)
            _place(img, lit, (0.97, 0.97, 0.94) if i == 0 else (0.62, 0.86, 1.0), cy, left=x0)
        return png(img)
    words = title.split()
    pitch = int(min(0.84 * w / (6 * max(len(x) for x in words) + 1), 0.74 * h / (8 * len(words) + 1)))
    for i, word in enumerate(words):
        lit, every = led_mask(word, pitch)
        cy = h / 2 + (i - (len(words) - 1) / 2) * 8.2 * pitch
        _place(img, every, (0.09, 0.1, 0.13), cy)
        _place(img, lit, (0.97, 0.97, 0.94), cy)
    return png(img)


LED_SCHEMES = [((0.06, 0.2, 0.52), (0.97, 0.97, 0.97)), ((0.95, 0.95, 0.95), (0.08, 0.2, 0.5)),
               ((0.05, 0.36, 0.3), (0.97, 0.97, 0.97))]                 # LED boards: (background, letters)


def led_board(title: str, scheme: int, w: int = 1024, h: int = 128) -> bytes:
    """An LED board (about 7 m x 0.9 m): the event's name in one line, on one of LED_SCHEMES."""
    bg, fg = LED_SCHEMES[scheme]
    img = np.empty((h, w, 3))
    img[:] = bg
    mask = text_mask(title, max(4, min(int(0.82 * h / 9), int(0.86 * w / (6 * len(title) + 2)))))
    _place(img, mask, fg, h / 2)
    g = np.random.default_rng(SEED + 300 + scheme)
    img *= 1 + 0.03 * (g.random((h, w, 1)) - 0.5)
    return png(img)


def distance_board(text: str, w: int = 256, h: int = 144) -> bytes:
    """A distance board: dark digits on white in a dark frame."""
    img = np.empty((h, w, 3))
    img[:] = (0.1, 0.12, 0.15)
    f = h // 14
    img[f:h - f, f:w - f] = (0.96, 0.96, 0.95)
    mask = text_mask(text, max(3, min(int(0.68 * h / 9), int(0.8 * w / (6 * len(text) + 2)))))
    _place(img, mask, (0.08, 0.1, 0.14), h / 2)
    return png(img)


# ------------------------------------------------------------------------------------------------ sky and city
SUN_DIR = (0.35, 0.45, -1.0)              # the stadium's sun shines along this (scene.SUN)
CUBE = ".U..LFRB.D.."                     # MuJoCo's grid layout of a cube texture in one file (3 x 4 faces)


def _cube_dirs(n: int, face: str) -> np.ndarray:
    """(n, n, 3) world directions of a cube face's texels (rows top first): MuJoCo draws a skybox cube texture with
    OpenGL's face conventions in a frame of its own, GL (x, y, z) = world (x, z, -y) (measured)."""
    u = (np.arange(n) + 0.5) / n * 2 - 1
    sc, tc = np.meshgrid(u, u)
    one = np.ones_like(sc)
    gx, gy, gz = {"R": (one, -tc, -sc), "L": (-one, -tc, sc), "U": (sc, one, tc), "D": (sc, -one, -tc),
                  "F": (sc, -tc, one), "B": (-sc, -tc, -one)}[face]
    v = np.stack([gx, -gz, gy], axis=-1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def clouds(n: int = 512) -> np.ndarray:
    """The cloud layer's density, a periodic n x n field (fractal value noise), about [0, 1]."""
    g = np.random.default_rng(SEED + 5)
    octaves = [(4, 1.0), (8, 0.5), (16, 0.25), (32, 0.13), (64, 0.07), (128, 0.04)]
    return sum(w * tileable_noise(n, c, g) for c, w in octaves) / sum(w for _, w in octaves)


def sky_colour(d: np.ndarray, layer: np.ndarray) -> np.ndarray:
    """The colour of the sky along directions d (n, 3): blue overhead, paler to a hazy horizon, a glow around the
    sun, and fair-weather cumulus on a layer 1500 m up (`layer`: clouds(), 2.6 km a period; thresholded, brighter
    on the sun's side, greyer underneath where thick, fading into the haze far off); below the horizon the haze."""
    zen, hor = np.array([0.2, 0.38, 0.72]), np.array([0.7, 0.8, 0.9])
    col = np.empty((len(d), 3))
    col[:] = hor * 0.97
    up = d[:, 2] > 0.015
    d = d[up]
    z = d[:, 2]
    t = (1 - z) ** 3.2
    sky = zen * (1 - t[:, None]) + hor * t[:, None]
    sun = -np.asarray(SUN_DIR) / np.linalg.norm(SUN_DIR)
    cos = np.clip(d @ sun, 0, 1)
    sky += np.array([1.0, 0.95, 0.85]) * (0.25 * cos ** 24 + 0.6 * cos ** 800)[:, None]
    s = 1500.0 / z / 2600.0                                             # where the ray meets the cloud layer
    u, v = d[:, 0] * s, d[:, 1] * s
    dens = sample(layer, u, v)
    lit = sample(layer, u + sun[0] * 0.01, v + sun[1] * 0.01)
    cover = np.clip((dens - 0.53) * 4.0, 0, 1)
    light = np.clip(0.9 + (dens - lit) * 6.0, 0.68, 1.05) * (1 - 0.22 * np.clip((dens - 0.6) * 3.0, 0, 1))
    fade = np.clip((z - 0.015) / 0.18, 0, 1) ** 0.7                     # far clouds sink into the haze
    cloud = np.array([0.97, 0.97, 0.98]) * (light * (1 - 0.3 * (1 - fade)))[:, None] + hor * (0.3 * (1 - fade))[:, None]
    a = (cover * fade)[:, None]
    col[up] = sky * (1 - a) + cloud * a
    return np.clip(col, 0, 1)


def sky_cube(n: int = 384) -> bytes:
    """The open stadium's sky as one cube texture (CUBE layout)."""
    layer = clouds()
    img = np.zeros((3 * n, 4 * n, 3))
    for i, ch in enumerate(CUBE):
        if ch != ".":
            r, c = divmod(i, 4)
            img[r * n:(r + 1) * n, c * n:(c + 1) * n] = sky_colour(_cube_dirs(n, ch).reshape(-1, 3), layer).reshape(n, n, 3)
    return png(img, level=1)


def windows(w: int = 256, h: int = 512, seed: int = SEED + 7) -> bytes:
    """A tower's facade: floors of windows (some lit, most reflecting the sky) between pale bands, in the haze."""
    g = np.random.default_rng(seed)
    img = np.empty((h, w, 3))
    img[:] = (0.7, 0.74, 0.8)
    fh, cw = h // 32, w // 16
    for f in range(32):
        for c in range(16):
            tone = g.uniform(0.5, 0.66)
            img[f * fh + 2:(f + 1) * fh - 1, c * cw + 2:(c + 1) * cw - 2] = (tone, tone + 0.04, tone + 0.1)
    return png(img)


@functools.lru_cache(maxsize=None)
def files(variant: str = "arena", title: str = "") -> dict[str, bytes]:
    """The venue's textures by file name, for the scene variant and the event's name (on the boards)."""
    out = {f"venue_crowd{i}.png": crowd(i) for i in range(2)}
    out["venue_grass.png"] = grass((0.22, 0.41, 0.18))
    out["venue_stripe.png"] = grass((0.27, 0.48, 0.22), seed=SEED + 1)
    out["venue_tartan.png"] = tartan((0.66, 0.27, 0.2))
    out["venue_apron.png"] = tartan((0.52, 0.29, 0.25), seed=SEED + 3)
    out["venue_score.png"] = scoreboard(title or " ")
    out.update({f"venue_led{i}.png": led_board(title or " ", i) for i in range(len(LED_SCHEMES))})
    if variant == "stadium":
        out["venue_sky.png"] = sky_cube()
        out["venue_windows.png"] = windows()
    return out


def distances(labels: tuple[str, ...]) -> dict[str, bytes]:
    """The distance boards' faces by file name (venue_dist<i>.png, in the order of `labels`)."""
    return {f"venue_dist{i}.png": distance_board(t) for i, t in enumerate(labels)}
