"""The hall's textures (scene/*.png, committed; scenery.py draws them): python3 scenery_tex.py writes them all. Their
only words are the sport's name ("CURLING"); besides it they show the sheet letters (A-E), the end numbers and the
thinking-time clocks of a scoreboard (a static layout: the scores are blank, the hammer marked, both clocks 38:00). No
emblem, logo or sponsor.

  ice.png          the pebble, neutral grey levels (2 m of ice)
  boards.png       the rink's dasher boards: three 4 m panels (navy, the sport's name, a stone pictogram)
  endboard_X.png   the end boards of sheet X (A-E): the sport's name either side of the sheet's letter
  sheetboard_X.png the scoreboard over each end of sheet X: its letter, the two teams' stones (yellow above red), the
                   hammer, ends 1-8 and the total (blank), the thinking-time clocks
  video.png        the end video boards: an overhead house view beside the line score of sheet C
  cube.png         the faces of the centre-hung scoreboard: the sport's name over the line score of sheet C
  ribbon.png       the ribbon boards round the stands (16 m)
  clock.png        the officials' time clock: each team's stone and thinking time"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "scene")
FONTS = ("/usr/share/fonts/truetype/noto/NotoSans-CondensedBold.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
DIGITS = ("/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf")
LETTERS = "ABCDE"
MATCH_SHEET = "C"                                     # the match's sheet (the middle one)
N_ENDS = 8

NAVY, NAVY2, DEEP = (11, 22, 54), (20, 42, 96), (6, 9, 18)
ICE_BLUE, WHITE, GREY = (128, 178, 226), (242, 244, 248), (150, 156, 168)
YELLOW, RED, AMBER = (240, 196, 30), (206, 26, 34), (255, 178, 46)
HOUSE_BLUE, HOUSE_RED = (8, 66, 168), (198, 16, 26)


def font(size: int, digits: bool = False):
    for path in (DIGITS if digits else FONTS):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def tracked(d: ImageDraw.ImageDraw, xy, text: str, size: int, fill, track: float = 0.12, anchor: str = "mm",
            digits: bool = False) -> float:
    """Text with letter spacing (track: a fraction of the size) centred (anchor "mm") or left-aligned ("lm") at xy;
    returns its width."""
    f = font(size, digits)
    widths = [d.textlength(c, font=f) for c in text]
    w = sum(widths) + track * size * (len(text) - 1)
    x = xy[0] - (w / 2 if anchor == "mm" else 0)
    for c, cw in zip(text, widths):
        d.text((x, xy[1]), c, font=f, fill=fill, anchor="lm")
        x += cw + track * size
    return w


def fitted(d, text: str, width: float, size: int, track: float = 0.12) -> int:
    """The largest size (from `size` down) at which tracked text fits `width`."""
    while size > 6:
        f = font(size)
        if sum(d.textlength(c, font=f) for c in text) + track * size * (len(text) - 1) <= width:
            return size
        size -= 2
    return size


def stone(d, cx, cy, r, colour):
    """A curling stone seen from above: the granite ring round the team's top, the handle across it."""
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(118, 122, 132))
    d.ellipse([cx - 0.68 * r, cy - 0.68 * r, cx + 0.68 * r, cy + 0.68 * r], fill=colour)
    d.rounded_rectangle([cx - 0.5 * r, cy - 0.12 * r, cx + 0.5 * r, cy + 0.12 * r], radius=0.1 * r,
                        fill=tuple(int(c * 0.7) for c in colour))


def stone_side(d, cx, cy, r, line):
    """A curling stone seen from the side, drawn as a white outline pictogram (the boards and ribbons)."""
    w = max(2, int(r * 0.12))
    d.rounded_rectangle([cx - r, cy - 0.25 * r, cx + r, cy + 0.55 * r], radius=0.3 * r, outline=line, width=w)
    d.line([cx - r + w, cy + 0.15 * r, cx + r - w, cy + 0.15 * r], fill=line, width=w)
    d.line([cx - 0.05 * r, cy - 0.25 * r, cx - 0.05 * r, cy - 0.55 * r], fill=line, width=w)
    d.line([cx - 0.05 * r, cy - 0.55 * r, cx + 0.7 * r, cy - 0.55 * r], fill=line, width=w)


def line_score(d, x0, y0, w, h, letter: str | None):
    """A scoreboard's line score in the box (x0, y0, w, h): [the sheet's letter], the end numbers over two team rows
    (the hammer marker, the team's stone, ends 1-8 blank, the total blank, the thinking-time clock 38:00)."""
    lx = x0
    if letter:                                          # the sheet's letter: a navy block
        lw = int(0.62 * h)
        d.rectangle([x0, y0, x0 + lw, y0 + h - 1], fill=NAVY2)
        d.rectangle([x0, y0, x0 + lw, y0 + max(4, h // 40)], fill=ICE_BLUE)
        d.text((x0 + lw / 2, y0 + h / 2 + h * 0.02), letter, font=font(int(h * 0.62)), fill=WHITE, anchor="mm")
        lx = x0 + lw + int(0.03 * w)
    R = x0 + w - lx                                     # the columns: fractions of what is left
    ham_w, team_w, grid_w, tot_w, clock_w = 0.04 * R, 0.09 * R, 0.5 * R, 0.09 * R, 0.22 * R
    grid_x = lx + ham_w + team_w + 0.02 * R
    tot_x = grid_x + grid_w + 0.01 * R
    clock_x = x0 + w - clock_w
    cell = grid_w / N_ENDS
    head = 0.22 * h
    row = (h - head) / 2
    fs = int(min(0.72 * head, 0.8 * cell))
    for k in range(N_ENDS):                             # the end numbers
        d.text((grid_x + (k + 0.5) * cell, y0 + head / 2), str(k + 1), font=font(fs, True), fill=GREY, anchor="mm")
    pad = max(2, int(0.07 * row))
    for i, colour in enumerate((YELLOW, RED)):
        ry = y0 + head + i * row
        if i == 0:                                      # the hammer (last stone in this end)
            d.polygon([(lx + 0.1 * ham_w, ry + 0.34 * row), (lx + 0.9 * ham_w, ry + 0.5 * row),
                       (lx + 0.1 * ham_w, ry + 0.66 * row)], fill=WHITE)
        stone(d, lx + ham_w + team_w / 2, ry + row / 2, min(0.4 * row, 0.45 * team_w), colour)
        for k in range(N_ENDS):
            cx = grid_x + k * cell
            d.rectangle([cx + pad / 2, ry + pad, cx + cell - pad / 2, ry + row - pad], fill=(16, 20, 32),
                        outline=(46, 54, 76), width=2)
        d.rectangle([tot_x, ry + pad, tot_x + tot_w, ry + row - pad], fill=(22, 28, 46), outline=(118, 128, 156),
                    width=3)
        d.rectangle([grid_x - 0.012 * R, ry + pad, grid_x - 0.004 * R, ry + row - pad], fill=colour)
        d.text((clock_x + clock_w / 2, ry + row / 2), "38:00", font=font(int(min(0.6 * row, clock_w / 3.2)), True),
               fill=AMBER, anchor="mm")


def write_ice():
    g = np.random.default_rng(5)
    n = 512                                            # 2 m of ice: 4 mm a texel

    def noise(scale):                                  # tileable: white noise low-passed in the frequency domain
        f = np.fft.fft2(g.normal(size=(n, n)))
        k = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n)))
        v = np.real(np.fft.ifft2(f * np.exp(-(k * scale) ** 2)))
        return v / v.std()
    pebble = np.zeros((n, n))
    for _ in range(9000):                              # droplets: a bright crown, a faint shadow beside it
        y, x, r = g.integers(0, n), g.integers(0, n), g.uniform(0.8, 2.2)
        yy, xx = np.ogrid[-4:5, -4:5]
        bump = (np.exp(-(xx ** 2 + yy ** 2) / (2 * r * r))
                - 0.5 * np.exp(-((xx - 1.5) ** 2 + (yy - 1.5) ** 2) / (2 * r * r)))
        ys, xs = (np.arange(y - 4, y + 5) % n)[:, None], (np.arange(x - 4, x + 5) % n)[None, :]
        pebble[ys, xs] += bump
    streak = noise(3)
    streak = np.repeat(streak.mean(axis=0, keepdims=True), n, axis=0)   # faint scrape marks along the sheet (v)
    v = 0.996 + 0.012 * pebble / np.abs(pebble).max() + 0.003 * streak + 0.003 * noise(40)   # mostly white (1)
    img = (np.clip(v, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(np.stack([img] * 3, axis=-1)).save(os.path.join(TEX, "ice.png"))


def write_boards():
    """Three 4 m x 0.72 m panels (scenery.BOARD_PANEL): navy with the sport's name, the middle one lighter with a
    stone pictogram; thin ice-blue lines along the top and the bottom."""
    W, H = 768, 138
    img = Image.new("RGB", (3 * W, H), NAVY)
    d = ImageDraw.Draw(img)
    for k in range(3):
        x0 = k * W
        d.rectangle([x0, 0, x0 + W - 1, H - 1], fill=NAVY2 if k == 1 else NAVY)
        d.rectangle([x0, 10, x0 + W - 1, 13], fill=ICE_BLUE)
        d.rectangle([x0, H - 14, x0 + W - 1, H - 11], fill=ICE_BLUE)
        d.rectangle([x0 + W - 3, 0, x0 + W - 1, H - 1], fill=(4, 8, 22))
        size = fitted(d, "CURLING", 0.62 * W, 82, 0.2)
        if k == 1:
            stone_side(d, x0 + 0.17 * W, H / 2 + 6, 34, WHITE)
            tracked(d, (x0 + 0.58 * W, H / 2), "CURLING", size, WHITE, 0.2)
        else:
            tracked(d, (x0 + W / 2, H / 2), "CURLING", size, WHITE, 0.2)
    img.save(os.path.join(TEX, "boards.png"))


def write_endboards():
    """Sheet X's end boards (4.65 m x 0.24 m): navy, the sport's name either side of a white square with X."""
    for letter in LETTERS:
        img = Image.new("RGB", (2048, 106), NAVY)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 2047, 4], fill=ICE_BLUE)
        size = fitted(d, "CURLING", 640, 70, 0.22)
        for cx in (520, 1528):
            tracked(d, (cx, 56), "CURLING", size, WHITE, 0.22)
        d.rounded_rectangle([1024 - 52, 8, 1024 + 52, 100], radius=8, fill=WHITE)
        d.text((1024, 56), letter, font=font(84), fill=NAVY, anchor="mm")
        img.save(os.path.join(TEX, f"endboard_{letter}.png"))


def write_sheetboards():
    """The scoreboard over each end of sheet X (3.6 m x 1.3 m): a dark LED face, the line score with X's letter."""
    for letter in LETTERS:
        img = Image.new("RGB", (1024, 370), DEEP)
        d = ImageDraw.Draw(img)
        d.rectangle([4, 4, 1019, 365], outline=(34, 40, 56), width=6)
        line_score(d, 22, 22, 980, 326, letter)
        img.save(os.path.join(TEX, f"sheetboard_{letter}.png"))


def house_view(size: int) -> Image.Image:
    """The overhead house camera's picture of an empty house (the video boards)."""
    s = 4
    big = Image.new("RGB", (size * s, size * s), (246, 247, 249))
    d = ImageDraw.Draw(big)
    c, px = size * s / 2, size * s / 5.2                # px per m: 5.2 m across
    for r, col in ((1.829, HOUSE_BLUE), (1.219, (246, 247, 249)), (0.610, HOUSE_RED), (0.152, (246, 247, 249))):
        d.ellipse([c - r * px, c - r * px, c + r * px, c + r * px], fill=col)
    d.line([c, 0, c, size * s], fill=(30, 30, 30), width=s)
    d.line([0, c, size * s, c], fill=(30, 30, 30), width=s)
    d.line([0, c - 1.829 * px, size * s, c - 1.829 * px], fill=(30, 30, 30), width=s)
    return big.resize((size, size), Image.LANCZOS)


def write_video():
    """The end video boards (10 m x 3.2 m): the overhead house view on the left, the sport's name over the line score
    of sheet C on the right."""
    W, H = 1600, 512
    img = Image.new("RGB", (W, H), DEEP)
    d = ImageDraw.Draw(img)
    for y in range(H):                                  # a dark blue gradient
        t = y / H
        d.line([0, y, W, y], fill=(int(8 + 10 * t), int(14 + 18 * t), int(34 + 40 * t)))
    img.paste(house_view(H - 40), (20, 20))
    d.rectangle([20, 20, H - 21, H - 21], outline=(60, 70, 96), width=4)
    x0 = H + 20
    tracked(d, (x0 + (W - x0) / 2, 92), "CURLING", 104, WHITE, 0.24)
    d.rectangle([x0 + 40, 160, W - 40, 164], fill=ICE_BLUE)
    line_score(d, x0, 200, W - x0 - 30, 280, MATCH_SHEET)
    img.save(os.path.join(TEX, "video.png"))


def write_cube():
    """The centre-hung scoreboard's faces (4.64 m x 2.44 m): the sport's name over the line score of sheet C."""
    W, H = 1024, 540
    img = Image.new("RGB", (W, H), DEEP)
    d = ImageDraw.Draw(img)
    d.rectangle([10, 10, W - 11, H - 11], outline=(48, 58, 84), width=6)
    tracked(d, (W / 2, 110), "CURLING", fitted(d, "CURLING", 760, 130, 0.24), WHITE, 0.24)
    d.rectangle([60, 196, W - 60, 200], fill=ICE_BLUE)
    line_score(d, 40, 240, W - 80, 260, MATCH_SHEET)
    img.save(os.path.join(TEX, "cube.png"))


def write_ribbon():
    """The ribbon boards (16 m x 0.9 m, a texture repeat): navy, the sport's name twice, stone pictograms between."""
    img = Image.new("RGB", (2048, 116), NAVY)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 2047, 4], fill=ICE_BLUE)
    d.rectangle([0, 111, 2047, 115], fill=ICE_BLUE)
    for k in range(2):
        x0 = 1024 * k
        tracked(d, (x0 + 512, 60), "CURLING", 70, WHITE, 0.3)
        stone_side(d, x0 + 40, 62, 22, ICE_BLUE)
        stone_side(d, x0 + 984, 62, 22, ICE_BLUE)
    img.save(os.path.join(TEX, "ribbon.png"))


def write_clock():
    """The officials' time clock (0.36 m x 0.14 m): each team's stone beside its thinking time, amber on black."""
    img = Image.new("RGB", (360, 140), DEEP)
    d = ImageDraw.Draw(img)
    for i, colour in enumerate((YELLOW, RED)):
        y = 35 + 70 * i
        stone(d, 40, y, 24, colour)
        d.text((210, y), "38:00", font=font(54, True), fill=AMBER, anchor="mm")
    img.save(os.path.join(TEX, "clock.png"))


def write_all() -> None:
    os.makedirs(TEX, exist_ok=True)
    write_ice()
    write_boards()
    write_endboards()
    write_sheetboards()
    write_video()
    write_cube()
    write_ribbon()
    write_clock()


if __name__ == "__main__":
    write_all()
