"""The tag on every re-rendered frame (renderer rule 5): which renderer drew it, bottom right."""
from __future__ import annotations

import numpy as np


def label_text(engine_title: str, decor: bool = False) -> str:
    return f"re-rendered: {engine_title}" + (" | surroundings for presentation only" if decor else "")


def stamp(img: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(np.ascontiguousarray(img))
    d = ImageDraw.Draw(im, "RGBA")
    s = max(10, im.size[1] // 40)
    try:
        f = ImageFont.truetype("DejaVuSans.ttf", s)
    except OSError:
        f = ImageFont.load_default()
    w = d.textlength(text, font=f)
    W, H = im.size
    d.rectangle([W - w - 16, H - s - 14, W - 4, H - 4], fill=(0, 0, 0, 150))
    d.text((W - w - 10, H - s - 10), text, font=f, fill=(255, 255, 255, 235))
    return np.asarray(im)
