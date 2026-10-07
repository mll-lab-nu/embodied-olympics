"""Observations (sport rule 1, docs/framework_zh.md §9): what a seat gets is the camera images, its own body and the
referee's information, and nothing else. The sport declares the fields of Match.observe() in sport.toml
([observation] fields); a field outside that whitelist is never delivered and is a technical error of the match.

The camera images: Match.cameras(seat, query) returns camera definitions, the task's renderer (renderers/, chosen by
the task parameter `renderer`) draws them from the sport's scene and Match.render_state(), and the core lays the
images out as tiles of one PNG (left to right, `columns` per row), described in the reply (`tiles`)."""
from __future__ import annotations

import struct
import zlib

import numpy as np


class WhitelistError(Exception):
    pass


def filter_fields(obs: dict, allowed: set[str] | None) -> tuple[dict, list[str]]:
    """(the whitelisted part of obs, the names that were not allowed)."""
    if allowed is None:
        return obs, []
    bad = sorted(k for k in obs if k not in allowed)
    return {k: v for k, v in obs.items() if k in allowed}, bad


def png(img: np.ndarray) -> bytes:
    """A minimal RGB8 PNG encoder (no imaging library needed in the sim)."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    h, w = img.shape[:2]
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def compose(images: list[np.ndarray], names: list[str], columns: int = 2) -> tuple[np.ndarray, list[dict]]:
    """Tiles left to right, `columns` per row, each at its own size; -> (sheet, [{camera, x, y, width, height}])."""
    rows = [list(range(i, min(i + columns, len(images)))) for i in range(0, len(images), columns)]
    widths = [sum(images[j].shape[1] for j in r) for r in rows]
    heights = [max(images[j].shape[0] for j in r) for r in rows]
    sheet = np.zeros((sum(heights), max(widths), 3), np.uint8)
    tiles, y = [], 0
    for r, hgt in zip(rows, heights):
        x = 0
        for j in r:
            h, w = images[j].shape[:2]
            sheet[y:y + h, x:x + w] = images[j][..., :3]
            tiles.append({"camera": names[j], "x": x, "y": y, "width": w, "height": h})
            x += w
        y += hgt
    return sheet, tiles


class CameraWorker:
    """Draws a seat's camera definitions with the task's renderer (in-process or inside a render worker process)."""

    def __init__(self, scene, renderer_name: str | None):
        import renderers
        if getattr(scene, "match", None) is not None:
            raise ValueError("the players' images are drawn from the match scene (Sport.scene); a presentation scene "
                             "is for spectators only (renderer rule 6)")
        self.name = renderer_name or renderers.DEFAULT
        self.renderer = renderers.load(self.name)(scene)

    def draw(self, state: dict, cams: list[dict], columns: int = 2) -> dict:
        from renderers.base import CameraDef
        defs = [CameraDef.from_dict(c) for c in cams]
        images = self.renderer.render(state, defs)
        sheet, tiles = compose(images, [c.name for c in defs], columns)
        return {"png": png(sheet), "tiles": tiles, "renderer": self.name}
