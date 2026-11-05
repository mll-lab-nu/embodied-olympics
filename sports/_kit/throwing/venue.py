"""The throwing area and its landing rules (World Athletics Technical Rules, Book C2.1): one function per rule.

Two kinds of venue, x = the middle of the landing sector:
  circle   throw from a circle centred at the origin (discus: radius 1.25 m; shot put, hammer: 1.0675 m; sector
           34.92 deg), the shot put's with a stop board on the rim at the front
  arc      run up the runway along -x to an arc of radius `radius` that crosses the runway's centre line at x = 0
           (javelin: radius 8 m, sector 28.96 deg from the arc's centre (-radius, 0))
The stop board is the only solid part (board_xml): the robot's feet and shins stand against it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Venue:
    kind: str                       # circle | arc
    radius: float                   # m
    sector_deg: float               # the sector's full angle
    runway_width: float = 4.0       # arc only, m
    board: tuple = ()               # circle only: the stop board (length along its inner edge, width, height), m
    reach_m: float = 100.0          # how far the landing area is drawn and watched (scene.py: lines, arcs, cameras)
    cage_m: float = 0.0             # circle only: the cage's height (the discus's, the hammer's: TR 35.4, 37.4), m;
                                    # drawn only (scene.py), it stops nothing; 0: no cage

    @property
    def centre(self) -> tuple[float, float]:
        """The measuring centre: the circle's centre, or the arc's."""
        return (0.0, 0.0) if self.kind == "circle" else (-self.radius, 0.0)

    def spec(self) -> dict:
        return {"kind": self.kind, "radius_m": self.radius, "sector_deg": self.sector_deg,
                "measuring_centre": list(self.centre),
                **({"runway_width_m": self.runway_width} if self.kind == "arc" else {}),
                **({"stop_board": dict(zip(("length_m", "width_m", "height_m"), self.board))} if self.board else {})}


BOARD_SEGMENTS = 6
BOARD_TOP_M = 0.005               # a touch this close to the board's top is on its top (its inner top edge included)


def board_xml(v: Venue) -> str:
    """The stop board (TR 33): white, on the rim at the front of the circle, its inner edge along the inside of the
    rim; BOARD_SEGMENTS straight pieces along the arc (geoms board0, board1, ...). Solid by the robot library's bits
    (conaffinity 5: the robot's body, contype 4, and its feet's contact spheres, contype 1, which the implement shares)."""
    if not v.board:
        return ""
    length, width, height = v.board
    half = math.asin(length / 2 / v.radius)
    r = v.radius + width / 2
    out = []
    for i in range(BOARD_SEGMENTS):
        a = -half + (i + 0.5) * 2 * half / BOARD_SEGMENTS
        seg = r * 2 * math.sin(half / BOARD_SEGMENTS)
        out.append(f'<geom name="board{i}" type="box" pos="{r * math.cos(a):.4f} {r * math.sin(a):.4f} {height / 2}" '
                   f'size="{width / 2} {seg / 2 + 0.002:.4f} {height / 2}" euler="0 0 {a:.5f}" contype="0" '
                   f'conaffinity="5" friction="0.8 0.02 0.002" rgba="0.96 0.96 0.96 1"/>')
    return "".join(out)


def beyond(v: Venue, p) -> bool:
    """TR 32.16: where the implement first lands lies beyond the circle (or the arc), not short of it."""
    cx, cy = v.centre
    return math.hypot(p[0] - cx, p[1] - cy) > v.radius


def in_sector(v: Venue, p) -> bool:
    """TR 32.16: where the implement first lands lies inside the sector lines (touching a line is a failure)."""
    cx, cy = v.centre
    return abs(math.degrees(math.atan2(p[1] - cy, p[0] - cx))) <= v.sector_deg / 2


def mark(v: Venue, p) -> float:
    """TR 32.20: from the nearest mark of the fall to the inner edge of the circle (or arc), along the line to its
    centre, rounded down to the whole centimetre."""
    cx, cy = v.centre
    return math.floor((math.hypot(p[0] - cx, p[1] - cy) - v.radius) * 100 + 1e-9) / 100


def overstep(v: Venue, p) -> float:
    """How far beyond the foul line a point on the ground is (m; < 0 behind it): beyond the inside edge of the circle's
    rim, or beyond the arc and the lines from its ends square to the runway (TR 32.14.2, 32.14.4)."""
    cx, cy = v.centre
    if v.kind == "circle":
        return math.hypot(p[0] - cx, p[1] - cy) - v.radius
    y = min(abs(p[1] - cy), v.runway_width / 2)
    return p[0] - (cx + math.sqrt(v.radius ** 2 - y ** 2))


def on_board_top(v: Venue, p) -> bool:
    """TR 32.14.2: a touch of the stop board on its top (its inner top edge is part of the top); its inner side may be
    touched."""
    return bool(v.board) and p[2] >= v.board[2] - BOARD_TOP_M


def stepped_out(over: float) -> bool:
    """TR 32.14.2 (circle), 32.14.4 (arc): the thrower touched the top of the rim (or of the stop board) or the arc,
    or the ground beyond (`over` = the largest overstep of its contacts with the ground, 0 for the board's top)."""
    return over >= 0.0


def fell(fall) -> bool:
    """[deviation D1] the robot fell (`fall`: which part, when and why, or None) before it stood still after the throw
    (in place of TR 32.17: leaving the circle or the runway before the implement lands, or not from behind): by the
    event's fall rule (world.FallWatch: load on the parts but the feet, the torso's tilt, the pelvis's height), else a
    part of the robot other than its feet touched the ground."""
    return fall is not None


def first_part_ok(part: str, allowed: tuple[str, ...]) -> bool:
    """TR 32.16, 38 (javelin): the tip of the metal head strikes the ground first; `allowed` = () accepts
    any part (discus)."""
    return not allowed or part in allowed
