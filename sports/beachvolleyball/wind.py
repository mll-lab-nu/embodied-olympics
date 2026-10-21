"""The wind of a unit of play (a round of trials, a rally) and the windsocks that show it (sports/_kit/wind.py's copy).

The wind is horizontal and uniform, drawn by name from the core's random streams (core.rng), so a replay draws the same
wind. Players never get its numbers: they read it off the windsocks in the camera images. A windsock points downwind
and droops below horizontal by 90 deg x (1 - speed / FULL_SPEED); at FULL_SPEED or more it is horizontal.
"""
from __future__ import annotations

import math

import numpy as np

FULL_SPEED = 10.0                          # m/s: the windsock is horizontal at this speed
SOCK_LENGTH = 1.8                          # m
STRIPES = 5


def draw(cfg, name: str, max_speed: float) -> np.ndarray:
    """A horizontal wind [wx, wy, 0] (m/s): speed uniform in [0, max_speed], direction uniform."""
    from core.rng import stream                            # (the simulator's; the practice simulator draws none)
    g = stream(cfg, f"wind/{name}")
    speed, heading = g.uniform(0.0, max_speed), g.uniform(-math.pi, math.pi)
    return np.array([speed * math.cos(heading), speed * math.sin(heading), 0.0])


def sock_quat(wind) -> list[float]:
    """The windsock's orientation (w, x, y, z): its body +x points downwind, drooping with low wind."""
    speed = math.hypot(wind[0], wind[1])
    yaw = math.atan2(wind[1], wind[0]) if speed > 1e-9 else 0.0
    droop = math.radians(90.0 * (1.0 - min(1.0, speed / FULL_SPEED)))
    cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(droop / 2), math.sin(droop / 2)
    return [cy * cp, -sy * sp, cy * sp, sy * cp]           # yaw about z, then pitch down about the new y


def sock_xml(name: str, scale: float = 1.0) -> str:
    """A windsock as a mocap body (its origin = the mouth, on top of a pole drawn by the scene): 5 tapering stripes,
    orange at the mouth, along body +x. Visual only."""
    seg, out = SOCK_LENGTH * scale / STRIPES, []
    for i in range(STRIPES):
        r = 0.18 * scale * (1 - 0.45 * (i + 0.5) / STRIPES)
        rgba = "1 0.45 0.05 1" if i % 2 == 0 else "0.97 0.97 0.97 1"
        out.append(f'<geom type="cylinder" fromto="{i * seg:.4f} 0 0 {(i + 1) * seg:.4f} 0 0" size="{r:.4f}" '
                   f'rgba="{rgba}" contype="0" conaffinity="0"/>')
    return f'<body name="{name}" mocap="true" pos="0 0 -50">{"".join(out)}</body>'
