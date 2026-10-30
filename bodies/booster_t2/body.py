"""Booster T2, 31 DoF (head 2, arms 2 x 7, waist 3, legs 2 x 6): Booster's official MJCF with the vendor's limits,
armature and torque-speed curves on every joint and self-collision (bodies/vendor_body.py; body.toml)."""
from pathlib import Path

from .. import vendor_body

HERE = Path(__file__).resolve().parent


def load():
    return vendor_body.load(HERE)
