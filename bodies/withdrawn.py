"""Robots of the registry (bodies/__init__.py BODIES / ROBOTS) whose files this release does not ship.

bodies/__init__.py and bodies/servo.py are copied into the simulators of the sports that use the robot library, so
they enter those Tasks' release digests; removing a name there waits for the next lock revision of those Tasks. Until
then the tools, checks and tests that walk the registry skip the names below (shipped()), and a sport may not declare
one of them.
"""
from __future__ import annotations

WITHDRAWN = {
    "tianji_marvin_pro": "removed from the v1.0.1 tree: its NOTICE required the vendor's written confirmation before a "
                         "public release; no sport uses it. The registry entry and the comments in bodies/__init__.py "
                         "and bodies/servo.py go at the next lock revision.",
}


def shipped(names) -> list[str]:
    """names without the withdrawn robots, in their order."""
    return [n for n in names if n not in WITHDRAWN]


def leftover_files(name: str, root) -> list:
    """Files of a robot's directory under root/bodies/ other than Python's caches (__pycache__): an older checkout
    upgraded in place keeps the caches of a removed robot, which are no part of it. [] when the robot is absent."""
    from pathlib import Path  # noqa: PLC0415
    d = Path(root) / "bodies" / name
    if not d.is_dir():
        return []
    return sorted(p for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
