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
