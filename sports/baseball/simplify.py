"""The physics step (task 31: the tables recalibrated at a 2 ms physics step, calibrate.py; 2 ms is the release's step,
the user's decision of 2026-11-01). An environment variable of the simulator for development only:

    RCB_BB_PHYS_MS  physics step in ms: 2 (default: 5 physics steps per 10 ms control step; MuJoCo's own default
                    step, unitree_rl_gym's deploy_mujoco simulation_dt 0.002) or 1 (the step up to g1-11's first
                    candidate, its own tables; set, the match is that world bit for bit).
"""
from __future__ import annotations

import os

PHYS_MS = int((os.environ.get("RCB_BB_PHYS_MS") or "2").strip())
assert PHYS_MS in (1, 2), f"RCB_BB_PHYS_MS {PHYS_MS}: 1 or 2"
PHYS_S = 0.001 if PHYS_MS == 1 else 0.002          # s: the physics step (0.001: the literal of scene.H)
CONE = "pyramidal" if PHYS_MS == 1 else "elliptic"  # the friction cone: at 2 ms the pyramidal cone lets the feet
                                                    # turn on the ground about twice as far as at 1 ms (condim 3: a
                                                    # foot resists a turn through its contact points' friction only):
                                                    # a pitch's body 48 deg against 22 deg, the ball 3 m wide; the
                                                    # elliptic cone turns it alike at 1 and 2 ms (_scratch/recal2ms.md)


def table(path: str) -> str:
    """A calibrated table's file at this physics step: at 1 ms `path`, at 2 ms NAME_2ms.EXT beside it (calibrate.py
    reads and writes the same file: RCB_BB_PHYS_MS=2 python3 calibrate.py ... recalibrates the 2 ms tables)."""
    if PHYS_MS == 1:
        return path
    head, name = os.path.split(path)
    stem, ext = name.split(".", 1)
    return os.path.join(head, f"{stem}_{PHYS_MS}ms.{ext}")


def active() -> dict:
    """The physics step when it is not the release's (final.json records it: a measured match says what it ran)."""
    return {"phys_ms": PHYS_MS} if PHYS_MS != 2 else {}
