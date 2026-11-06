"""The physics step (task 31: the tables recalibrated at a 2 ms physics step, calibrate.py; 2 ms is the release's step,
the user's decision of 2026-11-01). An environment variable of the simulator for development only:

    RCB_BB_PHYS_MS  physics step in ms: 2 (default: 10 physics steps per 20 ms control step; MuJoCo's own default
                    step, unitree_rl_gym's deploy_mujoco simulation_dt 0.002) or 1 (the step up to g1-11's first
                    candidate, its own tables, with the 10 ms control step; set, the match is that world bit for bit).
    RCB_BB_CTRL_MS  control step in ms (task 46): 20 (default: one plan row, one observation and one camera frame per
                    20 ms, each row held over its step's physics steps by the arbiter, as at 10 ms: a zero-order hold) or
                    10 (the 10 ms control step up to task 46, its own tables; set, the match is that world bit for bit).
"""
from __future__ import annotations

import os

PHYS_MS = int((os.environ.get("RCB_BB_PHYS_MS") or "2").strip())
assert PHYS_MS in (1, 2), f"RCB_BB_PHYS_MS {PHYS_MS}: 1 or 2"
CTRL_MS = int((os.environ.get("RCB_BB_CTRL_MS") or ("10" if PHYS_MS == 1 else "20")).strip())
assert CTRL_MS in (10, 20) and (CTRL_MS, PHYS_MS) != (20, 1), f"RCB_BB_CTRL_MS {CTRL_MS}: 10, or 20 at 2 ms physics"
CTRL_S = CTRL_MS / 1000.0                           # s: the control step (world.DT)
PHYS_S = 0.001 if PHYS_MS == 1 else 0.002          # s: the physics step (0.001: the literal of scene.H)


def steps(seconds: float) -> int:
    """Control steps nearest to `seconds`."""
    return int(round(seconds / CTRL_S))
CONE = "pyramidal" if PHYS_MS == 1 else "elliptic"  # the friction cone: at 2 ms the pyramidal cone lets the feet
                                                    # turn on the ground about twice as far as at 1 ms (condim 3: a
                                                    # foot resists a turn through its contact points' friction only):
                                                    # a pitch's body 48 deg against 22 deg, the ball 3 m wide; the
                                                    # elliptic cone turns it alike at 1 and 2 ms (_scratch/recal2ms.md)


def table(path: str) -> str:
    """A calibrated table's file at this physics and control step: at 1 ms (10 ms control) `path`, at 2 ms and 10 ms
    NAME_2ms.EXT beside it, at 2 ms and 20 ms NAME_20ms.EXT (calibrate.py reads and writes the same file:
    RCB_BB_PHYS_MS=2 RCB_BB_CTRL_MS=10 python3 calibrate.py ... recalibrates the 2 ms, 10 ms tables)."""
    if PHYS_MS == 1:
        return path
    head, name = os.path.split(path)
    stem, ext = name.split(".", 1)
    return os.path.join(head, f"{stem}_{PHYS_MS if CTRL_MS == 10 else CTRL_MS}ms.{ext}")


def active() -> dict:
    """The physics and control steps when they are not the release's (final.json records them: a measured match says
    what it ran)."""
    return {**({"phys_ms": PHYS_MS} if PHYS_MS != 2 else {}), **({"ctrl_ms": CTRL_MS} if CTRL_MS != 20 else {})}
