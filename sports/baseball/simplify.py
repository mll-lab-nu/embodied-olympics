"""The physics step's switch (task 31: the tables recalibrated at a 2 ms physics step, calibrate.py). An environment
variable of the simulator, off by default; off, the match is the same bit for bit as without this module.

    RCB_BB_PHYS_MS  physics step in ms: 1 (default) or 2 (5 physics steps per 10 ms control step; MuJoCo's own
                    default step, unitree_rl_gym's deploy_mujoco simulation_dt 0.002). From the simplify study's branch
                    (dev/pingyue-baseball-simplify), this switch only.
"""
from __future__ import annotations

import os

PHYS_MS = int((os.environ.get("RCB_BB_PHYS_MS") or "1").strip())
assert PHYS_MS in (1, 2), f"RCB_BB_PHYS_MS {PHYS_MS}: 1 or 2"
PHYS_S = 0.001 if PHYS_MS == 1 else 0.002          # s: the physics step (0.001: the literal of scene.H)


def active() -> dict:
    """The switches that are on (final.json records them: a measured match says what it ran)."""
    return {"phys_ms": PHYS_MS} if PHYS_MS != 1 else {}
