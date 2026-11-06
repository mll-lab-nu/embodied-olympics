"""No walking policy on the G1 (tabletennis_g1 g1tt-10, framework v0.1: the Engineer seat is given nothing, sport.toml
[seat.low] policies = []). The robot library's G1 rig always builds a walking policy for its legs (bodies/unitree_g1
body.py WALKERS: Unitree's, FALCON, AGILE; the open-control arbiter runs it in the shadow even while the legs are
the agent's), and each of those is a platform policy a seat given nothing must not hold. This module registers one
more walker, "hold", in this process's copy of the library: no policy at all, its leg targets are the stance it was
given (the ready pose's legs) at the body's own leg PD ([legs] kp / kd, the vendor's deployment gains). Nothing in the
match ever gives it the legs: every robot's legs are its program's from the start of every point (OpenArbiter.reset(d,
legs="agent"): held at the ready pose at those gains until the first command), and `walk` is refused.

    import g1_hold
    g1_hold.install(READY_Q[:12])                 # before the first rig is built (idempotent)
    rig = load_body("unitree_g1").rig(m, prefix, arm="right", hand="paddle", walker="hold")

A workaround in the sport, not a library change: the library has no walker-less G1 rig (a note for the library's
owner in the sport's release card). Numpy only.
"""
from __future__ import annotations

import numpy as np

NAME = "hold"


class Hold:
    """The walker slot without a policy: its targets are the stance, whatever the state or command."""

    def __init__(self, decl: dict, stance):
        legs = decl.get("legs") or {}
        self.default = np.asarray(stance, float).copy()
        self.kp = np.asarray(legs.get("kp"), float).copy()
        self.kd = np.asarray(legs.get("kd"), float).copy()
        assert self.default.shape == (12,) and self.kp.shape == (12,) and self.kd.shape == (12,)

    def reset(self):
        pass

    def step(self, *args, **kwargs):
        return self.default.copy()

    def state(self):
        return np.zeros(0)

    def wrist_torque(self, kp):
        return 0.0


def install(stance) -> None:
    """Register the walker "hold" (stance: the 12 leg targets) in the robot library's G1 body of this process."""
    from bodies.unitree_g1 import body as BM
    if NAME in BM.G1Body.walkers:
        return
    orig = BM.walker_class
    st = np.asarray(stance, float).copy()

    def walker_class(walker: str):
        if walker == NAME:
            return lambda decl, **_kw: Hold(decl, st)
        return orig(walker)
    BM.walker_class = walker_class
    BM.G1Body.walkers = tuple(BM.G1Body.walkers) + (NAME,)
