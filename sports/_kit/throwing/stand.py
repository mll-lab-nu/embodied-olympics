"""The legs' stand-in walker of a thrower that is given no walking policy (v0.1 1.6: [seat.low] policies = []).

The robot library's rig takes a walking policy module (bodies/unitree_g1/body.py G1Rig: imported by name, WALKERS), but
a thrower never walks: its legs are under the sport's hold and the athlete's plans from the first step to the last, and
every plan carries its gains. Stand is no learned policy: it holds body.toml [legs] stance at [legs] kp / kd and never
walks, so the world, the seat and the practice tree need none of the walkers' code, parameters or weights. The same file
is in the seat (/opt/robot/stand.py): register(G1) then G1.rig(model, "", hand=None, walker="stand") builds the rig the
match runs. numpy only."""
from __future__ import annotations

import sys

import numpy as np

NAME = "stand"


class Stand:
    def __init__(self, decl, **_):
        self.default = np.array(decl["legs"]["stance"], float)
        self.kp, self.kd = np.array(decl["legs"]["kp"], float), np.array(decl["legs"]["kd"], float)

    def reset(self):
        pass

    def step(self, *args, **kwargs):
        return self.default.copy()

    def wrist_torque(self, kp):
        return np.zeros(14)

    def state(self):
        return np.zeros(0)


def register(body) -> str:
    """Make Stand a walker the rig of `body` (the library's G1) can take; returns its name."""
    mod = sys.modules[type(body).__module__]
    name = f"{mod.__package__}._throwing_stand" if mod.__package__ else "_throwing_stand"
    sys.modules.setdefault(name, type(sys)(name)).Stand = Stand
    mod.WALKERS[NAME] = (name.rsplit(".", 1)[-1], "Stand")
    if NAME not in body.walkers:
        body.walkers = (*body.walkers, NAME)
    return NAME
