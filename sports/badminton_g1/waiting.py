"""Commands waiting for their control step (a plan's or walk_plan's k0), the same in every G1 sport.
A command with k0 takes over at control step k0 (row 0 of its rows); until then the robot goes on with the commands
before it, and one waiting for an earlier step takes over at its own. A command sent replaces, of the commands waiting
for its step or a later one, the parts it has (its walk: WALK_PART; its plan: PLAN_PART); one left with neither part
is dropped. k0 past or none: the command takes over at once (the caller's), its rows of steps past skipped.
"""
from __future__ import annotations

import json

WALK_PART = ("v", "goal", "face", "hold_face")
PLAN_PART = ("groups", "q", "qd", "tau", "kp", "kd", "wait")


def later(waiting: dict, cmd: dict) -> dict | None:
    """A command waiting for a step, once cmd is sent for an earlier or the same step: without the parts cmd has;
    None if neither part is left."""
    drop = [part for part in (WALK_PART, PLAN_PART) if any(k in cmd for k in part)]
    out = {k: v for k, v in waiting.items() if not any(k in part for part in drop)}
    return out if any(k in out for k in WALK_PART + PLAN_PART) else None


class Waiting:
    """One robot's commands waiting for their step, in its order."""

    def __init__(self):
        self.cmds: list[dict] = []

    def send(self, cmd: dict, k: int) -> bool:
        """cmd sent before control step k: True if it waits (its k0 is later), else the caller has it take over."""
        k0 = cmd.get("k0", k)
        kept = (later(c, cmd) if c["k0"] >= k0 else c for c in self.cmds)
        self.cmds = [c for c in kept if c is not None]
        if k0 <= k:
            return False
        self.cmds = sorted(self.cmds + [cmd], key=lambda c: c["k0"])
        return True

    def due(self, k: int) -> list[dict]:
        """The commands whose step has come by control step k, in their order (to take over now)."""
        out = [c for c in self.cmds if c["k0"] <= k]
        self.cmds = self.cmds[len(out):]
        return out

    def memory(self) -> list:
        """Its state for a state hash: the commands through JSON first (the same whether their values came as numpy
        scalars in this process or as JSON over the service)."""
        return [repr(sorted(json.loads(json.dumps(c)).items())) for c in self.cmds]
