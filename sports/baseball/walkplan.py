"""walk_plan: walking and an upper-body plan in one low-level command (both levels: the high level lowers every intent
to one). Self-contained (numpy; the robot's arbiter, bodies/control/arbiter.py, is driven by the caller).

A walk_plan replaces the robot's previous one from its step k0 (waiting.py: the robot going on as it is until then; k0
past or none: now). Its walk part is exactly one of
  v      [vx, vy, wz]: a walking command (the arbiter's walk), held; or rows of it, one per control step from the next,
         standing (zeros) after the last
  goal   [x, y, speed] (m, m, m/s) with optional face (rad) and hold_face: the platform's navigation
         (navigate.py), each control step a command towards (x, y) at most `speed`, then standing there facing `face`
Its arm part (optional) is a plan of the arbiter (groups, q, qd, tau, kp, kd, as the plan command) whose row 0 is for
the step it takes over (k0: rows of steps past skipped), or (wait, with a face) for STILL_STEPS after the robot has been
there and faces `face` (navigate.Navigator reached and turned; or WAIT_MAX steps after it took over), standing from
then: meanwhile a plan holding its groups at their targets with its gains and its first row's torques. It goes to the
arbiter as it takes over (refused then, a walk_plan for now changes nothing; one for later reports why).
A walk command, or a plan or release of the legs, ends the walk part; a plan or release of a group of an arm part not
yet started drops the arm part.
"""
from __future__ import annotations

import numpy as np

import simplify
from navigate import Navigator

STILL_S, WAIT_MAX_S = 0.6, 5.0                       # s: a robot stands still before rows that waited; turns at most
STILL_STEPS = int(round(STILL_S / simplify.CTRL_S))  # control steps: the same (RCB_BB_CTRL_MS)
WAIT_MAX = int(round(WAIT_MAX_S / simplify.CTRL_S))  # before its rows start
ARM = ("groups", "q", "qd", "tau", "kp", "kd")       # the arm part's fields (the arbiter's plan)


class WalkPlan:
    """One robot's walk_plan (a parsed command) received before control step k; k0: its arm part's start step (in
    the same count as k) if the command gives one."""

    def __init__(self, cmd: dict, k: int, walking: dict, k0: int | None = None):
        self.k = k
        self.v = None if cmd.get("v") is None else np.asarray(cmd["v"], float)
        face = None if cmd.get("face") is None else float(cmd["face"])
        g = cmd.get("goal")
        self.nav = None if g is None else Navigator(walking, g[0], g[1], g[2], face, bool(cmd.get("hold_face")))
        self.face = face
        self.walking = True                          # its walk part runs (a walk or a legs command ends it)
        self.arm = {f: cmd[f] for f in ARM if f in cmd} if cmd.get("q") is not None else None
        self.wait = bool(cmd.get("wait")) and self.arm is not None and face is not None
        self.deferred = self.arm is not None and (self.wait or k0 is not None)   # a stroke: the pocket lets go
        self.swing = self._swing()                   # its first row moving the arms (from there the pocket lets go)
        self.start = None if self.wait else k0 if k0 is not None else k   # the arm part's row 0 (None: waiting)
        self.sent = False                            # its arm part has gone to the arbiter

    def rows(self) -> int:
        return 0 if self.arm is None else len(self.arm["q"])

    def _swing(self) -> int:
        """The arm part's first row whose arm targets differ from its row 0 (the arms' 14 columns come last)."""
        if self.arm is None or "arms" not in self.arm["groups"]:
            return self.rows()
        a = np.asarray(self.arm["q"], float)[:, -14:]
        moved = np.flatnonzero(np.abs(a - a[0]).max(axis=1) > 1e-9)
        return int(moved[0]) if len(moved) else self.rows()

    def command(self, k: int, state: dict) -> np.ndarray:
        """The walking command for control step k of the robot at `state` (x, y, yaw, vx, vy, walk:
        navigate.Navigator.step; the arm part's wait first: there facing `face`, it stands from now and its rows start
        STILL_STEPS later)."""
        if self.wait and (self.nav.reached and self.nav.turned or k - self.k > WAIT_MAX):
            self.wait, self.nav, self.v, self.start = False, None, None, k + STILL_STEPS
        if self.nav is not None:
            return self.nav.step(state)
        if self.v is None:
            return np.zeros(3)
        if self.v.ndim == 1:
            return self.v
        return self.v[k - self.k] if k - self.k < len(self.v) else np.zeros(3)

    def due(self, k: int) -> bool:
        """Is the arm part to go to the arbiter at control step k?"""
        return self.arm is not None and not self.sent and self.start is not None and k >= self.start

    def plan(self, k: int) -> dict | None:
        """The arm part as the arbiter's plan from control step k (the rows of steps past skipped), None if every row
        is past."""
        skip = k - self.start
        if skip >= self.rows():
            return None
        return {f: (np.asarray(v)[skip:] if f in ("q", "qd", "tau") else v) for f, v in self.arm.items()}

    def memory(self) -> list:
        """Its state for a state hash."""
        return [self.k, self.start, self.sent, self.wait, self.walking, self.rows(),
                None if self.nav is None else self.nav.memory()]

    def drop(self, groups) -> None:
        """A walk, plan or release command for `groups` came after this walk_plan."""
        if "legs" in groups:
            self.walking = False
        if self.arm is not None and not self.sent and set(groups) & set(self.arm["groups"]):
            self.arm = None
            self.wait = False
