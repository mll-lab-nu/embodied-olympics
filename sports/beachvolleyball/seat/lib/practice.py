"""The low level's practice simulator (toolkit: /opt/ro/lib/practice.py): your G1 in the match's own world, built by
the match's own code (world.py and its modules under /opt/ro/sim, the robot library under /opt/ro/bodies: the same
robots, arbiters, FALCON, servo and ball physics; the venue's looks left out, which moves nothing: a robot moves the
same, bit for bit). Robot 1 is yours, the other three stand parked out of the way; no referee, no opponents.

    from practice import Practice
    sim = Practice(spec, x=3.0, y=0.0, yaw=math.pi)   # spec: the game's /spec (its ball, its robot)
    sim.act({"type": "plan", "groups": ["arms"], "q": rows, ...})   # the low level's commands: None or why refused
    sim.launch(p, v)                 # a ball launcher: the ball in flight from p (m) at velocity v (m/s)
    events = sim.step(n)             # n control steps of 10 ms: the ball's events (touch, net, cross, land ...)
    sim.state()                      # your robot as the match observes it, with t (s)
    sim.palms()                      # practice only: each palm's centre, normal (its y axis) and velocity
    sim.ball()                       # practice only: the ball's position and velocity

numpy + mujoco only (the simulator's versions: [seat.low] pip).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEAT = (HERE.parent / "sim").is_dir()                # the seat (/opt/ro/sim, /opt/ro) or the repository (the sport,
for d in (HERE.parent / "sim", HERE.parent) if SEAT else (HERE.parents[1], HERE.parents[3]):          # its root)
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import world as W  # noqa: E402

PARKED = ((-7.0, 4.0), (7.0, 4.0), (7.0, -4.0))      # the other robots, standing out of the way
YOU = 0


class Practice:
    def __init__(self, spec, x: float = 3.0, y: float = 0.0, yaw: float = 0.0, wind=(0.0, 0.0)):
        self.w = W.World(spec, [wind[0], wind[1], 0.0], [], looks=False)
        self.w.place(YOU, x, y, yaw)
        for i, (px, py) in zip(range(1, 4), PARKED):
            self.w.place(i, px, py, 0.0)
        mujoco.mj_forward(self.w.model, self.w.data)

    def act(self, cmd: dict) -> str | None:
        """A low-level command of your robot (walk, plan, release) from the next control step: None, or why the
        arbiter refused it (it then changes nothing)."""
        return self.w.command(YOU, cmd)

    def launch(self, p, v) -> None:
        b = self.w.ball
        b.held, b.p, b.v = None, np.array(p, float), np.array(v, float)

    def step(self, n: int = 1) -> list[dict]:
        out = []
        for _ in range(n):
            out += self.w.step()
        return out

    def state(self) -> dict:
        return self.w.robot_state(YOU) | {"t": round(float(self.w.data.time), 3)}

    def palms(self) -> dict:
        m, d, out = self.w.model, self.w.data, {}
        for side, g in zip(("left", "right"), self.w.palms[YOU]):
            v = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, g, v, 0)
            out[side] = {"centre": d.geom_xpos[g].copy(), "normal": d.geom_xmat[g].reshape(3, 3)[:, 1].copy(),
                         "velocity": v[3:].copy()}
        return out

    def ball(self) -> tuple[np.ndarray, np.ndarray]:
        return self.w.ball.p.copy(), self.w.ball.v.copy()
