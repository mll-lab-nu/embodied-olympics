"""The post-match skill test's world (simulator side only since 2026-10-18: the seat's practice goes through the
practice service, seat/lib/practice.py; lowlevel/evaluator.py api_case): one G1 in the match's own world, built by the
match's own code (world.py: the same robots, arbiters, walker, servo and ball physics; the venue's looks left out,
which moves nothing: a robot moves the same, bit for bit). Robot 1 is the tested one (under open robot control when
the spec has open_control: the match's OpenArbiter and walker), the other three stand parked out of the way; no
referee, no opponents.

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
for d in (HERE.parent, HERE.parents[2]):             # the sport, the repository's root
    if (d / "core").is_dir() or (d / "world.py").is_file():
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import world as W  # noqa: E402

PARKED = ((-6.5, 4.5), (6.5, 4.5), (6.5, -4.5))      # the other robots, standing out of the way
YOU = 0


class Practice:
    def __init__(self, spec, x: float = 3.0, y: float = 0.0, yaw: float = 0.0, wind=(0.0, 0.0), walkerless=False,
                 sensing_seed=None):
        """walkerless: no walking policy on any robot, as a low duel's when the seat is given none (plugin.py
        PLAYER_WALKER); the skill diagnostic (evaluator.py api_case, not scored) keeps the walker standing its robot.
        sensing_seed: the joint sensors' seed (world.World; a match's is its seed)."""
        opn = range(4) if spec.get("open_control") else ()
        self.w = W.World(spec, [wind[0], wind[1], 0.0], [], looks=False, open_robots=opn,   # (as a low duel's)
                         walkerless=opn if walkerless else (), sensing_seed=sensing_seed)
        self.w.place(YOU, x, y, yaw)
        for i, (px, py) in zip(range(1, 4), PARKED):
            self.w.place(i, px, py, 0.0)
        mujoco.mj_forward(self.w.model, self.w.data)

    def act(self, cmd: dict) -> str | None:
        """A low-level command of your robot (joints, plan, walk_plan) from the next control step: None, or why the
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
