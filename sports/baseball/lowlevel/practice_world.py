"""The post-match skill test's world (simulator side only since baseball-g1-2, open robot control: the seat gets no
world, lowlevel/evaluator.py api_case): your G1 in the match's own world, built by the match's own code (world.py and
its modules: the same robots, arbiters, walker, servo, bat, ball, hands and pocket laws). The batter stands in its
box with its bat and the pitcher just behind the rubber with a new ball in its right hand, placed as a pitch places
them (their legs held where they stand: World.stand_ready); no fielders, no referee, no clock, no execution scatter
(D9). Under open robot control (open=True, the low level's: sport.toml [modes.low] official = "open") both robots are
on the match's OpenArbiter and walker, as a low-level player's. A robot moves the same here as in a match, bit for
bit, from the same state.

    from practice_world import Practice
    sim = Practice("pitcher", open=True)   # or "batter": your robot is that one
    sim.act(cmd)                     # a low-level command of your robot (walk, plan, release, walk_plan, joints; a
                                     # plan's `open`): None, or why it was refused (nothing changes then)
    events = sim.step(n)             # n control steps of 10 ms: the world's events (release, bat, touch, fall, ...)
    sim.state()                      # your robot as the match observes it (observation robots entry), with t (s) and
                                     # k (the control step, the count a plan's k0 refers to)
    sim.ball()                       # practice only: the ball's position and velocity
    sim.put_ball(p, v)               # practice only: the ball free at p with velocity v (a pitch to swing at)
    sim.sweet_spot()                 # practice only: the bat's sweet spot's position and velocity
    sim.place()                      # placed again as for a pitch

numpy + mujoco only (the simulator's versions: [seat.low] pip).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for d in (HERE.parent, HERE.parents[2]):             # the sport, the repository's root
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import field as F  # noqa: E402
import robots as R  # noqa: E402
import world as W  # noqa: E402

ROLE = {"batter": R.BATTER, "pitcher": R.PITCHER}


class Practice:
    def __init__(self, role: str, open: bool = False, walker: str | None = None):
        self.you = ROLE[role]
        self.w = W.World(2, looks=False, open_walker=walker)    # the field's looks are visual only
        for i in ROLE.values():
            self.w.set_open(i, open)
        self.place()

    def place(self) -> None:
        """The batter in its box with its bat, the pitcher on the rubber with a new ball in its hand, as for a pitch."""
        w = self.w
        w.place(R.BATTER, *F.BATTER_SPOT)
        w.place(R.PITCHER, *F.MOUND)
        w.settle()
        w.hands.give(R.PITCHER, "hand")
        w.pending_release.clear()
        w.stand_ready()

    def act(self, cmd: dict) -> str | None:
        """A low-level command of your robot from the next control step: None, or why it was refused."""
        return self.w.command(self.you, cmd, self.w.team.k)

    def step(self, n: int = 1) -> list[dict]:
        out = []
        for _ in range(n):
            out += self.w.step()
        return out

    def state(self) -> dict:
        k = self.w.team.k
        return self.w.robot_state(self.you) | {"t": round(k * W.DT, 3), "k": k}

    def ball(self) -> tuple[np.ndarray, np.ndarray]:
        return self.w.ball_pos(), self.w.ball_vel()

    def put_ball(self, p, v) -> None:
        self.w.put_ball(p, v)

    def sweet_spot(self) -> tuple[np.ndarray, np.ndarray]:
        m, d = self.w.model, self.w.data
        s = m.site(R.prefix(R.BATTER) + "bat_sweet").id
        v = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, s, v, 0)
        return d.site_xpos[s].copy(), v[3:].copy()
