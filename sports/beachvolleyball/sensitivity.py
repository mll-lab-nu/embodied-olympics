"""Capability sensitivity (docs/construction_zh.md, step 4: the score drops as one capability is weakened): the
reference player with one capability weakened at strength F, its skills the same, single format, high level, in this
process (core/local.py), paired with the reference player as it is on the same seeds (the point share's difference):

    none  -   the reference player as it is
    rep   K   a replica (the noise): the reference player with its hits' points moved by up to 5e-5 m (one decimal
              more than it sends), its K-th draw
    A1    S   3D perception: every camera ray it sees the ball on moved by a random S m (each axis)
    A2    F   physics: its flight model's drag times F
    A4    F   latency: its commands reach the match DELAY s after it made them (a timed one counts from its arrival, as
              over the service) and it allows for F of that (the control: F = 1)
    B2    F   strategy: its returns go F of the way from short (the opponents wait deep) to the nearer opponent

    python3 sensitivity.py CAP F LEVEL [--fast] SEED...      one JSON line per match (the point share)

--fast: true perception, no rendering (fast.py; step 4's large samples; A1's noise is then on the true rays).

Run in the sport's directory with the repository on the path."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import builtin_players as bp  # noqa: E402
import fast  # noqa: E402
from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from plugin import PIN  # noqa: E402

PLUGIN = str(HERE / "plugin.py")
DELAY = 0.15                                     # s: A4's command latency (about the live service's)
EVERY = 5                                        # control steps between a player's acts (core/local.py play)
WAIT = (2.8, 1.05)                               # m: where the scripted pair waits (scripted.DEFEND, its y)
F = 1.0                                          # the strength (set from the command line)


class Replica(bp.Reference):
    """rep: its hits' points moved by up to 5e-5 m (an irrelevant detail: the noise of a replica)."""

    def send(self, st, e, cmd):
        if cmd["type"] == "hit":
            g = np.random.default_rng([int(F), *self.points, len(cmd["p"])])
            cmd = dict(cmd, p=[float(x) + float(g.uniform(-5e-5, 5e-5)) for x in cmd["p"]])
        return super().send(st, e, cmd)


class Seeing(bp.Reference):
    """A1: each ray moved by N(0, F) m on each axis."""

    def new_rally(self):
        super().new_rally()
        add, g = self.track.add, np.random.default_rng([self.seed, self.rallies, 7])
        self.track.add = lambda t, rays, hit=None: add(t, [(o + g.normal(0, F, 3), d) for o, d in rays], hit)


class Drag(bp.Reference):
    """A2: drag times F (the tracker copies the flight model each rally)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.flight.k *= F
        self.track = bp.Tracker(self.flight)


class Late(bp.Reference):
    """A4: each act reaches the match DELAY later (EVERY steps between acts, core/local.py); allows for F of it."""

    def act(self, view):
        q = self.__dict__.setdefault("late", [])
        q.append(super().act(view))
        return q.pop(0) if len(q) > round(DELAY * bp.RATE / EVERY) else None

    def lag(self) -> float:
        return F * DELAY


class Aim(bp.Reference):
    """B2: returns F of the way toward the nearer opponent's wait spot."""

    def outgoing(self, nxt, p, h):
        g = np.random.default_rng([self.seed, *self.points, 3])
        short = np.array([-h * float(g.uniform(1.7, 2.8)), float(g.uniform(-0.55, 0.55))])
        deep = np.array([-h * WAIT[0], WAIT[1] if short[1] >= 0 else -WAIT[1]])
        aim = (1 - F) * short + F * deep
        self.return_aim = (h, aim)                                   # (its returns' landing correction, the same)
        x, y = aim - self.return_err.get(h, 0.0)
        return self.flight.launch(p, [x, y, 0.1], 3.0)


PLAYERS = {"none": bp.Reference, "rep": Replica, "A1": Seeing, "A2": Drag, "A4": Late, "B2": Aim}   # (A3 at the high
                                                 # level is the platform's: not the player's, construction step 4)


def match(cap: str, level: int, seed: int, quick: bool = False) -> dict:
    sport = load_plugin(PLUGIN)
    cfg = MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=seed, first="A",
                      action_level="high", level=level, params=PIN)
    built, build = [], sport.build
    sport.build = lambda c: built.append(build(c)) or built[-1]
    cls = fast.truth(PLAYERS[cap]) if quick else PLAYERS[cap]
    pl = cls(local.seat_spec(sport, cfg, "A", plugin=PLUGIN), "A", seed)
    pl.world = lambda: built[-1].W
    with tempfile.TemporaryDirectory() as tmp:
        r = local.play(sport, cfg, {"A": pl}, data=tmp, plugin=PLUGIN, render=not quick)
    m = built[-1]
    return {"cap": cap, "f": F, "level": level, "seed": seed, "fast": quick, "score": dict(m.score),
            "point_share": round(m.continuous_score()["A"], 4), "winner": r["winner"], "finished": r["finished"]}


if __name__ == "__main__":
    cap, F, level, args = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
    for s in (a for a in args if a != "--fast"):
        print(json.dumps(match(cap, level, int(s), "--fast" in args)), flush=True)
