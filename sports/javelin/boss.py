"""The javelin's BOSS: the strongest level of its single format (sport.toml [spec] field_levels "4" = {boss = true}),
seven scripted robots with privileges, each declared in sport.toml [[deviations]] (D11):

  information  before it throws, each knows the round's true wind (the simulator's number, not the windsocks) and its
               own gripper timing error of that trial (the draw of its own stream that a player only meets as scatter),
               and moves its release time against that error (its release is where it plans it)
  computation  a table made offline (boss.json, by kit_offline.throwing.boss): every candidate's mark over a grid of
               winds; and rehearsals: the seven share out the candidates in the table's order for the true wind (robot i
               takes the i-th, the (i+7)-th, ...), each throws its first REHEARSE in its own world under the true
               conditions and keeps the farthest valid one (the world is deterministic, so the kept rehearsal is its
               trial); if none beats the player's mark (below), up to MORE further ones of its share until one does.
               So the field's best of a round is at least the best of the table's top 7 x REHEARSE candidates
  the player   it reads the commands the player's robot took in its last trial (kit.throwing.field: rival; the stance,
               every plan with its rows, release time, gains and feed-forward, every walk and handback) and replays
               them in its own world under the round's true wind and the player's true timing error of the round: the
               mark the player throws this round if it repeats its last trial. Its target is that mark or the player's
               best so far, whichever is farther (one replay a round, kept for the round's other robots; a robot after
               the player in the round replays the trial just thrown, so its target is that trial's own mark)
  candidates   every technique of techniques.json and the specialists of boss_techniques.json (each the farthest valid
               technique of a search in one wind without robustness: optimize.py --wind --exact), each with its release
               shifted (kit_offline.throwing.boss SHIFTS_MS)

The robot, its limits, the physics and the referee are everyone's: the privilege is information and computation only.
It has no bold technique (it knows how each throw ends): what the player's commands change is how far down its share
it searches. Each aims as its technique does (its own facing).

The runtime only, private_official (sport.toml [package]): the official simulator's field builds it through the plugin
(plugin.py make_boss, ThrowEvent.boss; kit.throwing.field), a practice tree has neither it nor its data. The table and
the specialists are built offline, outside every simulator, seat and practice sandbox:
    python3 -m kit_offline.throwing.boss sports/javelin/plugin.py all --ways DIR     (sports/_kit_offline/__init__.py)
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from kit.throwing import technique

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE, SPECIALIST_FILE = "boss.json", "boss_techniques.json"
REHEARSE = 3                              # candidates a robot rehearses, of its share, best rated first
MORE = 3                                  # further ones of its share while none beats the target (the farthest valid stands)


def load(here: str) -> dict | None:
    """The BOSS's data of the event in directory `here` (the table and the specialists), or None if it has none."""
    path = os.path.join(here, TABLE)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    spec = os.path.join(here, SPECIALIST_FILE)
    data["specialists"] = technique.load(spec) if os.path.exists(spec) else {}
    return data


def candidates(ev, data: dict) -> list[tuple[str, int, technique.Technique]]:
    """(name, shift ms, technique) of every candidate, in the table's order."""
    techs = {**ev.techniques, **data["specialists"]}
    return [(n, int(s), techs[n]) for n, s in data["candidates"]]


def shifted(tech: technique.Technique, shift_ms: float) -> technique.Technique:
    return technique.Technique(tech.keys, tech.times, round(tech.release_s + shift_ms / 1000, 4), tech.x, tech.y,
                               tech.facing)


def trial(world, stance: dict, plan: dict, wind, jitter_s: float) -> dict:
    """A trial of these commands under this wind and timing error, the release moved against the error (the BOSS's
    correction: the hand lets go when the plan says)."""
    return world.throw(plan["rows"], round(plan["release_s"] - jitter_s, 4),
                       (stance["x"], stance["y"], math.radians(stance["facing"])), np.asarray(wind, float), jitter_s,
                       qd=plan["qd"])


class Boss:
    """The BOSS's choice of a throw (kit.throwing.field.Field at a boss level), from its data in this directory."""

    def __init__(self, ev):
        data = load(HERE)
        if not data:
            raise ValueError(f"{ev.name}: a boss level needs sports/{ev.name}/{TABLE} (python3 -m kit_offline.throwing.boss)")
        self.ev = ev
        self.cands = [(n, s, t.commands(ev.robot)) for n, s, t in
                      ((n, s, shifted(t, s)) for n, s, t in candidates(ev, data))]
        self.axes = [np.asarray(data["grid"][k], float) for k in ("wind_x", "wind_y")]
        self.marks = np.asarray(data["marks"], float).reshape(len(self.cands), *(len(a) for a in self.axes))
        self.seen = (None, 0.0)               # (which trial, wind and timing error; the replay's mark)

    def rate(self, wind) -> np.ndarray:
        """Each candidate's mark (0: not valid) in the table at this wind (bilinear in the grid, clamped at its
        edges)."""
        out = self.marks
        for ax, v in zip(self.axes, wind[:2]):
            v = min(max(float(v), ax[0]), ax[-1])
            i = int(np.clip(np.searchsorted(ax, v) - 1, 0, len(ax) - 2))
            u = (v - ax[i]) / (ax[i + 1] - ax[i])
            out = (1.0 - u) * out[:, i] + u * out[:, i + 1]
        return out

    def target(self, world, wind, rival: dict | None) -> float:
        """The mark to beat: the player's best so far, or its last trial's commands replayed in `world` under this
        wind and the player's timing error of the round, whichever is farther (0 without a player)."""
        if not rival:
            return 0.0
        best = rival["best"] or 0.0
        if rival["sent"] is None:
            return best
        key = (rival["trials"], tuple(np.round(np.asarray(wind, float), 6)), rival["jitter_s"])
        if self.seen[0] != key:
            from kit.throwing.sport import judge
            self.seen = (key, judge(self.ev, world.replay(rival["sent"], wind, rival["jitter_s"]))[0] or 0.0)
        return max(best, self.seen[1])

    def throw(self, world, i: int, size: int, wind, jitter_s: float, rival: dict | None = None) -> tuple[dict, dict]:
        """Scripted robot i's (0 .. size - 1) trial in `world` (the scripted athletes' own) under the round's true wind
        and its true timing error, against the player (`rival`, see target): the result of its farthest valid
        rehearsal (or of its first, none being valid) and what it threw."""
        return self.pick(world, self.options(world, i, size, wind, jitter_s), i, size, wind, jitter_s, rival)

    def options(self, world, i: int, size: int, wind, jitter_s: float) -> dict:
        """What robot i throws before the player's trial is known (kit.throwing.fieldproc throws it ahead): its share
        of the candidates and its first REHEARSE rehearsals."""
        rated = self.rate(wind)
        share = sorted(range(len(self.cands)), key=lambda c: (-rated[c], c))[i::size][:REHEARSE + MORE]
        return {"share": share, "done": [trial(world, *self.cands[c][2], wind, jitter_s) for c in share[:REHEARSE]]}

    def extend(self, world, opts: dict, wind, jitter_s: float) -> bool:
        """One more rehearsal of the share into its options, which pick may use (False: all thrown)."""
        if len(opts["done"]) >= len(opts["share"]):
            return False
        opts["done"].append(trial(world, *self.cands[opts["share"][len(opts["done"])]][2], wind, jitter_s))
        return True

    def pick(self, world, opts: dict, i: int, size: int, wind, jitter_s: float, rival: dict | None = None) -> tuple:
        """throw() from its options: further rehearsals of the share while none beats the target."""
        from kit.throwing.sport import judge
        goal = self.target(world, wind, rival)
        best = first = None
        n = 0                                            # rehearsals
        for c in opts["share"]:
            if n >= REHEARSE and best is not None and best[0] > goal:
                break
            r = opts["done"][n] if n < len(opts["done"]) else trial(world, *self.cands[c][2], wind, jitter_s)
            n += 1
            mark = judge(self.ev, r)[0]
            first = first or (r, c)
            if mark is not None and (best is None or mark > best[0]):
                best = (mark, r, c)
        r, c = best[1:] if best else first
        return r, {"boss": {"technique": self.cands[c][0], "shift_ms": self.cands[c][1], "rehearsed": n,
                            "target": round(goal, 2)}}
