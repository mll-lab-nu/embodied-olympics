"""Simple baseline players (docs/construction_zh.md, step 4: each loses most of its matches against every scripted
level), single format, high level, in this process (core/local.py). Each serves as the reference player does (step
4: the simple players all serve so; a baseline must not lose for not serving):

    fixed    does nothing else
    random   builtin_players.Random's plausible random intents otherwise
    reflect  the reference player that never walks: its hits from wherever the robot stands
    middle   the reference player whose robots only stand in the middle of their half and hit from there

    python3 baselines.py PLAYER LEVEL [--fast] SEED...      one JSON line per match (the scores)

--fast: true perception, no rendering (fast.py; step 4's large samples).

Run in the sport's directory with the repository on the path."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import builtin_players as bp  # noqa: E402
import fast  # noqa: E402
import world as W  # noqa: E402
from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from plugin import PIN  # noqa: E402

PLUGIN = str(HERE / "plugin.py")
MIDDLE = (2.1, 0.85)                              # m: the middle of a half (off the net, either side of the axis)


class Fixed(bp.Reference):
    """The reference player's serve, nothing else."""

    def act(self, view):
        st = view.get("state") or {}
        if st.get("situation") == "between_rallies" or st.get("situation") == "service" and st.get("serving"):
            return super().act(view)
        return None

    def send(self, st, e, cmd):
        if e == st.get("server"):                                        # (the partner stays)
            super().send(st, e, cmd)


class Random:
    """builtin_players.Random's intents, but the serve: the reference player's (Fixed)."""

    def __init__(self, spec, seat, seed=0, serve=Fixed):
        self.server, self.rnd = serve(spec, seat, seed), bp.Random(spec, seat, seed)

    def act(self, view):
        st = view.get("state") or {}
        if st.get("situation") in ("between_rallies", "service"):
            return self.server.act(view)
        return self.rnd.act(view)

    def review(self, reply):
        return self.rnd.review(reply)


class Reflect(bp.Reference):
    """The reference player whose moves keep each robot where it stands."""

    def spot(self, st, e):
        r = st["robots"][e]
        return r["x"], r["y"]

    def kept(self, st, e, cmd):
        if cmd["type"] != "move":
            return cmd
        x, y = self.spot(st, e)
        return dict(cmd, x=x, y=y)

    def lower(self, st, e, cmd, ch):
        return super().lower(st, e, self.kept(st, e, cmd), ch)

    def send(self, st, e, cmd):
        return super().send(st, e, self.kept(st, e, cmd))


class Middle(Reflect):
    """The reference player whose moves go to the middle of its half (each robot its own side of the axis)."""

    def spot(self, st, e):
        side = 1.0 if sorted(st["robots"]).index(e) == 0 else -1.0
        return st["half"] * MIDDLE[0], side * MIDDLE[1]


PLAYERS = {"fixed": Fixed, "random": Random, "reflect": Reflect, "middle": Middle}


def player(name: str, spec, seed: int, world=None):
    """The baseline; with world (a callable: the match's World) seeing the truth (fast.py)."""
    if world is None:
        return PLAYERS[name](spec, "A", seed)
    if name == "random":
        out = Random(spec, "A", seed, serve=fast.truth(Fixed))
        out.server.world = world
        return out
    out = fast.truth(PLAYERS[name])(spec, "A", seed)
    out.world = world
    return out


def match(name: str, level: int, seed: int, quick: bool = False) -> dict:
    sport = load_plugin(PLUGIN)
    cfg = MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=seed, first="A",
                      action_level="high", level=level, params=PIN)
    built, build, touches, touch = [], sport.build, [], W.World.touch
    players = {"A": player(name, local.seat_spec(sport, cfg, "A", plugin=PLUGIN), seed,
                           (lambda: built[-1].W) if quick else None)}
    sport.build = lambda c: built.append(build(c)) or built[-1]          # (the match, for its points)

    def touched(self, i, t, part, where):                                # (who played the ball, for each point)
        touches.append((t, i))
        return touch(self, i, t, part, where)
    W.World.touch = touched
    try:
        with tempfile.TemporaryDirectory() as tmp:
            r = local.play(sport, cfg, players, data=tmp, plugin=PLUGIN, render=not quick)
    finally:
        W.World.touch = touch
    m, points, t0 = built[-1], {}, -1.0
    for p in m.points:                           # a point: who won it, by which rule, and whether the side that
        own = {m.team[i] for t, i in touches if t0 < t <= p["t"]}   # lost it touched the ball in that rally
        k = f"{p['winner']} {p['rule']}{' (loser touched)' if any(x != p['winner'] for x in own) else ''}"
        points[k], t0 = points.get(k, 0) + 1, p["t"]
    share = m.continuous_score()["A"]
    return {"player": name, "level": level, "seed": seed, "fast": quick, "scores": r["scores"], "winner": r["winner"],
            "finished": r["finished"], "point_share": round(share, 4), "points": points}


if __name__ == "__main__":
    name, level, args = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    for s in (a for a in args if a != "--fast"):
        print(json.dumps(match(name, level, int(s), "--fast" in args)), flush=True)
