"""The scripted levels against each other (docs/construction_zh.md, step 4: the levels are monotone): a single match
whose side A is a second scripted pair (scripted.Team at level MINE on A's robots, in this process) against the
scripted pair at level THEIRS; A's seat itself does nothing.

    python3 levels.py MINE THEIRS SEED...      one JSON line per match

Run in the sport's directory with the repository on the path."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import scripted  # noqa: E402
from reference_check import rallies, received, receives, services, tallied  # noqa: E402
from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from plugin import PIN  # noqa: E402

PLUGIN = str(HERE / "plugin.py")


class Idle:
    """Side A's seat: nothing (its robots are the second pair's)."""

    def act(self, view):
        return None


def match(mine: int, theirs: int, seed: int) -> dict:
    sport = load_plugin(PLUGIN)
    cfg = MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=seed, first="A",
                      action_level="high", level=theirs, params=PIN)
    build, built = sport.build, []

    def with_ours(c):                                    # the match, its scripted pair also playing side A's robots
        m = build(c)
        m.W.players = frozenset()                        # (side A's robots: the second pair's, the platform's)
        ours = scripted.team(m, [i for i in range(4) if m.team[i] == "A"], mine)
        act, new, plat, apply = m.scripted.act, m.scripted.new_rally, m.platform_commands, m.apply
        prep = m.scripted.prepare
        m.scripted.act = lambda: (act(), ours.act())
        m.scripted.new_rally = lambda: (new(), ours.new_rally())
        m.scripted.prepare = lambda: (prep(), ours.prepare())     # (both pairs' legs before each placement)
        m.platform_commands = lambda k, wait=True: plat(k, wait) + [("A", r) for r in ours.due(k, wait)]
        m.apply = lambda seat, cmd: ours.install(cmd) if seat == "A" and cmd.get("type") == "scripted" else \
            apply(seat, cmd)
        m.setup()                                        # (placed again: side A's legs now its pair's)
        tallied(m)
        received(m)
        m.ours = ours
        built.append(m)
        return m
    sport.build = with_ours
    with tempfile.TemporaryDirectory() as tmp:
        r = local.play(sport, cfg, {"A": Idle()}, data=tmp, plugin=PLUGIN, render=False)
    m = built[-1]
    return {"mine": mine, "theirs": theirs, "seed": seed, "score": {s: sum(p["winner"] == s for p in m.points)
                                                                    for s in ("A", "scripted")},
            "winner": r["winner"], "finished": r["finished"], "services": services(m), "rallies": rallies(m),
            "receives": receives(m),
            "timing": {"A": m.ours.timing_report(), "scripted": m.scripted.timing_report()}}


if __name__ == "__main__":
    mine, theirs = int(sys.argv[1]), int(sys.argv[2])
    for s in sys.argv[3:]:
        print(json.dumps(match(mine, theirs, int(s))), flush=True)
