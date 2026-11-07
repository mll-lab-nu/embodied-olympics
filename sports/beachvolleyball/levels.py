"""The scripted levels against each other (docs/ARCHITECTURE.md §7, step 4: the levels are monotone): a single match
whose side A is a second scripted pair (scripted.Team at level MINE on A's robots, in this process) against the
scripted pair at level THEIRS; A's seat itself does nothing.

    python3 levels.py MINE THEIRS SEED... [--low]      one JSON line per match (--low: the Engineer tasks' action
                                                       level, open robot control for both pairs; default high)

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


class Both:
    """The world's scripted pair and the second pair (side A's robots): both act, start a rally and take their legs;
    everything else is the world's pair's."""

    def __init__(self, theirs, ours):
        self.theirs, self.ours = theirs, ours

    def act(self):
        self.theirs.act()
        self.ours.act()

    def new_rally(self):
        self.theirs.new_rally()
        self.ours.new_rally()

    def prepare(self):                                   # (both pairs' legs before each placement)
        self.theirs.prepare()
        self.ours.prepare()

    def install(self, row) -> dict:                      # (the second pair's rows come as the platform side's,
        if row.get("pair") == "A":                       # marked: platform_commands below)
            return self.ours.install({k: v for k, v in row.items() if k != "pair"})
        return self.theirs.install(row)

    def __getattr__(self, k):
        return getattr(self.theirs, k)


def match(mine: int, theirs: int, seed: int, action_level: str = "high") -> dict:
    sport = load_plugin(PLUGIN)
    cfg = MatchConfig(sport="beachvolleyball", format="match", seats=("A",), seed=seed, first="A",
                      action_level=action_level, level=theirs, params=PIN,
                      platform_seat={})                  # ({}: both pairs inside the world, alike: no platform seat)
    build, built = sport.build, []

    def with_ours(c):                                    # the match, its scripted pair also playing side A's robots
        m = build(c)
        W = m.W
        W.players = frozenset()                          # (side A's robots: the second pair's, the platform's)
        mine_robots = [i for i in range(4) if m.team[i] == "A"]
        if W.walkerless:                                 # the low level: a player's robots are walkerless; the
            W.walkerless = W.walkerless - set(mine_robots)   # second pair's legs are the platform's, as the first's
            for i in mine_robots:                        # (its rig and arbiter as the scripted pair's at the start)
                W.give(i, W.spec.get("open_walker", "falcon_legs"))
        ours = scripted.team(m, mine_robots, mine)
        plat = m.platform_commands
        m.scripted = Both(m.scripted, ours)              # (a pair's own attributes stay plain: its memory is pickled)
        m.platform_commands = lambda k, wait=True: plat(k, wait) + [("scripted", dict(r, pair="A"))
                                                                    for r in ours.due(k, wait)]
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
    return {"mine": mine, "theirs": theirs, "seed": seed, "action_level": action_level, "score": {s: sum(p["winner"] == s for p in m.points)
                                                                    for s in ("A", "scripted")},
            "winner": r["winner"], "finished": r["finished"], "services": services(m), "rallies": rallies(m),
            "receives": receives(m),
            "timing": {"A": m.ours.timing_report(), "scripted": m.scripted.timing_report()}}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    al = "low" if "--low" in sys.argv[1:] else "high"
    mine, theirs = int(args[0]), int(args[1])
    for s in args[2:]:
        print(json.dumps(match(mine, theirs, int(s), al)), flush=True)
