"""The reference check's match (sport.toml [reference] match; docs/screening/README.md "Reference check", tools/check
stage 5): the reference player (builtin_players.Reference, the platform's skills only) against the scripted pair at a
level, in this process. perception "camera": the player unchanged (camera images); "truth": the same player seeing the
true ball and wind (fast.truth), nothing rendered. Its report: legal returns (a hit of ours after which the ball crosses
the net inside, before our next touch) of its hits."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import builtin_players as bp  # noqa: E402
import fast  # noqa: E402
from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(HERE / "plugin.py")


def reference_match(format="single", level=1, seed=1, perception="truth") -> dict:
    sport = load_plugin(PLUGIN)
    cfg = MatchConfig(sport="beachvolleyball", format=format, seats=("A",), seed=seed, first="A",
                      action_level="high", level=level)
    built, build, count = [], sport.build, {"hits": 0, "returns": 0, "open": False}

    def counted(c):                                        # our hits, and the ones that crossed the net inside
        m = build(c)
        step = m.step

        def stepped():
            events = step()
            for e in events or []:
                if e["kind"] == "touch":
                    ours = m.team[e["robot"]] == "A"
                    count["hits"] += ours and not count["open"]
                    count["open"] = ours
                elif e["kind"] == "cross" and count["open"]:
                    count["returns"] += bool(e.get("inside"))
                    count["open"] = False
            return events
        m.step = stepped
        built.append(m)
        return m
    sport.build = counted
    player = (fast.truth(bp.Reference) if perception == "truth" else bp.Reference)(
        local.seat_spec(sport, cfg, "A", plugin=PLUGIN), "A", seed)
    player.world = lambda: built[-1].W
    r = local.play(sport, cfg, {"A": player}, plugin=PLUGIN, render=perception == "camera")
    m = built[-1]
    return {"won": r["winner"] == "A", "scores": [m.score["A"], m.score["scripted"]],
            "report": {"legal returns": [count["returns"], count["hits"]]}}
