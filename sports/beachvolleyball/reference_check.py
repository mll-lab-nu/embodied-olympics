"""The reference check's match (sport.toml [reference] match; docs/screening/README.md "Reference check", tools/check
stage 5): the reference player (builtin_players.Reference, the platform's skills only) against the scripted pair at a
level, in this process. perception "camera": the player unchanged (camera images); "truth": the same player seeing the
true ball and wind (fast.truth), nothing rendered. action_level "low": the low level's reference, the Engineer tasks'
oracle (builtin_players.OpenReference: the same decisions as raw commands, its hits by its own skill). Its report:
legal returns (a hit of ours after which the ball crosses the net inside, before our next touch) of its hits, and the
services of either side and how many were legal (not a service fault).

    python3 reference_check.py LEVEL PERCEPTION ACTION_LEVEL SEED...     one JSON line per match"""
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


def reference_match(format="single", level=1, seed=1, perception="truth", action_level="high") -> dict:
    sport = load_plugin(PLUGIN)
    cfg = MatchConfig(sport="beachvolleyball", format=format, seats=("A",), seed=seed, first="A",
                      action_level=action_level, level=level)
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
        tallied(m)
        built.append(m)
        return m
    sport.build = counted
    cls = bp.OpenReference if action_level == "low" else bp.Reference
    player = (fast.truth(cls) if perception == "truth" else cls)(local.seat_spec(sport, cfg, "A", plugin=PLUGIN), "A", seed)
    player.world = lambda: built[-1].W
    r = local.play(sport, cfg, {"A": player}, plugin=PLUGIN, render=perception == "camera")
    m = built[-1]
    return {"won": r["winner"] == "A", "scores": [m.score["A"], m.score["scripted"]],
            "report": {"legal returns": [count["returns"], count["hits"]], **services(m)}, "rallies": rallies(m)}


def tallied(m):
    """m.step wrapped to count the ball's touches of each rally (m.touches: unit -> touches, the service's included)."""
    m.touches, step = {}, m.step

    def stepped():
        u = m.unit()
        events = step()
        m.touches[u] = m.touches.get(u, 0) + sum(e["kind"] == "touch" for e in events or [])
        return events
    m.step = stepped


def rallies(m) -> dict:
    """The rallies' lengths in touches (the service's included): mean, and how many had 3 or more."""
    n = list(m.touches.values())
    return {"n": len(n), "touches_mean": round(sum(n) / len(n), 2) if n else None, "long": sum(x >= 3 for x in n)}


def services(m) -> dict:
    """Each side's services: [legal, served] (a service fault: the first ones served again, D10, and the points)."""
    out = {}
    for side, name in (("A", "our legal services"), ("scripted", "their legal services")):
        mine = [i for i in range(4) if m.team[i] == side]
        faults = sum(f["server"] in mine for f in m.serve_faults) + \
            sum(p["server"] in mine and p["service_fault"] for p in m.points)
        served = sum(f["server"] in mine for f in m.serve_faults) + sum(p["server"] in mine for p in m.points)
        out[name] = [served - faults, served]
    return out


if __name__ == "__main__":
    import json
    for s in sys.argv[4:]:
        print(json.dumps({"level": int(sys.argv[1]), "perception": sys.argv[2], "action_level": sys.argv[3],
                          "seed": int(s), **reference_match("single", int(sys.argv[1]), int(s), sys.argv[2],
                                                            sys.argv[3])}), flush=True)
