"""The reference check's match (sport.toml [reference] match; docs/screening/README.md "Reference check", tools/check
stage 5): the reference player against the scripted pair at a level, in this process. action_level "low" (the
default, what stage 5 checks: only the Engineer track is released): the low level's reference, the Engineer tasks'
oracle (builtin_players.OpenReference: the reference's decisions as raw commands, its hits by its own skill); "high":
builtin_players.Reference on the platform's skills (the Athlete track, not released: kept, not checked). perception
"camera": the player unchanged (camera images); "truth": the same player seeing the true ball and wind (fast.truth),
nothing rendered. Its report:
legal returns (a hit of ours after which the ball crosses the net inside, before our next touch) of its hits, and the
services of either side and how many were legal (not a service fault).

    python3 reference_check.py LEVEL PERCEPTION ACTION_LEVEL SEED...     one JSON line per match
    python3 reference_check.py sum FILE...                               the matches' JSON lines -> a Markdown table per
                                                                         level (the reference's ladder)"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import builtin_players as bp  # noqa: E402
import fast  # noqa: E402
from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from plugin import PIN  # noqa: E402

PLUGIN = str(HERE / "plugin.py")


def reference_match(format="single", level=1, seed=1, perception="truth", action_level="low") -> dict:
    t0 = time.monotonic()
    sport = load_plugin(PLUGIN)
    cfg = MatchConfig(sport="beachvolleyball", format=format, seats=("A",), seed=seed, first="A",
                      action_level=action_level, level=level, params=PIN)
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
        received(m)
        falls(m)
        built.append(m)
        return m
    sport.build = counted
    cls = bp.OpenReference if action_level == "low" else bp.Reference
    player = (fast.truth(cls) if perception == "truth" else cls)(local.seat_spec(sport, cfg, "A", plugin=PLUGIN), "A", seed)
    player.world = lambda: built[-1].W
    r = local.play(sport, cfg, {"A": player}, plugin=PLUGIN, render=perception == "camera",
                   every=1 if action_level == "low" else 5)   # (the low level's oracle drives every joint every step)
    m = built[-1]
    return {"won": r["winner"] == "A", "scores": [m.score["A"], m.score["scripted"]], "falls": m.fall_count,
            "game_s": round(m.k / 100.0, 1), "wall_s": round(time.monotonic() - t0, 1),
            "report": {"legal returns": [count["returns"], count["hits"]], **services(m)}, "rallies": rallies(m),
            "receives": receives(m), "timing": m.scripted.timing_report() if m.scripted else r.get("platform_seat")}


def tallied(m):
    """m.step wrapped to count the ball's touches of each rally (m.touches: unit -> touches, the service's included)."""
    m.touches, step = {}, m.step

    def stepped():
        u = m.unit()
        events = step()
        m.touches[u] = m.touches.get(u, 0) + sum(e["kind"] == "touch" for e in events or [])
        return events
    m.step = stepped


def falls(m):
    """m.step wrapped to count each side's falls (a robot going down: world.fallen from false to true): m.fall_count."""
    m.fall_count, step, down = {"A": 0, "scripted": 0}, m.step, set()

    def stepped():
        events = step()
        for i in range(len(m.team)):
            if m.W.fallen(i):
                if i not in down:
                    m.fall_count[m.team[i]] += 1
                    down.add(i)
            else:
                down.discard(i)
        return events
    m.step = stepped


def ladder(rows) -> str:
    """The matches' results (reference_match rows with level, seed) as a Markdown table, a row per level: matches won,
    the points (ours : theirs), our legal services of served, our good receives of their legal services, our falls,
    the mean game time of a match."""
    name = {1: "L1", 2: "L2", 3: "L3", 4: "BOSS"}
    out = ["| Level | Won | Points (ours : theirs) | Our legal services | Our receives (good / their legal) | Our falls "
           "| Mean match (game s) |", "|---|---|---|---|---|---|---|"]
    for lv in sorted({r["level"] for r in rows}):
        R = [r for r in rows if r["level"] == lv]
        sv = [sum(r["report"]["our legal services"][i] for r in R) for i in (0, 1)]
        rx = [sum((r["receives"].get("A") or {}).get(k, 0) for r in R) for k in ("good", "legal")]
        pct = lambda a, b: f"{a} / {b} ({100 * a / b:.0f} %)" if b else f"{a} / {b}"  # noqa: E731
        out.append(f"| {name.get(lv, lv)} | {sum(r['won'] for r in R)} / {len(R)} | {sum(r['scores'][0] for r in R)} : "
                   f"{sum(r['scores'][1] for r in R)} | {pct(*sv)} | {pct(*rx)} | {sum(r['falls']['A'] for r in R)} | "
                   f"{sum(r['game_s'] for r in R) / len(R):.0f} |")
    return "\n".join(out)


def received(m):
    """m.step wrapped to judge each service's receive as b9.py does (b9.judge: the receivers touch it first, and the
    ball, by its true flight from 5 control steps after that touch, rises b9.RISE above the contact and comes down
    inside): m.receives, one per service: the receiving side, received (good) and why, legal (not a service fault,
    known once its rally ends)."""
    import b9
    from tactics import Flight
    m.receives, step = [], m.step
    fl = Flight(m.W.spec["ball"] | {"air_density_kg_m3": m.W.spec["air_density_kg_m3"]})
    state = {"rx": None, "judge": None}

    def stepped():
        r, n_end = m.rally, len(m.points)
        events = step()
        rx = state["rx"]
        for e in events or []:
            if e["kind"] != "touch" and e["kind"] != "land" or rx is not None and rx.get("why") is not None:
                continue
            if e["kind"] == "touch" and rx is None and e["robot"] == r.server:     # the service
                rx = state["rx"] = {"side": next(s for s in m.order[:2] if s != m.team[r.server]), "good": False,
                                    "why": None, "legal": None}
                m.receives.append(rx)
            elif rx is not None and e["kind"] == "touch":
                rx["at"] = [round(abs(float(m.W.ball.p[0])), 2), round(float(m.W.ball.p[1]), 2)]
                if m.team[e["robot"]] == rx["side"]:
                    state["judge"] = m.k + 5
                    rx["why"] = "judging"
                else:
                    rx["why"] = "first touch: the serving side"
            elif rx is not None:
                rx["why"], rx["at"] = "not reached", [round(abs(float(e["point"][0])), 2), round(float(e["point"][1]), 2)]
        if state["judge"] is not None and m.k >= state["judge"]:
            fl.wind = m.W.wind.copy()
            rx["good"], rx["why"] = b9.judge(fl, m.W.ball.p, m.W.ball.v, m.half[rx["side"]])
            state["judge"] = None
        if len(m.points) != n_end:                            # the rally over: its service legal or a fault
            if rx is not None:
                rx["legal"] = not m.points[-1]["service_fault"]
                rx["why"] = rx["why"] or "timeout"
            state["rx"], state["judge"] = None, None
        return events
    m.step = stepped


def receives(m) -> dict:
    """Each receiving side's legal services and its good receives of them (received), with the misses' reasons and
    by depth (where the receive's touch or the ball's landing was, m off the net: short < 2.5 <= mid < 4.5 <= deep)."""
    out = {}
    for rx in getattr(m, "receives", []):
        if not rx["legal"]:
            continue
        o = out.setdefault(rx["side"], {"legal": 0, "good": 0, "why": {}, "depth": {}})
        x = rx.get("at", [None])[0]
        band = "?" if x is None else "short" if x < 2.5 else "mid" if x < 4.5 else "deep"
        o["depth"][band] = [a + b for a, b in zip(o["depth"].get(band, [0, 0]), (int(rx["good"]), 1))]
        o["legal"] += 1
        o["good"] += rx["good"]
        why = rx["why"].split(" (")[0].split(" at ")[0] if not rx["good"] else "good"
        o["why"][why] = o["why"].get(why, 0) + 1
    return out


def rallies(m) -> dict:
    """The rallies' lengths in touches (the service's included): mean, and how many had 3 or more."""
    n = list(m.touches.values())
    return {"n": len(n), "touches_mean": round(sum(n) / len(n), 2) if n else None, "long": sum(x >= 3 for x in n)}


def services(m) -> dict:
    """Each side's services: [legal, served] (a service fault loses the point)."""
    out = {}
    for side, name in (("A", "our legal services"), ("scripted", "their legal services")):
        mine = [i for i in range(4) if m.team[i] == side]
        faults = sum(p["server"] in mine and p["service_fault"] for p in m.points)
        served = sum(p["server"] in mine for p in m.points)
        out[name] = [served - faults, served]
    return out


if __name__ == "__main__":
    import json
    if sys.argv[1] == "sum":
        print(ladder([json.loads(x) for f in sys.argv[2:] for x in Path(f).read_text().splitlines() if x.strip()]))
        sys.exit(0)
    for s in sys.argv[4:]:
        print(json.dumps({"level": int(sys.argv[1]), "perception": sys.argv[2], "action_level": sys.argv[3],
                          "seed": int(s), **reference_match("single", int(sys.argv[1]), int(s), sys.argv[2],
                                                            sys.argv[3])}), flush=True)
