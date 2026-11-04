"""athletics: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric / num / den names).

features(final, events, seat) reads world/final.json sport_fields `results` (one row per race: per side lane, status
finished | dq | dnf, time, reason, progress_m, hurdles_down, reaction_s) and the world's events (episode.jsonl: `down`
and `hurdle_passed` with their race). `seat` is the program's side. Counts per match (the nodes pool them over the
checkpoint's matches), and `cv` (the spread of the three attempts' times, when all three finished). Never imported by
the simulator (tools/sportlib.py NOT_IN_SIM); imports nothing of the framework.
"""
from __future__ import annotations

NEEDS_EVENTS = True                      # the falls (`down`) and hurdle 1 (`hurdle_passed`) of each race
FOULS = ("TR16.8", "TR17.3.1", "TR22.6.1")   # false start, leaving the lane, a leg beside a hurdle
START_M = 5.0
HURDLE1_M = 13.72
FEW_DOWN = 6                             # hurdles knocked down: the reference program's median in a finished race
                                         # (5-9 at x1 in process, 20 seeds; the 0.08 m hurdles)


def _results(final: dict) -> list:
    sf = final.get("sport_fields") if isinstance(final.get("sport_fields"), dict) else final
    return [r for r in (sf or {}).get("results") or [] if isinstance(r, dict)]


def features(final: dict, events: list, seat: str) -> dict:
    races = [r.get(seat) for r in _results(final)]
    races = [r for r in races if isinstance(r, dict)]
    if not races:
        return {}
    down, h1 = set(), set()
    for e in events or []:
        if not isinstance(e, dict) or e.get("side") != seat:
            continue
        kind = e.get("ev") or e.get("type")
        if kind == "down":
            down.add(e.get("race"))
        elif kind == "hurdle_passed" and e.get("hurdle") == 1:
            h1.add(e.get("race"))
    out = {"races": len(races), "starts": 0, "upright": 0, "finished": 0, "no_foul": 0, "first_hurdle": 0,
           "few_hits": 0}
    times = []
    for i, r in enumerate(races, 1):
        status, reason = r.get("status"), str(r.get("reason") or "")
        prog = float(r.get("progress_m") or 0.0)
        fin = status == "finished"
        out["finished"] += fin
        out["starts"] += prog >= START_M and not reason.startswith("TR16.8")
        out["upright"] += (i not in down) if events else (fin or not reason.startswith("down"))
        out["no_foul"] += not reason.startswith(FOULS)
        out["first_hurdle"] += (i in h1) if events else prog > HURDLE1_M + 0.5
        out["few_hits"] += fin and int(r.get("hurdles_down") or 0) <= FEW_DOWN
        if fin and isinstance(r.get("time"), (int, float)):
            times.append(float(r["time"]))
    if len(times) == len(races) and len(times) >= 2:
        m = sum(times) / len(times)
        out["cv"] = round((sum((t - m) ** 2 for t in times) / len(times)) ** 0.5 / m, 4)
    return out
