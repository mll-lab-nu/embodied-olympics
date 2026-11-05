"""baseball: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric names).

features(final, events, seat) reads world/final.json sport_fields (`pitches`: batting side, result, swung; `stats`:
the box score per batting side; `runs`; `decisions`: the half-innings) and the world's `fall` events (robot, n: the
physics step). A robot's side changes with the half-inning: the offence slots (robot_model.OFFENCE) belong to the
batting side, the others to the fielding side. Never imported by the simulator (tools/sportlib.py NOT_IN_SIM);
imports nothing of the framework (sport isolation).
"""
from __future__ import annotations

NEEDS_EVENTS = True
PHYSICS_DT = 0.002                    # s: the physics step of the events' n (sport.toml [spec] physics: 2 ms)
OFFENCE = (0, 6, 7, 8)                # robot_model.OFFENCE: the batter and the three runners
STRIKES = ("called_strike", "swinging_strike", "foul", "foul_tip", "in_play")   # the umpire's strikes (in play too)
CONTACT = ("foul", "foul_tip", "in_play")


def _halves(decisions: list) -> list:
    """[(t_end, batting side)] of the half-innings, from their half_over decisions (who = the batting side)."""
    return sorted((float(d.get("t") or 0.0), d.get("who")) for d in decisions or []
                  if isinstance(d, dict) and d.get("kind") == "half_over")


def _batting_at(halves: list, t: float):
    for t_end, who in halves:
        if t <= t_end:
            return who
    return halves[-1][1] if halves else None


def features(final: dict, events: list, seat: str) -> dict:
    sf = final.get("sport_fields") or {}
    pitches = [p for p in sf.get("pitches") or [] if isinstance(p, dict) and p.get("batting") is not None]
    if not pitches:
        return {}
    thrown = [p for p in pitches if p.get("batting") != seat]           # pitched by the seat's side
    faced = [p for p in pitches if p.get("batting") == seat]
    swings = [p for p in faced if p.get("swung")]
    halves = _halves(sf.get("decisions"))
    falls = 0
    for e in events or []:
        if e.get("ev") != "fall" or e.get("n") is None:
            continue
        batting = _batting_at(halves, float(e["n"]) * PHYSICS_DT)
        if batting is None:
            continue
        offence = e.get("robot") in OFFENCE
        falls += (batting == seat) == offence                          # the seat's robot at that time
    stats = sf.get("stats") or {}
    mine = stats.get(seat) or {}
    theirs = next((v for k, v in stats.items() if k != seat and isinstance(v, dict)), {})
    fielded = sum(1 for _, who in halves if who is not None and who != seat)
    runs = (sf.get("runs") or {}).get(seat)
    return {
        "falls": falls, "no_fall": falls == 0,
        "pitches": len(thrown), "strikes": sum(p.get("result") in STRIKES for p in thrown),
        "swings": len(swings), "contacts": sum(p.get("result") in CONTACT for p in swings),
        "hits": mine.get("hits"), "runs": runs, "scored": None if runs is None else runs >= 1,
        "outs_made": sum(int(v) for v in (theirs.get("outs") or {}).values()), "halves_fielded": fielded,
    }
