"""The high level's throws: what each technique of an event releases as its release time shifts. For every technique
(techniques.json) and every shift of its release within +-SHIFT_MS, the trial in still air from the technique's own
stance: the release as the robot measures it (speed, angle, and heading against the robot's facing) and whether the
throw stands (valid, or a failure only for leaving the sector: the athlete aims by turning). The high level's planner
(kit.throwing.sport.HighLayer) throws the entry nearest to a requested release, from where the entry was measured: the
technique's own stance, turned up to TURN_MAX for the requested heading (placed: about the circle's centre, which
keeps the robot's feet as far from the rim; on a runway in place); /spec lists the entries with their stance. The sport's throws.json is written by sports/_kit_offline/throwing/optimize.py with its techniques (or alone: --library).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

SHIFT_MS, STEP_MS = 40, 5
SCALE = {"speed": 0.1, "angle": 5.0, "heading": 5.0}   # the distance's units: 10 % of the speed, 5 deg, 5 deg
FAR = 1.5                                               # a request farther than this from every entry is refused
TURN_MAX = 20.0                                         # deg: the planner turns a technique's stance at most this far
MATCH_ROUNDS = 30                                       # match_validity: rounds of a match's conditions
B9_VALID = 0.9                                          # robot and mode rule 2: the safest technique valid this often


def build(ev) -> list[dict]:
    """The entries of an event (techniques by name, shifts in order)."""
    from kit.throwing.sport import judge
    from kit.throwing.world import World
    w, out = World(ev), []
    for name, t in sorted(ev.techniques.items()):
        share = round(match_validity(ev, t, world=w), 2)
        stance, plan = t.commands(ev.robot)
        start = (stance["x"], stance["y"], math.radians(stance["facing"]))
        for ms in range(-SHIFT_MS, SHIFT_MS + 1, STEP_MS):
            r = w.throw(plan["rows"], round(plan["release_s"] + ms / 1000, 4), start, np.zeros(3), qd=plan["qd"])
            foul = judge(ev, r)[1]
            if r["release"] is None or foul not in (None, "outside the sector"):
                continue
            rel = r["release"]
            out.append({"technique": name, "shift_ms": ms, "speed": rel["speed"], "angle": rel["angle"],
                        "heading": round(wrap(rel["heading"] - stance["facing"]), 3), "valid_share": share})
    return out


def match_validity(ev, tech, n: int = MATCH_ROUNDS, world=None) -> float:
    """The share of valid trials of a technique from its own stance in n rounds' conditions drawn as a match draws them
    (seeds 100.. of the single format: round 1's wind, bib 1's gripper timing error)."""
    from core.rng import stream
    from core.sport import MatchConfig
    from kit import wind as windmod
    from kit.throwing.sport import judge, start
    from kit.throwing.world import World
    w = world or World(ev)
    stance, plan = tech.commands(ev.robot)
    valid = 0
    for k in range(n):
        c = MatchConfig(sport=ev.name, format="single", seats=("A",), seed=100 + k, first="A", action_level="low")
        j = ev.jitter_s
        jitter = float(np.clip(stream(c, "jitter/1/round1").normal(0.0, j), -3 * j, 3 * j))
        r = w.throw(plan["rows"], plan["release_s"], start(stance), windmod.draw(c, "round1", ev.wind_max), jitter,
                    qd=plan["qd"])
        valid += judge(ev, r)[0] is not None
    return valid / n


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def own_stance(technique) -> dict:
    """The stance a technique's throws are measured from (x, y in m; facing in deg)."""
    return {"x": technique.x, "y": technique.y, "facing": technique.facing}


def placed(e: dict, technique, venue, heading: float) -> tuple[dict, float]:
    """Where the planner stands the robot for entry e to leave at `heading` (deg): its technique's stance turned by the
    turn the heading needs, at most TURN_MAX, about the circle's centre (a circle) or in place (a runway); and how far
    (deg) the heading is then missed."""
    turn = wrap(heading - technique.facing - e["heading"])
    t = max(-TURN_MAX, min(TURN_MAX, turn))
    x, y = technique.x, technique.y
    if venue.kind == "circle":                    # the circle is the same all round: the feet stay as far from the rim
        c, s = math.cos(math.radians(t)), math.sin(math.radians(t))
        x, y = round(c * x - s * y, 4), round(s * x + c * y, 4)
    return {"x": x, "y": y, "facing": round(wrap(technique.facing + t), 3)}, abs(turn - t)


def nearest(entries: list[dict], techniques: dict, venue, speed: float, angle: float,
            heading: float) -> tuple[dict, dict, float]:
    """The entry nearest to the request, the stance it is thrown from (placed) and its distance in SCALE units (the
    heading counts only beyond the turn; the first of equals: the order is fixed)."""
    best = None
    for e in entries:
        stance, miss = placed(e, techniques[e["technique"]], venue, heading)
        d = math.sqrt(((e["speed"] - speed) / (SCALE["speed"] * max(speed, 1.0))) ** 2
                      + ((e["angle"] - angle) / SCALE["angle"]) ** 2 + (miss / SCALE["heading"]) ** 2)
        if best is None or d < best[2]:
            best = (e, stance, d)
    return best


def load(path: str) -> tuple:
    if not os.path.exists(path):
        return ()
    with open(path) as f:
        return tuple(json.load(f))


def dump(path: str, entries: list[dict]) -> None:
    """One entry per line."""
    with open(path, "w") as f:
        f.write("[\n" + ",\n".join(" " + json.dumps(e) for e in entries) + "\n]\n")
