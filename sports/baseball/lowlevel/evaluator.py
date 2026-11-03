"""baseball's hooks for the post-match evaluator of the low level (framework/skilleval/evaluate.py; sport.toml [modes.low]
evaluator). The low level implements pitch and swing (skill_api.py), both in the deliverable /app/output/skill/pitch.py;
a case's `skill` says which.

skill_spec()                  what every call of the skill receives as `spec` (plugin.skill_spec, as in the match)
platform()                    our implementation, in process: the high level's lowering (skills.lower, the calibrated
                              pitches and swings: throwing.py, batting.py) in the world api_case hands it
api_case(case, skill)         one hidden request on the match's own world (lowlevel/practice_world.py, simulator side:
                              the batter and the pitcher placed as for a pitch; under open robot control, as the low
                              level's, on the match's OpenArbiter and walker, our implementation on the plain arbiter
                              as the high level's), the skill's command through the low level's checks
                              (lowcmd.PlanLayer.parse) and the world:
                              pitch  the ball's velocity when the hand opens (no scatter) against the request: speed,
                                     elevation and heading errors; counted: refused, fell, slipped, no release within
                                     WATCH_S
                              swing  the sweet spot's closest pass, within WINDOW_S of t and over the plate, to the
                                     line a pitch through (height, y) travels: its distance, its time from t, its speed
                                     then (slow_mps below skill_api.SWING_MIN_MPS); counted: refused, fell. A case's t
                                     is from the call: the skill gets the match time

  python3 sports/baseball/lowlevel/evaluator.py asked SEED OUT.json    (repository root) the pitches and swings the
                              scripted teams ask for in single matches of SEED (levels 1 and 3)
  python3 sports/baseball/lowlevel/evaluator.py keep OUT.json KEPT.json  those the platform delivers (the contract's
                              `feasible`), with its errors
  python3 sports/baseball/lowlevel/evaluator.py make-cases KEPT.json...  rebuild lowlevel/cases/ from them
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT_DIR = HERE.parent
for p in (SPORT_DIR, HERE, *(q for q in (SPORT_DIR.parent, SPORT_DIR.parents[1])
                                                   if (q / "core").is_dir())):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import lowcmd  # noqa: E402
import plugin as PL  # noqa: E402
import robots as R  # noqa: E402
import simplify  # noqa: E402
import skills  # noqa: E402
from core.sport import MatchConfig, Refused  # noqa: E402
from match import OPEN  # noqa: E402
from practice_world import Practice  # noqa: E402
from skill_api import CONTRACTS, SWING_MIN_MPS  # noqa: E402, F401  (CONTRACTS: a hook)
from world import DT  # noqa: E402

STILL = simplify.steps(0.3)       # control steps standing before the call
WATCH_S = 3.0                     # s: a pitch's release watched for this long after the call
WINDOW_S = 0.15                   # s: a swing's pass counted this near t
PLATE_X = (0.0, 0.5)              # m: ... and over the plate
ENTITY = {"pitch": "pitcher", "swing": "batter"}
LOW = lowcmd.PlanLayer()


def cfg(seed: int, level: str = "low", opponent: int = 1) -> MatchConfig:
    return MatchConfig(sport="baseball", format="single", seats=("A",), seed=seed, first="A", action_level=level,
                       level=opponent)


def skill_spec() -> dict:
    return PL.skill_spec()


class _Match:
    """What the high level's lowering (skills.lower) reads of a match, for the practice simulator's world."""

    stage = "ready"

    def __init__(self, world):
        self.W = world

    @property
    def k(self):
        return self.W.team.k

    def roles_of(self, side):
        return ("batter", "pitcher")


class Platform:
    """Our implementation: the high level's pitch and swing (skills.lower) in the world api_case hands it."""

    world = None

    def pitch(self, speed, elevation, azimuth, *, state, spec):
        return self._lower({"type": "pitch", "speed": speed, "elevation": elevation, "azimuth": azimuth})

    def swing(self, t, height, y, *, state, spec):
        return self._lower({"type": "swing", "t": t, "height": height, "y": y})

    def _lower(self, cmd):
        low, _ = skills.lower(_Match(self.world), "A", cmd)
        return None if low["type"] == "noop" else low


def platform():
    return Platform()


def hand(skill, world):
    """Our implementation acts in `world` (an evaluated one has only its state and spec)."""
    if isinstance(getattr(skill, "impl", None), Platform):
        skill.impl.world = world


def world_for(role: str, skill) -> Practice:
    """The practice world of a case: under open robot control for a player's skill, on the plain arbiter for ours
    (the high level's lowering)."""
    return Practice(role, open=OPEN and not isinstance(getattr(skill, "impl", None), Platform))


class _Seat:
    open = OPEN

    def entities(self, seat):
        return ("batter", "pitcher")


def send(sim, body, entity) -> int:
    """A skill's command (or None) to the practice simulator's robot through the low level's checks: 1 if refused."""
    if body is None:
        return 0
    try:
        cmd = LOW.parse("A", {**body, "entity": entity} if body.get("type") != "batch" else
                        {**body, "cmds": [{**c, "entity": entity} for c in body.get("cmds", [])]}, _Seat(), {})
    except (Refused, AttributeError, TypeError):
        return 1
    cmds = cmd["cmds"] if cmd["type"] == "batch" else [cmd]
    return int(any(sim.act(c) is not None for c in cmds))


def api_case(case: dict, skill) -> dict:
    return (api_pitch if case.get("skill") == "pitch" else api_swing)(case, skill)


def api_pitch(case: dict, skill) -> dict:
    r = case["request"]
    sim = world_for("pitcher", skill)
    sim.step(STILL)
    hand(skill, sim.w)
    refused = send(sim, skill.call("pitch", r["speed"], r["elevation"], r["azimuth"], state=sim.state()), "pitcher")
    fell = slipped = False
    v = None
    for _ in range(round(WATCH_S / DT)):
        for e in sim.step(1):
            if e["ev"] == "release" and e.get("robot") == R.PITCHER:
                v = sim.w.hands.released[2]
            slipped |= e["ev"] == "slip"
        fell |= sim.state()["fallen"]
        if v is not None:
            break
    out = {"measured": v is not None, "refused": refused, "fell": int(fell), "slipped": int(slipped),
           "no_release": int(v is None)}
    if v is not None:
        s = float(np.linalg.norm(v))
        el, az = math.degrees(math.asin(v[2] / s)), math.degrees(math.atan2(v[1], v[0]))
        out.update(speed_err_mps=round(s - r["speed"], 4), elevation_err_deg=round(el - r["elevation"], 3),
                   azimuth_err_deg=round((az - r["azimuth"] + 180.0) % 360.0 - 180.0, 3))
    return out


def api_swing(case: dict, skill) -> dict:
    r = case["request"]
    sim = world_for("batter", skill)
    sim.step(STILL)
    hand(skill, sim.w)
    t = sim.state()["t"] + r["t"]
    refused = send(sim, skill.call("swing", t, r["height"], r["y"], state=sim.state()), "batter")
    best, fell = None, False
    while sim.state()["t"] <= t + WINDOW_S:
        sim.step(1)
        fell |= sim.state()["fallen"]
        now = sim.state()["t"]
        p, v = sim.sweet_spot()
        if abs(now - t) <= WINDOW_S and PLATE_X[0] <= p[0] <= PLATE_X[1]:
            d = math.hypot(p[1] - r["y"], p[2] - r["height"])
            if best is None or d < best[0]:
                best = (d, now - t, float(np.linalg.norm(v)))
    out = {"measured": best is not None, "refused": refused, "fell": int(fell)}
    if best is not None:
        out.update(miss_m=round(best[0], 4), time_err_s=round(best[1], 3),
                   slow_mps=round(max(0.0, SWING_MIN_MPS - best[2]), 3), speed_mps=round(best[2], 3))
    return out


# ------------------------------------------------------------------ the cases
def asked(seeds) -> list[dict]:
    """The pitches and swings the scripted teams ask for in single matches (levels 1 and 3): as cases."""
    import scripted
    from match import Baseball
    rows, k_now = [], {}
    lower = skills.lower

    def record(match, side, cmd, prepared=None):
        kind = cmd["type"]
        if kind == "pitch":                 # the azimuth in the contract's range (the scripted team's may pass 180)
            az = (float(cmd["azimuth"]) + 180.0) % 360.0 - 180.0
            rows.append({"skill": "pitch", "request": {"speed": round(float(cmd["speed"]), 3),
                                                       "elevation": round(float(cmd["elevation"]), 3),
                                                       "azimuth": round(az, 3)}})
        elif kind == "swing":
            rows.append({"skill": "swing", "request": {"t": round(float(cmd["t"]) - match.k * DT, 3),
                                                       "height": round(float(cmd["height"]), 3),
                                                       "y": round(float(cmd["y"]), 3)}})
        if rows and "seed" not in rows[-1]:
            rows[-1].update(seed=k_now["seed"], id=f"{rows[-1]['skill']}-s{k_now['seed']}-{len(rows)}")
        return lower(match, side, cmd, prepared)

    skills.lower = scripted.skills.lower = record
    try:
        for seed in seeds:
            for level in (1, 3):
                k_now["seed"] = seed * 10 + level
                m = Baseball(cfg(seed, "high", level))
                team = scripted.Team(m, "A", 3)
                while m.stage != "over":
                    team.act()
                    m.step()
                    if m.review:
                        m.resume()
    finally:
        skills.lower = scripted.skills.lower = lower
    return rows


def keep(asked_cases: list[dict]) -> list[dict]:
    """The asked pitches and swings the platform delivers (the contract's `feasible`), each with its errors
    (`reference`)."""
    from skilleval.sandbox import InProcessSkill
    out = []
    for case in asked_cases:
        m = api_case(case, InProcessSkill(platform(), context={"spec": skill_spec()}))
        if CONTRACTS[case["skill"]].judge(m).get("success"):
            out.append({**case, "reference": {k: v for k, v in m.items() if k.endswith(("_err_mps", "_err_deg",
                                                                                     "_err_s", "_m"))}})
    return out


HIDDEN, PUBLIC = {"pitch": 40, "swing": 20}, {"pitch": 15, "swing": 8}   # cases per skill at most


def make_cases(kept: list[dict], share: float = 0.3) -> tuple[int, int]:
    """lowlevel/cases/{hidden,public}.jsonl: the kept cases split by id (framework/skilleval/cases.py), at most HIDDEN and
    PUBLIC of each skill (the first by the split's own hash: the API test's time)."""
    from skilleval import cases as C
    public, hidden = C.split(kept, share)
    def first(rows, cap):
        return [c for sk, n in cap.items()
                for c in sorted((c for c in rows if c["skill"] == sk), key=lambda c: C.bucket(c["id"]))[:n]]
    public, hidden = first(public, PUBLIC), first(hidden, HIDDEN)
    C.write(HERE / "cases" / "hidden.jsonl", hidden)
    C.write(HERE / "cases" / "public.jsonl", [C.practice_view(c) for c in public])
    return len(hidden), len(public)


if __name__ == "__main__":
    import json
    what, args = sys.argv[1], sys.argv[2:]
    if what == "asked":
        json.dump(asked([int(args[0])]), open(args[1], "w"))
    elif what == "keep":
        json.dump(keep(json.load(open(args[0]))), open(args[1], "w"))
    elif what == "make-cases":
        print("hidden, public:", make_cases([c for f in args for c in json.load(open(f))]))
