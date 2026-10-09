"""basketball3x3's hooks for the post-match evaluator of the low level (skilleval/evaluate.py; sport.toml [modes.low]
evaluator).

skill_spec()                  what every call of the skill receives as `spec`: the low-level seat's game spec
platform()                    our implementation of throw, in process (lowlevel/reference/throw.py: the low level's
                              reference solution, built from the toolkit alone; the high level is not published)
api_case(case, skill)         one hidden request: the robot alone on the court (the solo world) at the case's spot and
                              heading with the ball in its closed right hand, still for 0.2 s; throw() then step()
                              every 20 ms (each command through the low level's checks and the world's arbiter) until
                              the hand opens or 2.5 s; measured: the ball's velocity at the release against the
                              request, the release's time and height; counted: refused commands, a fall (until 1 s
                              after the release), a slip, no release, the pelvis more than 0.5 m from its spot
competition_match(skill, s)   our fixed reference strategy (builtin_players.Reference, camera-only) on all six robots of
                              a 3 v 3 match, seed s: team A's robots throw with the evaluated implementation, team B's
                              with ours; success = team A wins

  python3 sports/basketball3x3/lowlevel/evaluator.py make-cases   (repository root) rebuild lowlevel/cases/
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT_DIR = HERE.parent
for p in (SPORT_DIR, *(q for q in (SPORT_DIR.parent, SPORT_DIR.parents[1]) if (q / "core").is_dir())):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import plugin as P  # noqa: E402
import world as W  # noqa: E402
from core import local  # noqa: E402
from core.spec import load  # noqa: E402
from core.sport import MatchConfig, Refused, parse_action  # noqa: E402
from skill_api import AFTER_S, CONTRACTS, RELEASE_MAX_S, THROW  # noqa: E402, F401  (CONTRACTS: a hook)
from skilleval import cases as C  # noqa: E402

PLUGIN = str(SPORT_DIR / "plugin.py")
DECL = load(PLUGIN)
COMPETITION_SEEDS = [1, 2]
CASE_SEEDS = range(1001, 1007)  # the reference players' matches the API-test requests come from
TRAVEL_M = 0.5
FMT = DECL["formats"]["team"]


def cfg(seed: int, first: str = "A") -> MatchConfig:
    return MatchConfig(
        sport="basketball3x3",
        format="team",
        seats=tuple(FMT["seats"]),
        seed=seed,
        first=first,
        action_level="low",
        sides=dict(FMT["sides"]),
    )


_SPEC: dict = {}


def skill_spec() -> dict:
    if "s" not in _SPEC:
        _SPEC["s"] = local.seat_spec(P.SPORT, cfg(1), "A1", plugin=PLUGIN)
    return _SPEC["s"]


def _load(path: Path, tag: str):
    spec = importlib.util.spec_from_file_location(f"bb3_{tag}_{len(sys.modules)}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def platform():
    """Our implementation in process: the reference throw (a fresh module: its memory is its own)."""
    return _load(HERE / "reference" / "throw.py", "platform")


def _state(w, name):
    st = w.self_state(name)
    st["t"] = round(w.t(), 3)
    return st


def _send(w, layer, m, name, body) -> int:
    """A skill's command through the low level's checks (parse) and the world: 1 if refused, else 0."""
    if body is None:
        return 0
    try:
        cmd = parse_action(layer, name, body, m, {})
    except Refused:
        return 1
    out = w.command(name, cmd)
    return int("refused" in out)


class _Solo:
    """The match object the low level's parse needs, over a solo world."""

    def __init__(self, w):
        self.w = w

    def robot(self, seat):
        return seat


def api_case(case: dict, skill) -> dict:
    r = case["request"]
    s0 = case.get("state") or {}
    w = W.World(seed=int(case.get("seed", 1)), mode="solo")
    w.place("A1", float(s0.get("x", 2.9)), float(s0.get("y", 0.0)), float(s0.get("yaw", math.pi)))
    w.hand_ball("A1")
    for _ in range(10):
        w.advance()
    layer, m = P.RobotLayer(), _Solo(w)
    st = _state(w, "A1")
    yaw0, xy0, t0 = st["pose"]["yaw"], np.array([st["pose"]["x"], st["pose"]["y"]]), w.t()
    refused = _send(w, layer, m, "A1", skill.call("throw", r["speed"], r["elevation_deg"], r["azimuth_deg"], state=st))
    has_step = skill.has("step")
    travelled = 0
    while w.last_throw is None and w.t() - t0 < RELEASE_MAX_S and not w.fallen["A1"] and w.holder == "A1":
        w.advance()
        if np.hypot(*(w.xy(0) - xy0)) > TRAVEL_M:
            travelled = 1
        if has_step and w.last_throw is None and w.holder == "A1" and not w.fallen["A1"]:
            refused += _send(w, layer, m, "A1", skill.call("step", state=_state(w, "A1")))
    lt = w.last_throw
    if lt is not None:
        for k in range(int(AFTER_S / W.CONTROL_DT)):
            w.advance()
            if has_step and k < int(0.5 / W.CONTROL_DT) and not w.fallen["A1"]:
                refused += _send(w, layer, m, "A1", skill.call("step", state=_state(w, "A1")))
    out = {
        "measured": True,
        "refused": refused,
        "fell": int(w.stats["A1"]["falls"] > 0),
        "travelled": travelled,
        "slipped": int(bool(lt and lt["slipped"])),
        "no_release": int(lt is None),
    }
    if lt is None:
        return out
    az = (lt["heading_deg"] - math.degrees(yaw0) + 180.0) % 360.0 - 180.0
    out.update(
        speed_err_mps=round(lt["speed"] - r["speed"], 4),
        elevation_err_deg=round(lt["angle_deg"] - r["elevation_deg"], 3),
        azimuth_err_deg=round((az - r["azimuth_deg"] + 180.0) % 360.0 - 180.0, 3),
        release_s=round(lt["n"] * W.PHYS_DT - t0, 3),
        release_height_m=lt["release_height"],
        released=[lt["speed"], lt["angle_deg"], round(az, 3)],
    )
    return out


class _Wrapped:
    """An evaluated skill for builtin_players.Reference: its call() (the sandbox) with spec from its context."""

    def __init__(self, skill):
        self.skill = skill

    def call(self, name, *args, **kw):
        if name == "step" and not self.skill.has("step"):
            return None
        return self.skill.call(name, *args, **kw)


def competition_match(skill, seed: int) -> dict:
    import builtin_players as bp

    c = cfg(seed, first="A" if seed % 2 else "B")
    players = local.make_players(P.SPORT, c, {s: "reference" for s in c.seats}, plugin=PLUGIN)
    for s in ("A1", "A2", "A3"):
        players[s] = bp.Reference(skill_spec_for(c, s), s, seed, skill=_Wrapped(skill))
    res = local.play(P.SPORT, c, players, plugin=PLUGIN)
    sc = res["scores"]
    return {
        "seed": seed,
        "success": int(bool(res["finished"]) and res["winner"] == "A"),
        "points": sc.get("A", 0),
        "points_against": sc.get("B", 0),
        "finished": int(bool(res["finished"])),
    }


def skill_spec_for(c, seat):
    return local.seat_spec(P.SPORT, c, seat, plugin=PLUGIN)


# ------------------------------------------------------------------ the API-test cases
class _Recorder:
    """Our throw, recording every request and the robot's spot when it is called (the reference matches)."""

    def __init__(self, mod, seen):
        self.mod, self.seen = mod, seen

    def throw(self, speed, elevation_deg, azimuth_deg, *, state, spec):
        p = state["pose"]
        self.seen.append(
            {
                "request": {
                    "speed": round(float(speed), 4),
                    "elevation_deg": round(float(elevation_deg), 4),
                    "azimuth_deg": round(float(azimuth_deg), 4),
                },
                "state": {"x": round(p["x"], 3), "y": round(p["y"], 3), "yaw": round(p["yaw"], 4)},
            }
        )
        return self.mod.throw(speed, elevation_deg, azimuth_deg, state=state, spec=spec)

    def step(self, *, state, spec):
        return self.mod.step(state=state, spec=spec)


def make_cases(share: float = 0.3) -> tuple[int, int]:
    """Requests from our reference players' own matches (CASE_SEEDS): every throw they asked for, with the robot's spot
    and heading. Kept if feasible under the real limits: our implementation delivers it within the tolerances."""
    import builtin_players as bp
    from skilleval.sandbox import InProcessSkill

    rows = []
    for seed in CASE_SEEDS:
        seen = []
        c = cfg(seed, first="A" if seed % 2 else "B")
        players = {s: bp.Reference(skill_spec_for(c, s), s, seed, skill=_Recorder(platform(), seen)) for s in c.seats}
        local.play(P.SPORT, c, players, plugin=PLUGIN)
        for i, x in enumerate(seen):
            if THROW.valid_request(x["request"]):
                continue
            case = {"id": f"s{seed}-t{i + 1}", "seed": seed, **x}
            mm = api_case(case, InProcessSkill(platform(), context={"spec": skill_spec()}))
            if THROW.judge(mm)["success"]:
                case["reference"] = {k: mm[k] for k in ("speed_err_mps", "elevation_err_deg", "azimuth_err_deg")}
                rows.append(case)
        print(f"seed {seed}: {len(seen)} throws, {len(rows)} cases so far", flush=True)
    public, hidden = C.split(rows, share)
    C.write(HERE / "cases" / "hidden.jsonl", hidden)
    C.write(HERE / "cases" / "public.jsonl", [C.practice_view(r) for r in public])
    return len(hidden), len(public)


if __name__ == "__main__":
    if sys.argv[1:2] == ["make-cases"]:
        print("hidden, public:", make_cases())
    else:
        print(__doc__)
