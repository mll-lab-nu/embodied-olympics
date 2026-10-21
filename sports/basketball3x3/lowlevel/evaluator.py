"""basketball3x3's hooks for the post-match evaluator of the low level (framework/skilleval/evaluate.py; sport.toml [modes.low]
evaluator).

skill_spec()                  what every call of the skill receives as `spec`: the low-level seat's game spec
platform()                    our implementation of throw, in process (lowlevel/reference/throw.py: the low level's
                              reference solution, built from the toolkit alone; the high level is not published)
api_case(case, skill)         one hidden request: the robot alone on the court (the solo world) at the case's spot and
                              heading with the ball in its closed right hand, still for 0.2 s; throw() then step()
                              every 20 ms (each command through the low level's checks and the world's arbiter) until
                              the hand opens or 2.5 s; measured: the ball's velocity at the release against the
                              request, the ball's centre then against the contract's release point (skill_api
                              release_point: the point the reference strategy aims from), the release's time and
                              height; counted: refused commands, a fall (until 1 s after the release), a slip, no
                              release, the pelvis more than 0.5 m from its spot
competition_match(skill, s)   our fixed reference strategy (builtin_players.Reference, camera-only) on all six robots of
                              a 3 v 3 match, seed s: team A's robots throw with the evaluated implementation (each its
                              own instance: one process per robot), team B's with ours; the strategy decides when to
                              throw and what to request, the wiring (_Robot, _TickLayer) calls step() every 0.1 s (the
                              team-program tick) within the contract's window; success = team A wins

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
from skill_api import (  # noqa: E402, F401  (CONTRACTS: a hook)
    AFTER_S,
    COMPETITION_STEP_S,
    CONTRACTS,
    RELEASE_MAX_S,
    STEP_AFTER_S,
    THROW,
    release_point,
)
from skilleval import cases as C  # noqa: E402
from skilleval.sandbox import InProcessSkill, SkillError, SkillProcess  # noqa: E402

PLUGIN = str(SPORT_DIR / "plugin.py")
DECL = load(PLUGIN)
COMPETITION_SEEDS = [1, 2]
CASE_SEEDS = range(1001, 1007)  # the reference players' matches the API-test requests come from
TRAVEL_M = 0.5
STEP_EVERY = int(round(COMPETITION_STEP_S / W.CONTROL_DT))  # the competition test's tick: core local.play's `every`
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
    lt, ball = w.last_throw, w.release_ball
    if lt is not None:
        for k in range(int(AFTER_S / W.CONTROL_DT)):
            w.advance()
            if has_step and k < int(STEP_AFTER_S / W.CONTROL_DT) and not w.fallen["A1"]:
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
        release_point_err_m=release_point_err(ball, st["pose"], r),
        release_s=round(lt["n"] * W.PHYS_DT - t0, 3),
        release_height_m=lt["release_height"],
        released=[lt["speed"], lt["angle_deg"], round(az, 3)],
    )
    return out


def release_point_err(ball, pose: dict, request: dict) -> float:
    """The ball's centre at the release against the contract's release point for the request, with the pelvis at
    `pose` when throw() was called (m)."""
    return round(math.dist(ball, release_point(pose, request["azimuth_deg"], request["elevation_deg"])), 4)


class _Robot:
    """One of team A's robots in the competition test: its own instance of the evaluated skill, called as the contract
    says. The strategy (builtin_players.Reference) decides when to throw and what to request: its throw() goes through
    here; then _TickLayer calls step() at every team-program tick (STEP_EVERY world steps, 0.1 s: core local.play's
    cadence of the strategy's own calls, just before them) until STEP_AFTER_S after the ball leaves the hand (watched at
    every world step), or RELEASE_MAX_S without that (or a fall, or a stoppage), and applies each command. The
    strategy's own step() calls do not reach the skill: they get the latest command the skill gave since the strategy's
    previous call (already applied: _Seat does not apply it again), so that its decisions stay what they were (the skill
    hands the robot back with a command after the release). Our throw plays the same matches as when the strategy
    called it directly; only a skill's calls beyond the contract's window are no longer made."""

    def __init__(self, skill, seat, wiring):
        self.skill, self.seat, self.wiring = skill, seat, wiring
        self.win = None  # the throw under way: t0 (the call), unit (the stoppage count), off (the ball left the hand)
        self.latest = None  # the latest command of step() since the strategy's previous step() call
        self.shown = None  # what the strategy got from its last step() call (_Seat: not applied again)

    def call(self, name, *args, **kw):
        if name == "throw":
            self.win = None  # a new throw() replaces one under way
            ret = self.skill.call("throw", *args, **kw)
            w = self.wiring.m.w
            self.win, self.latest = dict(t0=w.t(), unit=len(w.stops), off=None), None
            return ret
        if name == "step":
            self.shown, self.latest = self.latest, None
            return self.shown
        return None

    def tick(self, m):
        """The throw's window at this world step; step() if the window is open and this is a team-program tick: the
        skill's command, or None."""
        win, w = self.win, m.w
        if win is None or not self.skill.has("step"):
            return None
        t = w.t()
        if win["off"] is None and w.holder != self.seat:
            win["off"] = t
        if (
            len(w.stops) != win["unit"]
            or w.fallen[self.seat] is not None
            or (win["off"] is None and t - win["t0"] > RELEASE_MAX_S + 1e-9)
            or (win["off"] is not None and t - win["off"] > STEP_AFTER_S - W.CONTROL_DT + 1e-9)
        ):
            self.win = None
            return None
        if w.k % STEP_EVERY:
            return None
        try:
            body = self.skill.call("step", state={**w.self_state(self.seat), "t": round(t, 3)})
        except SkillError:
            return None
        if body is not None:
            self.latest = body
        return body


class _Seat:
    """The strategy's player for one of team A's robots: a command it returns that the wiring already applied (the
    skill's, handed on by _Robot) is not applied again."""

    def __init__(self, player, robot):
        self.player, self.robot = player, robot

    def act(self, view):
        body = self.player.act(view)
        if body is not None and body is self.robot.shown:
            return None
        return body

    def __getattr__(self, name):
        return getattr(self.player, name)


class _TickLayer(P.RobotLayer):
    """The low level with the competition test's per-step tick (core local.play applies what it returns): team A's
    robots' step() calls, each command through the low level's checks."""

    def __init__(self, robots):
        super().__init__()
        self.robots = robots

    def tick(self, seat, m):
        r = self.robots.get(seat)
        body = r.tick(m) if r is not None else None
        if body is None:
            return None
        try:
            cmd = parse_action(self, seat, body, m, {})
        except Refused:  # as local.play counts a strategy's refused command: not in the result
            return None
        return self.lower(seat, cmd, None, m)[0]


class _Wiring:
    """The sport as core local.play sees it in the competition test: our plugin, with _TickLayer as the low level, and
    the match it builds kept (the robots' clocks and stoppages)."""

    def __init__(self, robots):
        self.layer, self.m = _TickLayer(robots), None

    def build(self, cfg):
        self.m = P.SPORT.build(cfg)
        return self.m

    def action_layer(self, level):
        return self.layer

    def __getattr__(self, name):
        return getattr(P.SPORT, name)


def _another(skill):
    """A fresh instance of the evaluated skill for another robot: a process of the same deliverable with the harness's
    settings (framework/skilleval/evaluate.py new_skill), or an in-process implementation loaded again."""
    if isinstance(skill, SkillProcess):
        return SkillProcess(
            skill.dir,
            skill.module,
            context={"spec": skill_spec()},
            timeouts=skill.timeouts,
            default_timeout_s=skill.default_timeout_s,
            load_timeout_s=float(skill.timeouts.get("load", 30.0)),
        )
    impl = skill.impl
    fresh = _load(Path(impl.__file__), "robot") if hasattr(impl, "__file__") else type(impl)()
    return InProcessSkill(fresh, context=skill.context)


def competition_match(skill, seed: int, fresh=_another, **play) -> dict:
    """One match of the competition test: team A's robots each with their own instance of the evaluated skill (the
    harness's and two fresh ones), the strategy wired through _Seat / _Robot / _Wiring; play: core local.play's
    keywords (tests: max_steps, render)."""
    import builtin_players as bp

    c = cfg(seed, first="A" if seed % 2 else "B")
    skills = {"A1": skill, "A2": fresh(skill), "A3": fresh(skill)}
    robots: dict = {}
    wiring = _Wiring(robots)
    players = local.make_players(P.SPORT, c, {s: "reference" for s in c.seats}, plugin=PLUGIN)
    for s in ("A1", "A2", "A3"):
        robots[s] = _Robot(skills[s], s, wiring)
        players[s] = _Seat(bp.Reference(skill_spec_for(c, s), s, seed, skill=robots[s]), robots[s])
    try:
        res = local.play(wiring, c, players, plugin=PLUGIN, **{"every": STEP_EVERY, **play})
    finally:
        for s in ("A2", "A3"):  # the harness reports the counters of the skill it passed: theirs added to it
            o = skills[s]
            o.close()
            skill.errors += o.errors
            skill.timeouts_hit += o.timeouts_hit
            skill.calls += o.calls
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
