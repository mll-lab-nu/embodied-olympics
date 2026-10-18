"""beachvolleyball's hooks for the post-match evaluator of the low level (skilleval/evaluate.py; sport.toml [modes.low]
evaluator).

skill_spec()                  what every call of the skill receives as `spec`: the low-level seat's game spec
platform()                    our implementation of hit, in process: the high level's (plan.swing: the swing by IK and
                              a timed stroke from plan.LEAD steps on, previewed on the world and planned again on the
                              trunk it will have), lowered to one arm walk_plan with k0
api_case(case, skill)         one hidden request on the toolkit's practice simulator (seat/lib/practice.py: the
                              match's own world, robot 1 alone): standing at the case's spot, arms at rest, still for
                              0.3 s; hit() then step() every 20 ms (each command through the low level's checks and the
                              arbiter) until 0.3 s after the contact; measured at the contact's control step: the
                              palm's centre, normal and speed along n; counted: refused commands, a fall (until AFTER_S
                              after the contact)
competition_match(skill, s)   our fixed reference strategy (builtin_players.Reference, camera-only) on side A of a
                              single match against the scripted pair (level 1), its hits by the evaluated
                              implementation (ours: the high level's match); success = A wins

  python3 sports/beachvolleyball/lowlevel/evaluator.py make-cases   (repository root) rebuild lowlevel/cases/
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT_DIR = HERE.parent
for p in (SPORT_DIR, SPORT_DIR / "seat" / "lib", *(q for q in (SPORT_DIR.parent, SPORT_DIR.parents[1])
                                                   if (q / "core").is_dir())):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import plan  # noqa: E402
import plugin as P  # noqa: E402
import world  # noqa: E402
from core import local  # noqa: E402
from core.sport import MatchConfig, Refused  # noqa: E402
from practice import Practice  # noqa: E402
from skill_api import AFTER_S, CONTRACTS, HIT  # noqa: E402, F401  (CONTRACTS: a hook)

PLUGIN = str(SPORT_DIR / "plugin.py")
COMPETITION_SEEDS = [1, 2, 3, 4]
STEP_EVERY = 2                    # control steps between step() calls (20 ms)
STILL = 30                        # control steps standing before the call


def cfg(seed: int, level: str = "low") -> MatchConfig:
    return MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=seed, first="A",
                       action_level=level, level=1)


_SPEC: dict = {}


def skill_spec() -> dict:
    if "s" not in _SPEC:
        _SPEC["s"] = local.seat_spec(P.SPORT, cfg(1), "A", plugin=PLUGIN)
    return _SPEC["s"]


class Platform:
    """Our implementation, the high level's: plan.swing (the swing planned, previewed on the world and planned again
    on the trunk it will have: one open-loop arm plan). The high level has the match's world; here api_case hands it
    the practice simulator's (world)."""

    world = None

    def hit(self, in_s, arm, p, n, speed, *, state, spec):
        body = plan.Body(spec["robot"])
        got = plan.swing(body, self.world, 0, {"in_s": in_s, "arm": arm, "p": p, "n": n, "speed": speed})
        return dict(got["cmd"], k0=self.world.k + plan.LEAD, entity="1") if got["cmd"] else None


def platform():
    return Platform()


class _Seat:
    """The match object the low level's checks need (its schema), for robot 1 of the practice simulator."""

    def schema(self, seat):
        return P.low_schema(("1",))


def send(sim, body) -> int:
    """A skill's command through the low level's checks (parse) and the arbiter: 1 if refused, else 0."""
    if body is None:
        return 0
    try:
        cmd = P.PlanLayer().parse("A", body, _Seat(), {})
    except Refused:
        return 1
    if cmd["type"] == "toss":
        return 1                                           # (no ball to toss in the API test)
    return int(sim.act(cmd) is not None)


def palm(sim, arm: str, n) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(centre, normal: the face towards n, velocity) of the palm (both: the middle of the two)."""
    got = sim.palms()
    sides = ["left", "right"] if arm == "both" else [arm]
    c = np.mean([got[s]["centre"] for s in sides], axis=0)
    nn = np.mean([got[s]["normal"] * (1.0 if got[s]["normal"] @ n >= 0 else -1.0) for s in sides], axis=0)
    return c, nn / np.linalg.norm(nn), np.mean([got[s]["velocity"] for s in sides], axis=0)


def api_case(case: dict, skill) -> dict:
    r, s0 = case["request"], case["state"]
    p, n = np.asarray(r["p"], float), np.asarray(r["n"], float) / np.linalg.norm(r["n"])
    sim = Practice(skill_spec(), s0["x"], s0["y"], s0["yaw"])
    sim.step(STILL)
    if isinstance(getattr(skill, "impl", None), Platform):            # our implementation: the world, as the high
        skill.impl.world = sim.w                                       # level has the match's
    refused = send(sim, skill.call("hit", r["in_s"], r["arm"], r["p"], r["n"], r["speed"], state=sim.state()))
    has_step = skill.has("step")
    k_c = int(round(r["in_s"] / world.DT))
    out, fell, near = None, 0, []
    for k in range(1, k_c + int(round(AFTER_S / world.DT)) + 1):
        sim.step(1)
        fell |= sim.state()["fallen"]
        c, nn, v = palm(sim, r["arm"], n)
        if abs(k - k_c) <= 10:
            near.append((float(np.linalg.norm(c - p)), (k - k_c) * world.DT))
        if k == k_c:
            out = {"pos_err_m": round(float(np.linalg.norm(c - p)), 4),
                   "normal_err_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(nn @ n))))), 3),
                   "speed_err_mps": round(float(v @ n) - r["speed"], 4), "speed": r["speed"]}
        if has_step and k % STEP_EVERY == 0 and k <= k_c + 30 and not fell:
            refused += send(sim, skill.call("step", state=sim.state()))
    out.update(measured=True, refused=refused, fell=int(fell), closest_dt_s=round(min(near)[1], 3))
    return out


class _Wrapped:
    """An evaluated skill for builtin_players.Reference: its call() (the sandbox), step() only if it has one."""

    def __init__(self, skill):
        self.skill = skill

    def call(self, name, *args, **kw):
        if name == "step" and not self.skill.has("step"):
            return None
        return self.skill.call(name, *args, **kw)


def competition_match(skill, seed: int) -> dict:
    """Our reference strategy on side A against the scripted pair (level 1): its hits by the evaluated implementation
    at the low level; ours (the platform row) is the high level's own match."""
    import builtin_players as bp

    ours = isinstance(getattr(skill, "impl", None), Platform)
    c = cfg(seed, "high" if ours else "low")
    spec = local.seat_spec(P.SPORT, c, "A", plugin=PLUGIN)
    players = {"A": bp.Reference(spec, "A", seed) if ours else bp.Reference(spec, "A", seed, skill=_Wrapped(skill))}
    res = local.play(P.SPORT, c, players, plugin=PLUGIN)
    sc = res["scores"]
    return {"seed": seed, "success": int(bool(res["finished"]) and res["winner"] == "A"),
            "points": sc.get("A", 0), "finished": int(bool(res["finished"]))}


# ------------------------------------------------------------------ the API-test cases
CASE_SEEDS = range(1001, 1017)    # the reference players' matches the API-test requests come from (16, final)
PER_BIN = 4                       # requests kept per bin of the request space (diverse)


def bin_of(req: dict) -> tuple:
    """A request's bin: its arm, its speed (1 m/s), its in_s (0.2 s), its contact height (0.2 m)."""
    return req["arm"], math.floor(req["speed"]), math.floor(req["in_s"] / 0.2), math.floor(req["p"][2] / 0.2)


def diverse(rows: list[dict], n: int = PER_BIN) -> list[dict]:
    """At most n requests per bin (bin_of), the first in the matches' order: the hidden set covers the skill's
    request space instead of copying one request as often as the matches make it (each serve is planned again
    shortly before its contact, for one). Set before any skill is scored; the same for every implementation."""
    seen, out = {}, []
    for r in rows:
        b = bin_of(r["request"])
        seen[b] = seen.get(b, 0) + 1
        if seen[b] <= n:
            out.append(r)
    return out


def make_cases(share: float = 0.3) -> tuple[int, int]:
    """Requests from our reference players' own matches (CASE_SEEDS, high level, duel): every hit they asked for, with
    the spot and heading their robot had at the contact. Kept if feasible under the real limits (our implementation
    delivers it within the tolerances), at most PER_BIN per bin (diverse)."""
    from skilleval import cases as C
    from skilleval.sandbox import InProcessSkill

    rows = []
    for seed in CASE_SEEDS:
        seen = record(seed)
        for i, x in enumerate(seen):
            if HIT.valid_request(x["request"]):
                continue
            case = {"id": f"s{seed}-h{i + 1}", "seed": seed, **x}
            mm = api_case(case, InProcessSkill(platform(), context={"spec": skill_spec()}))
            if HIT.judge(mm)["success"]:
                case["reference"] = {k: mm[k] for k in ("pos_err_m", "normal_err_deg", "speed_err_mps")}
                rows.append(case)
        print(f"seed {seed}: {len(seen)} hits, {len(rows)} cases so far", flush=True)
    public, hidden = C.split(diverse(rows), share)
    C.write(HERE / "cases" / "hidden.jsonl", hidden)
    C.write(HERE / "cases" / "public.jsonl", [C.practice_view(r) for r in public])
    return len(hidden), len(public)


def record(seed: int) -> list[dict]:
    """The hits the reference players asked for in a duel of the high level (seed): each request as lowered by the
    high level, and its robot's spot and heading at the contact."""
    import tempfile

    c = MatchConfig(sport="beachvolleyball", format="duel", seats=("A", "B"), seed=seed,
                    first="A" if seed % 2 else "B", action_level="high")
    Volley, High = type(P.SPORT.build(c)), P.HighLayer
    asked, poses = [], {}
    lower, step = High.lower, Volley.step

    def lower_rec(self, seat, cmd, prepared, match):
        out = lower(self, seat, cmd, prepared, match)
        if cmd["type"] == "hit" and not out[1]:
            i = match.robot(seat, cmd["entity"])
            asked.append((i, match.k + int(round(cmd["in_s"] / world.DT)), cmd))
        return out

    def step_rec(self):
        out = step(self)
        for i in range(4):
            st = self.W.robot_state(i)
            poses[(i, self.k)] = {"x": st["x"], "y": st["y"], "yaw": st["yaw"]}
        return out

    High.lower, Volley.step = lower_rec, step_rec
    try:
        with tempfile.TemporaryDirectory() as tmp:
            local.play(P.SPORT, c, local.make_players(P.SPORT, c, {"A": "reference", "B": "reference"}, plugin=PLUGIN),
                       data=tmp, plugin=PLUGIN)
    finally:
        High.lower, Volley.step = lower, step
    out = []
    for i, k_c, cmd in asked:
        if (i, k_c) in poses:
            req = {k: cmd[k] for k in HIT.args}
            out.append({"request": req, "state": poses[(i, k_c)]})
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["make-cases"]:
        print("hidden, public:", make_cases())
    else:
        print(__doc__)
