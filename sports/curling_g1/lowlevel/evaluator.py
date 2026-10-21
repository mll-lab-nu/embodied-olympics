"""curling_g1's hooks for the post-match evaluator of the low level (skilleval/evaluate.py; sport.toml [modes.low]
evaluator).

skill_spec()                  what every call of the skill receives as `spec`: the low-level seat's game spec
platform()                    our implementation of throw as a low-level skill: the high level's action layer (its
                              lower(): skill.py's calibrated push-off, delivery angle, start offset and the standard
                              handle turn as plan rows), looked up when the evaluation starts
api_case(case, skill)         one hidden request: the skill's command through the low level's own parse (core's
                              parse_action with the plugin's DeliverLayer: plugin.parse_deliver, the ranges and
                              delivery.check_plan), then the sport's delivery (delivery.shared().run) without execution
                              scatter from the robot ready in the hack; the release state measured against the request
                              (skill_api.py)
competition_match(skill, s)   our fixed reference strategy (builtin_players.Reference at the high level, its perception
                              the true stones as tools/check stage 5 runs it: refcheck.Truth), each throw lowered by the
                              skill (CompetitionLayer: skilleval.layer.SkillLayer, the command checked by the low
                              level's parse), the match format against the scripted level 3, seed s
fallback(seat, match)         what a failed skill call delivers in the competition test (no push-off: the stone never
                              reaches the release line and leaves play)

Why api_case runs the delivery itself and not the match's apply: apply would add the execution scatter (the API test is
noiseless) and the stone's path on the sheet, which the contract does not judge; the delivery is the same
delivery.Delivery.run the plugin's delivery calls, on the command the low level's parse accepted.

  python3 sports/curling_g1/lowlevel/evaluator.py make-cases     (sport image, repo root) rebuild lowlevel/cases/
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT_DIR = HERE.parent
for p in (SPORT_DIR, *(q for q in (SPORT_DIR.parent, SPORT_DIR.parents[1]) if (q / "core").is_dir())):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import plugin as P  # noqa: E402
import refcheck  # noqa: E402
from core import local  # noqa: E402
from core.observe import filter_fields  # noqa: E402
from core.outcome import decide  # noqa: E402
from core.spec import load  # noqa: E402
from core.sport import FINISHED, MatchConfig, Refused, parse_action  # noqa: E402
from skilleval import cases as C  # noqa: E402
from skilleval.layer import SkillLayer  # noqa: E402
from skilleval.sandbox import InProcessSkill, SkillError  # noqa: E402
from skill_api import CONTRACTS, THROW, Y_RELEASE  # noqa: E402

PLUGIN = str(SPORT_DIR / "plugin.py")
DECL = load(PLUGIN)
SEAT = "A"
CTX_KEYS = ("clock_left_s",)          # core facts the action layers copy into a command (the chess clocks)
CLOCK_S = 3600.0
COMPETITION_LEVEL = 3
COMPETITION_SEEDS = [7303, 7313, 7323, 7343]   # the official level-3 match seeds (the hammer in end 1 balanced)
CASE_SEEDS = range(1001, 1006)        # the reference player's matches (level 3) the API-test requests come from
MAX_CASES = 100                       # requests tried, evenly over those matches (the API test's time: ~1.3 s each)
NO_THROW = {"type": "deliver", "push_off": 0.0, "angle": 0.0}
ERRORS = ("speed_err_m_s", "direction_err_deg", "release_x_err_m")
MIRROR = {"ccw": "cw", "cw": "ccw"}
_CACHE: dict = {}


def cfg(seed: int, level: str, fmt: str = "match", opp: int = COMPETITION_LEVEL) -> MatchConfig:
    seats, extra = ((SEAT,), {"level": opp}) if fmt == "match" else (("A", "B"), {})
    return MatchConfig(sport="curling_g1", format=fmt, seats=seats, seed=seed, first=SEAT, action_level=level, **extra)


def skill_spec() -> dict:
    return local.seat_spec(P.SPORT, cfg(1, "low"), SEAT, plugin=PLUGIN)


def _match():
    """A duel match (no scripted stones at its build) for the action layers' parse and lower."""
    if "match" not in _CACHE:
        _CACHE["match"] = P.SPORT.build(cfg(1, "low", fmt="duel"))
    return _CACHE["match"]


def _delivery():
    import delivery
    return delivery.shared()                        # the plugin's own model (one per process)


def _plain(cmd):
    """The command as JSON data (what a skill process returns)."""
    return json.loads(json.dumps(cmd, default=float))


class Platform:
    """Our implementation: the high level's action layer (plugin.py), the throw lowered to its deliver command."""

    def __init__(self):
        self.high = P.SPORT.action_layer("high")

    def throw(self, speed, angle, spin, *, state=None, spec=None):
        m = _match()
        cmd = parse_action(self.high, m.to_move(), {"type": "throw", "speed": speed, "angle": angle, "spin": spin},
                           m, {})
        low, _ = self.high.lower(m.to_move(), cmd, None, m)
        return _plain({k: v for k, v in low.items() if k not in CTX_KEYS})


def platform():
    return Platform()


# ------------------------------------------------------------------ the API test
def check_low(cmd) -> dict:
    """The command through the low level's own parse (raises Refused): what the match accepts."""
    m = _match()
    return parse_action(P.SPORT.action_layer("low"), m.to_move(), cmd, m, {})


def deliver(low: dict) -> dict:
    """The sport's delivery of an accepted command, without execution scatter (raises Refused for a plan the delivery
    refuses)."""
    plan = low.get("plan") or {}
    try:
        return _delivery().run(low["push_off"], low["angle"], rows=plan.get("rows"), k0=plan.get("k0", 0),
                               start_x=low.get("start_x") or 0.0)
    except ValueError as e:
        raise Refused(str(e)) from e


def measure(req: dict, rel: dict) -> dict:
    """The contract's measurement of a delivery (skill_api.THROW)."""
    out = {"measured": bool(rel["released"]), "refused": 0, "faults": int(bool(rel["fault"])),
           "wrong_spin": int(rel["spin"] != req["spin"]), "fell": int(bool(rel["fell"]))}
    if rel["fault"]:
        out["fault"] = rel["fault"]
    if rel["released"]:
        x_err = float(rel["x"]) - Y_RELEASE * math.tan(math.radians(req["angle"]))
        out.update(speed_err_m_s=round(abs(float(rel["speed"]) - req["speed"]), 6),
                   direction_err_deg=round(abs(float(rel["direction_deg"]) - req["angle"]), 6),
                   release_x_err_m=round(abs(x_err), 6),
                   release={"speed": round(float(rel["speed"]), 6),
                            "direction_deg": round(float(rel["direction_deg"]), 6), "x": round(float(rel["x"]), 6),
                            "omega": round(float(rel["omega"]), 4), "spin": rel["spin"]})
    return out


def api_case(case: dict, skill) -> dict:
    r = case["request"]
    cmd = skill.call(THROW.name, *THROW.args_of(r), state=case.get("state", {}))
    try:
        rel = deliver(check_low(cmd))
    except Refused as e:
        return {"measured": False, "refused": 1, "why": str(e)[:200]}
    return measure(r, rel)


# ------------------------------------------------------------------ the competition test
def fallback(seat, match):
    return dict(NO_THROW)


class CompetitionLayer(SkillLayer):
    """SkillLayer whose skill answer is checked by the low level's own parse (the plugin's DeliverLayer:
    plugin.parse_deliver; SkillLayer's core.sport.check_command does not read the plan object), with the high level's
    reply (the reference learns the ice from it)."""

    def __init__(self, skill, high=None):
        super().__init__(high or P.SPORT.action_layer("high"), CONTRACTS, skill, DECL, fallback=fallback)
        self.low = P.SPORT.action_layer("low")

    def lower(self, seat, cmd, prepared, match):
        c = self.contracts.get(cmd.get("type"))
        if c is None:
            return self.high.lower(seat, cmd, prepared, match)
        ctx = {k: cmd[k] for k in CTX_KEYS if k in cmd}
        state, _ = filter_fields(match.observe(seat), self.allowed)
        try:
            low = parse_action(self.low, seat, self.skill.call(c.name, *c.args_of(cmd), state=state), match, ctx)
        except (SkillError, Refused) as e:
            self.failures.append(f"{type(e).__name__}: {e}"[:300])
            return parse_action(self.low, seat, self.fallback(seat, match), match, ctx), {"skill_failed": True}
        return low, {"skill": c.name}

    def reply(self, seat, cmd, info, match):
        return self.high.reply(seat, cmd, info, match)


def play(layer, seed: int, level: int = COMPETITION_LEVEL):
    """One match-format match of the reference (true perception, reviews with its stone at rest, as refcheck plays
    it) through `layer` against the scripted team: (match, outcome)."""
    c = cfg(seed, "high", opp=level)
    m = P.SPORT.build(c)
    views = local.Views(P.SPORT, c, m, DECL, False, PLUGIN)
    p = refcheck.Truth(local.seat_spec(P.SPORT, c, SEAT, m=m, plugin=PLUGIN), SEAT, seed)
    while m.phase().state != FINISHED:
        v = views.view(SEAT, {"phase": "play", "turn": "you", "your_turn": True, "awaiting_review": False,
                              "done": False, "clock_left_s": CLOCK_S})
        v["observation"] = {"_stones": refcheck._stones(m.render_state())}
        cmd = parse_action(layer, SEAT, p.act(v), m, {"clock_left_s": {SEAT: CLOCK_S}})
        low, info = layer.lower(SEAT, cmd, None, m)
        applied = m.apply(SEAT, low) or {}
        if m.phase().state == FINISHED:
            break
        reply = layer.reply(SEAT, cmd, {**applied, **info}, m)
        reply["observation"] = {"image_png_b64": "-", "tiles": [{"camera": "house"}],
                                "_stones": refcheck._stones(applied["after"])}
        p.review(reply)
    return m, decide(m, None, None, c.side_list(), c.side_of)


def competition_match(skill, seed: int) -> dict:
    layer = CompetitionLayer(skill)
    m, oc = play(layer, seed)
    sc = m.scores()
    pf, pa = int(sc[SEAT]), int(sc[P.OPP])
    return {"seed": seed, "success": int(oc.winner == SEAT), "points_for": pf, "points_against": pa,
            "stone_share": P.stone_share(pf, pa), "skill_failures": len(layer.failures)}


# ------------------------------------------------------------------ the API-test cases
class _Recorder:
    """The high level, recording every throw it lowers."""

    def __init__(self, high):
        self.high, self.seen = high, []

    def __getattr__(self, k):
        return getattr(self.high, k)

    def lower(self, seat, cmd, prepared, match):
        self.seen.append({k: cmd[k] for k in THROW.args})
        return self.high.lower(seat, cmd, prepared, match)


def spread(items: list, n: int) -> list:
    if len(items) <= n:
        return list(items)
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def make_cases(share: float = 0.3) -> tuple[int, int]:
    """Requests from our reference player's own matches (CASE_SEEDS, the match format against level 3, the high
    level): MAX_CASES / 2 of its throws evenly over them, each with its mirror image (speed, -angle, the other spin:
    the sheet and the ice law are symmetric about the centre line, so it is the throw of the mirrored position; the
    reference tries ccw first and almost never throws cw, so without the mirrors the API test would not ask for cw).
    Kept if feasible under the real limits: our implementation delivers it within the contract's tolerances
    (noiseless, the same api_case). A throw and its mirror go to the same side of the hidden / public split."""
    tried = []
    for seed in CASE_SEEDS:
        rec = _Recorder(P.SPORT.action_layer("high"))
        play(rec, seed)
        tried += [(seed, i, r) for i, r in enumerate(rec.seen)]
    plat = InProcessSkill(platform(), context={"spec": skill_spec()})
    pairs = []
    for seed, i, r in spread(tried, MAX_CASES // 2):
        req = {"speed": round(float(r["speed"]), 4), "angle": round(float(r["angle"]), 4), "spin": r["spin"]}
        mirror = {"speed": req["speed"], "angle": round(-req["angle"], 4) + 0.0, "spin": MIRROR[req["spin"]]}
        keep = []
        for suffix, q in (("", req), ("m", mirror)):
            if THROW.valid_request(q):
                continue
            got = api_case({"request": q}, plat)
            if THROW.judge(got)["success"]:
                keep.append({"id": f"s{seed}-t{i + 1}{suffix}", "request": q,
                             "reference": {k: got[k] for k in ERRORS}})
        if keep:
            pairs.append(keep)
    public_ids = {c["id"] for c in C.split([p[0] for p in pairs], share)[0]}
    public = [c for p in pairs if p[0]["id"] in public_ids for c in p]
    hidden = [c for p in pairs if p[0]["id"] not in public_ids for c in p]
    C.write(HERE / "cases" / "hidden.jsonl", hidden)
    C.write(HERE / "cases" / "public.jsonl", [C.practice_view(r) for r in public])
    return len(hidden), len(public)


if __name__ == "__main__":
    if sys.argv[1:2] == ["make-cases"]:
        print("hidden, public:", make_cases())
    else:
        print(__doc__)
