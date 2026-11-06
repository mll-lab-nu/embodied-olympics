"""curling_g1's hooks for the post-match evaluator of the low level (framework/skilleval/evaluate.py; sport.toml [modes.low]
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
                              level's parse), the match format against the scripted level 2, seed s
fallback(seat, match)         what a failed skill call delivers in the competition test (no push-off: the stone never
                              moves; it stops still held and leaves play)

Why api_case runs the delivery itself and not the match's apply: apply would add the execution scatter (the API test is
noiseless) and the stone's path on the sheet, which the contract does not judge; the delivery is the same
delivery.Delivery.run the plugin's delivery calls, on the command the low level's parse accepted.

  python3 sports/curling_g1/lowlevel/evaluator.py make-cases     (sport image, repo root) rebuild lowlevel/cases/ (the
                              matches run in parallel, a few minutes)
"""
from __future__ import annotations

import itertools
import json
import math
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT_DIR = HERE.parent
for p in (SPORT_DIR, *(q for q in (SPORT_DIR.parent, SPORT_DIR.parents[1]) if (q / "core").is_dir())):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import curling as CURL  # noqa: E402
import curling_opponent as OPP  # noqa: E402  (the scripted team: private, as this evaluator)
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
COMPETITION_LEVEL = 2                 # curling_g1-16: level 2 (level 3 until curling_g1-15: the same program)
COMPETITION_SEEDS = [7303, 7313, 7323, 7343]   # the official level-2 match seeds (73xx: level 3's until curling_g1-15; the hammer in end 1 balanced)
CASE_SEEDS = range(1001, 1011)        # the matches (the reference player against the scripted team) the API-test requests
CASE_LEVELS = (1, 2)                  # come from, one per (scripted level, seed); the stored ids say l2 / l3: these
                                      # two levels' numbers until curling_g1-15 (the same programs)
SPEED_BANDS = ((0.0, 2.0), (2.0, 2.3), (2.3, 2.8), (2.8, 9.9))   # m/s at the release: short guards, guards and draws,
PAIRS = 60                            # light takeouts and peels, hard takeouts; a throw and its mirror = 2 cases, so
                                      # 60 pairs = 120 cases, evenly over the bands (a band with fewer gives what it has,
                                      # the others take its share)
PUBLIC_SHARE = 0.3
PUBLIC_PER_BAND = 5                   # pairs the public practice set holds in every band at least (all but one of a
                                      # band that has fewer: the hidden set keeps a pair of every band too)
SPLIT_SALT = "7"                      # of skilleval.cases.split: the first of "", "0", "1", ... that gives every band its
                                      # PUBLIC_PER_BAND public pairs ("" leaves 3 pairs in the hard-takeout band and none
                                      # above 3.05 m/s; make_cases fails and names the salt when the pairs change)
DEDUP = (0.04, 0.4)                   # requests closer than this (m/s, deg: one grid cell) count as the same throw
NO_THROW = {"type": "deliver", "accel": [0.0], "angle": 0.0, "release_s": 1.0}
ERRORS = ("speed_err_m_s", "direction_err_deg", "release_x_err_m")
MIRROR = {"ccw": "cw", "cw": "ccw"}
_CACHE: dict = {}


def cfg(seed: int, level: str, fmt: str = "match", opp: int = COMPETITION_LEVEL) -> MatchConfig:
    seats, extra = ((SEAT,), {"level": opp}) if fmt == "match" else (("A", "B"), {})
    return MatchConfig(sport="curling_g1", format=fmt, seats=seats, seed=seed, first=SEAT, action_level=level, **extra)


def skill_spec() -> dict:
    return P.SPORT.skill_spec()                     # the low level's game spec (plugin.Curling.skill_spec)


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
        return _delivery().run(low["accel"], low["angle"], rows=plan.get("rows"), k0=plan.get("k0", 0),
                               kp=plan.get("kp"), kd=plan.get("kd"), tau=plan.get("tau"),
                               start_x=low.get("start_x") or 0.0, release_s=low["release_s"])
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
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)] if n > 1 else [items[len(items) // 2]]


def standing_lines(m) -> list[dict]:
    """The scripted team's draws and guards as the match's ice makes them (its planner's standing lines on a bare sheet,
    curling_opponent.l3_candidates): the matches themselves seldom throw a guard (none in 20 matches), but the game
    asks the skill for them."""
    kd = m.g.kd
    out = []
    for c in OPP.l3_candidates(CURL.Sheet(kd), m.g.context(), False, False):
        t = CURL.plan_to_throw(c, kd)
        if t is not None and c["kind"] in ("draw", "guard"):
            out.append({"speed": t[0], "angle": t[1], "spin": t[2]})
    return out


def match_requests(level: int, seed: int) -> list[dict]:
    """The high-level throw requests of both teams in one match (the reference player against the scripted team of
    `level`): the reference's, recorded at its action layer, the scripted team's, the throw commands of the match log
    (team 1; the log keeps the request, the execution scatter is drawn apart from it), and the scripted team's standing
    lines (standing_lines)."""
    rec = _Recorder(P.SPORT.action_layer("high"))
    m, _ = play(rec, seed, level)
    scripted = [r["cmd"] for r in m.g.log if r["team"] == 1 and "cmd" in r]
    return [{"id": f"{who}-l{level}-s{seed}-{i + 1}",
             "request": {"speed": round(float(r["speed"]), 4), "angle": round(float(r["angle"]), 4), "spin": r["spin"]}}
            for who, seen in (("ref", rec.seen), ("scr", scripted), ("std", standing_lines(m)))
            for i, r in enumerate(seen)]


def mirrored(q: dict) -> dict:
    """The same throw mirrored about the centre line (the sheet and the ice law are symmetric): same speed, the angle
    negated, the other spin."""
    return {"speed": q["speed"], "angle": round(-q["angle"], 4) + 0.0, "spin": MIRROR[q["spin"]]}


def ccw_angle(q: dict) -> float:
    """The angle of the throw or of its mirror, whichever curls ccw: the key a throw and its mirror share."""
    return q["angle"] if q["spin"] == "ccw" else -q["angle"]


def band_of(q: dict) -> int:
    return next(i for i, (lo, hi) in enumerate(SPEED_BANDS) if lo <= q["speed"] < hi)


def distinct(cases: list[dict]) -> list[dict]:
    """The first of the requests that fall in one grid cell (DEDUP) of speed and ccw angle: a throw and its mirror
    are one."""
    seen, out = set(), []
    for c in cases:
        q = c["request"]
        cell = (round(q["speed"] / DEDUP[0]), round(ccw_angle(q) / DEDUP[1]))
        if cell not in seen:
            seen.add(cell)
            out.append(c)
    return out


def feasible_pair(plat, c: dict) -> list[dict]:
    """The case and its mirror (id + "m") that our implementation delivers within the contract's tolerances
    (noiseless, the same api_case), each with its `reference` result."""
    keep = []
    for suffix, q in (("", c["request"]), ("m", mirrored(c["request"]))):
        if THROW.valid_request(q):
            continue
        got = api_case({"request": q}, plat)
        if THROW.judge(got)["success"]:
            keep.append({"id": c["id"] + suffix, "request": q, "reference": {k: got[k] for k in ERRORS}})
    return keep


def shares(supply: list[int], total: int) -> list[int]:
    """`total` split one by one over the bands, none above its supply."""
    out = [0] * len(supply)
    while total > 0 and any(o < n for o, n in zip(out, supply)):
        for b, n in enumerate(supply):
            if total > 0 and out[b] < n:
                out[b] += 1
                total -= 1
    return out


def select(plat, pool: list[dict]) -> list[list[dict]]:
    """PAIRS throws and their mirrors, evenly over the speed bands (shares), in a band spread evenly over the angle,
    each one feasible (an infeasible one is replaced by one of those left in its band)."""
    left = [sorted((c for c in distinct(pool) if band_of(c["request"]) == b), key=lambda c: ccw_angle(c["request"]))
            for b in range(len(SPEED_BANDS))]
    pairs = []
    for b, n in enumerate(shares([len(x) for x in left], PAIRS)):
        got = []
        while len(got) < n and left[b]:
            for c in spread(left[b], n - len(got)):
                left[b].remove(c)
                keep = feasible_pair(plat, c)
                if keep:
                    got.append(keep)
        pairs += got
    return pairs


def public_pairs(pairs: list[list[dict]], salt: str) -> set:
    """The ids (of the pairs' first cases) in the public set: skilleval.cases.split on those, so a throw and its
    mirror stay on one side."""
    return {c["id"] for c in C.split([p[0] for p in pairs], PUBLIC_SHARE, salt)[0]}


def splits_bands(pairs: list[list[dict]], salt: str) -> bool:
    """Every band has its PUBLIC_PER_BAND pairs in the public set (fewer: all but one) and one in the hidden set."""
    pub = public_pairs(pairs, salt)
    for b in range(len(SPEED_BANDS)):
        n = [p[0]["id"] in pub for p in pairs if band_of(p[0]["request"]) == b]
        if sum(n) < min(PUBLIC_PER_BAND, len(n) - 1) or sum(n) == len(n):
            return False
    return True


def make_cases() -> tuple[int, int]:
    """The API test's requests: the high-level throws of BOTH teams in real matches (the reference player and the
    scripted team, levels CASE_LEVELS, seeds CASE_SEEDS, plus the scripted team's standing lines), kept if our
    implementation can deliver them (noiseless, the same api_case), each with its mirror image (the reference tries ccw
    first and almost never throws cw, so without the mirrors the API test would not ask for cw), PAIRS of them evenly
    over the speed bands (select). A throw and its mirror go to the same side of the hidden / public split, whose salt
    (SPLIT_SALT) leaves every speed band in both sets (splits_bands)."""
    jobs = [(lv, sd) for lv in CASE_LEVELS for sd in CASE_SEEDS]
    with ProcessPoolExecutor(min(len(jobs), 8), mp_context=multiprocessing.get_context("fork")) as ex:
        pool = [c for cs in ex.map(match_requests, *zip(*jobs)) for c in cs]
    plat = InProcessSkill(platform(), context={"spec": skill_spec()})
    pairs = select(plat, pool)
    if not splits_bands(pairs, SPLIT_SALT):
        salt = next(s for s in ("", *map(str, itertools.count())) if splits_bands(pairs, s))
        raise SystemExit(f"the split misses a speed band with SPLIT_SALT = {SPLIT_SALT!r}: set it to {salt!r}")
    public_ids = public_pairs(pairs, SPLIT_SALT)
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
