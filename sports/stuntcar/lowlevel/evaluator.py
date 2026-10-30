"""stuntcar's hooks for the post-match evaluator of the low level (framework/skilleval/evaluate.py; sport.toml [modes.low]
evaluator). The skill under test is one controller module (/app/output/skill/land.py: the eight car skills + step).

skill_spec()                  the `spec` keyword of a call when the case gives none: the low-level seat's game spec
                              (bigair L2 seed 1); every API-test call gets its own case's spec (its course)
platform()                    our implementation in process: the platform's controller (skills.Platform), the same one
                              the high level runs, with the low level's timing (LEAD 0.14 s, see lowlevel/reference)
api_case(case, skill)         one run of our reference player's matches replayed from rest at the low level: its skill
                              calls at their control steps, step() every D = 3 steps, each answer acting D steps after
                              the state it answered (the evaluation's fixed act latency, the former match reaction
                              delay: the contract's timing, kept); measured by the referee at the run's
                              last jump (skill_api.py LAND / ROLL)
competition_match(skill, s)   our fixed reference strategy (builtin_players.Reference's decisions, unchanged) flying
                              with the implementation: a bigair L2 event on seed s, scored as in a match

  python3 sports/stuntcar/lowlevel/evaluator.py make-cases     (sport image, repo root) rebuild lowlevel/cases/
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

import builtin_players as bp  # noqa: E402
import plugin as P  # noqa: E402
import skills as K  # noqa: E402
import stunt as S  # noqa: E402
from core import local  # noqa: E402
from core.observe import filter_fields  # noqa: E402
from core.spec import load, whitelist  # noqa: E402
from core.sport import MatchConfig, Refused, check_command  # noqa: E402
from skilleval import cases as C  # noqa: E402
from skilleval.sandbox import InProcessSkill, SkillError  # noqa: E402
from skill_api import CONTRACTS  # noqa: E402

PLUGIN = str(SPORT_DIR / "plugin.py")
DECL = load(PLUGIN)
ALLOWED = whitelist(DECL)
D = 3                                     # the evaluation's decision period and act latency (control steps): the
                                          # former match reaction delay, kept as the skill contract's timing
COMPETITION_SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]
COMPETITION = ("bigair", 2)
CASE_FORMATS = ("bigair", "precision", "slopestyle")
CASE_LEVELS = (2, 3, 4)
CASE_SEEDS = range(1001, 1009)            # the low-level reference player's matches the API-test requests come from
NOOP = {"type": "noop"}


def cfg(fmt: str, level: int, seed: int, alevel: str = "low") -> MatchConfig:
    return MatchConfig(sport="stuntcar", format=fmt, seats=("A",), seed=seed, first="A", action_level=alevel, level=level)


def skill_spec() -> dict:
    return local.seat_spec(P.SPORT, cfg("bigair", 2, 1), "A", plugin=PLUGIN)


# ------------------------------------------------------------------ our implementation (the reference row)
class Platform:
    """skills.Platform (the high level's controller) behind the skill API, with the low level's timing."""

    def __init__(self):
        self.plat, self.run = None, None

    def _p(self, state, spec):
        if self.plat is None or state.get("run") != self.run:
            self.plat, self.run = K.Platform((spec.get("stunt") or spec)), state.get("run")
            self.plat.LEAD = 0.14
        return self.plat

    def _cmd(self, state, spec):
        ins = state["ins"]
        u, w, st = self._p(state, spec).command(ins, ins["t"])
        return {"type": "thrust", "nozzles": [round(float(v), 4) for v in u], "wheels": [round(float(v), 2) for v in w],
                "duration": 0.06, "steer": round(float(st), 4)}

    def _req(self, k, a, state, spec):
        if not state or "ins" not in state:
            return dict(NOOP)
        a = dict(a, type=k)
        if k == "line" and not a.get("on", True):
            a["y"] = None
        self._p(state, spec).request(a, state["ins"]["t"])
        return self._cmd(state, spec)

    def step(self, *, state=None, spec=None):
        return self._cmd(state, spec) if state and "ins" in state else dict(NOOP)


def _bind(name):
    c = CONTRACTS[name]

    def f(self, *args, state=None, spec=None):
        return self._req(name, dict(zip(c.args, args)), state, spec)
    f.__name__ = name
    return f


for _n in CONTRACTS:
    setattr(Platform, _n, _bind(_n))


def platform():
    return Platform()


def reference_module():
    """lowlevel/reference/land.py in process (its toolkit from seat/lib): make-cases' feasibility filter."""
    sys.path.insert(0, str(SPORT_DIR / "seat" / "lib"))
    spec = importlib.util.spec_from_file_location("stuntcar_reference_pilot", HERE / "reference" / "land.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ the API test
def _match_at_run(fmt, level, seed, run):
    """A low-level match whose event stands at the start of run `run` (earlier runs skipped: each run starts from rest
    with its own conditions drawn from the seed and the run number)."""
    m = P.SPORT.build(cfg(fmt, level, seed))
    ev = m.ev
    if run > 1:
        ev.results = [{"run": i, "practice": ev.is_practice(i), "end": "skipped", "fail": None, "points": 0.0,
                       "trick": "none", "jumps": []} for i in range(1, run)]
        ev.start_run()
    return m


def _events(run):
    """The run's anchor events so far: [(kind, jump index, control step)], "start" first."""
    ev = [("start", 0, 0)]
    for i, j in enumerate(run.jumps):
        ev.append(("airborne", i, int(round(j.airborne_t / S.DT))))
        if j.mt["touchdown_t"] is not None:
            ev.append(("touchdown", i, int(round(j.mt["touchdown_t"] / S.DT))))
    return ev


def anchor(run, k):
    """A call that took effect at step k, anchored to the run's latest event at or before k: [kind, jump, offset]."""
    kind, i, ka = max((e for e in _events(run) if e[2] <= k), key=lambda e: e[2])
    return [kind, i, k - ka]


def _state(m):
    st, _ = filter_fields(m.observe("A"), ALLOWED)
    return st


def _checked(ret):
    if ret is None:
        return dict(NOOP), 0
    try:
        return check_command(P.LOW_SCHEMA, ret), 0
    except Refused:
        return dict(NOOP), 1


def replay(case, skill, spec=None):
    """Fly one case: (the run's result, counters). A call is anchored to an event of the run (its start, a jump's
    take-off or touchdown) and an offset in control steps; the implementation is called D steps before the step the
    call took effect at in the reference's match (at once if the event comes later than that)."""
    m = _match_at_run(case["format"], case["level"], case["seed"], case["run"])
    spec = spec or local.seat_spec(P.SPORT, cfg(case["format"], case["level"], case["seed"]), "A", plugin=PLUGIN)
    todo = list(case["calls"])                    # [kind, jump, offset, act]
    pending, refused, errors = [], 0, 0
    run = m.ev.run
    limit = int((S.RUN_LIMIT_S.get(case["format"], 50.0) + 2.0) / S.DT)

    def ask(fn, args, st):
        nonlocal refused, errors
        try:
            cmd, bad = _checked(skill.call(fn, *args, state=st, spec=spec))
        except SkillError:
            cmd, bad = dict(NOOP), 0
            errors += 1
        refused += bad
        return cmd

    while not m.review and not m.ev.over and run.k < limit:
        k = run.k
        st = None
        if k % D == 0:
            st = _state(m)
            pending.append((k + D, ask("step", [], st)))
        evs = {(e[0], e[1]): e[2] for e in _events(run)}
        keep = []
        for call in todo:
            kind, ji, off, act = call
            ka = evs.get((kind, ji))
            if ka is not None and ka + off - D <= k:
                st = st or _state(m)
                c = CONTRACTS[act["type"]]
                req = {f: act.get(f, c.args[f].get("default")) for f in c.args}
                pending.append((k + D, ask(act["type"], c.args_of(req), st)))
            else:
                keep.append(call)
        todo = keep
        due = [c for kk, c in pending if kk <= k]
        pending = [(kk, c) for kk, c in pending if kk > k]
        for cmd in due:
            if cmd.get("type") != "noop":
                m.apply("A", cmd)
        m.step()
    res = m.ev.results[-1] if m.ev.results and m.ev.results[-1].get("run") == case["run"] else dict(run.result or {})
    return res, {"refused": refused, "call_errors": errors}


def measure(case, res, counters) -> dict:
    jumps = res.get("jumps") or []
    if not jumps:
        return {"measured": True, "refused": counters["refused"], "failed": 1, "why": res.get("fail") or res.get("end"),
                "turn_err_deg": 999.0, "sink_excess_m_s": 99.0, "peak_g": 99.0}
    last = jumps[-1]
    failed = int(bool(res.get("fail")) or any(j.get("fail") for j in jumps))
    sink = abs(float(last.get("sink_m_s") or 0.0)) if last.get("sink_m_s") is not None else 99.0
    out = {"measured": True, "refused": counters["refused"], "failed": failed,
           "peak_g": round(float(last.get("peak_g") or 0.0), 3), "sink_m_s": round(sink, 3),
           "air_used_kg": round(float(res.get("air_used_kg") or 0.0), 2), "points": res.get("points"),
           "why": res.get("fail") or last.get("fail")}
    r = case["request"]
    if case["skill"] == "land":
        out["sink_excess_m_s"] = round(max(0.0, sink - max(float(r["sink"]), 0.0)), 3)
    else:
        out["turn_err_deg"] = round(abs(float(last.get("roll_deg") or 0.0) - 360.0 * float(r["turns"])), 2)
    return out


def api_case(case: dict, skill) -> dict:
    res, counters = replay(case, skill)
    return measure(case, res, counters)


# ------------------------------------------------------------------ the competition test
class SkillPlayer(bp.Reference):
    """Our fixed reference strategy (Reference's decisions) flying with the implementation under test: its skill
    requests go to the implementation's functions, step() fills the decisions without one; every answer is the
    thrust command sent (D = 3 steps later)."""

    def __init__(self, spec, seat, seed, skill):
        super().__init__(spec, seat, seed)
        self.skill, self.spec_full = skill, spec
        self.failures = 0

    def thrust(self, view):
        st = view["state"]
        if st.get("world", "running") != "running" or st.get("run_over") or "ins" not in st:
            return None
        new = self._decide(view)
        ret = None
        try:
            for cmd in (new if isinstance(new, list) else [new] if new else []):
                c = CONTRACTS[cmd["type"]]
                req = {f: cmd.get(f, c.args[f].get("default")) for f in c.args}
                ret = self.skill.call(cmd["type"], *c.args_of(req), state=view["obs"], spec=self.spec_full)
            if ret is None:
                ret = self.skill.call("step", state=view["obs"], spec=self.spec_full)
        except SkillError:
            self.failures += 1
            return None
        try:
            return check_command(P.LOW_SCHEMA, ret) if ret is not None else None
        except Refused:
            self.failures += 1
            return None


def competition_match(skill, seed: int) -> dict:
    fmt, level = COMPETITION
    c = cfg(fmt, level, seed)
    m = P.SPORT.build(c)
    spec = local.seat_spec(P.SPORT, c, "A", m=None, plugin=PLUGIN)
    player = SkillPlayer(spec, "A", seed, skill)
    pending = []
    while not m.ev.over:
        if m.review:
            m.resume()
            pending = []
            continue
        k = m.k
        due = [c2 for kk, c2 in pending if kk <= k]
        pending = [(kk, c2) for kk, c2 in pending if kk > k]
        for cmd in due:
            if cmd.get("type") != "noop":
                m.apply("A", cmd)
        if k % D == 0 and not pending:
            obs = _state(m)
            full = m.observe("A")
            full["world"] = "running"
            a = player.thrust({"state": full, "obs": obs})
            if a is not None:
                pending = [(k + D, a)]
        m.step()
    f = m.final_fields()
    return {"seed": seed, "success": int(f["success"]), "score": round(float(f["total"]), 3),
            "skill_failures": player.failures}


# ------------------------------------------------------------------ the API-test cases
def record_reference(fmt, level, seed):
    """Our reference player's high-level match: per run, its skill calls with the control step they took effect."""
    c = cfg(fmt, level, seed, "high")
    m = P.SPORT.build(c)
    layer = P.SPORT.action_layer("high")
    spec = local.seat_spec(P.SPORT, c, "A", plugin=PLUGIN)
    player = bp.Reference(spec, "A", seed)
    pending, runs = [], {}
    while not m.ev.over:
        if m.review:
            m.resume()
            pending = []
            continue
        k = m.k
        tick = layer.tick("A", m)
        if tick is not None:
            m.apply("A", tick)
        due = [c2 for kk, c2 in pending if kk <= k]
        pending = [(kk, c2) for kk, c2 in pending if kk > k]
        for cmd in due:
            runs.setdefault(m.ev.run.number, []).append(anchor(m.ev.run, m.ev.run.k) + [dict(cmd)])
            low, _ = layer.lower("A", cmd, None, m)
            if low.get("type") != "noop":
                m.apply("A", low)
        if k % D == 0 and not pending:
            st = m.observe("A")
            st["world"] = "running"
            a = player.act({"state": st, "observation": {}})
            if a is not None:
                pending = [(k + D, layer.parse("A", a, m, {}))]
        m.step()
    return runs, m.ev.results


class _RecordingLow(bp.LowReference):
    """The low-level reference player, recording its skill decisions (what it asks its own controller) with their
    anchors: the effect step is D steps after the decision (the thrust command it sends acts then)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.calls, self.match = {}, None

    def _decide(self, view):
        new = super()._decide(view)
        if new and self.match is not None:
            run = self.match.ev.run
            kind, ji, off = anchor(run, run.k)
            for cmd in (new if isinstance(new, list) else [new]):
                self.calls.setdefault(run.number, []).append([kind, ji, off + D, dict(cmd)])
        return new


def record_low(fmt, level, seed):
    """Our low-level reference player's match (its own controller, the low level's timing): per run, its skill
    decisions anchored to the run's events."""
    c = cfg(fmt, level, seed, "low")
    m = P.SPORT.build(c)
    layer = P.SPORT.action_layer("low")
    spec = local.seat_spec(P.SPORT, c, "A", plugin=PLUGIN)
    spec["action_level"] = "low"
    player = _RecordingLow(spec, "A", seed)
    player.match = m
    pending = []
    while not m.ev.over:
        if m.review:
            m.resume()
            pending = []
            continue
        k = m.k
        due = [c2 for kk, c2 in pending if kk <= k]
        pending = [(kk, c2) for kk, c2 in pending if kk > k]
        for cmd in due:
            low, _ = layer.lower("A", cmd, None, m)
            if low.get("type") != "noop":
                m.apply("A", low)
        if k % D == 0 and not pending:
            st = m.observe("A")
            st["world"] = "running"
            a = player.act({"state": st, "observation": {}})
            if a is not None:
                pending = [(k + D, layer.parse("A", a, m, {}))]
        m.step()
    return player.calls, m.ev.results


def _cases_of(args):
    fmt, level, seed = args
    ref = reference_module()
    rows = []
    runs, results = record_low(fmt, level, seed)
    spec = local.seat_spec(P.SPORT, cfg(fmt, level, seed), "A", plugin=PLUGIN)
    for res in results:
        n = res["run"]
        calls = runs.get(n) or []
        rolls = [c4[3] for c4 in calls if c4[3]["type"] == "roll"]
        lands = [c4[3] for c4 in calls if c4[3]["type"] == "land" and float(c4[3].get("sink", -1)) >= 0]
        jumps = res.get("jumps") or []
        if not lands or not jumps:
            continue
        skill = "roll" if rolls and str(jumps[-1].get("trick") or "").startswith("roll") else "land"
        req = rolls[-1] if skill == "roll" else lands[-1]
        c = CONTRACTS[skill]
        request = {f: req.get(f, c.args[f].get("default")) for f in c.args}
        case = {"id": f"{fmt}-L{level}-s{seed}-r{n}", "skill": skill, "request": request, "format": fmt,
                "level": level, "seed": seed, "run": n, "calls": calls}
        ref._ctl, ref._run = None, None
        r, cnt = replay(case, InProcessSkill(ref), spec=spec)
        meas = measure(case, r, cnt)
        if c.judge(meas)["success"]:
            case["reference"] = {k: meas[k] for k in ("peak_g", "sink_m_s") if k in meas}
            rows.append(case)
    return rows


def make_cases(share: float = 0.3, jobs: int = 12) -> tuple[int, int]:
    """One case per run of our low-level reference player's matches (CASE_SEEDS x CASE_FORMATS x CASE_LEVELS) that
    ends with a land (straight) or a roll; kept if our reference skill (lowlevel/reference) delivers it within the
    contract when replayed."""
    from multiprocessing import Pool
    grid = [(f, lv, sd) for f in CASE_FORMATS for lv in CASE_LEVELS for sd in CASE_SEEDS]
    with Pool(jobs) as pool:
        parts = pool.map(_cases_of, grid)
    rows = [r for part in parts for r in part]
    public, hidden = C.split(rows, share)
    C.write(HERE / "cases" / "hidden.jsonl", hidden)
    C.write(HERE / "cases" / "public.jsonl", [C.practice_view(r) for r in public])
    return len(hidden), len(public)


if __name__ == "__main__":
    if sys.argv[1:2] == ["make-cases"]:
        print("hidden, public:", make_cases())
    else:
        print(__doc__)
