"""Unit tests of skilleval/ on a synthetic sport (skilleval/tests/fixture: one seat commanding two robots). Standard
library only (python >= 3.11):

    python3 skilleval/tests/test_skilleval.py
"""

from __future__ import annotations

import sys
import traceback
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.sport import Refused, check_command  # noqa: E402
from skilleval.evaluate import Harness  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixture"
CASES = [{"id": "c1", "request": {"arm": "left", "t": 0.5}}, {"id": "c2", "request": {"arm": "both", "t": 1.0}}]


def test_contract_enum_field():
    """An enum field in the core's format validates a request as the core's check_command does, and describe() and
    the act schema made from the contract carry it."""
    c = Harness(FIXTURE, "platform", None).contracts["swing"]
    arm = {"type": "enum", "values": ["left", "right", "both"]}
    assert c.describe()["request"]["arm"] == arm and c.request_schema()["swing"]["arm"] == arm
    for v in ("left", "right", "both", "up", "", ["left"], None, 1):
        why = c.valid_request({"arm": v, "t": 0.5})
        try:
            check_command(c.request_schema(), {"type": "swing", "arm": v, "t": 0.5})
            core_ok = True
        except Refused:
            core_ok = False
        assert (why is None) == core_ok == (v in arm["values"]), (v, why)
        assert why in (None, "arm must be one of ['left', 'right', 'both']"), why


def test_checks_ignore_only_the_core_entity():
    """Stage 6: the act of a seat that commands several robots carries the core's entity beside the skill's fields;
    the contract check leaves out that field and nothing else."""
    h = Harness(FIXTURE, "platform", None)
    same, valid = h.checks(CASES)
    assert same["ok"] and "entity" not in same["detail"]["high"], same
    assert valid["ok"], valid
    c = h.contracts["swing"]
    h.contracts = {"swing": replace(c, args={**c.args, "t": {**c.args["t"], "max": 2.0}})}
    assert not h.checks(CASES)[0]["ok"]


def test_inloop_lowers_with_the_players_skill():
    """skilleval/inloop.py: a skill call is lowered by the player's own skill in its sandbox (a private copy of the
    files: a change during a unit does not reach it, at the next unit it is reloaded), its answer checked by the low
    level's parser (an invalid or missing answer is a no-op); other acts pass only where raw_allowed says so (else
    409); step() runs every step_every steps through tick; every call is logged with the files' sha256."""
    import tempfile
    from skilleval.contract import SkillContract, Tolerance
    from skilleval.inloop import InLoop, InLoopLayer, files_sha

    class Low:
        def schema(self, match, seat):
            return {"go": {"x": {"type": "number", "min": -1, "max": 1}}}

        def parse(self, seat, body, match, ctx):
            return check_command(self.schema(match, seat), body)

        def lower(self, seat, cmd, prepared, match):
            return cmd, {}

        def reply(self, seat, cmd, info, match):
            return {}

    class Match:
        k, u, live = 0, 0, False

        def observe(self, seat, query=None):
            return {"pos": 0.5, "secret": 1}

        def unit(self):
            return self.u

    aim = SkillContract(name="aim", call="aim(x)", args={"x": {"type": "number", "min": -1, "max": 1}},
                        returns="go", measured="-", tolerances=(Tolerance("err", 0.1),))
    d = Path(tempfile.mkdtemp())
    (d / "aim.py").write_text("def aim(x, *, state, spec):\n    return {'type': 'go', 'x': x / 2} if x < 0.9 else {'type': 'go', 'x': 5}\n"
                              "def step(*, state, spec):\n    return {'type': 'go', 'x': state['pos'] + ('secret' in state)}\n")
    loop = InLoop(d, "aim", spec={}, timeouts={"aim": 5, "step": 5})
    m = Match()
    lay = InLoopLayer(Low(), {"aim": aim}, {"A": loop}, {"observation": {"fields": ["pos"]}},
                      raw_allowed=lambda seat, match: not match.live, noop={"type": "noop"}, step_every=2)
    assert lay.parse("A", {"type": "aim", "x": 0.4}, m, {}) == {"type": "aim", "x": 0.4}
    for bad in ({"type": "aim", "x": 3}, {"type": "aim"}):
        try:
            lay.parse("A", bad, m, {})
            raise AssertionError(bad)
        except Refused as e:
            assert e.code == 400
    assert lay.parse("A", {"type": "go", "x": 0.1}, m, {}) == {"type": "go", "x": 0.1}
    m.live = True
    try:
        lay.parse("A", {"type": "go", "x": 0.1}, m, {})
        raise AssertionError("raw command accepted while live")
    except Refused as e:
        assert e.code == 409
    low, info = lay.lower("A", {"type": "aim", "x": 0.4}, None, m)
    assert low == {"type": "go", "x": 0.2} and info["ok"] and info["sha256"] == files_sha(d)
    low, info = lay.lower("A", {"type": "aim", "x": 0.95}, None, m)      # an invalid answer: a no-op, counted
    assert low == {"type": "noop"} and info["skill_failed"] and lay.failures
    assert lay.tick("A", m) == {"type": "go", "x": 0.5}                  # the whitelisted state only (no secret)
    m.k = 1
    assert lay.tick("A", m) is None
    sha0 = files_sha(d)
    (d / "aim.py").write_text("def aim(x, *, state, spec):\n    return {'type': 'go', 'x': -x}\n")
    m.k = 0
    assert lay.lower("A", {"type": "aim", "x": 0.4}, None, m)[0] == {"type": "go", "x": 0.2}   # same unit: old code
    m.u = 1
    assert lay.lower("A", {"type": "aim", "x": 0.4}, None, m)[0] == {"type": "go", "x": -0.4}  # next unit: reloaded
    assert lay.tick("A", m) is None                                     # the new skill has no step
    shas = [c["sha256"] for c in loop.calls]
    assert shas[0] == sha0 and shas[-1] == files_sha(d) != sha0
    sm = loop.summary()
    assert sm["aim"]["n"] == 4 and sm["step"]["n"] == 1 and len(sm["loads"]) == 2
    loop.close()


def test_one_deliverable_with_several_skill_functions():
    """[modes.low.deliverable] functions: one file implements several skills (its stem need not be a skill); every
    listed function must be in implements (which, without [modes.high], are the sport's own skills), in the
    signature and in the time limits; the evaluator asks the deliverable for each function, and a case without a
    `skill` goes to the first. The one-skill form (no functions) is unchanged."""
    import shutil
    import tempfile
    from skilleval import declare
    with tempfile.TemporaryDirectory() as tmp:
        sd = Path(tmp) / "sport"
        shutil.copytree(FIXTURE, sd)
        (sd / "seat").mkdir()
        (sd / "seat" / "toolkit.toml").write_text('[toolkit]\nid = "x"\n')
        low = {"implements": ["hit", "defend"], "toolkit": "seat/toolkit.toml", "evaluator": "evaluator.py",
               "deliverable": {"path": "/app/output/skill/skill.py", "functions": ["hit", "defend"],
                               "signature": "hit(x, *, state, spec) -> cmd; defend(y, *, state, spec) -> cmd",
                               "allowed": "numpy", "time_limits_s": {"load": 30, "hit": 1, "defend": 1}}}
        d = {"modes": {"action_levels": ["high", "low"], "low": low}, "arm": {"body": "x"}}

        def rows_of(dd):
            return {n: ok for n, ok, _ in declare.check("x", dd, sd)}
        r = rows_of(d)
        dl_row = next(n for n in r if n.startswith("[modes.low.deliverable]"))
        assert r["[modes.low] implements skills of [modes.high]"] and r[dl_row], r
        for bad in ({"functions": ["hit", "prepare"]},                       # not implemented
                    {"signature": "hit(x, *, state, spec) -> cmd"},           # defend missing from the signature
                    {"time_limits_s": {"load": 30, "hit": 1}}):               # no time limit for defend
            dd = {**d, "modes": {**d["modes"], "low": {**low, "deliverable": {**low["deliverable"], **bad}}}}
            assert not rows_of(dd)[dl_row], bad
        one = {**low, "implements": ["skill"], "deliverable": {**low["deliverable"], "functions": None,
                                                                 "signature": "skill(x, *, state, spec) -> cmd",
                                                                 "time_limits_s": {"load": 30, "skill": 1}}}
        assert rows_of({**d, "modes": {**d["modes"], "low": one}})[dl_row]       # the one-skill form as before
        toml = (sd / "sport.toml").read_text().replace('path = "/app/output/skill/swing.py"',
                                                       'path = "/app/output/skill/skill.py"\nfunctions = ["swing", "aim"]')
        (sd / "sport.toml").write_text(toml)
        skill = Path(tmp) / "skill"
        skill.mkdir()
        (skill / "skill.py").write_text("def swing(arm, t, *, state, spec):\n    return None\n")
        h = Harness(sd, "skill", skill)
        assert h.functions == ["swing", "aim"] and h.skill == "swing" and h.fn == "skill"
        why = h.deliverable_problem()
        assert why and "aim" in why and "swing" not in why.split("function")[-1], why
        (skill / "skill.py").write_text("def swing(arm, t, *, state, spec):\n    return None\n"
                                        "def aim(x, *, state, spec):\n    return None\n")
        assert h.deliverable_problem() is None


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    bad = 0
    for n, f in tests:
        try:
            f()
            print("ok  ", n)
        except Exception:  # noqa: BLE001
            bad += 1
            print("FAIL", n)
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
