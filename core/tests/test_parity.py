"""Platform parity (core 0.4.7, core/parity.py): a platform side plays under the seat's timing and information.

  - PlatformLink: commands decided at k take effect at k + L in order (core 0.5.0: no D); sense() returns the
    snapshot the seat's channel delivers (k - latency); the report measures both; clear() drops the queued ones
  - ActionQueue: a platform command is held until its receipt + L (core 0.5.0: e = r + L, as a seat's act; the
    core's timing fields are stripped before Match.apply); its program latency = effect - decided_step; one without
    decided_step is applied at once and counted untimed
  - compare / undeclared: an advantage needs a sport.toml [[asymmetry]] declaration, a handicap is reported only,
    an unmeasured side fails
  - with_timing: the Host's numbers in MatchConfig.timing (only for a match with a platform side), read back by
    seat_timing; problems() checks the declarations
Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_parity.py
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core import parity  # noqa: E402
from core.acts import ActionQueue  # noqa: E402
from core.sport import MatchConfig  # noqa: E402


def test_link_delays_commands_and_views():
    t = parity.SeatTiming(plan=3, camera=4)
    link = parity.PlatformLink(t, "P")
    got = {}
    for k in range(20):
        v = link.sense("camera", k, {"k": k})
        s = link.sense("state", k, {"k": k})
        assert s["k"] == k
        assert (v is None) == (k < 4) and (v is None or v["k"] == k - 4), (k, v)
        if k % 5 == 0:
            link.submit(k, [{"cmd": k}])
        for c in link.due(k):
            got[c["cmd"]] = k
    assert got == {0: 3, 5: 8, 10: 13, 15: 18}, got
    rep = link.report()
    assert rep["action_delay_steps"] == {"min": 3, "p50": 3, "p90": 3, "max": 3, "n": 4}, rep
    assert rep["observation_age_steps"]["camera"]["min"] == 4 and rep["observation_age_steps"]["state"]["max"] == 0
    link.submit(30, [{"x": 1}, {"x": 2}])
    assert link.clear() == 2 and link.report()["dropped"] == 2


class _M:
    def __init__(self, cmds):
        self.k, self.dt, self.cmds = 0, 0.01, cmds

    def unit(self):
        return 0

    def platform_commands(self, k, wait=True):
        return self.cmds.pop(k, [])


class _Layer:
    delay_steps = 0


def test_queue_holds_platform_commands_until_their_effect_step():
    """core 0.5.0 (Chi 10-29): a platform command received at r takes effect at r + L, whatever its decision step;
    its program latency is effect - decision."""
    applied = []
    m = _M({0: [("P", {"type": "a", "decided_step": 0, "info_steps": {"camera": -2}})],
            1: [("P", {"type": "untimed"})], 4: [("P", {"type": "b", "decided_step": 2})]})
    q = ActionQueue(_Layer(), plan=3, apply=lambda s, low, item, when: applied.append((m.k, s, low)) or {},
                    seats=lambda: [])
    for k in range(9):
        m.k = k
        q.apply_due(m)
    assert applied == [(1, "P", {"type": "untimed"}), (3, "P", {"type": "a"}), (7, "P", {"type": "b"})], applied
    rep = q.parity_report()["P"]
    assert rep["commands"] == 3 and rep["untimed"] == 1, rep
    assert rep["action_delay_steps"]["min"] == 3 and rep["action_delay_steps"]["max"] == 5, rep   # b: 2 -> 4 + 3
    assert rep["observation_age_steps"]["camera"]["min"] == 2, rep
    m.cmds = {9: [("P", {"type": "c", "decided_step": 8})]}
    m.k = 9
    q.apply_due(m)
    q.drop_all("unit_over")
    assert q.parity_report()["P"]["dropped"] == 1


def test_platform_program_latency_at_l0():
    """core 0.5.0 (Chi 10-29): at L = 0 a platform command takes effect at the boundary where it is handed over,
    however long its planner took (its program latency, effect - decision, p50 / p90 measured), never stamped late;
    the core's timing fields never reach Match.apply."""
    applied, plat = [], []
    m = _M({1: [("P", {"type": "a", "decided_step": 0})], 5: [("P", {"type": "b", "decided_step": 2})],
            9: [("P", {"type": "c", "decided_step": 4})]})
    q = ActionQueue(_Layer(), apply=lambda s, low, item, when: applied.append((m.k, low)) or {}, seats=lambda: [],
                    platform_wait=False, on_platform=lambda side, low, info: plat.append(low))
    for k in range(10):
        m.k = k
        q.apply_due(m)
    assert applied == [(1, {"type": "a"}), (5, {"type": "b"}), (9, {"type": "c"})], applied
    assert all("late_steps" not in x for x in plat), plat
    assert q.parity_report()["P"]["action_delay_steps"] == {"min": 1, "p50": 3, "p90": 5, "max": 5, "n": 3}


def test_compare_needs_a_declaration_for_an_advantage():
    t = parity.SeatTiming(plan=2, camera=10)
    fast = {"commands": 5, "decisions": 5, "untimed": 0, "action_delay_steps": {"min": 0, "p50": 0, "max": 0},
            "observation_age_steps": {"camera": {"min": 5, "p50": 5, "max": 5}, "truth": {"min": 0, "p50": 0,
                                                                                         "max": 0}}}
    d = parity.compare(fast, t, [])
    kinds = sorted((x["what"], x.get("channel"), x["direction"]) for x in d)
    assert kinds == [("action_delay", None, "advantage"), ("observation", "camera", "advantage"),
                     ("observation", "truth", "advantage")], kinds
    assert len(parity.undeclared(d)) == 3
    dec = [{"id": "X1", "what": "observation", "channel": "truth", "text": "reads the true course: declared"}]
    assert len(parity.undeclared(parity.compare(fast, t, dec))) == 2
    slow = {"commands": 5, "decisions": 5, "untimed": 0, "action_delay_steps": {"min": 2, "p50": 4, "max": 9},
            "observation_age_steps": {"camera": {"min": 10, "p50": 30, "max": 40}}}
    d = parity.compare(slow, t, [])
    assert {x["direction"] for x in d} == {"handicap", "program_latency"} and not parity.undeclared(d), d
    assert [x["direction"] for x in d if x["what"] == "action_delay"] == ["program_latency"], d
    assert parity.undeclared(parity.compare(None, t, []))[0]["what"] == "unmeasured"


def test_timing_in_the_config_and_the_declarations():
    decl = {"timing": {"layer_delay_steps": {"skill": 5, "joint": 0}},
            "observation": {"latency_steps": 2}, "tracks": {"athlete": "high", "engineer": "low"},
            "asymmetry": [{"id": "A1", "what": "observation", "channel": "truth", "levels": [2, 3],
                           "formats": ["match"], "text": "level 2 and 3 know the true course"}]}
    cfg = MatchConfig(sport="x", format="match", seats=("A",), seed=1, level=2, action_level="high")
    c2 = parity.with_timing(cfg, decl)
    assert "reaction_delay_steps" not in c2.timing and c2.timing["layer_delay_steps"] == 5, c2.timing
    assert MatchConfig.from_json(c2.to_json()).timing == c2.timing
    assert parity.seat_timing(c2).lead() == 5 and parity.seat_timing(c2).latency("camera") == 2
    # an episode header recorded before core 0.5.0 keeps its D + L for the replay; a declaration naming D is refused
    old = {"reaction_delay_steps": 3, "layer_delay_steps": 5, "camera_latency_steps": 2, "protocol": "realtime"}
    assert parity.SeatTiming.from_json(old).lead() == 8
    try:
        parity.with_timing(cfg, {**decl, "timing": {"reaction_delay_steps": 3}})
        raise AssertionError("a declared reaction delay was accepted")
    except ValueError as exc:
        assert "reaction_delay_steps" in str(exc), exc
    duel = MatchConfig(sport="x", format="duel", seats=("A", "B"), seed=1)
    assert parity.with_timing(duel, decl).timing is None and "timing" not in duel.to_json()
    assert parity.track_of(c2, decl) == "athlete"
    assert [a["id"] for a in parity.declared_for(decl, "match", 2, "athlete")] == ["A1"]
    assert parity.declared_for(decl, "match", 1, "athlete") == []
    assert parity.problems(decl) == []
    assert parity.problems({"asymmetry": [{"id": "B", "what": "speed", "text": "x"}]})
    assert parity.seat_timing(cfg, decl, "turn").lead() == 0


def test_action_timing_is_never_declarable():
    """Information may be a declared difficulty lever; action timing never: stage 1 rejects what = action_delay and no
    declaration covers a side that acts sooner than the seat (it fails in every gate mode)."""
    bad = {"asymmetry": [{"id": "X", "what": "action_delay", "text": "the opponent acts at once, a design choice"}]}
    msg = parity.problems(bad)
    assert msg and "not declarable" in msg[0], msg
    t = parity.SeatTiming(plan=2)
    fast = {"commands": 5, "decisions": 5, "untimed": 0, "action_delay_steps": {"min": 0, "p50": 0, "max": 0},
            "observation_age_steps": {"truth": {"min": 0, "p50": 0, "max": 0}}}
    dec = bad["asymmetry"] + [{"id": "T", "what": "observation", "channel": "truth", "text": "reads the true course"}]
    d = parity.compare(fast, t, dec)
    und = parity.undeclared(d)
    assert [x["what"] for x in und] == ["action_delay"], und          # the truth is declared, the timing never
    assert parity.timing_violations(d) and parity.timing_violations(d)[0]["declared"] is None
    untimed = dict(fast, untimed=3, action_delay_steps=None)
    assert any(x["what"] == "action_delay" and x["direction"] == "unmeasured" for x in
               parity.undeclared(parity.compare(untimed, t, dec)))
    ok = dict(fast, action_delay_steps={"min": 2, "p50": 2, "max": 4})
    assert not parity.timing_violations(parity.compare(ok, t, dec)) and not parity.undeclared(parity.compare(ok, t, dec))


def test_gate_mode():
    import datetime
    assert parity.gate_mode(datetime.date(2026, 10, 31), "warn_until 2026-11-01") == "warn"
    assert parity.gate_mode(datetime.date(2026, 11, 1), "warn_until 2026-11-01") == "fail"
    assert parity.gate_mode(gate="fail") == "fail" and parity.gate_mode(gate="warn") == "warn"
    assert parity.gate_mode() in ("warn", "fail")                       # the repository's GATE is well formed
    assert parity.GATE == "warn" and parity.gate_mode(datetime.date(2027, 1, 1)) == "warn"   # Chi 11-01: no date
    try:
        parity.gate_mode(gate="sometimes")
        raise AssertionError("a bad GATE must raise")
    except ValueError:
        pass


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    ok = 0
    for f in tests:
        t = time.time()
        try:
            f()
            ok += 1
            print(f"ok   {f.__name__} ({time.time() - t:.1f} s)")
        except Exception:  # noqa: BLE001
            print(f"FAIL {f.__name__}\n{traceback.format_exc()}")
    print(f"{ok}/{len(tests)} passed")
    return 0 if ok == len(tests) else 1


if __name__ == "__main__":
    sys.exit(main())
