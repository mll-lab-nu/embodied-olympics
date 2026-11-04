"""racing_full's practice world of formats time_trial and passing (card audit 11-04, B13; sport.toml [devworld]): the
practice_config / practice_seats hooks, the practice world's cars and observations against the match's, the practice
racer's declared truth on its own car only, and the practice racer (practice_player/racer.py) driving car B through a
new unit. Run alone (in the sport's image): python3 tools/ci/sport_test_runner.py sports/racing_full/tests/test_practice.py."""

import sys
from pathlib import Path

from core.episode import load_plugin
from core.sport import FINISHED, UNIT_OVER, MatchConfig, Refused

HERE = Path(__file__).resolve().parents[1]
SPORT = load_plugin(str(HERE / "plugin.py"))
sys.path.insert(0, str(HERE / "practice_player"))
import racer  # noqa: E402  (the practice player's own module, never the seat's)


def raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    raise AssertionError(f"{fn.__name__}{args} did not raise {exc.__name__}")


def cfg(fmt, seed=1, level=1):
    return MatchConfig(sport="racing_full", format=fmt, seats=("A",), seed=seed, first="A", level=level, action_level="low")


def test_practice_config_and_seats():
    for fmt in ("time_trial", "passing"):
        c_none = SPORT.practice_config(cfg(fmt), "A", "none", 3, None)
        assert c_none.seats == ("A",) and c_none.seed == 1_000_003 and c_none.level is None
        assert SPORT.practice_seats(c_none, "A") == ("A",)
        c_pp = SPORT.practice_config(cfg(fmt), "A", "practice_player", 3, {})
        assert c_pp.seats == ("A", "B") and SPORT.practice_seats(c_pp, "A") == ("A",)
        c_self = SPORT.practice_config(cfg(fmt), "A", "self", 3, None)
        assert SPORT.practice_seats(c_self, "A") == ("A", "B")
        for bad in ("L4", "L1", "reference"):           # the official defender's levels are never offered
            raises(Refused, SPORT.practice_config, cfg(fmt), "A", bad, 3, None)
        raises(Refused, SPORT.practice_config, cfg(fmt), "A", "none", 3, {"level": 4})
    raises(ValueError, SPORT.build, MatchConfig(sport="racing_full", format="passing", seats=("A", "B"), seed=1,
                                                first="A", level=1, action_level="low"))   # a match keeps its one seat


def test_practice_worlds_have_the_match_shape():
    """The practising seat's observation has the match's keys in every practice world; the practice racer's car alone
    gets truth_world and draws no camera; opponent none takes car B off the course."""
    layer = SPORT.action_layer("low")
    for fmt in ("time_trial", "passing"):
        mm = SPORT.build(cfg(fmt))
        keys = set(mm.observe("A"))
        assert "truth_world" not in keys
        for opp in ("none", "practice_player", "self"):
            cp = SPORT.practice_config(cfg(fmt), "A", opp, 2, None)
            m = SPORT.build(cp)
            assert set(m.w.cars) == set(cp.seats)
            assert set(m.observe("A")) == keys, (fmt, opp)
            assert len(m.cameras("A")) == 1
            spec = SPORT.spec(cp, "A", m)
            assert ("defender" in spec) == (fmt == "passing") and spec["config"]["level"] is None
            if opp == "none":
                assert m.platform_seats() == [] and m.w.defender is None
                continue
            ob = m.observe("B")
            if opp == "practice_player":
                assert ob["truth_world"]["cars"][0]["seat"] == "A" and m.cameras("B") == []
            else:
                assert set(ob) == keys and len(m.cameras("B")) == 1
            m.apply("B", layer.parse("B", {"type": "drive", "throttle": 0.5, "brake": 0, "steer": 0, "gear": 1}, m, None))
            assert m.w.commands["B"]["throttle"] == 0.5 and m.w.commands["A"]["brake"] == 1.0


def test_practice_racer_drives_car_b_through_a_new_unit():
    """Passing practice against the practice racer with your car standing: attempt 1 ends (stopped 10 s), the review
    is answered, and the practice racer drives car B from the grid again in attempt 2 (its tracking restarts)."""
    cp = SPORT.practice_config(cfg("passing", seed=4), "A", "practice_player", 4, None)
    m = SPORT.build(cp)
    layer = SPORT.action_layer("low")
    rc = racer.Racer(SPORT.spec(cp, "B", m), "B", 4)
    seen_units, prog_at_end = set(), {}
    for _ in range(4000):
        ph = m.phase()
        if ph.state == FINISHED:
            break
        if ph.state == UNIT_OVER:
            prog_at_end[m.w.unit] = m.w.st["B"]["prog"]
            assert rc.act({"state": m.observe("B"), "observation": {}}) is None    # nothing while frozen
            m.resume()
            continue
        ob = m.observe("B")
        seen_units.add(ob["unit"])
        cmd = rc.act({"state": ob, "observation": {}})
        if cmd:
            m.apply("B", layer.parse("B", cmd, m, None))
        m.step()
    prog_at_end[m.w.unit] = m.w.st["B"]["prog"]
    assert seen_units == {1, 2}
    assert [r["why"] for r in m.w.results] == ["stopped", "stopped"]
    for u in (1, 2):                                   # about 10 s at racing speed each time, never off the road
        assert prog_at_end[u] > 300.0, prog_at_end
    assert not m.w.st["B"]["dnf"] and m.w.st["B"]["limits"] == 0
