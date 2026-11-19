#!/usr/bin/env python3
"""curling_g1's retest-only level 21 (as badminton_g1 #665): in format match the red team is the practice
player (plugin.RetestMatch: practice_player/ Player, mode strong, its own true state); never a level a seat is offered;
refused in the duel. curling_g1-18: the scripted retest-only levels 11 and 13 (levels 1 and 3 as evaluated before revision 17).
python3 sports/curling_g1/tests/test_retest_level.py"""
from __future__ import annotations

import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import plugin as P  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

DECL = tomllib.loads((HERE / "sport.toml").read_text())


def cfg(seed, fmt="match", level=21):
    seats = ("A",) if fmt == "match" else ("A", "B")
    return MatchConfig(sport="curling_g1", format=fmt, seats=seats, seed=seed, first="A", action_level="low",
                       level=level)


def test_declared_and_never_offered():
    assert P.RETEST_LEVELS == (21, 11, 13)
    for lv in P.RETEST_LEVELS:
        assert lv not in DECL["formats"]["match"]["levels"], lv
        assert lv not in DECL["official"]["levels"], lv
    assert set(P.SCRIPTED_RETEST_LEVELS) <= set(P.RETEST_LEVELS)
    assert "practice_player" in DECL["package"]["private_official"]


def test_the_practice_player_throws_for_red():
    import retest_metrics as RM   # here, not at import: the simulator's sport tree (stage 2) has no retest_metrics.py
    m = P.CurlingMatch(cfg(9101))               # seed 9101: the player has the hammer, so red throws first
    assert isinstance(m.g, P.RetestMatch)
    assert m.hammer1 == 0
    (r,) = m.g.log
    assert (r["team"], r["plan"]) == (1, "practice_player"), r
    assert not (r.get("release") or {}).get("fault"), r
    assert "noise_cancelled" not in r           # the world adds its noise; the practice player cancels its own draw
    assert m.final_fields()["level"] == 21
    assert P.SPORT.spec(m.cfg, "A", m)["match"]["opponent"] == "the practice player (a retest-only level)"
    assert RM.features({"sport_fields": m.final_fields()}, [], "A") == {}   # before the seat's first stone
    assert RM.features({"sport_fields": m.final_fields()}, [], "B") == {   # red's side: one legal stone
        "throws_own": 1, "legal_throws": 1, "falls": 0, "no_fall": True, "ends_n": 0, "scoring_ends": 0}


def test_duel_refuses_it():
    try:
        P.CurlingMatch(cfg(1, fmt="duel"))
    except ValueError:
        return
    raise AssertionError("a duel at level 21 was built")


def test_level_13_is_curling_g1_16s_level_3():
    """Level 13 (curling_g1-18, re-test only): curling_g1-16's level 3 verbatim, played by the scripted team (not the
    practice player); it reads the player's issued spins; the seat is told level 3; refused in the duel."""
    import curling as C
    import curling_opponent as O
    assert O.LEVELS[13] == {"seed": 7404, "guards": True, "deep": True, "cancels_noise": True, "reads_commands": True,
                            "min_reads": 5, "top": 6, "budget": 800, "phi0": 0.3, "w_close": 0.2, "w_guard": 0.8,
                            "w_house": 0.1}
    m = P.CurlingMatch(cfg(9101, level=13))
    assert not isinstance(m.g, P.RetestMatch) and m.g.level == 13 and m.g.L["reads_commands"]
    assert P.SPORT.spec(m.cfg, "A", m)["match"]["opponent_level"] == 3
    g = C.Match(13, 1.0)
    g.L["seed"], g.hammer = 11, 1
    g.player_throw({"type": "throw", "speed": 2.13, "angle": 0.4, "spin": "ccw"})
    assert "player_spins" in g.context()
    try:
        P.CurlingMatch(cfg(1, fmt="duel", level=13))
    except ValueError:
        return
    raise AssertionError("a duel at level 13 was built")


def test_level_11_is_curling_g1_16s_level_1():
    """Level 11 (curling_g1-18, re-test only): curling_g1-16's level 1 verbatim (the situation planner one ply deep),
    played by the scripted team; the seat is told level 1."""
    import curling_opponent as O
    assert O.LEVELS[11] == {"seed": 7202, "guards": True, "lookahead": True, "plies": 1, "top": 3, "reply": "greedy",
                            "phi0": 0.3, "w_close": 0.2, "w_guard": 0.8, "w_house": 0.1}
    m = P.CurlingMatch(cfg(9101, level=11))
    assert not isinstance(m.g, P.RetestMatch) and m.g.level == 11
    assert P.SPORT.spec(m.cfg, "A", m)["match"]["opponent_level"] == 1


def test_official_levels_unchanged():
    assert not isinstance(P.CurlingMatch(cfg(9101, level=3)).g, P.RetestMatch)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
