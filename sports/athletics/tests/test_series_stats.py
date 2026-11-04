#!/usr/bin/env python3
"""athletics' series_stats and feed_fields hooks (the previous-meeting feed of a persistent series; STANDARDS A4-persist,
D1-feed): each race's result from the world's final.json, and the allow-list of sport_fields a seat reads. Standard
library only: python3 sports/athletics/tests/test_series_stats.py (plain test functions: pytest and
tools/ci/sport_test_runner.py)"""
from __future__ import annotations

import importlib.util
from pathlib import Path

_HOOK = Path(__file__).resolve().parents[1] / "series_stats.py"
H = None
if _HOOK.is_file():        # the simulator's copy of the sport has no series_stats.py (tools/sportlib.py NOT_IN_SIM):
    spec = importlib.util.spec_from_file_location("ath_series_stats", _HOOK)   # core/testkit.py t_exploits imports
    H = importlib.util.module_from_spec(spec)                                    # every tests/test_*.py there, and
    spec.loader.exec_module(H)                                                   # calls only the exploit tests

R = {"lane": 4, "status": "finished", "time": 47.8, "reason": None, "progress_m": 110.0, "hurdles_down": 3,
     "reaction_s": 0.16}
SOLO = {"event": "110mh", "action_level": "low", "rounds": ["race 1", "race 2", "race 3"],
        "results": [{"A": R}, {"A": {**R, "status": "dq", "time": None, "reason": "TR17.3.1: left lane 4",
                                     "progress_m": 31.2}}],
        "best_time": {"A": 47.8}, "best_progress_m": {"A": 110.0}, "attempt_times_s": {"A": [47.8, 150.0, 150.0]},
        "mean_time_s": {"A": 115.933333}, "countback_s": {"A": [47.8, 150.0, 150.0]}, "race_wins": None,
        "world_revision": "athletics-7", "owner_switches": {"A": {"legs": 2}}, "forfeit": None}
DUEL = {"event": "100m", "rounds": ["heat", "semi-final", "final"],
        "results": [{"A": {**R, "time": 35.0}, "B": {**R, "lane": 5, "time": 34.6}}],
        "race_wins": {"A": 0, "B": 1}, "best_time": {"A": 35.0, "B": 34.6},
        "owner_switches": {"A": {"legs": 1}, "B": {"legs": 7}}, "secret_internal": 1}


def test_solo_races():
    assert H is not None, f"{_HOOK} missing"
    out = H.series_stats({"you_side": "A", "final": {"sport_fields": SOLO}})
    assert out["races"][0] == {"race": 1, "round": "race 1", "you": R}, out["races"][0]
    assert out["races"][1]["you"]["status"] == "dq"
    assert (out["mean_time_s"], out["best_time"]) == (115.933333, 47.8)
    assert out["attempt_times_s"] == [47.8, 150.0, 150.0]


def test_duel_sides():
    out = H.series_stats({"you_side": "B", "final": {"sport_fields": DUEL}})
    assert out["races"][0]["you"]["time"] == 34.6
    assert out["races"][0]["opponent"]["time"] == 35.0
    assert (out["race_wins"], out["race_wins_opponent"]) == (1, 0)


def test_empty():
    assert H.series_stats({"you_side": "A", "final": {}}) == {"races": []}


def test_feed_fields_allow_list():
    out = H.feed_fields({"you_side": "A", "final": {"sport_fields": DUEL}})
    assert "secret_internal" not in out                      # a field not listed reaches no seat
    assert out["owner_switches"] == {"A": {"legs": 1}}         # the arbiter's record: the seat's own robot only
    assert out["results"] == DUEL["results"]                   # the referee's results: public
    assert H.feed_fields({"you_side": "A", "final": {}}) == {}


if __name__ == "__main__":
    for _n, _f in list(globals().items()):
        if _n.startswith("test_") and callable(_f):
            _f()
            print("ok", _n)
