#!/usr/bin/env python3
"""curling_g1's series hooks (STANDARDS A4-persist, D1-feed): series_stats from the world's final.json (each end from
the seat's side, the faults) and feed_fields (the allow-list: no throw log, no decisions, no ice_kd). Standard library
only: python3 sports/curling_g1/tests/test_series_stats.py"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def hooks():
    """series_stats.py, loaded when a test runs and not at import: stage 2 imports every tests/test_*.py inside the
    simulator container, and series_stats.py is not in it."""
    spec = importlib.util.spec_from_file_location("cu_series_stats", Path(__file__).resolve().parents[1] / "series_stats.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# trimmed from a GPU Opus match against L3 (11-03, seed 1): end 1 scored by you, end 2 blank, end 3 by the opponent
MATCH = {"ends": [{"end": 0, "team": 0, "points": 1, "score": [1, 0],
                   "stones": [[1, 0.5597, 32.5549], [0, 0.4696, 38.5458], [1, -0.1324, 35.1978]]},
                  {"end": 1, "team": -1, "points": 0, "score": [1, 0], "stones": []},
                  {"end": 2, "team": 1, "points": 2, "score": [1, 2],
                   "stones": [[1, 0.1, 38.4], [1, -0.5, 38.9], [0, 1.9, 38.4]]}],
         "n_ends_played": 3, "throws": 30, "tiebreak": None, "level": 3, "points_for": 1, "points_against": 2,
         "hammer_end_1": "opponent", "stone_share": 0.333333, "delivery_faults": {"you": 0, "opponent": 1},
         "log": [{"end": 0, "k": 0, "team": 1, "plan": "guard", "noise": [0.01, 0.1]}],
         "decisions": [{"type": "throw", "cmd": {"type": "deliver"}}], "ice_kd": 1.06}
DUEL = {"ends": [{"end": 0, "team": 1, "points": 1, "score": [0, 1], "stones": [[1, 0.0, 38.4]]}],
        "n_ends_played": 1, "throws": 10, "tiebreak": None, "n_shots": 10, "first_player": "A",
        "threw_first_in_end_1": 0, "stone_share": {"A": 0.0, "B": 1.0}, "delivery_faults": {"A": 2, "B": 0},
        "log": [], "decisions": [], "ice_kd": 0.9}


def test_match_ends_from_the_seat():
    out = hooks().series_stats({"you": "A", "you_side": "A", "final": {"sport_fields": MATCH}})
    assert out["ends"] == [
        {"end": 1, "scored": "you", "points": 1, "score_you_opp": [1, 0], "in_house_you_opp": [1, 0]},
        {"end": 2, "scored": None, "points": 0, "score_you_opp": [1, 0], "in_house_you_opp": [0, 0]},
        {"end": 3, "scored": "opponent", "points": 2, "score_you_opp": [1, 2], "in_house_you_opp": [1, 2]}], out
    assert (out["n_ends_played"], out["delivery_faults_you_opp"], out["hammer_end_1"]) == (3, [0, 1], "opponent")


def test_duel_seat_b():
    out = hooks().series_stats({"you": "B", "you_side": "B", "final": {"sport_fields": DUEL}})
    assert out["ends"] == [{"end": 1, "scored": "you", "points": 1, "score_you_opp": [1, 0],
                            "in_house_you_opp": [1, 0]}], out
    assert out["delivery_faults_you_opp"] == [0, 2]


def test_feed_fields_allow_list():
    for sf in (MATCH, DUEL):
        out = hooks().feed_fields({"you": "A", "final": {"sport_fields": sf}})
        assert not {"log", "decisions", "ice_kd"} & set(out), sorted(out)
        assert out["ends"] == sf["ends"]
    assert hooks().PUBLIC_EVENTS == frozenset()


def test_empty():
    assert hooks().series_stats({"you": "A", "final": {}}) == {"ends": []}
    assert hooks().feed_fields({"you": "A", "final": {}}) == {}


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
