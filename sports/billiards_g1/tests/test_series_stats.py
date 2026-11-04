#!/usr/bin/env python3
"""billiards_g1's series hooks (STANDARDS A4-persist, D1-feed): the per-player statistics of a rack and the part of
final.json sport_fields a seat sees. Standard library only: python3 sports/billiards_g1/tests/test_series_stats.py"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("bg_series_stats", Path(__file__).resolve().parents[1] / "series_stats.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

STROKE = {"bridge": "rest", "stance": [0.3, -0.7, 1.28], "contact": True, "V0": 0.95, "phi": 90.0, "a": -0.07, "b": 0.04}


def shot(k, player, **kw):
    x = {"k": k, "player": player, "break": k == 0, "requested": {"type": "stroke", "bridge": "rest",
         "plan": {"rows": 692, "sha256": "f6cd9d3dfd4c49d7"}}, "stroke": dict(STROKE), "cue_placed_at": None,
         "first_hit": "3", "potted": [], "pockets": {}, "cue_ball_pocketed": False, "off_table": [], "foul": None,
         "eight_respotted": False, "call": "3:rc", "call_made": False, "group_assigned": None, "keeps_turn": False,
         "object_balls_to_cushion": 1, "game_over": False, "result": None}
    x.update(kw)
    return x


SF = {"result": "8 potted legally in the called pocket", "game_over": True, "breaker": "A", "level": 3,
      "your_group": "stripes", "opponent_group": "solids", "your_balls_left": 1, "opponent_balls_left": 0,
      "our_shots": 3, "opponent_shots": 2, "our_pots": 1, "our_fouls": 1, "physics_retries": 0, "physics_voids": 1,
      "shots": [shot(0, 0, call=None, foul="illegal break: no ball potted"),
                shot(1, 1, potted=["2"], pockets={"2": "lb"}, call_made=True, keeps_turn=True, call="2:lb"),
                shot(2, 1, potted=[], call="safety"),
                shot(3, 0, potted=["12"], pockets={"12": "rt"}, call_made=True, call="12:rt"),
                shot(4, 0, cue_ball_pocketed=True, foul="cue ball potted"),
                shot(5, 0, void=True)],
      "decisions": [{"type": "stroke", "player": 0, "plan": {"rows": 692}}, {"type": "shoot", "player": 1, "aim_deg": 6.4}]}
CTX = {"you_side": "A", "header": {"seats": ["A"]}, "final": {"sport_fields": SF}}


def test_series_stats():
    out = H.series_stats(CTX)
    assert out["you"] == {"shots": 3, "potted": 1, "fouls": {"illegal break": 1, "cue ball potted": 1},
                          "calls_made": 1, "safeties": 0, "scratches": 1}, out["you"]
    assert out["opponent"] == {"shots": 2, "potted": 1, "fouls": {}, "calls_made": 1, "safeties": 1,
                               "scratches": 0}, out["opponent"]
    assert out["result"] == SF["result"]
    json.dumps(out)


def test_feed_hides_the_opponents_commands_and_measurements():
    out = H.feed_fields(CTX)
    assert out["your_balls_left"] == 1
    mine = [x for x in out["shots"] if x["player"] == 0]
    theirs = [x for x in out["shots"] if x["player"] == 1]
    assert mine and all("stroke" in x and "requested" in x for x in mine)
    assert theirs
    for x in theirs:
        assert not ({"stroke", "requested"} & set(x)), x
        assert {"call", "potted", "foul", "first_hit"} <= set(x), x
    assert out["decisions_yours"] == [SF["decisions"][0]]
    assert "decisions" not in out


def test_duel_seat_b():
    sf = {"shots": [shot(0, 0), shot(1, 1)], "balls_left": {"A": 7, "B": 6}, "n_shots": 2}
    ctx = {"you_side": "B", "header": {"seats": ["A", "B"]}, "final": {"sport_fields": sf}}
    out = H.feed_fields(ctx)
    assert "stroke" in out["shots"][1] and "stroke" not in out["shots"][0]
    assert out["balls_left"] == {"A": 7, "B": 6}
    assert H.series_stats(ctx)["you"]["shots"] == 1


def test_empty():
    assert H.feed_fields({"you_side": "A", "final": {}}) == {}
    assert H.series_stats({"you_side": "A", "final": {}})["you"]["shots"] == 0


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("ok  ", name)
