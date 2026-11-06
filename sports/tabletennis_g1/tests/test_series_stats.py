#!/usr/bin/env python3
"""tabletennis_g1's series_stats / feed_fields hooks (the previous-match feed of a persistent series: A4-persist,
D1-feed): the statistics from final.json and the allow-list of sport_fields. Standard library only:
python3 -m pytest sports/tabletennis_g1/tests/test_series_stats.py"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "series_stats.py"
H = None
if _PATH.exists():          # the sim tree (tools/check stage 2 loads every tests/test_*.py there) has no series_stats.py
    spec = importlib.util.spec_from_file_location("tt_g1_series_stats", _PATH)
    H = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(H)


def _absent() -> bool:
    if H is None:
        print("  (series_stats.py is not in this tree: skipped)")
    return H is None


def robot(falls=0, reflexes=0):
    return {"fallen": False, "falls": falls, "reflexes": reflexes, "selfcol_events": 0,
            "saturation": {"range": {"waist_pitch_joint": 9}}, "walker_usage": {"steps": 10}}


SF_MATCH = {
    "score": {"A": 11, "opponent": 7}, "hits": 61, "first_server": "A", "robots_built": ["A", "B"],
    "delay_faults": {"A": 0, "opponent": 0}, "disqualified": None, "level": 2, "seed": 1234, "won": True,
    "opponent": "platform seat", "opponent_decisions": [{"k": 10, "aim": [0.4, 0.8]}],
    "opponent_timing": {"plan_p99_ms": 40},
    "rejected_acts": {"A": 2, "opponent": 0},
    "robots": {"A": robot(1, 0), "opponent": robot(0, 2)},
    "points": [{"point": 1, "winner": "A", "loser": "B", "how": "B missed the ball", "score": {"A": 1, "B": 0},
                "hits": 3, "step": 300, "server": "A", "receiver": "B", "let": False, "net_touches": 0,
                "robots": {"A": robot(), "B": robot()}},
               {"point": 2, "winner": None, "loser": None, "how": "let: net", "score": {"A": 1, "B": 0},
                "hits": 1, "step": 420, "server": "A", "receiver": "B", "let": True, "net_touches": 1},
               {"point": 3, "winner": "B", "loser": "A", "how": "A's shot went out", "score": {"A": 1, "B": 1},
                "hits": 4, "step": 700, "server": "B", "receiver": "A", "let": False, "net_touches": 0}],
    "serves": [{"point": 0, "server": "A", "toss": {"pos": [0.1, -1.5, 0.3], "height": 0.3, "vz": 2.4, "k": 90},
                "verdict": "good", "why": "", "code": None, "strike": {"k": 140, "v": 2.1}, "net": False},
               {"point": 2, "server": "B", "toss": {"pos": [0.0, 1.5, 0.3], "height": 0.2, "vz": 2.0, "k": 500},
                "verdict": "good", "why": "", "code": None, "strike": {"k": 540, "v": 3.0}, "net": False}],
    "physics_steps": 7000,
}


def test_series_stats_match():
    if _absent():
        return
    out = H.series_stats({"you_side": "A", "final": {"sport_fields": SF_MATCH}})
    assert [p["won_by"] for p in out["points"]] == ["you", None, "opponent"]
    assert out["points_won"] == {"you_on_own_serve": 1, "opponent_on_own_serve": 1}
    assert out["serves"] == {"you": {"good": 1}, "opponent": {"good": 1}}
    assert out["your_robot"] == {"falls": 1, "reflexes": 0, "selfcol_events": 0}
    json.dumps(out)


def test_feed_fields_match_hides_the_opponents_internals():
    if _absent():
        return
    ff = H.feed_fields({"you_side": "A", "final": {"sport_fields": SF_MATCH}})
    for k in ("seed", "opponent", "opponent_decisions", "opponent_timing", "physics_steps"):
        assert k not in ff
    assert ff["score"] == {"A": 11, "opponent": 7}
    assert ff["rejected_acts"] == {"A": 2}
    assert ff["robots"]["opponent"] == {"fallen": False, "falls": 0, "reflexes": 2}
    assert "saturation" in ff["robots"]["A"]
    assert "robots" not in ff["points"][0]
    mine, theirs = ff["serves"]
    assert "toss" in mine
    assert set(theirs) == {"point", "server", "verdict", "code", "why", "net"}


def test_feed_fields_duel_seat_b():
    if _absent():
        return
    sf = dict(SF_MATCH, score={"A": 7, "B": 11}, rejected_acts={"A": 2, "B": 5},
              robots={"A": robot(1, 0), "B": robot(0, 2)}, delay_faults={"A": 0, "B": 0})
    for k in ("level", "seed", "won", "opponent", "opponent_decisions", "opponent_timing"):
        sf.pop(k)
    ff = H.feed_fields({"you_side": "B", "final": {"sport_fields": sf}})
    assert ff["rejected_acts"] == {"B": 5}
    assert ff["robots"]["A"] == {"fallen": False, "falls": 1, "reflexes": 0}
    assert "toss" in ff["serves"][1]
    assert "toss" not in ff["serves"][0]
    st = H.series_stats({"you_side": "B", "final": {"sport_fields": sf}})
    assert [p["won_by"] for p in st["points"]] == ["opponent", None, "you"]


def test_empty():
    if _absent():
        return
    assert H.series_stats({"you_side": "A", "final": {}})["points"] == []
    assert H.feed_fields({"you_side": "A", "final": {}}) == {}


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("ok")
