#!/usr/bin/env python3
"""javelin's series hooks (the previous-match feed of a persistent series, A4 / D1): the seat's final from the world's
final.json, and the allow-list of sport fields it may see. Standard library only:
python3 sports/javelin/tests/test_series_stats.py"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REL = {"t": 1.47, "pos": [-1.5, -0.4, 1.4], "speed": 9.5, "angle": 33.9, "heading": -1.0, "attitude": 30.0}
SF = {"bibs": {"A": 1},
      "standings": [{"rank": 1, "bib": 1, "marks": [None, 10.09], "best": 10.09}],
      "trials": [{"round": 1, "bib": 1, "mark": None, "foul": "not along its axis", "release": REL},
                 {"round": 2, "bib": 1, "mark": 10.09, "foul": None, "release": REL, "landing": [10.1, 0.2],
                  "part": "tip", "flight_s": 1.2, "self_collision": {"robot": {"events": 2}}}],
      "winds": [[-1.76, 1.52], [0.13, -0.6]],
      "release_jitter_s": {"1": [0.0008, -0.002]},
      "reference_m": 14.3,
      "self_collision": {"A": {"robot": {"events": 0}}}, "power": {"A": {"peak_10ms_kw": 2.6, "over_cap": 0}}}
CTX = {"you": "A", "you_side": "A", "final": {"sport_fields": SF, "state_sha": "abc"}}


def hooks():
    """series_stats.py, loaded when a test runs and not at import: stage 2 imports every tests/test_*.py inside the
    simulator container, and series_stats.py is not in it."""
    spec = importlib.util.spec_from_file_location("jv_series_stats", Path(__file__).resolve().parents[1] / "series_stats.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_series_stats_is_the_seats_own_final():
    out = hooks().series_stats(CTX)
    assert (out["best"], out["marks"], out["reference_m"]) == (10.09, [None, 10.09], 14.3)
    assert [t["round"] for t in out["trials"]] == [1, 2]
    assert "self_collision" not in json.dumps(out["trials"])
    assert not {"rank", "athletes", "winner_best", "field_level", "bib"} & set(out)       # no place: the seat is alone
    json.dumps(out)


def test_series_stats_without_a_valid_mark():
    sf = {"trials": [{"round": 1, "mark": None, "foul": "fell"}]}
    assert hooks().series_stats({"you": "A", "final": {"sport_fields": sf}})["best"] == 0.0


def test_feed_fields_allow_list():
    out = hooks().feed_fields(CTX)
    assert set(out) == {"winds", "reference_m", "trials", "release_jitter_s", "power", "self_collision"}
    assert out["release_jitter_s"] == [0.0008, -0.002]
    assert len(out["trials"]) == 2
    assert "state_sha" not in json.dumps(out) and "standings" not in out


def test_empty():
    h = hooks()
    assert h.series_stats({"you": "A", "final": {}}) == {"trials": []}
    assert h.feed_fields({"you": "A", "final": {}}) == {}
    assert h.PUBLIC_EVENTS == {"trial"}


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
