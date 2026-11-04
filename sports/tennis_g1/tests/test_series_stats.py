"""tennis_g1's series_stats hook (the previous-match feed of a persistent series, STANDARDS A4-persist / D1-feed):
the sport's statistics from final.json's tables seen from the seat's side (no replay), and feed_fields' allow-list
(the referee's public facts and the seat's own entries; never the other side's internals or the seed). Module-level
tests (pytest or tools/ci/sport_test_runner.py); the last two build a real match (the sport's image)."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
spec = importlib.util.spec_from_file_location("tennis_g1_series_stats", SPORT / "series_stats.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

ROBOT = {"fallen": False, "reflex": None, "reflex_until": None, "reflexes": 2, "falls": 1, "selfcol_events": 3,
         "walker": False, "hits": 4}


def _point(n, winner, server, how, hits, score, half="right"):
    return {"point": n, "winner": winner, "loser": None if winner is None else {"A": "B", "B": "A"}[winner],
            "how": how, "score": score, "hits": hits, "step": 100 * n, "k0": 100 * (n - 1), "server": server,
            "half": half, "let": winner is None, "net_touches": 0, "robots": {"A": dict(ROBOT), "B": dict(ROBOT)}}


def _final(other="B"):
    """A duel's (other = "B") or a match's (other = "opponent") sport fields: A serves point 1 (an unreturned serve),
    B points 2-3 (a double fault, then a let and a rally that A's shot ends out)."""
    pts = [_point(1, "A", "A", "B did not return the ball", 1, {"A": 1, "B": 0}),
           _point(2, "A", "B", "double fault: serve_fault:out: the service landed outside the service court", 0,
                  {"A": 2, "B": 0}, "left"),
           _point(3, None, "B", "let: the point lasted 88 s of game time (D9)", 3, {"A": 2, "B": 0}),
           _point(4, "B", "B", "A's shot landed out at (3.10, -2.00) of B's frame (Rule 24 c)", 5, {"A": 2, "B": 1})]
    toss = {"pos": [0.1, -5.9, 1.2], "height": 0.0, "vz": 0.0, "k": 7}
    serves = [{"point": 1, "server": "A", "half": "right", "serve_no": 1, "toss": dict(toss), "verdict": "good",
               "bounce": [1.0, 2.0], "speed": 11.5},
              {"point": 2, "server": "B", "half": "left", "serve_no": 1, "toss": dict(toss), "verdict": "fault",
               "code": "out", "why": "B SECRET the service landed outside", "bounce": [3.0, 1.0]},
              {"point": 2, "server": "B", "half": "left", "serve_no": 2, "toss": dict(toss), "verdict": "fault",
               "code": "out", "why": "B SECRET again"},
              {"point": 3, "server": "B", "half": "right", "serve_no": 1, "toss": dict(toss), "verdict": "let",
               "why": "the service touched the net and landed in (Rule 22 a)"},
              {"point": 3, "server": "B", "half": "right", "serve_no": 1, "toss": dict(toss), "verdict": "good",
               "bounce": [-1.0, 2.5], "speed": 9.25}]
    return {"score": {"A": 2, other: 1}, "points": pts, "hits": 9, "first_server": "A", "serves": serves,
            "decided_by": None, "level_end": None, "venue": {"id": "red_g1"}, "game_time_s": 77.0,
            "delay_faults": {"A": 0, other: 1}, "disqualified": None,
            "rejected_acts": {"A": 5, other: 7}, "max_racket_speed_at_hit": {"A": 6.5, other: 9.75},
            "robots": {"A": dict(ROBOT, saturation={"q": 1}, walker_usage=0.0), other: dict(ROBOT, falls=2)},
            "physics_steps": 77000, "new_internal_key": {"B": "SECRET"}}


def test_series_stats_seen_from_each_side():
    sf = _final()
    a = H.series_stats({"you_side": "A", "you": "A", "final": {"sport_fields": sf}})
    b = H.series_stats({"you_side": "B", "you": "B", "final": {"sport_fields": sf}})
    assert a["score"] == {"you": 2, "opponent": 1} and b["score"] == {"you": 1, "opponent": 2}
    assert [r["won_by"] for r in a["points"]] == ["you", "you", None, "opponent"]
    assert [r["won_by"] for r in b["points"]] == ["opponent", "opponent", None, "you"]
    assert [r["how"] for r in a["points"]] == ["not_returned", "double_fault", "let", "out"]
    assert a["points_played"] == 4 and a["points_replayed"] == 1
    pa, pb = a["per_side"]["you"], a["per_side"]["opponent"]
    assert (pa["service_points"], pa["points_won_on_serve"], pa["unreturned_serves"]) == (1, 1, 1)
    assert (pb["service_points"], pb["points_won_on_serve"], pb["points_replayed_on_serve"]) == (2, 1, 1)
    assert pa["points_won_on_return"] == 1 and pb["double_faults"] == 1 and pa["double_faults"] == 0
    assert (pb["first_serves"], pb["first_serves_in"], pb["second_serves"], pb["fault_out"], pb["serve_lets"]) == \
        (2, 1, 1, 2, 1)
    assert (pa["first_serves"], pa["first_serves_in"]) == (1, 1)
    assert pa["falls"] == 1 and pb["falls"] == 2 and pb["undue_delay_faults"] == 1
    assert a["points_lost_by"]["opponent"] == {"double_fault": 1, "not_returned": 1}
    assert a["points_lost_by"]["you"] == {"out": 1}
    assert a["rally_hits"] == {"mean": 2.0, "max": 5, "counts": {0: 1, 1: 1, 5: 1}}
    assert a["yours"]["max_racket_speed_at_hit"] == 6.5 and a["yours"]["rejected_acts"] == 5
    assert b["yours"]["max_racket_speed_at_hit"] == 9.75 and b["yours"]["rejected_acts"] == 7
    assert b["per_side"]["you"]["service_points"] == 2
    json.dumps(a)


def test_series_stats_names_nothing_of_the_other_side_beyond_the_public():
    """The statistics of side A hold the other side's public counts only: no racket speed, refused acts, robot
    reflexes or toss of B (format match: the platform's side is "opponent" in the tables, "B" in the points)."""
    for other in ("B", "opponent"):
        st = H.series_stats({"you_side": "A", "final": {"sport_fields": _final(other)}})
        raw = json.dumps(st)
        assert "9.75" not in raw and "SECRET" not in raw and "-5.9" not in raw, raw
        assert set(st["yours"]) == {"robot_reflexes", "robot_selfcol_events", "robot_hits", "max_racket_speed_at_hit",
                                    "rejected_acts"}
        assert st["score"] == {"you": 2, "opponent": 1}
    assert H.series_stats({"you_side": "A", "final": {}})["points"] == []


def test_feed_fields_allow_list():
    sf = _final()
    sf["seed"] = 123456789
    sf["opponent"] = {"decisions": 5, "player": {"aim": "SECRET"}}
    ff = H.feed_fields({"final": {"sport_fields": sf}, "you_side": "A", "you": "A"})
    raw = json.dumps(ff)
    for bad in ("seed", "opponent", "physics_steps", "new_internal_key"):
        assert bad not in ff, bad
    assert "SECRET" not in raw and "123456789" not in raw
    assert ff["score"] == {"A": 2, "B": 1} and ff["delay_faults"] == {"A": 0, "B": 1}
    assert ff["rejected_acts"] == {"A": 5} and ff["max_racket_speed_at_hit"] == {"A": 6.5}
    assert ff["robots"]["A"]["saturation"] == {"q": 1}                       # the seat's own robot: all
    assert ff["robots"]["B"] == {"falls": 2, "hits": 4, "fallen": False}     # the other: what a spectator sees
    assert all(set(p["robots"]["B"]) == set(H.ROBOT_PUBLIC) for p in ff["points"])
    assert ff["points"][0]["how"] == "B did not return the ball" and ff["points"][0]["robots"]["A"] == ROBOT
    assert ff["serves"][0] == sf["serves"][0]                                # the seat's own serve: all
    assert ff["serves"][1] == {"point": 2, "server": "B", "half": "left", "serve_no": 1, "verdict": "fault",
                               "code": "out", "bounce": [3.0, 1.0]}          # the other's: the umpire's call
    assert not any("toss" in x or "speed" in x for x in ff["serves"][1:])
    fb = H.feed_fields({"final": {"sport_fields": sf}, "you_side": "B", "you": "B"})
    assert fb["rejected_acts"] == {"B": 7} and "toss" in fb["serves"][1] and "toss" not in fb["serves"][0]
    assert H.feed_fields({"final": {}}) == {} and H.feed_fields({"final": {"sport_fields": "x"}}) == {}


def test_public_events_are_the_plugins_point_calls():
    """Every event kind the plugin's step announces is classified; the only one is the referee's point call (the
    framework reads PUBLIC_EVENTS from this file: framework/run/series_feed.py public_events; a sport's tests import
    no framework module, tools/ci/check-sport-isolation.sh)."""
    src = (SPORT / "plugin.py").read_text()
    kinds = set(re.findall(r'return \[\{"kind": "([a-z_]+)"', src))
    assert kinds == H.PUBLIC_EVENTS == {"point"}, kinds


def _match(fmt):
    for p in (str(SPORT / "sim"), str(SPORT), str(REPO)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import plugin
    from core.sport import MatchConfig
    seats = ("A",) if fmt == "match" else ("A", "B")
    m = plugin.SPORT.build(MatchConfig(sport="tennis_g1", format=fmt, seats=seats, seed=3, first="A", level=2,
                                       action_level="low"))
    g = m.g
    for w, how in (("A", "test: B did not return the ball"), ("B", "test: A's shot went into the net")):
        g._pending_point = ({"A": "B", "B": "A"}[w], how)
        g._commit_point()
    return m


def test_every_final_field_is_classified():
    """Each key of a real match's final_fields (format duel and match) is in exactly one of PUBLIC, OWN, the
    per-entry tables and PRIVATE (a new field fails here until it is classified); the feed of a real final holds no
    seed and no opponent report, and the statistics read it."""
    groups = [set(H.PUBLIC), set(H.OWN), set(H.PER_POINT), set(H.PRIVATE)]
    assert sum(len(x) for x in groups) == len(set().union(*groups))
    for fmt in ("duel", "match"):
        m = _match(fmt)
        try:
            ff = m.final_fields()
            assert set(ff) <= set().union(*groups), set(ff) - set().union(*groups)
            feed = H.feed_fields({"final": {"sport_fields": json.loads(json.dumps(ff))}, "you_side": "A"})
            assert not ({"seed", "opponent", "physics_steps"} & set(feed))
            assert len(feed["points"]) == 2 and set(feed["robots"]) == set(ff["robots"])
            st = H.series_stats({"final": {"sport_fields": ff}, "you_side": "A"})
            assert [r["won_by"] for r in st["points"]] == ["you", "opponent"]
            assert st["points_lost_by"] == {"you": {"net": 1}, "opponent": {"not_returned": 1}}
        finally:
            if m.platform is not None:
                m.platform.close()


def test_retest_metrics_read_the_referees_count():
    """The growth re-test's record metrics (retest_metrics.py features, framework/growth): strokes from the
    referee's own count per point (the server makes ceil(h / 2), the receiver floor(h / 2)), the seat's serve not a
    return, a return that ended the point out not in; receives and breaks of the opponent's serves."""
    spec = importlib.util.spec_from_file_location("tennis_g1_retest_metrics", SPORT / "retest_metrics.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    f = R.features({"sport_fields": _final("opponent")}, [], "A")
    assert f == {"points": 3, "falls": 1, "no_fall": False, "serves": 1, "serves_in": 1, "returns": 3,
                 "returns_in": 2, "opp_strokes": 5, "receives": 2, "receives_ok": 1, "breaks": 1,
                 "rally3_points": 1, "points_n": 3}, f
    assert R.features({"sport_fields": {}}, [], "A") == {} and R.NEEDS_EVENTS is False
