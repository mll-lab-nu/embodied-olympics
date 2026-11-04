"""series_stats.py: the persistent feed's statistics and the whitelist of sport_fields a seat may see (STANDARDS
A4-persist, D1-feed)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("bv_series_stats", Path(__file__).resolve().parents[1] / "series_stats.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

FINAL = {"sport_fields": {
    "order": ["A", "B"],
    "points": [
        {"winner": "B", "rule": "8.4.1", "why": "the ball landed out", "server": 0, "service_fault": True,
         "score": {"A": 0, "B": 1}, "t": 4.42},
        {"winner": "A", "rule": "8.3", "why": "the ball landed in", "server": 3, "service_fault": False,
         "score": {"A": 1, "B": 1}, "t": 7.96}],
    "wind": [3.8, -3.2],
    "power": {"cap_w": {"peak": 2700.0}, "sides": {"A": {"1": {"peak_w": 2041.2}}, "B": {"1": {"peak_w": 1900.0}}}},
    "walker_usage": {"A": {"1": {"steps": 5}}, "B": {"1": {"steps": 6}}},
    "self_collision": {"r0": {"events": 0}, "r1": {"events": 1}, "r2": {"events": 2}, "r3": {"events": 3}}}}


def test_series_stats_counts_per_side():
    st = S.series_stats({"final": FINAL, "you": "B", "you_side": "B"})
    assert st["won"] == {"you": 1, "opponent": 1}
    assert st["served"] == {"you": 1, "opponent": 1}                  # robot 0 is A's, robot 3 is B's
    assert st["service_faults"] == {"you": 0, "opponent": 1}
    assert [r["won_by"] for r in st["rallies"]] == ["you", "opponent"]


def test_feed_fields_public_and_own_only():
    f = S.feed_fields({"final": FINAL, "you": "A", "you_side": "A"})
    assert f["points"] == FINAL["sport_fields"]["points"] and f["order"] == ["A", "B"]
    assert "wind" not in f                                               # the true wind: never
    assert f["walker_usage"] == {"A": {"1": {"steps": 5}}}
    assert f["power"]["sides"] == {"A": {"1": {"peak_w": 2041.2}}} and f["power"]["cap_w"] == {"peak": 2700.0}
    assert set(f["self_collision"]) == {"r0", "r1"}


def test_public_events_have_no_touch():
    assert "touch" not in S.PUBLIC_EVENTS and "toss" not in S.PUBLIC_EVENTS
