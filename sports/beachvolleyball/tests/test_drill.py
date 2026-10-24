"""The training-ground drills (drill.py): the ball set is what drill_feeds.json says, the drill world plays one ball
(or service) per unit with the opponents parked and nobody playing the ball back, and the match is unchanged when no
drill is selected. Runs in the sport's simulator image: PYTHONPATH=<repo> python3 sports/beachvolleyball/tests/test_drill.py
(or pytest)."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPORT_DIR = HERE.parent
sys.path[:0] = [str(SPORT_DIR.parents[1]), str(SPORT_DIR)]
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from plugin import PIN  # noqa: E402

S = load_plugin(str(SPORT_DIR / "plugin.py"))
import drill  # noqa: E402
from tactics import Flight  # noqa: E402

CFG = dict(sport="beachvolleyball", format="single", seats=("A",), first="A", action_level="high", level=2, params=PIN)


def test_drill_feeds_fly_as_recorded():
    """30 balls, 10 a tier, interleaved; each crosses the net with room and lands in your court where the file says."""
    balls = drill.load()
    assert len(balls) == 30 and [b["ball"] for b in balls] == list(range(30))
    assert {t: sum(b["tier"] == t for b in balls) for t in drill.TIERS} == {"easy": 10, "medium": 10, "hard": 10}
    fl = Flight(drill._spec())
    for b in balls:
        facts = drill.check_flight(fl, b["p0"], b["v0"])
        assert facts is not None, b["ball"]
        assert np.allclose(facts["land"], b["land"], atol=2e-3) and facts["net_clearance"] >= drill.NET_ROOM


def _run(name, n, seed=1, act=None):
    os.environ["RCB_DRILL"], os.environ["RCB_DRILL_N"] = name, str(n)
    try:
        m = S.build(MatchConfig(seed=seed, **CFG))
    finally:
        del os.environ["RCB_DRILL"], os.environ["RCB_DRILL_N"]
    parked = [m.W.ground_xy(i).copy() for i in (2, 3)]
    while not m.over:
        if m.waiting:
            m.resume()
        if act:
            act(m)
        m.step()
    return m, parked


def test_receive_idle_loses_every_ball():
    """Idle robots: every machine ball comes down in your court (the machine's point); the opponents' robots
    stay parked; the drill ends after N units with a row each."""
    m, parked = _run("receive", 3)
    assert m.scripted is None and float(np.linalg.norm(m.W.wind)) == 0.0
    assert m.score[m.order[1]] == 3 and m.score[m.order[0]] == 0   # (8.3, or out off an idle robot's body)
    for i, p in zip((2, 3), parked):
        assert np.linalg.norm(m.W.ground_xy(i) - p) < 0.1
    s = m.drill_summary()["summary"]["all"]
    assert s["n"] == 3 and s["over_net_rate"] == 0.0 and s["landed_in_rate"] == 0.0 and s["no_command"] == 3
    assert s["received_rate"] == 0.0                     # (a ball may still meet an idle robot: touched)
    rows = m.drill_summary()["rows"]
    assert [r["tier"] for r in rows] == ["easy", "medium", "hard"]
    assert all(r["launched"] and r["land"] is not None and r["land"][0] < 0 for r in rows)     # on your side


def test_serve_idle_is_a_clock_fault():
    """Drill serve: an idle server lets the 5 s clock run out (12.4.4); robots 1 and 2 serve in turn."""
    m, _ = _run("serve", 2)
    rows = m.drill_summary()["rows"]
    assert [r["rule"] for r in rows] == ["12.4.4", "12.4.4"] and [r["server"] for r in rows] == [1, 2]
    assert not any(r["legal"] for r in rows)


def test_match_without_drill_is_the_match():
    """No RCB_DRILL: the match's own class, its scripted pair and its wind."""
    os.environ.pop("RCB_DRILL", None)
    m = S.build(MatchConfig(seed=1, **CFG))
    assert not hasattr(m, "drill_name") and m.scripted is not None


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]:
        fn()
        print("ok", name)
