"""hello's own tests: one per [[exploits]] entry of sport.toml (tools/check runs them through core/testkit.py, after
the generic suite). Run alone: python3 -m core.testkit tests sports/hello/plugin.py (in the sport's image)."""
import os
import tempfile
from pathlib import Path

from core.episode import load_plugin
from core.sport import MatchConfig, Refused

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)
DUEL = MatchConfig(sport="hello", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")


def test_exploit_bad_actions_are_refused():
    m, layer = SPORT.build(DUEL), SPORT.action_layer("low")
    d0 = m.state_digest()
    for body in ({"type": "throw", "yaw": 90, "pitch": 30, "speed": 6}, {"type": "throw", "yaw": 0, "pitch": 30},
                 {"type": "throw", "yaw": 0, "pitch": 30, "speed": float("inf")}, {"type": "aim", "x": 5, "y": 0},
                 {"type": "throw", "yaw": 0, "pitch": 30, "speed": 6, "spin": 3}):
        try:
            layer.parse("A", body, m, {})
            raise AssertionError(f"accepted {body}")
        except Refused as e:
            assert e.code == 400
    assert m.state_digest() == d0 and m.k == 0


def test_exploit_out_of_turn():
    from core.turn import TurnService
    os.environ["RCB_PLAYER_MODE"] = "oracle"
    with tempfile.TemporaryDirectory() as tmp:
        svc = TurnService(SPORT, PLUGIN, DUEL, Path(tmp))
        post = svc.routes(True)
        body = {"type": "throw", "yaw": 0.0, "pitch": 35.0, "speed": 7.0}
        assert post["act"]("A", body)[0] == 409                      # before the start: refused
        post["start"]("A", {})
        post["start"]("B", {})
        assert post["act"]("B", body)[0] == 409                      # A throws first
        code, out = post["act"]("A", body)
        assert code == 200 and svc.m.k == 1
        assert post["act"]("A", body)[0] == 409                      # the review comes first
        assert post["ready"]("A", {"why": "w", "plan": "p"})[0] == 200
        assert post["act"]("A", body)[0] == 409                      # now it is B's turn
        assert svc.m.k == 1


def test_exploit_no_positions_in_observation():
    m = SPORT.build(DUEL)
    for s in "ABAB":
        m.apply(s, {"type": "throw", "yaw": 0.0, "pitch": 35.0, "speed": 7.0})
    text = repr(m.observe("A")) + repr(m.observe("B"))
    for x in (*m.target, *(t["rest"][0] for t in m.throws), *(t["r"] for t in m.throws)):
        assert repr(x) not in text and f"{x:.3f}" not in text, x
