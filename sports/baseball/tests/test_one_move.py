"""The official opponent's team sends a robot at most one move a control step (scripted.py Team.move; Team.field:
clear_paths after the step's chaser and coverer are chosen, a fielder in two runners' ways out of the nearer one's).
Its arbiter takes one plan per 20 ms: a second move that step was refused, yet kept as sent, so the robot was never
sent there (11-01: 372 refusals in 15 matches, the first base coverer left off its base for a second or more).
Run alone: PYTHONPATH=framework:. python -m pytest sports/baseball/tests/test_one_move.py (a few minutes)."""
from collections import Counter
from pathlib import Path

from core import local
from core.episode import load_plugin
from core.sport import MatchConfig

HERE = Path(__file__).resolve().parents[1]
PLUGIN = str(HERE / "plugin.py")
SPORT = load_plugin(PLUGIN)

import builtin_players as BP  # noqa: E402  (the sport's directory is on the path once the plugin is loaded)
from world import DT  # noqa: E402
import reference_check as RC  # noqa: E402

STEPS = round(90.0 / DT)         # L3 seed 1 against the truth reference: 6 moves refused in 26 s before 11-01 (20 ms: the first ball in play at 52 s)


class Watched(RC._Recorded):
    """The sport, with the opponent side's plans and walk plans recorded as they take effect (k, entity, type, why)."""

    def __init__(self, sport):
        super().__init__(sport)
        self.sent = []

    def build(self, cfg):
        m = super().build(cfg)
        do, side = m.do, m.opponent_side()

        def watched(s, cmd, exact=False):
            info = do(s, cmd, exact)
            if s == side and cmd.get("type") in ("plan", "walk_plan"):
                self.sent.append((m.k, cmd.get("entity"), cmd["type"], info.get("rejected")))
            return info
        m.do = watched
        return m


def test_a_robot_moves_once_a_step():
    cfg = MatchConfig(sport=SPORT.name, format="single", seats=("A",), seed=1, level=3, action_level="high",
                      platform_seat={})
    sport = Watched(SPORT)
    player = BP.Reference(local.seat_spec(SPORT, cfg, "A", plugin=PLUGIN), "A", 1,
                          eye=RC.TruthEye(lambda: sport.match.W.ball_pos()))
    local.play(sport, cfg, {"A": player}, render=False, plugin=PLUGIN, max_steps=STEPS)
    walks = Counter((k, e) for k, e, t, _ in sport.sent if t == "walk_plan")
    assert len(walks) > 20, walks                                    # the fielders and runners moved
    assert max(walks.values()) == 1, [x for x, n in walks.items() if n > 1]
    refused = [x for x in sport.sent if (x[3] or "").startswith("one plan per")]
    assert not refused, refused
