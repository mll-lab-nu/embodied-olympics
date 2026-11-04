"""The official opponent's pitch sent again once its plan was not taken (scripted.py Team.pitch_again): its program as
a platform seat (camera latency 2) whose reply carrying the pitch comes LATE steps past the plan's step (a frame late
at x1: 11-01, vast, L3 seed 1, replies 33-168 steps late, every one refused, the pitch timer's balls walked batters
in). The late plan's rows of steps past are skipped and the world refuses its jump; the program sees its pitcher's
arbiter take no plan, pitches again REPITCH_LEAD steps later, and the ball leaves the hand before the pitch timer.
Run alone: PYTHONPATH=framework:. python -m pytest sports/baseball/tests/test_repitch.py (a minute)."""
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
import referee  # noqa: E402
import scripted  # noqa: E402

LATE = round(0.48 / DT)          # control steps past its plan's step, under REPITCH_AFTER (0.5 s): the first pitch's reply comes then
#                                 (at 20 ms a reply 0.46 s late is taken: its jump is within one step's move)
STEPS = round(9.0 / DT)


class LateFirstPitch(RC._Recorded):
    """The sport, the opponent's first pitch held back: its plan and the commands with it applied together LATE steps
    past the plan's step; every plan of the pitcher recorded as it takes effect (k, k0, rows, why)."""

    def __init__(self, sport):
        super().__init__(sport)
        self.held, self.plans, self.released = None, [], None

    def build(self, cfg):
        m = super().build(cfg)
        do, step, side = m.do, m.step, m.opponent_side()
        pitcher = lambda c: c.get("entity") == "pitcher"                    # noqa: E731

        def late(s, cmd, exact=False):
            if s != side or not pitcher(cmd):
                return do(s, cmd, exact)
            if cmd["type"] == "plan" and len(cmd["q"]) > 150 and self.held is None:
                self.held = {"k0": cmd["k0"], "cmds": [cmd], "k": m.k}
                return {}
            if self.held is not None and self.held["k"] == m.k and len(self.held["cmds"]) < 3 and "due" not in \
                    self.held:
                self.held["cmds"].append(cmd)                           # sent with it (its release)
                return {}
            info = do(s, cmd, exact)
            if cmd["type"] == "plan":
                self.plans.append((m.k, cmd.get("k0"), len(cmd["q"]), info.get("rejected")))
            return info

        def stepped():
            h = self.held
            if h is not None and "due" not in h and m.k >= h["k0"] + LATE:
                h["due"] = m.k
                for c in h["cmds"]:
                    late(side, c, exact=False)                          # in effect now: LATE steps late
            if self.released is None and m.ump is not None and m.ump.released is not None:
                self.released = (m.k, m.ump.k0)
            return step()
        m.do, m.step = late, stepped
        return m


def test_a_late_pitch_is_pitched_again():
    cfg = MatchConfig(sport=SPORT.name, format="single", seats=("A",), seed=1, level=1, action_level="high")
    sport = LateFirstPitch(SPORT)
    player = BP.Reference(local.seat_spec(SPORT, cfg, "A", plugin=PLUGIN), "A", 1,
                          eye=RC.TruthEye(lambda: sport.match.W.ball_pos()))
    r = local.play(sport, cfg, {"A": player}, render=False, plugin=PLUGIN, max_steps=STEPS)
    assert r["platform_seat"]["opponent"]["mode"] == "process"
    held = sport.held
    assert held is not None and "due" in held, held
    pitches = [p for p in sport.plans if p[2] > 150]
    first = next(p for p in pitches if p[1] == held["k0"])                                # the late one: refused
    assert first[0] == held["k0"] + LATE and "continuity" in (first[3] or ""), first
    again = [p for p in pitches if p[1] != held["k0"]]
    assert again and again[0][3] is None and again[0][1] > held["k0"], sport.plans         # pitched again: taken
    assert sport.released is not None, (sport.plans, {k: v for k, v in held.items() if k != "cmds"})
    k, k0 = sport.released
    assert k > again[0][0] and (k - k0) * scripted.DT < referee.PITCH_CLOCK, (sport.released, first)
