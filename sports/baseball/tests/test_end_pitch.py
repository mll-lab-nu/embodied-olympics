"""A pitch's record (match.pitches, final.json stats) is kept under the half it was thrown in: the play that made a
half's third out is over only in the next half (rules.Game has turned the sides), so a record of the inning and the side
batting at its end put the half's last pitch, put in play, under the other side.
Run: PYTHONPATH=framework:. python -m pytest sports/baseball/tests/test_end_pitch.py"""
from pathlib import Path

from core.episode import load_plugin
from core.sport import MatchConfig

HERE = Path(__file__).resolve().parents[1]
SPORT = load_plugin(str(HERE / "plugin.py"))
HIGH = MatchConfig(sport="baseball", format="duel", seats=("A", "B"), seed=1, first="A", action_level="high")


def test_the_half_s_last_pitch_is_its_own():
    m = SPORT.build(HIGH)                             # placed for its first pitch: the top of the first, A batting
    side, inning = m.batting(), m.game.inning
    m.ump.released, m.ump.info["result"] = m.k, "in_play"
    m.game.top, m.game.inning = not m.game.top, inning + 1     # the play ended the half (as rules.Game._end_half)
    assert m.batting() != side
    m.end_pitch()
    assert m.pitches[-1]["batting"] == side and m.pitches[-1]["inning"] == inning
    assert m.stats()[side]["balls_in_play"] == 1 and m.stats()[m.batting()]["balls_in_play"] == 0
