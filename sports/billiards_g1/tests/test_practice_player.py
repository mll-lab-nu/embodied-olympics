"""billiards_g1's black-box practice player (sport.toml [devworld.practice_player], practice_player/pp_player.py): the
practice opponent "practice_player" puts it on the other seat of a duel world; it plays from its seat's observation
(the state and its head camera's looks) at the low level, one whole stroke a turn; its directory is no official file and
imports no official module (framework/task/practice.py checks that over every task).

Run: python3 sports/billiards_g1/tests/test_practice_player.py [name ...]   (in the sport's image: pooltool, mujoco)"""

from __future__ import annotations

import os
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT_DIR))
for d in (ROOT, os.path.join(ROOT, "framework"), SPORT_DIR, os.path.join(SPORT_DIR, "practice_player")):
    if d not in sys.path:
        sys.path.insert(0, d)

from core.sport import MatchConfig  # noqa: E402

PLUGIN = os.path.join(SPORT_DIR, "plugin.py")
with open(os.path.join(SPORT_DIR, "sport.toml"), "rb") as _f:
    DECL = tomllib.load(_f)


def _cfg(fmt="eightball", seats=("A",)):
    return MatchConfig(sport="billiards_g1", format=fmt, seats=seats, seed=3, first=seats[0], action_level="low",
                       level=1 if fmt == "eightball" else None)


def test_practice_config_pp():
    """eightball and duel -> a duel world (A = you, B = the practice player; the other seat for B); you drive your
    seat only; first: you / opponent breaks."""
    from core.episode import load_plugin
    sp = load_plugin(PLUGIN)
    dw = DECL["devworld"]
    assert dw["practice_player"]["official"] is False and dw["practice_player"]["level"] == "low"
    assert "practice_player" in dw["opponents"]
    assert all("practice_player" in v for v in dw["opponents_by_format"].values())
    for cfg, seat in ((_cfg(), "A"), (_cfg("duel", ("A", "B")), "B")):
        c = sp.practice_config(cfg, seat, "practice_player", 4, None)
        assert c.format == "duel" and c.seats == ("A", "B") and c.level is None, c
        assert sp.practice_seats(c, seat, opponent="practice_player") == (seat,)
        assert sp.practice_seats(c, seat, opponent="self") == ("A", "B")
    c = sp.practice_config(_cfg(), "A", "practice_player", 4, None, first="opponent")
    assert c.params["practice"]["breaks"] == "B", c


def test_practice_player_plays_practice_world():
    """A practice world against the practice player in process (core/practice.py, core/practice_player.py Local): it
    breaks in /new (first: opponent), then plays each of its turns after your held strokes (fouls: it has ball in
    hand); every act passes the low-level layer (none refused, no fault), it asks for its looks first, and its
    strokes reach the cue ball."""
    from core import practice, taskspec
    os.environ["PRACTICE_PLAYER_LOCAL"] = "pp_player:Player"
    taskspec.reset()
    try:
        w = practice.PracticeWorld(PLUGIN, _cfg(), "A", "practice_player", 5, first="opponent")
        assert w.mine == ("A",) and w.pp_seats == ("B",), (w.mine, w.pp_seats)
        assert w.pp_info["acts"] == 1 and w.on_turn == "A", w.pp_info
        import stage
        hold = {"type": "stroke", "stance": [-0.8, 1.0, 0.0], "bridge": "rest", "call": "safety",
                "rows": [[round(float(q), 6) for q in stage.carry("rest")]]}           # held: a foul of yours
        r = None
        for _ in range(2):
            r = w.step({"acts": [dict(hold, cue_x=0.5, cue_y=0.3) if w.m.observe("A").get("ball_in_hand")
                                 else hold]})
            if r.get("done"):
                break
        pp = r["practice_player"]
        assert pp["acts"] >= 3 and pp["refused"] == 0 and pp["faults"] == 0, pp
        mine = [s for s in w.m.g.shots if s["player"] == w.m.player["B"]]
        hit = [s for s in mine if (s.get("stroke") or {}).get("contact") or s.get("first_hit")]
        assert len(mine) >= 3 and hit, [(s.get("foul"), s.get("first_hit")) for s in mine]
        w.close()
    finally:
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in dir() if n.startswith("test_")]
    for n in names:
        globals()[n]()
        print("ok", n)
