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
import eightball as E8  # noqa: E402  (the test reads the table's scatter as shoot() draws it)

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
    hand); every act passes the low-level layer (none refused, no fault), and its strokes reach the cue ball."""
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


def test_truth_modes_fixes():
    """C3 (11-02): the default mode is the strongest (the true table, its own shot choice), l1 (scene
    practice_player) the head camera's; scene think_s (20-600 s) caps its thinking; the practice world gives the
    practice player's seat its mode, its think_s and, strong, the true table, yours never; a stance is
    rehearsed as the match plays it (rounded, degrees back to radians); a stroke whose table is still there at the
    next turn did not play and is not sent again from it."""
    import math
    from core import practice, taskspec
    import pp_player as PP
    import pp_stroke as K
    pp = DECL["devworld"]["practice_player"]
    assert pp["player"] == "pp_player:Player" and pp["truth_state"] is True
    assert PP.MODES["strong"]["truth"] and PP.MODES["strong"]["side"] and not PP.MODES["l1"]["truth"]
    assert PP.MODES["strong"]["wall"] == 60.0                 # 11-05: its default; 600 s as an option (think_s)
    from core.episode import load_plugin
    from core.sport import Refused
    sp = load_plugin(PLUGIN)
    import importlib.util                                      # the plugin module's constants (load_plugin returns
    spec = importlib.util.spec_from_file_location("bg1_plugin_consts", PLUGIN)   # its Sport, not the module)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.PP_THINK_S == (20, 600)                         # the practice option (scene think_s)
    assert mod.PPOpponent.THINK_S == PP.MODES["strong"]["wall"] == 60.0  # the retest-only level thinks as in the
                                                                         # matches (billiards_g1-10, 11-05; -9: 600 s)
    c = sp.practice_config(_cfg(), "A", "practice_player", 6, {"practice_player": "l1"})
    assert c.params["practice"]["mode"] == "l1", c
    c = sp.practice_config(_cfg(), "A", "practice_player", 6, {"think_s": 60})
    assert c.params["practice"]["think_s"] == 60.0 and c.params["practice"]["mode"] == "strong", c
    for scene, opp in (({"practice_player": "x"}, "practice_player"), ({"practice_player": "l1"}, "self"),
                       ({"think_s": 5}, "practice_player"), ({"think_s": "60"}, "practice_player"),
                       ({"think_s": 60}, "self")):
        try:
            sp.practice_config(_cfg(), "A", opp, 6, scene)
            raise AssertionError(scene)
        except Refused:
            pass
    os.environ["PRACTICE_PLAYER_LOCAL"] = "pp_player:Player"
    taskspec.reset()
    try:
        w = practice.PracticeWorld(PLUGIN, _cfg(), "A", "practice_player", 6, first="you", scene={"think_s": 45})
        assert "practice_player" not in w.observe_seat("A", {})["now"]
        o = w.pp_view("B")["state"]["practice_player"]                                  # its view, as it gets it
        assert o["mode"] == "strong" and set(o["truth"]["balls"]) == set(w.m.g.pos) and len(w.m.g.pos) == 16, o
        assert o["think_s"] == 45.0, o
        sc = E8.scatter(w.m.g.seed, w.m.g.k)                       # its own coming shot's scatter, as shoot() draws it
        assert [o["truth"]["scatter"][k] for k in ("phi_deg", "speed_rel", "a", "b")] == [round(x, 6) for x in sc], o
        w.close()
    finally:
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()
    import plugin as plug                                                            # stance_rad: the match's
    st = K.as_sent((0.123456789123, 2.098765432123, 1.234567891234))
    sent = [round(st[0], 6), round(st[1], 6), round(math.degrees(st[2]), 6)]           # pp_stroke.command
    assert tuple(plug.stance_rad(sent)) == st, (plug.stance_rad(sent), st)
    a = {"cue": (0.5, 0.5), "3": (0.2, 1.0)}
    assert PP.same_table(a, {"cue": (0.51, 0.5), "3": (0.2, 1.01)})
    assert not PP.same_table(a, {"cue": (0.53, 0.5), "3": (0.2, 1.0)}) and not PP.same_table(a, {"cue": (0.5, 0.5)})


def test_look_ahead():
    """Its own look-ahead (pp_sim, pp_plan): a straight pot plays out as a pot, the 8 down early loses, a scratch
    fouls; rank() puts that pot first and only offers shots the robot can stand for."""
    import pp_plan as P
    import pp_sim as S
    pos = {"cue": (0.30, 0.30), "3": (0.50, 0.50), "8": (0.70, 1.50), "12": (0.80, 1.80)}
    o = S.play(pos, 45.0, 1.0, P.tilt_of((0.30, 0.30), 45.0)[0])     # straight on the side pocket rc
    assert S.judge(o, P.SOLIDS, ("3", "rc"), False) == "pot", o
    assert S.judge({"first": "8", "potted": {"8": "rt"}, "rail": True, "rest": {}}, ["3"], ("3", "rt"), False) == "lose"
    assert S.judge({"first": "3", "potted": {"cue": "lb"}, "rail": True, "rest": {}}, ["3"], ("3", "rt"), False) == "foul"
    state = {"your_group": "solids", "opponent_group": "stripes", "balls_on_table": ["3", "8", "12"]}
    c = P.rank(state, pos)
    assert c and c[0].call.startswith("3:") and c[0].rates["pot"] >= 0.8, c[:3]
    assert all(P.K.reachable(x.cue, x.aim) for x in c), c


def test_out_of_time():
    """Out of work after its first whole stroke (the settle's run), a strong turn keeps that stroke (late_ok: played
    out and sent if legal) where l1 has none."""
    import pp_plan as P
    import pp_stroke as K
    pos = {"cue": (0.30, 0.30), "3": (0.50, 0.50), "8": (0.70, 1.50), "12": (0.80, 1.80)}
    c = P.rank({"your_group": "solids", "opponent_group": "stripes", "balls_on_table": ["3", "8", "12"]}, pos)[0]
    B = K.Builder()
    for late_ok in (True, False):
        plan, out = K.plan_shot(B, tuple(c.cue), c.aim, c.v, pos, far_ok=True, work_cap=K.WORK[0] + 2,
                                late_ok=late_ok)
        if late_ok:
            assert plan is not None and out["contact"], out
        else:
            assert plan is None and out == "out of time", out


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in dir() if n.startswith("test_")]
    for n in names:
        globals()[n]()
        print("ok", n)
