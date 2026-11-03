"""soccer_ssl's practice worlds against a black-box practice player (sport.toml [devworld.practice_player]): the practice
opponent "practice_player" puts the practice player on the other team of the duel's world. Since Chi 11-03 that player
is TIGERs Sumatra (practice_player/champion.py; tests/test_champion.py); the scripted coach (practice_player/coach.py,
a screening baseline, never offered) is loaded here in its place (PRACTICE_PLAYER_LOCAL) to check the practice world's
player interface: it plays from a seat's observation through the skill level only; its directory is no official file
and imports no official module.

Run: python3 sports/soccer_ssl/tests/test_practice_player.py [name ...]   (in the sport's image: mujoco, numpy, Pillow)"""

from __future__ import annotations

import dataclasses
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT_DIR))
for d in (ROOT, os.path.join(ROOT, "framework"), SPORT_DIR, os.path.join(SPORT_DIR, "practice_player")):
    if d not in sys.path:
        sys.path.insert(0, d)
if os.path.isdir(os.path.join(ROOT, "framework", "skilleval")):   # the repository layout: the practice service's
    os.environ["PYTHONPATH"] = os.pathsep.join(                    # worker processes import skilleval too
        [os.path.join(ROOT, "framework")] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])

from core.sport import MatchConfig, Refused  # noqa: E402

PLUGIN = os.path.join(SPORT_DIR, "plugin.py")


def _sport():
    from core.episode import load_plugin
    return load_plugin(PLUGIN)


def _cfg(fmt="match", seats=("A",), level=2):
    return MatchConfig(sport="soccer_ssl", format=fmt, seats=seats, seed=3, action_level="high", level=level)


def test_practice_config_pp():
    """match -> the duel's world (A = you, B = the practice player); a duel task keeps its format with the practice player on the other seat;
    Division B likewise; first: you / opponent; no scripted level."""
    sp = _sport()
    c = sp.practice_config(_cfg(), "A", "practice_player", 4, None)
    assert c.format == "duel" and c.seats == ("A", "B") and c.level is None and c.first == "A", c
    assert sp.practice_seats(c, "A") == ("A",)
    c = sp.practice_config(_cfg("duel", ("A", "B"), None), "B", "practice_player", 4, None, first="opponent")
    assert c.format == "duel" and c.first == "A" and sp.practice_seats(c, "B") == ("B",), c
    c = sp.practice_config(_cfg("match"), "A", "practice_player", 4, None, first="opponent")
    assert c.format == "duel" and c.first == "B" and sp.practice_seats(c, "A") == ("A",), c
    try:
        sp.practice_config(_cfg(), "A", "L1", 4, None)
        raise AssertionError("the scripted levels are never practice opponents")
    except Refused:
        pass


# The practice player rule (declared non-official, no official file by digest, no import of an official module) is checked by
# framework/task/practice.py (kind "practice_player"), which tools/ci/check-task-lock.sh runs over every task; a sport test may
# not import the framework (tools/ci/check-sport-isolation.sh).


def test_practice_player_plays_practice_world():
    """A practice world against the practice player (core/practice.py with the practice player in-process, core/practice_player.py Local): it observes every
    5 steps (images included), its acts pass the action layer (none refused, no fault) and its robots leave their
    kick-off spots; its decision (image decode included) stays cheap."""
    from core import practice, taskspec
    os.environ["PRACTICE_PLAYER_LOCAL"] = "coach:Coach"
    taskspec.reset()
    decl_of = practice.practice_player_decl
    # the coach in the declared practice player's place (Sumatra, the Engineer level every 2 steps): its own level and
    # timing, the skill level every 5 control steps
    practice.practice_player_decl = lambda decl, name=None: (
        None if decl_of(decl, name) is None else {**decl_of(decl, name), "level": "high", "every": 5})
    try:
        w = practice.PracticeWorld(PLUGIN, _cfg(), "A", "practice_player", 2, first="opponent")
        assert w.mine == ("A",) and w.pp_seats == ("B",), (w.mine, w.pp_seats)
        team = w.m.team_of_seat("B")
        rid = (team, 2)
        p0 = [float(c) for c in w.m.w.robot_pose(rid)[0][:2]]
        r = None
        for _ in range(8):
            r = w.step({"acts": [], "n": 50})
        pp = r["practice_player"]
        assert pp["acts"] >= 20 and pp["refused"] == 0 and pp["faults"] == 0, pp
        st = w.m.w.referee
        assert st.stage == "FIRST_HALF", st.stage
        moved = any(abs(float(a) - b) > 0.05 for a, b in zip(w.m.w.robot_pose(rid)[0][:2], p0))
        coach = w.pp.players[(w.pp_world, "B")]
        assert moved or st.state != "RUNNING", (p0, w.m.w.robot_pose(rid)[0][:2])
        cost = sorted(coach.cost)
        assert cost and cost[len(cost) // 2] < 0.15, cost[len(cost) // 2]     # 15 ms typical; lenient on a busy host
        assert coach.ball.p is not None
        w.close()
    finally:
        practice.practice_player_decl = decl_of
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()


def test_coach_reads_the_vision_packets():
    """Division A's main formats: the coach reads SSL-Vision's packets (from_vision): the ball and the other team
    within a few centimetres of the truth at the capture."""
    import math
    import coach as C
    sp = _sport()
    cfg = dataclasses.replace(_cfg("duel", ("A", "B"), None), first="A")
    m = sp.build(cfg)
    for _ in range(30):
        m.step()
    o = m.observe("B")
    t, ball, opp = C.from_vision(o["vision"]["packets"], "blue", None, 1)
    assert t is not None and t <= (m.k - 4) * 0.01 + 1e-9
    w = m.w
    blue = [w.robot_pose(r)[0][:2] for r in w.ids if r[0] == "blue" and w.on_field[r]]
    assert len(opp) == len(blue)
    for p in blue:
        assert min(math.hypot(p[0] - q[0], p[1] - q[1]) for q in opp) < 0.05, p


def test_keeper_saves_far_post_shots():
    """SSLKEEPER 11-03: the coach's keeper alone (its team's other robots parked behind the far goal line, off its books)
    against shots at the far post: it stands on the ball's bisector out of its goal and meets each shot on its line,
    so none goes in (the keeper on its goal line let them in off its side: the 'own goals' of the 11-03 video)."""
    import math
    import coach as C
    from core import local
    from core.sport import parse_action
    sp = _sport()
    cfg = sp.practice_config(_cfg(), "A", "none", 5, None)
    m = sp.build(cfg)
    layer = sp.action_layer("high")
    c = C.Coach(local.seat_spec(sp, cfg, "A", m=m, plugin=PLUGIN), "A", 5)

    def run(n):
        for _ in range(n):
            if m.k % 5 == 0:
                st = {"seat": "A", "world": "running", "t_sim": m.k * m.dt, **m.observe("A")}
                st["robots"] = {k: v for k, v in (st.get("robots") or {}).items() if str(k) == "0"}
                body = c.act({"state": st, "observation": {}})
                if body is not None:
                    try:
                        m.apply("A", layer.lower("A", parse_action(layer, "A", body, m, {}), None, m)[0])
                    except Refused:
                        pass
            m.step()

    while m.w.referee.state != "RUNNING" and m.k < 20000:
        run(5)
    park = {str(n): [6.2, -4.0 + 0.8 * (n - 1), 0.0] for n in range(1, 11)}
    goals = 0
    for sx, sy, ty, v in ((-3.0, -1.0, 0.7, 4.0), (-2.8, 1.7, -0.75, 5.0), (-3.5, -2.5, 0.6, 5.5)):
        sp.practice_set(m, "A", {"robots": {"0": [-5.5, 0.0, 0.0], **park}, "ball": {"xy": [sx, sy]}})
        run(100)
        d = math.hypot(-6.0 - sx, ty - sy)
        sp.practice_set(m, "A", {"robots": park, "ball": {"xy": [sx, sy], "v": [(-6.0 - sx) / d * v,
                                                                                (ty - sy) / d * v]}})
        n0 = len(m.w.referee.events)
        run(250)
        goals += sum(e.get("type") == "GOAL" for e in m.w.referee.events[n0:])
    assert goals == 0, goals


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in list(globals()) if n.startswith("test_")]
    for n in names:
        t0 = time.time()
        globals()[n]()
        print(f"ok {n} ({time.time() - t0:.1f} s)", flush=True)
