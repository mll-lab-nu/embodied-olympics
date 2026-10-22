"""soccer_ssl's black-box practice NPC (sport.toml [devworld.npc], npc/coach.py): the practice opponent "npc" puts the
coach on the other team of the duel's world; it plays from a seat's observation (state + overhead cameras) through the
skill level only; its directory is no official file and imports no official module.

Run: python3 sports/soccer_ssl/tests/test_npc.py [name ...]   (in the sport's image: mujoco, numpy, Pillow)"""

from __future__ import annotations

import dataclasses
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT_DIR))
for d in (ROOT, os.path.join(ROOT, "framework"), SPORT_DIR, os.path.join(SPORT_DIR, "npc")):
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


def test_practice_config_npc():
    """match -> the duel's world (A = you, B = the NPC); a duel task keeps its format with the NPC on the other seat;
    Division B likewise; first: you / opponent; no scripted level."""
    sp = _sport()
    c = sp.practice_config(_cfg(), "A", "npc", 4, None)
    assert c.format == "duel" and c.seats == ("A", "B") and c.level is None and c.first == "A", c
    assert sp.practice_seats(c, "A") == ("A",)
    c = sp.practice_config(_cfg("duel", ("A", "B"), None), "B", "npc", 4, None, first="opponent")
    assert c.format == "duel" and c.first == "A" and sp.practice_seats(c, "B") == ("B",), c
    c = sp.practice_config(_cfg("match_b"), "A", "npc", 4, None, first="opponent")
    assert c.format == "duel_b" and c.first == "B" and sp.practice_seats(c, "A") == ("A",), c
    try:
        sp.practice_config(_cfg(), "A", "L1", 4, None)
        raise AssertionError("the scripted levels are never practice opponents")
    except Refused:
        pass


def test_npc_not_official():
    """framework/task/practice.py's rule for the sport's NPC: declared non-official, no official file by digest, no
    import of an official module (builtin_players, opponents, grade)."""
    import tomllib
    from framework.task import practice as tp
    decl = tomllib.loads(open(os.path.join(SPORT_DIR, "sport.toml"), "rb").read().decode())
    assert tp.npc_decl(decl)["player"] == "coach:Coach"
    assert tp.npc_problems("soccer_ssl", decl) == [], tp.npc_problems("soccer_ssl", decl)


def test_npc_plays_practice_world():
    """A practice world against the NPC (core/practice.py with the NPC in-process, core/npc.py Local): it observes every
    5 steps (images included), its acts pass the action layer (none refused, no fault) and its robots leave their
    kick-off spots; its decision (image decode included) stays cheap."""
    from core import practice, taskspec
    os.environ["PRACTICE_NPC_LOCAL"] = "coach:Coach"
    taskspec.reset()
    try:
        w = practice.PracticeWorld(PLUGIN, _cfg(), "A", "npc", 2, first="opponent")
        assert w.mine == ("A",) and w.npc_seats == ("B",), (w.mine, w.npc_seats)
        team = w.m.team_of_seat("B")
        rid = (team, 2)
        p0 = [float(c) for c in w.m.w.robot_pose(rid)[0][:2]]
        r = None
        for _ in range(8):
            r = w.step({"acts": [], "n": 50})
        npc = r["npc"]
        assert npc["acts"] >= 20 and npc["refused"] == 0 and npc["faults"] == 0, npc
        st = w.m.w.referee
        assert st.stage == "FIRST_HALF", st.stage
        moved = any(abs(float(a) - b) > 0.05 for a, b in zip(w.m.w.robot_pose(rid)[0][:2], p0))
        coach = w.npc.players[(w.npc_world, "B")]
        assert moved or st.state != "RUNNING", (p0, w.m.w.robot_pose(rid)[0][:2])
        cost = sorted(coach.cost)
        assert cost and cost[len(cost) // 2] < 0.15, cost[len(cost) // 2]     # 15 ms typical; lenient on a busy host
        assert coach.ball.p is not None
        w.close()
    finally:
        os.environ.pop("PRACTICE_NPC_LOCAL", None)
        taskspec.reset()


def test_coach_reads_the_images():
    """The coach's own detector on a rendered view (the camera previews, duel_cam): the ball and every robot of the
    other team within 2 cm."""
    import math
    from core import local
    from core import spec as spec_mod
    import coach as C
    sp = _sport()
    cfg = dataclasses.replace(_cfg("duel_cam", ("A", "B"), None), first="A")
    m = sp.build(cfg)
    for _ in range(30):
        m.step()
    views = local.Views(sp, cfg, m, spec_mod.load(PLUGIN), True, PLUGIN)
    v = views.view("B", {"t_sim": m.k * m.dt, "step": m.k})
    eyes = C.Eyes(local.seat_spec(sp, cfg, "B", m, PLUGIN))
    t0 = time.perf_counter()
    ball, opp = eyes.see(v["observation"], "blue")
    took = time.perf_counter() - t0
    k_cap = v["state"]["vision"]["step_capture"]
    assert k_cap <= m.k
    w = m.w
    bp = w.ball.pos
    assert ball is not None and math.hypot(ball[0] - bp[0], ball[1] - bp[1]) < 0.02, (ball, bp)
    blue = [w.robot_pose(r)[0][:2] for r in w.ids if r[0] == "blue" and w.on_field[r]]
    assert len(opp) == len(blue), (opp, blue)
    for p in blue:
        assert min(math.hypot(p[0] - q[0], p[1] - q[1]) for q in opp) < 0.02, p
    assert took < 0.25, took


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


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in list(globals()) if n.startswith("test_")]
    for n in names:
        t0 = time.time()
        globals()[n]()
        print(f"ok {n} ({time.time() - t0:.1f} s)", flush=True)
