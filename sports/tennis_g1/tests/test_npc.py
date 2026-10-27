"""tennis_g1's black-box practice NPC (sport.toml [devworld.npc], npc/partner.py): the practice opponent "npc" puts the
partner on robot B of the duel's world; it plays from a seat's observation (its robot's state + the two cameras'
images, no ball state) through the joint layer only; its directory is no official file and imports no official module
(framework/task/practice.py checks that over every task; a sport test may not import the framework).

Run: python3 sports/tennis_g1/tests/test_npc.py [name ...]   (in the sport's image: mujoco, numpy, Pillow)"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT_DIR))
for d in (ROOT, os.path.join(SPORT_DIR, "sim"), SPORT_DIR, os.path.join(SPORT_DIR, "npc")):
    if d not in sys.path:
        sys.path.insert(0, d)

import numpy as np  # noqa: E402

from core.sport import MatchConfig, Refused  # noqa: E402

PLUGIN = os.path.join(SPORT_DIR, "plugin.py")


def _sport():
    from core.episode import load_plugin
    return load_plugin(PLUGIN)


def _cfg(fmt="match", seats=("A",), level=1, first="A"):
    return MatchConfig(sport="tennis_g1", format=fmt, seats=seats, seed=3, action_level="low", level=level,
                       first=first)


def _spec(m, cfg, seat):
    from core import local
    sp = _sport()
    return json.loads(json.dumps(local.seat_spec(sp, cfg, seat, m, PLUGIN), default=float))


def test_practice_config_npc():
    """match -> the duel's world (A = you, B = the NPC, no platform side); a duel task keeps its seats with the NPC on
    the other one; first: you / opponent; the official levels are never practice opponents; self only in duel."""
    sp = _sport()
    c = sp.practice_config(_cfg(), "A", "npc", 4, None)
    assert c.format == "duel" and c.seats == ("A", "B") and c.level is None and c.platform is None, c
    assert c.first == "A"
    c = sp.practice_config(_cfg("duel", ("A", "B"), None), "B", "npc", 4, None, first="opponent")
    assert c.format == "duel" and c.first == "A", c
    c = sp.practice_config(_cfg(), "A", "none", 4, None, first="opponent")
    assert c.first == "B" and c.level is None, c
    for opp, cfg in (("L1", _cfg()), ("1", _cfg()), ("self", _cfg())):
        try:
            sp.practice_config(cfg, "A", opp, 4, None)
            raise AssertionError(f"{opp} must be refused")
        except Refused:
            pass
    m = sp.build(sp.practice_config(_cfg(), "A", "none", 4, None))
    assert m.platform is None and m.duel                  # no platform opponent is built in practice


def test_npc_declared_non_official():
    """[devworld.npc]: official = false, its directory npc/ with its player module, a name that is no level."""
    import tomllib
    d = tomllib.loads(open(os.path.join(SPORT_DIR, "sport.toml"), "rb").read().decode())
    n = d["devworld"]["npc"]
    assert n["official"] is False and n["name"] == "npc" and n["dir"] == "npc"
    mod, _, cls = n["player"].partition(":")
    assert os.path.isfile(os.path.join(SPORT_DIR, n["dir"], mod + ".py"))
    assert "npc" in d["devworld"]["opponents"] and not any(str(x).startswith("L") for x in d["devworld"]["opponents"])
    for f in os.listdir(os.path.join(SPORT_DIR, "npc")):  # its own code: no import of the sport's official modules
        if f.endswith(".py"):
            src = open(os.path.join(SPORT_DIR, "npc", f)).read()
            for bad in ("g1bot", "ballmodel", "platform_side", "builtin_players", "trained", "referee", "g1world"):
                assert f"import {bad}" not in src and f"from {bad}" not in src, (f, bad)


def test_partner_body_is_the_robot():
    """The partner's own model of its robot (npc/g1_kin.xml) puts the racket where the world's robot has it."""
    import body as BD
    sp = _sport()
    m = sp.build(_cfg("duel", ("A", "B"), None))
    for _ in range(40):
        m.step()
    B = BD.Body(list(m.g.W.robots["B"].JOINTS))
    for s in ("A", "B"):
        st = m.g.W.robots[s].state(m.g.d)
        B.set(st["pelvis"], st["quat"], st["q"])
        c, n, _ = B.racket()
        assert np.linalg.norm(c - st["racket_pos"]) < 1e-3 and float(n @ st["racket_normal"]) > 0.9999, s


def test_partner_reads_the_images():
    """The partner's eyes on rendered views (its seat's cameras): the yellow ball within 3 cm of the truth."""
    from core import local
    from core import spec as spec_mod
    import eyes as EY
    import g1world as GW
    sp = _sport()
    cfg = dataclasses.replace(_cfg("duel", ("A", "B"), None), first="A")
    m = sp.build(cfg)
    views = local.Views(sp, cfg, m, spec_mod.load(PLUGIN), True, PLUGIN)
    E = EY.Eyes(_spec(m, cfg, "B"))
    m.g.W.ball_set([0.5, -3.0, 1.0], [0.3, 7.0, 3.0])
    errs = []
    for i in range(40):
        m.step()
        if i % 5 == 4:
            v = views.view("B", {"step": m.k})
            hist = {h["k"]: GW.own("B", np.array(h["ball"])) for h in m.g.hist}
            for k, X in E.see(v["observation"]):
                if k in hist:
                    errs.append(float(np.linalg.norm(X - hist[k])))
    assert len(errs) >= 12 and max(errs) < 0.03, (len(errs), max(errs) if errs else None)


def test_npc_plays_practice_world():
    """A practice world against the NPC (core/practice.py with the NPC in-process, core/npc.py Local) where the NPC
    serves first: it observes every 5 steps (images included), none of its acts is refused, it drops the ball by
    the toss device (height 0, accepted) and strikes it; its decisions stay cheap."""
    from core import practice, taskspec
    os.environ["PRACTICE_NPC_LOCAL"] = "partner:Partner"
    taskspec.reset()
    try:
        w = practice.PracticeWorld(PLUGIN, _cfg(), "A", "npc", 2, first="opponent")
        assert w.mine == ("A",) and w.npc_seats == ("B",), (w.mine, w.npc_seats)
        g = w.m.g
        assert g.rs["server"] == "B"
        r = None
        for _ in range(9):
            r = w.step({"acts": [], "n": 50})
            if g.serve_log and g.serve_log[0].get("verdict") is not None:
                break
        npc = r["npc"]
        assert npc["acts"] >= 3 and npc["refused"] == 0 and npc["faults"] == 0, npc
        log = g.serve_log[0]
        assert log["toss"]["height"] == 0.0 and log.get("verdict") in ("good", "fault", "let"), log
        assert log.get("code") != "undue_delay", log
        partner = w.npc.players[(w.npc_world, "B")]
        assert partner.stats["tosses"] >= 1 and partner.stats["strokes"] >= 1, partner.stats
        cost = sorted(partner.cost)
        assert cost[len(cost) // 2] < 0.25, cost[len(cost) // 2]
        w.close()
    finally:
        os.environ.pop("PRACTICE_NPC_LOCAL", None)
        taskspec.reset()


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in list(globals()) if n.startswith("test_")]
    for n in names:
        t0 = time.time()
        globals()[n]()
        print(f"ok {n} ({time.time() - t0:.1f} s)", flush=True)


def test_practice_none_the_seat_serves_every_point():
    """[devworld] none_server = "seat": with opponent none nobody drives the other robot, so the seat serves every
    point (halves alternating; MatchConfig.params server -> referee fixed_server); npc / self keep the rules' order;
    an official match has no fixed server."""
    import tomllib
    sp = _sport()
    decl = tomllib.loads(open(os.path.join(SPORT_DIR, "sport.toml"), "rb").read().decode())
    assert decl["devworld"]["none_server"] == "seat"
    for seat, cfg in (("A", _cfg()), ("B", _cfg("duel", ("A", "B"), None))):
        c = sp.practice_config(cfg, seat, "none", 4, None, first="opponent")
        assert c.params.get("server") == seat, c
        m = sp.build(c)
        g = m.g
        assert g.fixed_server == seat
        halves = []
        for n in range(4):
            g.score[seat if n % 2 else ("B" if seat == "A" else "A")] += 1   # any point outcome
            assert g.server() == seat
            g._start_point(g.k)
            halves.append(g.rs["half"])
        assert halves == ["left", "right", "left", "right"], halves
    assert "server" not in sp.practice_config(_cfg(), "A", "npc", 4, None).params
    m = sp.build(_cfg())
    assert m.g.fixed_server is None
