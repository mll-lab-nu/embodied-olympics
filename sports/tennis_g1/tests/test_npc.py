"""tennis_g1's black-box practice player (sport.toml [devworld.practice_player], practice_player/partner.py; "the practice
NPC" until the framework's rename of 10-30): the practice opponent "practice_player" puts the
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
for d in (ROOT, os.path.join(SPORT_DIR, "sim"), SPORT_DIR, os.path.join(SPORT_DIR, "practice_player")):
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
    """match -> the duel's world (A = you, B = the practice player, no platform side); a duel task keeps its seats with it on
    the other one; first: you / opponent; the official levels are never practice opponents; self only in duel."""
    sp = _sport()
    c = sp.practice_config(_cfg(), "A", "practice_player", 4, None)
    assert c.format == "duel" and c.seats == ("A", "B") and c.level is None and c.platform is None, c
    assert c.first == "A"
    c = sp.practice_config(_cfg("duel", ("A", "B"), None), "B", "practice_player", 4, None, first="opponent")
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
    """[devworld.practice_player]: official = false, the framework's name and directory (practice_player/, with its
    player module; no name / dir keys), a name that is no level; the framework's own check finds no problem."""
    import tomllib
    d = tomllib.loads(open(os.path.join(SPORT_DIR, "sport.toml"), "rb").read().decode())
    assert "npc" not in d["devworld"]                     # the old key is refused (framework/task/practice.py)
    n = d["devworld"]["practice_player"]
    assert n["official"] is False and "name" not in n and "dir" not in n
    mod, _, cls = n["player"].partition(":")
    assert os.path.isfile(os.path.join(SPORT_DIR, "practice_player", mod + ".py"))
    assert "practice_player" in d["devworld"]["opponents"]
    assert not any(str(x).startswith("L") for x in d["devworld"]["opponents"])
    # (the framework's own check of the declaration, framework/task/practice.py, runs in tools/check stage 1: a
    # sport's tests import no framework module, tools/ci/check-sport-isolation.sh)
    for f in os.listdir(os.path.join(SPORT_DIR, "practice_player")):  # its own code: no import of the official modules
        if f.endswith(".py"):
            src = open(os.path.join(SPORT_DIR, "practice_player", f)).read()
            for bad in ("g1bot", "ballmodel", "platform_side", "builtin_players", "trained", "referee", "g1world"):
                assert f"import {bad}" not in src and f"from {bad}" not in src, (f, bad)


def test_partner_body_is_the_robot():
    """The partner's own model of its robot (practice_player/g1_kin.xml) puts the racket where the world's robot has it."""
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
    """A practice world against the practice player (core/practice.py with it in-process, core/practice_player.py Local) where it
    serves first: it observes every 5 steps (images included), none of its acts is refused, it drops the ball by
    the toss device (height 0, accepted) and strikes it; its decisions stay cheap."""
    from core import practice, taskspec
    os.environ["PRACTICE_PLAYER_LOCAL"] = "partner:Partner"
    taskspec.reset()
    try:
        w = practice.PracticeWorld(PLUGIN, _cfg(), "A", "practice_player", 2, first="opponent")
        assert w.mine == ("A",) and w.pp_seats == ("B",), (w.mine, w.pp_seats)
        g = w.m.g
        assert g.rs["server"] == "B"
        r = None
        for _ in range(9):
            r = w.step({"acts": [], "n": 50})
            if g.serve_log and g.serve_log[0].get("verdict") is not None:
                break
        npc = r["practice_player"]
        assert npc["acts"] >= 3 and npc["refused"] == 0 and npc["faults"] == 0, npc
        log = g.serve_log[0]
        assert log["toss"]["height"] == 0.0 and log.get("verdict") in ("good", "fault", "let"), log
        assert log.get("code") != "undue_delay", log
        partner = w.pp.players[(w.pp_world, "B")]
        assert partner.stats["tosses"] >= 1 and partner.stats["strokes"] >= 1, partner.stats
        cost = sorted(partner.cost)
        assert cost[len(cost) // 2] < 0.25, cost[len(cost) // 2]
        w.close()
    finally:
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()


def test_practice_none_the_seat_serves_every_point():
    """[devworld] none_server = "seat": with opponent none nobody drives the other robot, so the seat serves every
    point (halves alternating; MatchConfig.params server -> referee fixed_server); practice_player / self keep the rules' order;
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
    assert "server" not in sp.practice_config(_cfg(), "A", "practice_player", 4, None).params
    m = sp.build(_cfg())
    assert m.g.fixed_server is None


def test_partner_serve_kinds():
    """The partner serves flat or lob, drawn once per serve from its seed with the weights serve.kinds (partner.json:
    50/50): the same seed gives the same kinds, another seed others; the draw has its own stream (the returns' targets
    stay as they were); weights {flat: 1} give flat only."""
    import partner as PT
    sp = _sport()
    cfg = _cfg("duel", ("A", "B"), None)
    m = sp.build(cfg)
    spec = _spec(m, cfg, "B")
    P = PT.load_params()
    assert P["serve"]["kinds"] == {"flat": 0.5, "lob": 0.5}, P["serve"]["kinds"]
    keys = [(i, n) for i in range(100) for n in (1, 2)]
    a = PT.Partner(spec, "B", 5)
    kinds = [a._serve_kind(k) for k in keys]
    assert set(kinds) == {"flat", "lob"} and 70 <= kinds.count("lob") <= 130, kinds.count("lob")
    assert [a._serve_kind(k) for k in keys] == kinds                     # once per serve
    a2, c = PT.Partner(spec, "B", 5), PT.Partner(spec, "B", 6)
    assert [a2._serve_kind(k) for k in keys] == kinds
    assert [c._serve_kind(k) for k in keys] != kinds
    assert a.rng.uniform() == PT.Partner(spec, "B", 5).rng.uniform()      # the returns' stream untouched
    P["serve"]["kinds"] = {"flat": 1.0}
    b = PT.Partner(spec, "B", 5, params=P)
    assert {b._serve_kind(k) for k in keys} == {"flat"}


def test_partner_lob_aim():
    """The lob's aim (partner.json serve.lob, the partner's own ball model without spin) from the drop serve's contact:
    the half's elevation, over the net high (apex above 3 m, the official levels' serve: 3.7-4.7 m), into the service
    court."""
    import flight as FL
    import partner as PT
    sp = _sport()
    cfg = _cfg("duel", ("A", "B"), None)
    m = sp.build(cfg)
    F = FL.Flight(_spec(m, cfg, "B"))
    L = PT.load_params()["serve"]["lob"]
    for half, sgn, pel_x in (("right", 1.0, 0.4), ("left", -1.0, -0.5)):
        p = np.array([pel_x + 0.55, -F.cy - 0.3, 0.73])
        tl = L["target"][half]
        el = L["els_deg"][half] if isinstance(L["els_deg"], dict) else L["els_deg"]
        v = F.aim(p, (-sgn * tl[0], tl[1]), els=tuple(el), clear_min=L["clear"])
        assert v is not None, half
        elev = np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))
        assert abs(elev - el[0]) < 0.5, (half, elev)
        T, P_, V, bnc, net = F.roll(p, v, None, t_max=3.0, stop_bounces=1)
        assert not net and bnc and P_[:, 2].max() > 3.0, (half, P_[:, 2].max())
        bx, by = -bnc[0][1], -bnc[0][2]                                   # the receiver's frame
        assert 0.0 <= sgn * bx <= F.cx and -F.sy <= by <= 0.0, (half, bx, by)


def _npc_serve(kind, half, seed=2):
    """One serve of the partner in a practice world (core/practice.py, the practice player in-process) with the kind forced
    (serve.kinds); returns (serve log entry, the world's highest ball between the strike and the bounce, the kind
    the partner drew)."""
    import copy
    import partner as PT
    from core import practice, taskspec
    os.environ["PRACTICE_PLAYER_LOCAL"] = "partner:Partner"
    taskspec.reset()
    try:
        w = practice.PracticeWorld(PLUGIN, _cfg(), "A", "practice_player", seed, first="opponent")
        g = w.m.g
        if half == "left":
            g.rs["half"] = "left"
            g._apply_reset()
        partner = w.pp.players[(w.pp_world, "B")]
        P = copy.deepcopy(PT.load_params())
        P["serve"]["kinds"] = {kind: 1.0}
        partner.P = P
        top, log = 0.0, None
        for _ in range(800):
            w.step({"acts": [], "n": 1})
            sv = g.rs["sv"]
            if sv.get("struck") is not None and g.W.b_mode == "live":
                top = max(top, float(g.W.ball()[0][2]))
            done = [x for x in g.serve_log if x.get("verdict") in ("good", "fault", "let")]
            if done:
                log = done[0]
                break
        drawn = sorted(set(partner.serve_kinds.values()))
        w.close()
        return log, top, drawn
    finally:
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()


def test_npc_lob_serve_practice_world():
    """In the practice world the partner's lob (serve.kinds forced to lob) lands in the service court of both halves
    with its apex above 3 m (the official levels' serve S1C2: 3.7-4.7 m), its flat serve (forced) in with its apex
    under 2 m."""
    for half in ("right", "left"):
        log, top, drawn = _npc_serve("lob", half)
        assert drawn == ["lob"] and log is not None and log["verdict"] == "good", (half, log)
        assert top > 3.0, (half, top)
    log, top, drawn = _npc_serve("flat", "right")
    assert drawn == ["flat"] and log is not None and log["verdict"] == "good" and top < 2.0, (log, top)


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in list(globals()) if n.startswith("test_")]
    for n in names:
        t0 = time.time()
        globals()[n]()
        print(f"ok {n} ({time.time() - t0:.1f} s)", flush=True)
