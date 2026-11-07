"""tennis_g1's black-box practice player (sport.toml [devworld.practice_player]; "the practice NPC" until the framework's
rename of 10-30). Since tennis_g1-9 the default is practice_player/strong.py (StrongPartner): the official level 3's
networks (the c8 rally network and the S1C2 drop serve on the true ball, its 2-step command timing; level 4 until
tennis_g1-10) with a corner aim of its own since tennis_g1-11 (level 3 aims 0.1), so it is not the official level 3's
program (the unified level rule, 2026-11-06), its own code and its own network file (practice_player/strong_nets.npz), reading the ball's true state
that the practice world gives its seat only (declared truth_state). The scripted partner of before
(practice_player/partner.py) stays selectable as the variant `scripted`: it plays from a seat's observation (its
robot's state + the two cameras' images, no ball state). Both act through the joint layer only; the directory is no
official file and imports no official module (framework/task/practice.py checks that over every task; a sport test
may not import the framework).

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


LOCAL = json.dumps({"practice_player": "strong:StrongPartner", "scripted": "partner:Partner"})   # its container's


def test_npc_plays_practice_world():
    """A practice world against the scripted variant (core/practice.py with it in-process, core/practice_player.py
    Local) where it serves first: it observes every 5 steps (images included), none of its acts is refused, it drops the ball by
    the toss device (height 0, accepted) and strikes it; its decisions stay cheap."""
    from core import practice, taskspec
    os.environ["PRACTICE_PLAYER_LOCAL"] = LOCAL
    taskspec.reset()
    try:
        w = practice.PracticeWorld(PLUGIN, _cfg(), "A", "scripted", 2, first="opponent")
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
    os.environ["PRACTICE_PLAYER_LOCAL"] = LOCAL
    taskspec.reset()
    try:
        w = practice.PracticeWorld(PLUGIN, _cfg(), "A", "scripted", seed, first="opponent")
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


def test_strong_declared():
    """[devworld.practice_player] (tennis_g1-9): the default is StrongPartner, every 2 control steps, its seat's truth
    declared (truth_state), no images in real time (realtime_images = false); the scripted partner is the variant
    `scripted` (every 5, its cameras' images, no truth); practice_config offers both, and only the default's seat
    reads the truth."""
    import tomllib
    d = tomllib.loads(open(os.path.join(SPORT_DIR, "sport.toml"), "rb").read().decode())
    n = d["devworld"]["practice_player"]
    assert n["player"] == "strong:StrongPartner" and n["every"] == 2 and n["level"] == "low", n
    assert n["truth_state"] is True and n["realtime_images"] is False and n.get("describe")
    v = n["variants"]["scripted"]
    assert v["player"] == "partner:Partner" and v["every"] == 5 and v["truth_state"] is False
    assert v["realtime_images"] is True
    sp = _sport()
    c = sp.practice_config(_cfg(), "A", "practice_player", 4, None)
    assert c.params.get("pp_truth_seats") == ["B"], c.params
    c = sp.practice_config(_cfg("duel", ("A", "B"), None), "B", "practice_player", 4, None)
    assert c.params.get("pp_truth_seats") == ["A"], c.params
    c = sp.practice_config(_cfg(), "A", "scripted", 4, None)
    assert "pp_truth_seats" not in c.params and c.format == "duel", c.params
    for opp in ("none", "self"):
        cfg = _cfg("duel", ("A", "B"), None) if opp == "self" else _cfg()
        assert "pp_truth_seats" not in sp.practice_config(cfg, "A", opp, 4, None).params
    assert "pp_truth_seats" not in (_cfg().params or {})        # a match world never reads it


def test_strong_net_file_is_its_own():
    """practice_player/strong_nets.npz holds level 3's networks (trained/: rally_c8, serve_s1c2) value for value under
    keys of its own, in a file whose content is none of trained/'s (the framework's digest check); strong.json has
    ATHLETE's joint order, default pose, action scale and gains."""
    import hashlib
    import tomllib
    tr = os.path.join(SPORT_DIR, "trained")
    pp = os.path.join(SPORT_DIR, "practice_player")
    secret = {hashlib.sha256(open(os.path.join(tr, f), "rb").read()).hexdigest() for f in os.listdir(tr)
              if os.path.isfile(os.path.join(tr, f))}
    for f in os.listdir(pp):
        if os.path.isfile(os.path.join(pp, f)):
            assert hashlib.sha256(open(os.path.join(pp, f), "rb").read()).hexdigest() not in secret, f
    man = {w["id"]: w["file"] for w in tomllib.loads(open(os.path.join(tr, "weights.toml")).read())["weights"]}
    with np.load(os.path.join(pp, "strong_nets.npz")) as z:
        mine = {k: z[k] for k in z.files}
    for role, wid in (("rally", "rally_c8"), ("serve", "serve_s1c2")):
        with np.load(os.path.join(tr, man[wid])) as z:
            assert {f"{role}__{k}" for k in z.files} <= set(mine), role
            for k in z.files:
                assert np.array_equal(mine[f"{role}__{k}"], z[k]), (role, k)
    meta = json.load(open(os.path.join(tr, "meta.json")))
    conf = json.load(open(os.path.join(pp, "strong.json")))
    assert conf["joints"] == meta["joint_names"] and conf["q0"] == meta["default_joint_pos"]
    assert conf["scale"] == meta["action_scale"] and conf["kp"] == meta["joint_stiffness"]
    assert conf["kd"] == meta["joint_damping"]


def _strong_against_trained(first: str, seed: int, steps: int):
    """A duel world of two trained players on the true ball (trained/g1player.Player as sim/platform_side.py LEVELS[3]
    runs it, at the practice player's corner aim), robot `first` serving first; at every decision of robot A,
    StrongPartner's brain, given A's state as its
    seat's view gives it (JSON, with state.robot.practice_truth), must return the same commands, bit for bit, and the
    act it sends at step k must be the one it decided at k - 2. Returns (the duel, A's two players, A's states at its
    decisions, the decision records)."""
    for d in (os.path.join(SPORT_DIR, "trained"), os.path.join(SPORT_DIR, "seat", "lib")):
        if d not in sys.path:
            sys.path.insert(0, d)
    import g1player as GP
    import g1world as GW
    import mujoco as mj
    import strong as ST
    import g1_robot_sim as RS
    sp = _sport()
    cfg = dataclasses.replace(_cfg("duel", ("A", "B"), None, first=first), seed=seed)
    m = sp.build(cfg)
    g = m.g
    pp_truth = type(m).observe.__globals__["pp_truth"]     # the plugin module of this sport instance
    spec = _spec(m, cfg, "A")
    kin = GP.Kin(mj.MjModel.from_xml_string(RS.robot_xml()))
    trn = {s: GP.Player(spec, rally="rally_c8", serve="serve_s1c2", seed=11 + (s == "B"), kin=kin,
                         ball_lead_steps=2, aim_corner_p=ST.StrongPartner.AIM_CORNER_P) for s in "AB"}
    mine = ST.StrongPartner(spec, "A", 11)
    rec, seen = {}, []
    orig = mine.brain.decide

    def spy(k, st, truth=None):
        rec[k] = orig(k, st, truth=truth)
        return rec[k]
    mine.brain.decide = spy
    due, sent = [], []
    while g.k < steps and not g.done:
        k = g.k
        if k % 2 == 0:
            for s in "AB":
                st = m.observe(s)
                st["step"] = k
                parked = g.W.b_mode == "parked"
                p, v, _ = g.W.ball()
                cmds = trn[s].decide(k, st, truth=None if parked else (GW.own(s, p), GW.own(s, v)),
                                      truth_parked=parked)
                if s == "A":
                    view = {"state": json.loads(json.dumps(dict(st, seat="A", world="running", robot=dict(
                        st["robot"], practice_truth=pp_truth(g, "A"))))), "observation": {}}
                    body = mine.act(view)
                    assert json.dumps(rec[k]) == json.dumps(cmds), k          # the same commands, bit for bit
                    assert np.array_equal(mine.brain.p0, trn["A"].p0), k    # the same home (the home rule)
                    assert mine.brain.receiving == trn["A"].receiving, k
                    seen.append((k, st, mine.brain.receiving, mine.brain.p0.copy()))
                    if body is not None:
                        sent.append((k, body))
                for c in cmds:
                    due.append((k + 2, s, c))
        now = [x for x in due if x[0] <= k]
        due = [x for x in due if x[0] > k]
        for _e, s, c in now:
            if c["type"] == "toss":
                g.toss(s, c["pos"], c["height"])
            else:
                g.install(s, c)
        npts = len(g.points)
        g.step()
        if len(g.points) > npts:
            due = []
    assert len(rec) >= 500 and len(sent) >= len(rec) - 8, (len(rec), len(sent))
    for k, body in sent:                       # the act sent at k is the toss, else the joints, decided at k - 2
        cmds = rec[k - 2]
        want = next((c for c in cmds if c["type"] == "toss"), None) or next(c for c in cmds if c["type"] == "joints")
        assert body == want, k
    assert mine.stats["ball_true"] > 0 and mine.stats["no_truth"] == 0, mine.stats
    return m, trn["A"], mine, seen, rec


def test_strong_is_level3s_program():
    """The practice player is level 3's networks and timing (trained/g1player.Player on the true ball with the c8 rally
    network, its ball flown on 2 steps; sim/platform_side.py LEVELS[3], level 4 until tennis_g1-10) with a corner aim of
    its own (tennis_g1-11: the official level 3 must not be the practice player's program; level 3 aims 0.1): robot A
    serves the first point of a duel of two such players at the practice player's aim (seed 5); for 1200 control steps
    StrongPartner's brain returns A's commands bit for bit (_strong_against_trained)."""
    import platform_side as PS
    import strong as ST
    assert PS.LEVELS[3]["ball"] == "truth" and PS.LEVELS[3]["rally"] == "rally_c8"
    assert PS.LEVELS[3]["serve"] == "serve_s1c2"
    assert PS.LEVELS[3]["delay_steps"] == ST.StrongPartner.HOLD_STEPS
    assert PS.LEVELS[3]["ball_lead_steps"] == ST.StrongPartner.LEAD_STEPS
    assert ST.StrongPartner.AIM_CORNER_P != PS.LEVELS[3]["aim_corner_p"]          # not the official level 3's program
    assert all(ST.StrongPartner.AIM_CORNER_P != lv.get("aim_corner_p") or lv["ball"] != "truth"
               for lv in PS.LEVELS.values())
    _strong_against_trained("A", 5, 1200)


def test_strong_is_level3s_program_on_the_receive():
    """The receive point (tennis_g1-10: the placement and the home rule): robot A receives the first point (B serves,
    seed 5). A is placed at the centre of the serve's service court (sim/court.py: 0.5 x the half width from the centre
    line, 3.5 m from the net), its home stays there while the serve comes, its return is struck, and from the next
    decision its home is the ready spot on the centre line, in the trained player (trained/g1player.py) and in the
    practice player alike; all the while StrongPartner's brain returns A's commands bit for bit
    (_strong_against_trained)."""
    import court as CO
    m, trn, mine, seen, rec = _strong_against_trained("B", 5, 1200)
    first = [x for x in seen if x[1].get("point") == seen[0][1].get("point")]
    k0, st0, recv0, home0 = first[0]
    assert st0["you_receive_serve"] and recv0                                   # A receives this point
    half = (st0.get("serve") or {}).get("half")
    sign = 1.0 if half == "right" else -1.0
    assert abs(st0["pelvis"]["pos"][0] - sign * 0.5 * CO.COURT_X) < 0.05, st0["pelvis"]["pos"]   # the placement
    assert abs(home0[0] - sign * 0.5 * CO.COURT_X) < 0.05 and abs(home0[1] + 3.5) < 0.05, home0
    gone = [x for x in first if x[1].get("ball_state") == "going to the opponent"]
    assert gone, "A's return of the serve was not struck"                     # its return on the way
    kr = gone[0][0]
    before = [x for x in first if x[0] < kr]
    assert all(x[2] and np.array_equal(x[3][:2], home0[:2]) for x in before)    # its home at the placement till then
    after = [x for x in first if x[0] >= kr]
    assert all(not x[2] and tuple(x[3][:2]) == (0.0, -3.5) for x in after)     # then on the centre line, 3.5 m
    assert not trn.receiving and tuple(trn.p0[:2]) == (0.0, -3.5)


def test_strong_plays_practice_world():
    """A practice world against the practice player (the default, in-process: core/practice_player.py Local) where it
    serves first: it reads its seat's truth (never yours), none of its acts is refused, it drops the ball by the toss
    device and serves; one decision stays cheap."""
    from core import practice, taskspec
    os.environ["PRACTICE_PLAYER_LOCAL"] = LOCAL
    taskspec.reset()
    try:
        w = practice.PracticeWorld(PLUGIN, _cfg(), "A", "practice_player", 2, first="opponent")
        assert w.mine == ("A",) and w.pp_seats == ("B",) and w.pp_every == 2, (w.mine, w.pp_seats)
        g = w.m.g
        assert g.rs["server"] == "B"
        r = None
        for _ in range(9):
            r = w.step({"acts": [], "n": 50})
            assert "practice_truth" not in (r["now"].get("robot") or {}), r["now"].get("robot")
            if g.serve_log and g.serve_log[0].get("verdict") is not None:
                break
        info = r["practice_player"]
        assert info["acts"] >= 50 and info["refused"] == 0 and info["faults"] == 0, info
        log = g.serve_log[0]
        assert log["toss"]["height"] == 0.0 and log.get("verdict") in ("good", "fault", "let"), log
        pl = w.pp.players[(w.pp_world, "B")]
        assert pl.stats["tosses"] >= 1 and pl.stats["no_truth"] == 0 and pl.stats["ball_true"] > 0, pl.stats
        st = json.loads(json.dumps(w.pp_view("B")["state"]))        # (the view drawn once: time the decisions only)
        t0 = time.perf_counter()
        for _ in range(20):
            pl.brain.decide(g.k, dict(st))
        assert (time.perf_counter() - t0) / 20 < 0.02, (time.perf_counter() - t0) / 20
        w.close()
    finally:
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()


# ---------------------------------------------------------------------------------------------- growth re-test levels
def test_retest_level_plays_the_practice_player():
    """The retest-only level 21 of format match ([devworld.practice_player] platform_levels; sim/platform_side.py
    RETEST): robot B is the practice player (StrongPartner) on its seat's view with the ball's true state (never A's),
    deciding every 2 control steps with its own 2-step timing: it serves, its acts are joint-layer commands, none
    refused; its decisions are its own (the job's step), never the official levels' player."""
    import platform_side as PS
    sp = _sport()
    m = sp.build(dataclasses.replace(_cfg(level=21), seed=7, params={"server": "B"}))   # its serve (referee
    assert m.platform is not None and m.platform.cfg.get("practice_player") == "strong:StrongPartner"   # fixed_server)
    assert m.platform.delay == 0 and 21 not in PS.LEVELS
    assert "practice_truth" not in m.observe("A")["robot"]
    g = m.g
    assert g.rs["server"] == "B"
    kinds, decided = [], []
    for _ in range(900):
        for side, c in m.platform_commands(m.k, wait=True):
            kinds.append(c["type"])
            decided.append((c["decided_step"], m.k))
            r = m.apply(side, {x: v for x, v in c.items() if x not in ("decided_step", "info_steps")})
            assert "rejected" not in (r or {}), (c["type"], r)
        n = len(g.points)
        m.step()
        if len(g.points) > n:
            break
    assert "toss" in kinds and kinds.count("joints") > 50, kinds[:5]
    assert all(e == d for d, e in decided)                  # in effect at its decision step (+ L 0): its own hold
    assert g.serve_log and g.serve_log[0].get("verdict") in ("good", "fault", "let"), g.serve_log[:1]
    rep = m.platform.report()
    assert "practice player" in rep["kind"] and rep["level"] == 21, rep
    m.platform.close()


def test_retest_level_is_never_offered():
    """Level 21 is declared for the platform only: not in format match's levels or the official ladder; the simulator
    directory then holds practice_player/ (a private_official directory, never a seat's); the duel refuses it;
    level 3 is the official level 3 (tennis_g1-11: level 4 before), never the practice player; a seat's /spec says
    nothing of it."""
    import tomllib
    import platform_side as PS
    d = tomllib.loads(open(os.path.join(SPORT_DIR, "sport.toml"), "rb").read().decode())
    lv = d["devworld"]["practice_player"]["platform_levels"]
    assert lv == [21] and sorted(PS.RETEST) == lv
    assert not set(lv) & set(d["formats"]["match"]["levels"]) and not set(lv) & set(d["official"]["levels"])
    assert "practice_player" in d["package"]["private_official"]
    sp = _sport()
    try:
        sp.build(_cfg("duel", ("A", "B"), 21))
        raise AssertionError("the duel took level 21")
    except ValueError:
        pass
    m = sp.build(_cfg(level=3))
    assert not m.platform.cfg.get("practice_player") and m.platform.cfg["name"] == "L3"
    try:
        sp.build(_cfg(level=4))                                  # tennis_g1-11: three official levels
        raise AssertionError("the match took level 4")
    except ValueError:
        pass
    spec = json.dumps(_spec(m, m.cfg, "A"))
    assert "platform_levels" not in spec and "practice_truth" not in spec and "StrongPartner" not in spec


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in list(globals()) if n.startswith("test_")]
    for n in names:
        t0 = time.time()
        globals()[n]()
        print(f"ok {n} ({time.time() - t0:.1f} s)", flush=True)
