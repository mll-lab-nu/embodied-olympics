"""tabletennis_g1's tests (run in the sport's image, repo root on the path; core/testkit.py runs the [[exploits]] tests).

  b9            the feasibility gate's record (screen/b9.py -> tests/b9_record.json): the committed summary passes 90 %
                under D13 / D14, and a few serves replay in this world as recorded
  exploits      E1-E7 of sport.toml
  determinism   two in-process games of the same seed give the same digest
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
for p in (str(SPORT / "sim"), str(SPORT), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

from core.sport import MatchConfig, Refused  # noqa: E402

B9_RECORD = HERE / "b9_record.json"           # screen/b9.py's record (screen/ is not in a task's simulator)


def _build(fmt="match", seed=1, level=1, practice=None):
    import plugin
    seats = ("A",) if fmt == "match" else ("A", "B")
    params = {"practice": practice} if practice else {}
    cfg = MatchConfig(sport="tabletennis_g1", format=fmt, seats=seats, seed=seed, first="A", level=level,
                      action_level="low", params=params)
    return plugin.SPORT, plugin.SPORT.build(cfg)


def _layer():
    import plugin
    return plugin.SPORT.action_layer("low")


# ------------------------------------------------------------------------------------------------ B9
def test_b9_feasibility_record():
    """The feasibility gate (sport.toml D13, D14): the recorded B9 of screen/b9.py (this world, the joint interface,
    the strict rule) returns >= 90 % of the legal services of both serve sets under D13 (0.3 m) and D14 (0.6 m)."""
    rec = json.loads(B9_RECORD.read_text())
    for name in ("library", "synthetic"):
        r = rec["sets"][name]["gate"]
        assert r["depth_min"] == 0.3 and r["x_max"] == 0.6, r
        assert r["returned"] / r["serves"] >= 0.90, (name, r)


def test_b9_replays_in_this_world():
    """Three library serves of the record play in this world with the recorded outcome (deterministic physics). Needs
    the screening directory (the repository; a task's simulator has no screen/)."""
    if not (SPORT / "screen" / "b9.py").is_file():
        return
    sys.path.insert(0, str(SPORT / "screen"))
    import b9
    rec = json.loads(B9_RECORD.read_text())
    sample = rec["replay_sample"]
    b9.DELAY = int(rec["delay"])                      # the declared reaction delay the record was made with
    P = b9.Play()
    for it in sample:
        ret, how, _ = P.run(it["tip"], it["stance"], it["opt"], it["tip_t"], np.random.default_rng(it["rng"]), True)
        assert ret == it["returned"], (it["id"], how)


# ------------------------------------------------------------------------------------------------ exploits
def test_exploit_bad_commands_are_refused():
    S, m = _build()
    L = _layer()
    for body in ({}, {"type": "joints"}, {"type": "joints", "q": [0.0] * 28}, {"type": "joints", "q": [float("nan")] * 29},
                 {"type": "joints", "q": [[0.0] * 29] * 301}, {"type": "joints", "q": [0.0] * 29, "kp": [1.0] * 3},
                 {"type": "walk", "v": [1, 2]}, {"type": "toss", "pos": [0, 0], "height": 0.3}, {"type": "fly"}):
        try:
            L.parse("A", body, m, {})
        except Refused:
            continue
        raise AssertionError(f"accepted: {body}")


def test_exploit_targets_are_saturated():
    """A target far from the target in force is followed at the joints' speed limits; gains above the simulator's
    stability bound are clipped to it and counted (#417), negative gains refused; feed-forward torques are refused."""
    S, m = _build()
    g = m.g
    R = g.W.robots["A"]
    assert m.apply("A", {"type": "joints", "q": R.arb.q_b.tolist(), "kp": 50.0, "kd": 2.0}).get("command")
    m.step()                                          # every group is the player's (the legs are from the start)
    q0 = R.arb.q_b.copy()
    far = q0 + 3.0
    assert m.apply("A", {"type": "joints", "q": far.tolist(), "kp": 50.0, "kd": 2.0}).get("command") == "joints"
    m.step()
    step = np.abs(R.arb.q_b - q0)
    assert (step <= R.arb.speed * 0.01 + 1e-9).all(), step.max()
    big = R.arb.kp_max.max() * 2
    m.step()                                          # a new plan at most every 20 ms
    assert m.apply("A", {"type": "joints", "q": q0.tolist(), "kp": float(big)}).get("command") == "joints"
    m.step()
    assert R.arb.gain_clips[0].all(), R.arb.gain_clipping()
    assert all((p["kp"] <= R.arb.kp_max[R.arb.GROUPS[g]] + 1e-9).all() for g, p in R.arb.plans.items() if p)
    m.step()
    assert "rejected" in m.apply("A", {"type": "joints", "q": q0.tolist(), "kp": -1.0})
    assert R.arb.command(g.d, q=q0, tau=np.zeros(29)) is not None


def test_exploit_no_hidden_state():
    S, m = _build()
    for _ in range(5):
        m.step()
    o = json.dumps(m.observe("A"))
    for k in ("ball_pos", "ball_vel", "spin", "seed", "qpos", "opp_", "noise"):
        assert k not in o, k
    sp = json.dumps(S.spec(m.cfg, "A", m))
    assert "seed" not in sp


def test_exploit_never_serving_is_disqualified():
    S, m = _build(level=1)
    k = 0
    while m.phase().state != "finished" and k < 20000:
        m.step()
        if m.phase().state == "unit_over":
            m.resume()
        k += 1
    g = m.g
    assert g.done and g.winner == "B", (g.score, g.delay_faults)
    assert g.disqualified == "A" or g.score["B"] >= 5


def test_termination_bounds_hold():
    """sport.toml [termination] follows the rules: at most MAX_POINTS_WITH_LETS units (points, lets included), each at
    most the 0.8 s before its serve opens + POINT_LIMIT_S + one step, and the session's sum (g1tt-8)."""
    import tomllib
    import g1duel as GD
    t = tomllib.loads((SPORT / "sport.toml").read_text())["termination"]
    assert t["max_units"] >= GD.MAX_POINTS_WITH_LETS
    assert t["max_unit_sim_s"] >= (GD.READY_STEPS + 1) * GD.CONTROL_DT + GD.POINT_LIMIT_S - 1e-9
    assert t["max_sim_s"] >= t["max_units"] * t["max_unit_sim_s"] - 1e-9
    assert 2 * GD.CAP_POINTS - 1 + 3 <= GD.MAX_POINTS_WITH_LETS      # a full game (6:6 + 1) and 3 lets fit


def test_point_time_limit_is_the_receivers():
    """D15: a point not decided POINT_LIMIT_S after its serve opened is the receiver's (the expedite rule in time)."""
    import g1duel as GD
    S, m = _build(level=1)
    g = m.g
    while g.k < g.rs["serve"]["open_k"]:
        m.step()
    srv = g.rs["server"]
    g.rs["state"] = "live"
    g.k = g.rs["serve"]["open_k"] + int(round(GD.POINT_LIMIT_S / GD.CONTROL_DT)) - 1
    g.rs["last_event_k"] = g.k
    g._referee_time()
    assert g._pending_point is None
    g.k += 1
    g.rs["last_event_k"] = g.k
    g._referee_time()
    assert g._pending_point is not None and g._pending_point[0] == srv and "expedite" in g._pending_point[1]


def test_exploit_serve_rules():
    import serve as SV
    S, m = _build(fmt="duel")
    g = m.g
    L = _layer()
    try:
        L.parse("B", {"type": "toss", "pos": [0.0, -1.45, 0.3], "height": 0.3}, m, {})
        raise AssertionError("B tossed out of turn")
    except Refused as e:
        assert e.code == 409
    while g.k < g.rs["serve"]["open_k"]:
        m.step()
    try:
        L.parse("A", {"type": "toss", "pos": [0.0, -1.0, 0.3], "height": 0.3}, m, {})
        raise AssertionError("toss in front of the end line accepted")
    except Refused as e:
        assert e.code == 400
    j = SV.ServeJudge(0)
    j.projected = True
    j.contact("paddle_server", np.array([0.0, -1.45, 0.3]), np.array([0.0, 0.0, -1.0]), 1)
    j.contact("table_server", np.array([0.0, -0.5, 0.02]), np.zeros(3), 2)
    j.contact("table_receiver", np.array([0.0, 0.2, 0.02]), np.zeros(3), 3)
    assert j.verdict == "fault" and j.code == "short"
    j = SV.ServeJudge(0)
    j.projected = True
    j.contact("paddle_server", np.array([0.0, -1.45, 0.3]), np.array([0.0, 0.0, -1.0]), 1)
    j.contact("table_server", np.array([0.0, -0.5, 0.02]), np.zeros(3), 2)
    j.contact("table_receiver", np.array([0.7, 0.6, 0.02]), np.zeros(3), 3)
    assert j.verdict == "fault" and j.code == "wide"


def test_let_opens_no_review_window():
    """g1tt-11 (A4.3): a let (here D12's service let, ended as the referee does) scores nothing and opens no review
    window: the phase stays playing and the next serve follows; a scored point after it opens one review."""
    S, m = _build(fmt="duel")
    g = m.g
    while g.k < g.rs["serve"]["open_k"]:
        m.step()
    g._end_point(None, "let: the service touched the net assembly (Law 2.9.1.1)")
    n = len(g.points)
    while len(g.points) == n:
        m.step()
    assert g.points[-1]["let"] and g.score == {"A": 0, "B": 0}
    assert m.phase().state == "playing" and not g.review_due, m.phase()
    open_k = g.rs["serve"]["open_k"]
    while g.k < open_k:                                  # the next point's serve opens without a review
        m.step()
        assert m.phase().state == "playing"
    srv = g.rs["server"]
    g._end_point(srv, "serve_fault:undue_delay: test")
    while len(g.points) == n + 1:
        m.step()
    assert m.phase().state == "unit_over" and g.review_due
    m.resume()
    assert m.phase().state == "playing"


def test_exploit_reflex_and_fall_refuse_commands():
    S, m = _build()
    g = m.g
    R = g.W.robots["A"]
    R.hold, R.hold_until, R.reflex = R.arb.q_b.copy(), g.d.time + 1.0, (g.d.time, "speed")
    assert "rejected" in m.apply("A", {"type": "joints", "q": R.arb.q_b.tolist()})
    R.hold, R.hold_until, R.reflex, R.fallen = R.arb.q_b.copy(), None, None, True
    assert "rejected" in m.apply("A", {"type": "walk", "v": [0.0, 0.0, 0.0]})


def test_exploit_practice_public_only():
    import plugin
    import tomllib
    decl = tomllib.loads((SPORT / "sport.toml").read_text())
    pp = dict(decl["devworld"]["practice_player"], name="practice_player")
    assert set(decl["devworld"]["opponents"]) <= {"none", "self", pp["name"]}
    assert pp["official"] is False and pp["name"] not in ("L1", "L2", "L3", "opponent")
    cfg = MatchConfig(sport="tabletennis_g1", format="match", seats=("A",), seed=1, level=1, action_level="low")
    for opp in ("L1", "L2", "L3", "opponent"):
        try:
            plugin.SPORT.practice_config(cfg, "A", opp, 3, None)
            raise AssertionError(f"practice offered {opp}")
        except Refused:
            pass
    cp = plugin.SPORT.practice_config(cfg, "A", "none", 3, None)
    m = plugin.SPORT.build(cp)
    assert m.machine is not None and m.g.opp is None
    cp = plugin.SPORT.practice_config(cfg, "A", pp["name"], 3, None)     # the partner's world: no platform robot
    m = plugin.SPORT.build(cp)
    assert m.duel and m.g.opp is None and m.machine is None and cp.level is None and not cp.platform
    assert plugin.SPORT.practice_seats(cp, "A") == ("A",)


def test_practice_none_takes_the_other_side_off_the_field():
    """Opponent none (Chi 10-30): robot B is not built (not a standing dummy) in either format: the model, the render
    scene and the render worker hold robot A, the ball, the table and the net only; the ball machine's balls are
    played and judged as before; the practice player's and the match's worlds keep both robots."""
    import mujoco as mj
    import plugin
    import g1world as GW
    for fmt, seats in (("match", ("A",)), ("duel", ("A", "B"))):
        cfg = MatchConfig(sport="tabletennis_g1", format=fmt, seats=seats, seed=1, level=1 if fmt == "match" else None,
                          action_level="low")
        cp = plugin.SPORT.practice_config(cfg, "A", "none", 3, None)
        m = plugin.SPORT.build(cp)
        mm = m.g.W.m
        names = [mj.mj_id2name(mm, mj.mjtObj.mjOBJ_BODY, i) or "" for i in range(mm.nbody)]
        assert not [n for n in names if n.startswith(GW.PREFIX["B"])], names
        assert [n for n in names if n.startswith(GW.PREFIX["A"])]
        assert tuple(m.g.W.robots) == ("A",) and m.g.opp is None
        scene = mj.MjModel.from_xml_string(plugin.SPORT.scene(cp).xml)
        assert scene.nq == mm.nq == len(m.render_state()["qpos"])
        job, _meta = m.camera_job("A")
        assert job["solo"] is True
        png = plugin.SPORT.worker_call(None, "render", job)["png"]
        assert len(png) > 1000
        assert "off the field" in plugin.SPORT.spec(cp, "A", m)["match"]["opponent"]
        plugin.SPORT.practice_set(m, "A", {"balls": 2, "preset": "easy"})
        for _ in range(600):
            m.step()
        assert m.machine.fed >= 1 and m.g.points, (m.machine.summary(), m.g.points)
        assert set(m.final_fields()["robots"]) == {"A"}
    full = MatchConfig(sport="tabletennis_g1", format="match", seats=("A",), seed=1, level=1, action_level="low")
    assert plugin.SPORT.build(full).g.W.m.nq > mm.nq                   # the match keeps both robots
    cp = plugin.SPORT.practice_config(full, "A", "practice_player", 3, None)
    assert tuple(plugin.SPORT.build(cp).g.W.robots) == ("A", "B")


def test_practice_player_plays():
    """The practice player (sport.toml [devworld.practice_player], practice_player/partner.py) in a practice world with opponent practice_player
    (core/practice.py, the practice player in-process): it drives the other G1 every 2 control steps through the joint layer, no
    act refused or failed; it imports nothing of the official opponent or the reference (framework/task/practice.py
    checks the release: digests, imports, non-official declaration)."""
    import ast
    import os
    from core import practice, taskspec
    for f in (SPORT / "practice_player").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                    [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not {m.split(".")[0] for m in mods} & {"builtin_players", "opponent", "striker", "ttplan",
                                                          "control_loop", "g1world", "g1duel"}, (f, mods)
    sys.path.insert(0, str(SPORT / "practice_player"))
    os.environ["PRACTICE_PLAYER_LOCAL"] = "partner:Partner"
    taskspec.reset()
    try:
        cfg = MatchConfig(sport="tabletennis_g1", format="match", seats=("A",), seed=1, level=1, action_level="low")
        w = practice.PracticeWorld(str(SPORT / "plugin.py"), cfg, "A", "practice_player", 4, scene={"first": "opponent"})
        assert w.mine == ("A",) and w.pp_seats == ("B",)
        for _ in range(3):
            r = w.step({"n": 40})
        assert r["practice_player"]["acts"] >= 50 and r["practice_player"]["refused"] == 0 and r["practice_player"]["faults"] == 0, r["practice_player"]
        assert w.m.g.commands["B"] is not None and w.m.g.commands["A"] is None, w.m.g.commands
        w.close()
    finally:
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()


# ------------------------------------------------------------------------------------------------ v0.1 (g1tt-10)
def test_walk_is_refused():
    """No walking service (framework v0.1, [seat.low] policies = []): walk, as an act or as a joints act's field, is
    refused, and no robot holds a walking policy (the rig's walker slot is lib/g1_hold.py's "hold")."""
    import plugin
    S, m = _build()
    L = _layer()
    for body in ({"type": "walk", "v": [0.0, 0.0, 0.0]}, {"type": "joints", "q": [0.0] * 29, "walk": [0.0, 0.0, 0.0]}):
        try:
            L.parse("A", body, m, {})
        except Refused:
            continue
        raise AssertionError(f"accepted: {body}")
    assert plugin.DECL["seat"]["low"]["policies"] == []
    for R in m.g.W.robots.values():
        assert type(R.rig.policy).__name__ == "Hold", type(R.rig.policy)
        assert R.arb.owner["legs"] == "plan", R.arb.owner          # the legs the program's (held at the ready pose)


def _stand():
    import builtin_players as bp
    import g1world
    return {"A": bp.Stand({"ready_pose": g1world.READY_Q.tolist()}, "A")}


def test_opponent_is_a_platform_seat_and_replays():
    """framework v0.1 (core 0.5.6, sport.toml [platform_seat]): format match's opponent plays as a platform seat, its
    program (sim/opponent.py Program) in a process of its own, its commands recorded as the side's command rows (the
    toss and joint rows) and replayed without the program; without a wall clock each reply is received at its
    observation's step, so the inline program plays the same match (same digest)."""
    import os
    import tempfile
    from core import local
    from core.episode import read_rows, replay
    import plugin
    S = plugin.SPORT
    cfg = MatchConfig(sport="tabletennis_g1", format="match", seats=("A",), seed=2, level=1, action_level="low")
    kw = dict(render=False, plugin=str(SPORT / "plugin.py"), max_steps=1800)
    data = Path(tempfile.mkdtemp(prefix="tt-pseat-"))
    r = local.play(S, cfg, _stand(), data=data, **kw)        # A never tosses: two failed services, then B serves
    rows = read_rows(data / "episode.jsonl")
    assert rows[0]["cfg"]["platform_seat"]["mode"] == "process", rows[0]["cfg"]
    plat = [x for x in rows if x["ev"] == "cmd" and x["seat"] == plugin.OPPONENT]
    kinds = {x["cmd"].get("type") for x in plat}
    assert "toss" in kinds and "joints" in kinds, kinds
    rep = r["platform_seat"][plugin.OPPONENT]
    assert rep["replies"] == rep["observations"] > 0 and rep["dropped_replies"] == 0, rep
    assert rep["receipt_steps"]["max"] == 0, rep
    rp = replay(S, rows)
    assert rp["state_sha"] == r["digest"] and rp["k"] == r["k"], (rp["state_sha"], r["digest"])
    os.environ["RO_PLATFORM_SEAT"] = "inline"
    try:
        inl = local.play(S, cfg, _stand(), data=None, **kw)
    finally:
        os.environ.pop("RO_PLATFORM_SEAT")
    assert inl["platform_seat"][plugin.OPPONENT]["mode"] == "inline" and inl["digest"] == r["digest"]


def test_duel_has_no_platform_seat():
    S, m = _build("duel")
    assert m.platform_seats() == [] and m.g.opp_level is None


# ------------------------------------------------------------------------------------------------ determinism
def test_same_seed_same_digest():
    import builtin_players as bp
    digests = []
    for _ in range(2):
        S, m = _build(level=2, seed=5)
        spec = S.spec(m.cfg, "A", m)
        for _k in range(300):
            m.step()
        digests.append(m.state_digest())
    assert digests[0] == digests[1]
    assert bp.OpenReference                               # the oracle imports in the sim image


def test_oracle_acts_pass_the_core_checks():
    """The oracle's joint acts pass the core's action checks (core.sport.parse_action: the published schema, then the
    layer) and take effect."""
    from core import local
    from core.sport import parse_action
    import plugin
    S, m = _build()
    cfg = m.cfg
    pl = local.make_players(S, cfg, {"A": "reference"}, plugin=str(SPORT / "plugin.py"))["A"]
    L = _layer()
    views = local.Views(S, cfg, m, {}, False, str(SPORT / "plugin.py"))
    n = 0
    for _ in range(4):
        v = views.view("A", {"phase": "running", "world": "running", "step": m.k, "t_sim": m.k * m.dt, "done": False})
        body = pl.act(v)
        if body:
            cmd = parse_action(L, "A", body, m, {})
            assert "rejected" not in m.apply("A", cmd)
            n += 1
        m.step()
        m.step()
    assert n == 4 and plugin.SPORT


# ------------------------------------------------------------------------------------------------ growth re-test (11-04)
def test_retest_level_plays_the_practice_player():
    """The retest-only level 21 (sport.toml [devworld.practice_player] platform_levels; framework/growth's strongest
    tier) puts the practice player (practice_player/refpartner.py RefPartner, opponent.PARTNERS) on robot B through the
    joint layer: it reads its own seat's view with the ball's true frames (never A's), acts every 2 control steps, no
    act refused or failed; in line (a Game used directly) and as the platform seat (core/local.py: its own process)."""
    import opponent as OP
    import plugin
    from core import local
    from core.sport import parse_action
    S, m = _build(level=21, seed=3)
    assert m.partner and isinstance(m.g.opp, OP.PartnerProgram) and m.g.opp.ref == OP.PARTNERS[21]
    assert m.g.opp.every == 2
    pl = local.make_players(S, m.cfg, {"A": "reference"}, plugin=str(SPORT / "plugin.py"))["A"]   # A serves to it
    views, L = local.Views(S, m.cfg, m, {}, False, str(SPORT / "plugin.py")), _layer()
    truth = 0
    for _ in range(700):
        if m.k % 5 == 0:
            body = pl.act(views.view("A", {"phase": "running", "world": "running", "step": m.k, "t_sim": m.k * m.dt,
                                           "done": False}))
            if body:
                m.apply("A", parse_action(L, "A", body, m, {}))
        m.step()
        truth += "practice_truth" in m.partner_view()["state"]["robot"]
        assert "practice_truth" not in m.observe("A")["robot"]
    st = m.g.opp.stats
    assert st["acts"] >= 300 and st["refused"] == 0 and st["faults"] == 0, st
    assert m.g.commands["B"] is not None and truth > 0, (m.g.commands, truth)
    cfg = MatchConfig(sport="tabletennis_g1", format="match", seats=("A",), seed=3, level=21, action_level="low")
    r = local.play(S, cfg, _stand(), data=None, render=False, plugin=str(SPORT / "plugin.py"), max_steps=400)
    rep = r["platform_seat"][plugin.OPPONENT]
    assert rep["mode"] == "process" and rep["replies"] == rep["observations"] > 0 and rep["dropped_replies"] == 0, rep


def test_retest_level_is_never_offered():
    """Level 21 is declared for the platform only: not in format match's levels, the official ladder or the hidden
    seed cells, never in a seat's /spec, a task's instruction or its taskspec; practice_player/ (in the simulator
    directory with platform_levels) is private_official, so it never reaches a seat; the duel has no opponent."""
    import plugin
    D = plugin.DECL
    lv = D["devworld"]["practice_player"]["platform_levels"]
    assert lv == [21] and tuple(lv) == plugin.RETEST_LEVELS
    assert not set(lv) & set(D["formats"]["match"]["levels"]) and not set(lv) & set(D["official"]["levels"])
    assert not any(k.endswith("L21") for k in D["official"]["hidden_seeds"]["counts"])
    assert "practice_player" in D["package"]["private_official"]
    S, m = _build(level=1)
    spec = json.dumps(S.spec(m.cfg, "A", m))
    assert "practice_player" not in spec and "refpartner" not in spec.lower()
    S, m = _build("duel", level=21)
    assert not m.partner and m.g.opp_level is None
    for d in sorted((REPO / "tasks").glob("tabletennis_g1-*")):     # the source tree (no tasks/ in a simulator)
        for f in ("instruction.md", "taskspec.json", "task.toml"):
            if (d / f).exists():
                t = (d / f).read_text()
                assert "L21" not in t and "level 21" not in t and "platform_levels" not in t, (d.name, f)
