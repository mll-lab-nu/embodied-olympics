"""tennis_g1's tests (run in the sport's image, repo root on the path; core/testkit.py runs the [[exploits]] tests).

  b9            the feasibility gate's record (tests/b9_record.json, built by tests/b9.py from tests/b9/): measured
                with the trained controller on this revision's venue
  exploits      E1-E10 of sport.toml
  physics       the ball's ITF rebound, the players' ball model = the simulator's, the toolkit's robot = the match's
  determinism   two in-process games of the same inputs give the same digest; a replay of the recorded command rows
                (the platform side's included) gives the live game's digest without planning
"""
from __future__ import annotations

import json
import math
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

B9_RECORD = HERE / "b9_record.json"


def _build(fmt="match", seed=1, level=1, first="A", walkers=False):
    """walkers: the seats' robots on their walkers (walk_off_seats = []), for a test of the world's own mechanics that
    needs a standing robot without a program; tennis_g1-7's seats are given nothing (sim/nothing.py)."""
    import plugin
    seats = ("A",) if fmt == "match" else ("A", "B")
    cfg = MatchConfig(sport="tennis_g1", format=fmt, seats=seats, seed=seed, first=first, level=level,
                      action_level="low", params={"walk_off_seats": []} if walkers else {})
    return plugin.SPORT, plugin.SPORT.build(cfg)


def _layer():
    import plugin
    return plugin.SPORT.action_layer("low")


def _until(m, cond, n_max=3000):
    for _ in range(n_max):
        if cond():
            return True
        m.step()
        if m.phase().state == "unit_over":
            m.resume()
    return cond()


def _serve_in_play(m, side="A", v=None):
    """The serve of `side` struck at once (a synthetic strike of the projected toss, after its bounce with the drop
    serve: the referee's state as after the server's hit; for the tests that need the ball in play)."""
    g = m.g
    _until(m, lambda: g.k >= g.rs["sv"]["open_k"])
    import court as CO
    pel = g.pelvis_own(side)
    r = g.toss(side, [pel[0] - 0.4, -CO.COURT_Y - 0.15, 1.0], 0.0)
    assert "toss" in r, r
    _until(m, lambda: g.rs["state"] == "toss")
    import referee as RF
    if RF.DROP_SERVE:                                              # D13: struck after its bounce behind the baseline
        _until(m, lambda: g.rs["sv"]["drop_bounced"] and g.W.b_v[2] > 0, 400)
    import g1world as GW
    vw = GW.own(side, np.asarray(v if v is not None else [0.0, 6.0, 3.0], float))
    g.W.ball_set(g.W.b_p, tuple(vw))
    g._serve_event({"kind": "hit", "side": side, "speed": float(np.linalg.norm(vw)), "racket_speed": 0.0,
                    "pos": list(g.W.b_p), "offcentre": 0.0, "t": g.d.time, "k": g.k})
    assert g.rs["state"] == "live"


# ------------------------------------------------------------------------------------------------ B9
def test_b9_feasibility_record():
    """The feasibility gate (release plan 4.2 item 1; tests/b9.py): the record is MEASURED on this revision's default
    venue with the trained controller, and recomputing it from its evidence (tests/b9/, byte-identical gzipped copies
    of the runs' result JSONs) gives the record; its gate set returns >= 90 % of the good serves."""
    import court as CO
    sys.path.insert(0, str(HERE))
    import b9
    rec = json.loads(B9_RECORD.read_text())
    assert rec["status"] == "measured" and rec["venue"] == CO.VENUE_ID
    fresh = b9.build()
    assert fresh["sets"] == rec["sets"] and fresh["evidence_sha256"] == rec["evidence_sha256"], "re-run tests/b9.py record"
    assert fresh["gate_set"] == rec["gate_set"]
    g = rec["sets"][rec["gate_set"]]
    assert g["return_of_serve"]["rate"] >= rec["gate"]["min"] == b9.GATE, g["return_of_serve"]
    assert g["serves_good"] == g["serves_total"] > 0
    for v in rec["sets"]["ladder_game"]["source"], *rec["sets"]["ladder_rally"]["source"]:
        assert b9.load(v)["summary"]["venue"]["court_y"] == CO.COURT_Y         # the evidence is this court's
    assert rec.get("reproduction", {}).get("identical_points_to_ladder_game", True)


# ------------------------------------------------------------------------------------------------ exploits
def test_exploit_bad_commands_are_refused():
    S, m = _build()
    L = _layer()
    for body in ({}, {"type": "joints"}, {"type": "joints", "q": [0.0] * 28}, {"type": "joints", "q": [float("nan")] * 29},
                 {"type": "joints", "q": [[0.0] * 29] * 301}, {"type": "joints", "q": [0.0] * 29, "kp": [1.0] * 3},
                 {"type": "joints", "q": [0.0] * 29, "tau": [0.0] * 29},
                 {"type": "walk", "v": [1, 2]}, {"type": "toss", "pos": [0, 0], "height": 0.3}, {"type": "fly"}):
        try:
            L.parse("A", body, m, {})
        except Refused:
            continue
        raise AssertionError(f"accepted: {body}")


def test_exploit_targets_are_saturated():
    """A target far from the target in force is followed at the joints' speed limits; negative gains are refused, a kp
    above the simulator's stability bound is clipped to it and reported (#417: no realism cap on the gains);
    feed-forward torques are refused."""
    S, m = _build()
    g = m.g
    R = g.W.robots["A"]
    assert m.apply("A", {"type": "joints", "q": R.arb.q_b.tolist(), "kp": 50.0, "kd": 2.0}).get("command")
    m.step()
    q0 = R.arb.q_b.copy()
    assert m.apply("A", {"type": "joints", "q": (q0 + 3.0).tolist(), "kp": 50.0, "kd": 2.0}).get("command") == "joints"
    m.step()
    step = np.abs(R.arb.q_b - q0)
    assert (step <= R.arb.speed * 0.01 + 1e-9).all(), step.max()
    assert "rejected" in m.apply("A", {"type": "joints", "q": q0.tolist(), "kp": -1.0})
    assert m.apply("A", {"type": "joints", "q": q0.tolist(), "kp": float(R.arb.kp_max.max() * 2)}).get("command")
    m.step()
    assert np.allclose(R.arb.kp, R.arb.kp_max) and sum(R.arb.gain_clipping()["kp"].values()) >= 1
    assert R.arb.command(g.d, q=q0, tau=np.zeros(29)) is not None


def test_exploit_no_hidden_state():
    S, m = _build()
    for _ in range(5):
        m.step()
    o = json.dumps(m.observe("A"))
    for k in ("ball_pos", "ball_vel", "spin", "seed", "qpos", "opp_", "b_p"):
        assert k not in o, k
    assert "seed" not in json.dumps(S.spec(m.cfg, "A", m))


def test_exploit_never_serving_is_disqualified():
    """Two players that never serve (format duel): B, the second server, reaches its third undue-delay fault first
    (point 3) and loses the match."""
    S, m = _build(fmt="duel")
    g = m.g
    _until(m, lambda: g.done, 9000)
    assert g.done and g.disqualified == "B" and g.winner == "A" and g.decided_by == "undue_delay", \
        (g.score, g.delay_faults, g.decided_by)
    assert g.delay_faults == {"A": 2, "B": 3}
    assert all("undue_delay" in p["how"] for p in g.points)


def test_exploit_toss_rules():
    """Out of turn (409), out of reach (400) and, with the drop serve on (D13, the default), any height but 0 (400)
    refused at parse; not at rest refused at the effect; a drop that bounces twice without a swing is dropped again
    (Rule 19 Case 1); one bouncing twice while a swing (a joint plan) runs is a fault (missed_toss)."""
    import plugin
    import referee as RF
    assert RF.DROP_SERVE is True
    S, m = _build(fmt="duel", walkers=True)
    g = m.g
    L = _layer()
    y_ok = -CO_COURT_Y() - 0.2                                     # 0.2 m behind the baseline
    try:
        L.parse("B", {"type": "toss", "pos": [0.0, y_ok, 1.0], "height": 0.0}, m, {})
        raise AssertionError("B tossed out of turn")
    except Refused as e:
        assert e.code == 409
    _until(m, lambda: g.k >= g.rs["sv"]["open_k"])
    pel = g.pelvis_own("A")
    for bad, h in (([pel[0], -CO_COURT_Y() + 0.5, 1.0], 0.0), ([pel[0] + 2.0, y_ok, 1.0], 0.0),
                   ([pel[0], y_ok, 2.5], 0.0), ([pel[0] - 0.4, y_ok, 1.0], 0.3)):
        try:
            L.parse("A", {"type": "toss", "pos": bad, "height": h}, m, {})
            raise AssertionError(f"toss {bad} height {h} accepted")
        except Refused as e:
            assert e.code == 400
    R = g.W.robots["A"]
    g.d.qvel[R.root_v:R.root_v + 2] = [0.5, 0.0]                  # not at rest
    assert "rejected" in m.apply("A", {"type": "toss", "pos": [pel[0] - 0.4, y_ok, 1.0], "height": 0.0})
    g.d.qvel[R.root_v:R.root_v + 2] = 0.0
    assert "toss" in m.apply("A", {"type": "toss", "pos": [pel[0] - 0.4, y_ok, 1.0], "height": 0.0})
    _until(m, lambda: g.serve_log[-1].get("verdict") is not None, 600)
    assert g.serve_log[-1]["verdict"] == "dropped" and g.rs["serve_no"] == 1 and g.rs["sv"]["phase"] == "open"
    # the drop again (on its left: out of the racket's way), now with a swing under way (a joint plan swinging the
    # right arm)
    assert "toss" in m.apply("A", {"type": "toss", "pos": [pel[0] - 0.4, y_ok, 1.0], "height": 0.0})
    q = R.arb.q_b.copy()
    rows = []
    for i in range(60):
        r = q.copy()
        r[22] = q[22] - 1.4 * math.sin(math.pi * i / 59.0)          # the shoulder's pitch: the racket up and back
        rows.append(r[12:29].tolist())
    assert m.apply("A", {"type": "joints", "q": rows, "kp": 400.0, "kd": 10.0}).get("command") == "joints"
    _until(m, lambda: g.rs["serve_no"] == 2 or g.points, 600)
    assert any(s.get("code") == "missed_toss" for s in g.serve_log), g.serve_log
    assert plugin.REVISION


def CO_COURT_Y():
    import court as CO
    return CO.COURT_Y


def test_drop_serve_switch():
    """D13 (the switch, ON by default since revision tennis_g1-2): a drop must have height 0; the dropped ball's bounce
    behind the baseline is the method's (no fault), a strike before it is a fault; off, the referee is the plain Rule
    16 one (a toss with height is accepted)."""
    import referee as RF
    assert RF.DROP_SERVE is True
    y_ok = -CO_COURT_Y() - 0.2
    assert RF.toss_problem([0.5, y_ok, 1.0], 0.3, [0.45, -CO_COURT_Y() - 0.4]) is not None
    assert RF.toss_problem([0.5, y_ok, 1.0], 0.0, [0.45, -CO_COURT_Y() - 0.4]) is None
    S, m = _build(fmt="duel", walkers=True)
    g = m.g
    _until(m, lambda: g.k >= g.rs["sv"]["open_k"])
    pel = g.pelvis_own("A")
    assert "toss" in m.apply("A", {"type": "toss", "pos": [pel[0] - 0.4, y_ok, 1.0], "height": 0.0})
    _until(m, lambda: g.rs["sv"]["drop_bounced"] or g.serve_log[-1].get("verdict"), 300)
    assert g.rs["sv"]["drop_bounced"] and g.serve_log[-1].get("verdict") is None, g.serve_log[-1]
    # a strike before the bounce: a fault
    S, m = _build(fmt="duel", walkers=True)
    g = m.g
    _until(m, lambda: g.k >= g.rs["sv"]["open_k"])
    pel = g.pelvis_own("A")
    assert "toss" in m.apply("A", {"type": "toss", "pos": [pel[0] - 0.4, y_ok, 1.0], "height": 0.0})
    _until(m, lambda: g.rs["state"] == "toss")
    g._serve_event({"kind": "hit", "side": "A", "speed": 5.0, "racket_speed": 4.0, "pos": list(g.W.b_p),
                    "offcentre": 0.0, "t": g.d.time, "k": g.k})
    assert g.serve_log[-1]["code"] == "drop_not_bounced", g.serve_log[-1]
    saved = RF.DROP_SERVE
    try:
        RF.DROP_SERVE = False                                      # the switch off: a toss with height is legal
        assert RF.toss_problem([0.5, y_ok, 1.0], 0.3, [0.45, -CO_COURT_Y() - 0.4]) is None
    finally:
        RF.DROP_SERVE = saved


def test_venue_switches_are_complete():
    """Every venue gives every parameter the world and referee read (court, net, ball, spots); the athlete venue's
    ball keeps 0.825 of its tangential speed on a bounce and 0.745 of its normal speed."""
    import court as CO
    import ball as BL
    keys = {"court_x", "court_y", "service_y", "net_centre", "net_post", "post_out", "stick_r", "runback", "runside",
            "serve_spot", "receive_spot", "bounces", "ball"}
    for vid, v in CO.VENUES.items():
        assert keys <= set(v), (vid, keys - set(v))
        b = CO.BALLS[v["ball"]]
        assert {"mass", "radius", "c_d", "e_court", "mu_court", "e_strings", "rebound"} <= set(b), vid
    assert CO.VENUES["athlete"]["net_centre"] == 0.914 and CO.BALLS["yellow_athlete"]["e_court"] == 0.745
    saved = BL.RETENTION, BL.E_COURT
    try:
        BL.RETENTION, BL.E_COURT = 0.825, 0.745
        v2, w2 = BL.court_bounce((2.0, 1.0, -3.0), (0.0, 10.0, 0.0))
        assert np.allclose(v2, (1.65, 0.825, 2.235)) and np.allclose(w2, (0.0, 10.0, 0.0))
    finally:
        BL.RETENTION, BL.E_COURT = saved
    assert CO.HAND == "tennis_racket_athlete" and CO.RACKET["strung"] == (0.12, 0.17)


def test_default_venue_is_the_ladder_court():
    """Revision tennis_g1-2 (G0, D13, G3): the default venue is EXACTLY the court of the court ladder that the trained
    controller passed (eo/train/harness/sweep.sh "11.0x5.5_n080 5.5 2.75 0.80", g1game_drive.py set_venue), inside
    the red court's range of ITF Appendix VIII; the drop serve is on, and the device limits (D2) admit the trained
    serve's drop (1.3 m high, 0.30 m ahead and 0.50 m right of the pelvis at the server's spot). The receiver
    (tennis_g1-10, G3): 3.5 m from the net at the centre of the serve's service court, 0.5 x the half width (1.375 m)
    from the centre line on the half of the point."""
    import court as CO
    import referee as RF
    v = CO.VENUES[CO.VENUE_ID]
    assert CO.VENUE_ID == "red_g1" and CO.BALL is CO.BALLS["yellow"]
    want = dict(court_x=2.75, court_y=5.5, service_y=round(6.40 / 11.885 * 5.5, 4), net_centre=0.80, net_post=0.80,
                post_out=0.914, stick_r=0.0375, runback=3.0, runside=1.5, serve_spot=(0.45, 0.40),
                receive_spot=(1.375, round(3.5 - 5.5, 3)), bounces=1, ball="yellow")
    assert {k: v[k] for k in want} == want, {k: v[k] for k in want}
    assert 10.97 <= 2 * CO.COURT_Y <= 12.80 and 4.27 <= 2 * CO.COURT_X <= 6.10 and 0.800 <= CO.NET_H <= 0.838
    assert CO.net_top(0.0) == CO.net_top(CO.NET_POST) == 0.80                 # flat: the posts not raised (G0)
    assert RF.DROP_SERVE is True and RF.RECEIVE_SPOT == (1.375, 3.5)          # the receiver 3.5 m from the net (G3)
    assert RF.RECEIVE_SPOT[0] == 0.5 * CO.COURT_X                             # ... at its service court's centre
    for half, sign in (("right", 1.0), ("left", -1.0)):                       # the serve's service court: the server's
        x, y = RF.spot("receiver", half)                                      # half "right" (x > 0 in its frame) is
        assert (x, y) == (sign * 1.375, -3.5)                                 # the receiver's x > 0 too (diagonal)
        assert CO.describe()["spots"]["receiver"] == [1.375, -3.5]
    pel = RF.spot("server", "right")
    for half in ("right", "left"):
        pel = RF.spot("server", half)
        pos = [pel[0] + 0.50, min(pel[1] + 0.30, -CO.COURT_Y - 0.0335 - 0.02), 1.3]
        assert RF.toss_problem(pos, 0.0, pel) is None, (half, pos, RF.toss_problem(pos, 0.0, pel))


def test_racket_self_collision_pairs():
    """The racket is the sport's own (seat/lib/g1_racket.py, no bodies/hands entry): in the match's model both robots
    have the library's self-collision pairs with the racket as the right arm's tool (tool x own arm, tool x trunk and
    legs, tool x the other arm), as a library hand would; the robot's monitor finds them by its tag."""
    import g1world as GW
    import mujoco as mj
    m = GW.model()
    for s in GW.SIDES:
        pre = GW.PREFIX[s]
        names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_PAIR, i) or "" for i in range(m.npair)]
        mine = [i for i, n in enumerate(names) if n.startswith(pre + "selfcol_")]
        hand = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, pre + "hand")
        racket = [i for i in mine if hand in (m.geom_bodyid[m.pair_geom1[i]], m.geom_bodyid[m.pair_geom2[i]])]
        other = {mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g]))
                 for i in racket for g in (m.pair_geom1[i], m.pair_geom2[i])} - {pre + "hand"}
        assert len(racket) >= 60, (s, len(racket))
        assert {pre + "torso_link", pre + "right_elbow_link", pre + "left_wrist_yaw_link", pre + "right_knee_link"} \
            <= other, sorted(other)[:10]
        assert m.body_mass[hand] == 0.3


def test_exploit_reflex_and_fall_refuse_commands():
    S, m = _build()
    g = m.g
    R = g.W.robots["A"]
    R.hold, R.hold_until, R.reflex = R.arb.q_b.copy(), g.d.time + 1.0, (g.d.time, "speed")
    assert "rejected" in m.apply("A", {"type": "joints", "q": R.arb.q_b.tolist()})
    R.hold, R.hold_until, R.reflex, R.fallen = R.arb.q_b.copy(), None, None, True
    assert "rejected" in m.apply("A", {"type": "walk", "v": [0.0, 0.0, 0.0]})


def test_exploit_net_touch_loses():
    """With the ball in play, robot B placed with its racket through the net plane touches the net (a solid body:
    the contact pushes back): B loses the point (ITF Rule 24 g)."""
    S, m = _build(fmt="duel", walkers=True)
    g = m.g
    _serve_in_play(m, "A")
    g.W.robots["B"].place(g.d, (0.0, -0.45))
    g.W.settle()
    n = len(g.points)
    _until(m, lambda: len(g.points) > n, 50)
    p = g.points[-1]
    assert p["loser"] == "B" and "24 g" in p["how"], p
    assert g.W.robots["B"].f_net >= 0.0


def test_exploit_racket_law_has_no_gain():
    """The gain probe: (1) the impact law on random inputs (racket velocity, ball velocity and spin, the robot's
    effective mass, off-centre): the exit speed <= (1 + e) |v_racket . n| + e |v_in . n| + the tangential speeds
    + 0.3 m/s, the normal exit <= (1 + e) v_racket,n + e |v_in,n|; (2) in the world, a racket swung through balls:
    every hit keeps the bound, and its reaction impulse is applied to the racket."""
    import ball as BL
    rng = np.random.default_rng(3)
    for _ in range(2000):
        n = rng.normal(size=3); n /= np.linalg.norm(n)
        vr = rng.normal(size=3) * 6.0
        vin = rng.normal(size=3) * 8.0
        w = rng.normal(size=3) * 60.0
        if (vin - vr) @ n >= 0:
            continue
        v_out, w_out, e, eA, J = BL.racket_impact(vin, w, n, vr, float(rng.uniform(0, 1)), float(rng.uniform(0.1, 5)))
        vrn, vin_n = float(vr @ n), float(vin @ n)
        assert float(np.asarray(v_out) @ n) <= BL.gain_bound(vin_n, vrn) + 1e-9, (vr, vin)
        bound = (1 + BL.E_STRINGS) * abs(vrn) + BL.E_STRINGS * abs(vin_n) + \
            np.linalg.norm(vin - vin_n * n) + np.linalg.norm(vr - vrn * n) + 0.3
        assert np.linalg.norm(v_out) <= bound + 1e-9
        assert eA <= e + 1e-12 and e <= BL.E_STRINGS + 1e-12
        assert np.allclose(J, BL.BALL_M * (np.asarray(v_out) - vin))
    # (2) in the world: a ball shot at robot A's racket, the racket still and then swung (the waist turning)
    import g1world as GW
    W = GW.World(("A",))
    R = W.robots["A"]
    q = R.arb.q_b.copy()
    rows = []
    for i in range(60):
        r = q.copy()
        r[12] = q[12] + 0.8 * min(1.0, max(0.0, (i - 20) / 25.0))     # still for 0.2 s, then the waist turns
        rows.append(r.tolist())
    assert R.command(W.d, q=rows, kp=[700.0] * 12 + [500.0] * 3 + [400.0] * 14, kd=10.0) is None
    hits, applied = [], []

    def scan(events):
        hits.extend(e for e in events if e["kind"] == "hit")
        applied.append(float(np.linalg.norm(W.d.xfrc_applied[R.hand][:3])))
    for i in range(60):
        if i in (5, 35):                                            # a ball 4 cm in front of the strings, at 6 m/s
            c, Rr = R.racket_pose(W.d)
            W.ball_set(c + Rr[:, 0] * (BL.BALL_R + 0.04), -Rr[:, 0] * 6.0)
            n_hits = len(hits)
        W.step(scan)
        if i in (8, 38):
            assert len(hits) > n_hits, f"the probe's ball missed the strings at step {i}"
    assert len(hits) == 2 and max(applied) > 0.0                    # the reaction acted on the racket
    for h in hits:
        nn = np.asarray(h["normal"]); vr = np.asarray(h["racket_vel"]); vin = np.asarray(h["v_in"])
        vo = np.asarray(h["v_out"])
        assert float(vo @ nn) <= BL.gain_bound(float(vin @ nn), float(vr @ nn)) + 1e-6, h
        assert np.linalg.norm(vo) <= (1 + BL.E_STRINGS) * np.linalg.norm(vr) + BL.E_STRINGS * np.linalg.norm(vin) \
            + 0.3, h
        assert h["e_apparent"] < h["e"] and h["m_eff"] > 0.05
        J = np.asarray(h["impulse"])
        assert abs(np.linalg.norm(J) - BL.BALL_M * np.linalg.norm(vo - vin)) < 1e-3
    assert hits[1]["racket_speed"] > hits[0]["racket_speed"] + 0.3  # the second hit met a moving racket


def test_exploit_termination_bound():
    """sport.toml [termination] = the referee's guards, and the world keeps them: (a) the 40-unit guard (every point
    replayed: lets count), (c) a point is replayed at UNIT_CAP_S, (b) the game-time guard at MAX_SIM_S inside a point
    (the caps shortened to keep the test short; the code paths are the real ones)."""
    import tomllib
    import referee as RF
    decl = tomllib.loads((SPORT / "sport.toml").read_text())["termination"]
    assert decl["max_units"] == RF.MAX_UNITS and decl["max_sim_s"] == RF.MAX_SIM_S
    assert RF.UNIT_CAP_S < decl["max_unit_sim_s"] and decl["max_sim_s"] <= decl["max_units"] * decl["max_unit_sim_s"]
    saved = (RF.SERVE_CLOCK_S, RF.MAX_SIM_S, RF.UNIT_CAP_S)
    try:
        RF.SERVE_CLOCK_S, RF.UNIT_CAP_S = 30.0, 3.0                 # (a) + (c): every point a replay at 3 s
        S, m = _build(fmt="duel")
        g = m.g
        _until(m, lambda: g.done, 20000)
        assert g.done and g.decided_by == "guard_level" and len(g.points) == RF.MAX_UNITS, (len(g.points), g.decided_by)
        assert all(p["let"] and "D9" in p["how"] for p in g.points)
        assert all((p["step"] - p["k0"]) * 0.01 <= 3.0 + 0.011 for p in g.points)
        assert g.winner is None and g.level and g.level_why == "points"   # no point won: level (D8, tennis_g1-6)
        RF.SERVE_CLOCK_S, RF.UNIT_CAP_S, RF.MAX_SIM_S = saved[0], saved[2], 12.0     # (b)
        S, m = _build(fmt="duel")
        _until(m, lambda: m.g.done, 5000)
        assert m.g.done and abs(m.g.k * 0.01 - 12.0) < 0.011, m.g.k
        assert (m.g.decided_by, m.g.level_why) in (("guard", None), ("guard_level", "game_time")), m.g.decided_by
    finally:
        RF.SERVE_CLOCK_S, RF.MAX_SIM_S, RF.UNIT_CAP_S = saved


def test_exploit_failsafe_stands():
    """Match.failsafe, never zero torque: a seat's robot (nothing given, tennis_g1-7) holds its last joint targets by
    plain PD at the gains in force; a robot on its walker (the platform's) gets a walk command of zero and stays up
    for 3 s after its program left in the middle of a joint command."""
    S, m = _build()
    R = m.g.W.robots["A"]
    q = R.arb.q_b.copy()
    q[22] -= 0.8
    m.apply("A", {"type": "joints", "q": q.tolist()})
    for _ in range(20):
        m.step()
    fs = m.failsafe("A", "stop")
    assert fs["type"] == "joints" and len(fs["q"]) == 29 and len(fs["kp"]) == 29
    assert "rejected" not in m.apply("A", fs)
    m.step()
    assert R.arb.owner["legs"] == "plan" and R.arb.walker_usage()["walker_steps"] == 0
    assert np.max(np.abs(m.g.d.ctrl[R.arb.aid])) > 1.0               # torques are applied (not a limp robot)
    S, m = _build(walkers=True)
    g = m.g
    R = g.W.robots["A"]
    q = R.arb.q_b.copy()
    q[22] -= 0.8
    m.apply("A", {"type": "joints", "q": q.tolist()})                # every joint the agent's (the legs too)
    for _ in range(20):
        m.step()
    fs = m.failsafe("A", "stop")                                   # (A not given nothing here)
    assert fs == {"type": "walk", "v": [0.0, 0.0, 0.0]}
    assert "rejected" not in m.apply("A", fs)
    for _ in range(300):
        m.step()
    assert not R.fallen and R.arb.owner["legs"] == "walk"
    assert np.max(np.abs(g.d.ctrl[R.arb.aid])) > 1.0


# ------------------------------------------------------------------------------------------------ physics
def test_ball_rebound_and_models_agree():
    """The venue's ball rebounds within the ITF range in this simulator; the players' ball model (the baseline's) is
    the simulator's; the toolkit's robot is the match's (ready pose, racket)."""
    import ball as BL
    import court as CO
    import g1world as GW
    lo, hi = CO.BALL["rebound"]
    assert lo <= BL.drop_rebound(BL.E_COURT) <= hi
    sys.path.insert(0, str(SPORT / "lowlevel" / "baseline"))
    sys.path.insert(0, str(SPORT / "seat" / "lib"))
    import ballmodel
    import g1_robot_sim
    import g1bot
    bm = ballmodel.BallModel.from_spec(g1bot.default_spec())
    rng = np.random.default_rng(5)
    for _ in range(5):
        p = np.array([rng.uniform(-2, 2), rng.uniform(-5, -1), rng.uniform(0.5, 1.5)])
        v = np.array([rng.uniform(-2, 2), rng.uniform(5, 12), rng.uniform(0, 4)])
        w = rng.normal(size=3) * 30
        P, V, Wl, ev = BL.predict(p, v, w, n_max=1500, stop_bounces=1)
        P2, V2, b2, net = bm.rollout(p, v, w, n_max=len(P), stop_bounces=1)
        n = min(len(P), len(P2), *[e[0] for e in ev if e[1] in ("cord", "net")])   # (the cord: the sim's only)
        assert np.max(np.abs(P[:n] - P2[:n])) < 1e-9
    assert abs(bm.toss_vz(0.35) - BL.toss_vz(0.35)) < 1e-6
    assert np.array_equal(g1_robot_sim.READY_Q, GW.READY_Q) and g1_robot_sim.HAND == CO.HAND == GW.HAND


# ------------------------------------------------------------------------------------------------ determinism
def _play_platform(m, steps, record=None, replay=None):
    """Step a match as the Host does: the platform side's commands at each boundary (record them), or the recorded
    rows applied at their steps (a replay: never plans)."""
    for _ in range(steps):
        if replay is not None:
            for k, c in replay.get(m.k, []):
                m.apply("opponent", c)
        else:
            for side, c in m.platform_commands(m.k, wait=True):
                m.apply(side, c)
                if record is not None:
                    record.setdefault(m.k, []).append((m.k, c))
        m.step()
        if m.phase().state == "unit_over":
            m.resume()


def test_same_inputs_same_digest_and_replay():
    """Two live games (the platform's trained player planning in its own process: numpy on one BLAS thread, its
    camera tiles drawn there) give the same digest; a replay of the recorded command rows, without planning, gives
    it too."""
    digests = []
    rec = {}
    for i in range(2):
        S, m = _build(level=2, seed=5)
        _play_platform(m, 500, record=rec if i == 0 else None)
        digests.append(m.state_digest())
    assert digests[0] == digests[1]
    S, m = _build(level=2, seed=5)
    _play_platform(m, 500, replay=rec)
    assert m.state_digest() == digests[0]
    assert m.platform is not None and not m.platform.planning
    import builtin_players as bp
    assert bp.TrainedReference and bp.OpenReference


def test_platform_levels_at_seat_parity():
    """The official opponents (sim/platform_side.py LEVELS = sport.toml levels; tennis_g1-11: exactly three): L1, L2 the
    trained rally networks F1, F2b on the cameras, L3 c8 on the true ball (level 4 until tennis_g1-10; the camera F3
    level 3 of then dropped), all with the S1C2 drop serve; every command carries its
    decision step and takes effect at decision + L + the level's own delay_steps (tennis_g1-6, option 1: 2 steps by
    design, the timing the networks were fine-tuned for; the seat's rule is r + L, L = 0: core 0.5.0, no D; without a
    wall clock the core receives it at the step the level hands it over); L1, L2 decide on camera frames exactly camera_latency_steps
    old (the seat's latency), L3 on the truth of the decision step (sport.toml [[asymmetry]] TG1L3); the ball
    each plays is flown on to its command's effect step (LEVELS ball_lead_steps = delay_steps, as tennis_g1-4/5's lead
    D + L and the 2026-10-29 level table; 2026-11-01: at the decision step's ball L1-L2 levelled out)."""
    import tomllib
    import platform_side as PS
    decl = tomllib.loads((SPORT / "sport.toml").read_text())
    assert sorted(PS.LEVELS) == decl["formats"]["match"]["levels"] == decl["official"]["levels"]
    assert sorted(PS.LEVELS) == [1, 2, 3]                        # tennis_g1-11: exactly three official levels
    assert [PS.LEVELS[i]["rally"] for i in (1, 2, 3)] == ["rally_f1", "rally_f2b", "rally_c8"]
    assert all(PS.LEVELS[i]["ball"] == "camera" for i in (1, 2)) and PS.LEVELS[3]["ball"] == "truth"
    assert PS.LEVELS[3].get("seed_level") == 4                     # L3 plays bit for bit as the level 4 of before
    # tennis_g1-8 (the 11-03 recalibration): the levels' style (no timing or information lever)
    style = {i: (PS.LEVELS[i].get("ball_noise_m", 0.0), PS.LEVELS[i].get("aim_corner_p", 0.0)) for i in (1, 2, 3)}
    assert style == {1: (0.0, 0.0), 2: (0.02, 0.0), 3: (0.0, 0.1)}, style
    truth = [a for a in decl["asymmetry"] if a.get("channel") == "truth"]
    assert len(truth) == 1 and truth[0]["levels"] == [3]
    from core import spec as spec_mod
    assert "reaction_delay_steps" not in decl["timing"]           # core 0.5.0 refuses it (spec.check_removed)
    lat, L = decl["observation"]["latency_steps"], spec_mod.layer_delay(decl, "low")
    assert L == 0
    assert all(PS.LEVELS[i]["delay_steps"] == 2 for i in (1, 2, 3))
    assert all(PS.LEVELS[i]["ball_lead_steps"] == PS.LEVELS[i]["delay_steps"] for i in (1, 2, 3))
    for level in (1, 3):
        S, m = _build(level=level, seed=3)
        assert m.platform._init()["lead"] == L + PS.LEVELS[level]["ball_lead_steps"] == 2   # the player's ball lead
        seen = []
        for _ in range(160):
            for side, c in m.platform_commands(m.k, wait=True):
                assert c["decided_step"] + L + PS.LEVELS[level]["delay_steps"] == m.k, (c["decided_step"], m.k)
                seen.append(c["info_steps"])
                m.apply(side, {k: v for k, v in c.items() if k not in ("decided_step", "info_steps")})
            m.step()
        assert seen
        for info in seen:
            if level == 3:
                assert info["truth"] == info["state"]
            elif "camera" in info:
                assert info["state"] - info["camera"] == lat, info



def test_reference_program_is_f3():
    """Our reference program (builtin_players.TrainedReference, the oracle) and the trained player's defaults play
    F3 + S1C2 (since tennis_g1-5; the networks of the camera level 3 of tennis_g1-5..10, dropped from the levels in
    tennis_g1-11), with the levels' drop serve, so the reference stays the same program when the levels change."""
    import inspect
    import platform_side as PS
    import builtin_players as bp
    sys.path.insert(0, str(SPORT / "trained"))
    import g1player as gp
    for f in (bp.TrainedReference.__init__, gp.Player.__init__):
        ps = inspect.signature(f).parameters
        assert (ps["rally"].default, ps["serve"].default) == ("rally_f3", "serve_s1c2"), f
    assert all(PS.LEVELS[i]["serve"] == "serve_s1c2" for i in PS.LEVELS)


def test_screening_frames_are_as_old_as_a_match_delivers_them():
    """tennis_g1-8 (lever 0): in process (stage 5's reference hook, screen/reference.py -> screen/hooks.py) a seat's
    camera frames are those a real match delivers: the newest at least [observation] latency_steps old, the same
    snapshots a platform level reads at that step (sim/platform_side.py); before, the in-process seat saw the frame of
    the step itself (0 steps old) and the reference's drop serve came out slower and shorter than the levels'."""
    import importlib.util
    import tomllib
    import referee as RF
    decl = tomllib.loads((SPORT / "sport.toml").read_text())
    lat = int(decl["observation"]["latency_steps"])
    assert decl["reference"]["match"] == "screen.reference:match" and "hooks.py" in (SPORT / "screen" / "reference.py").read_text()
    spec = importlib.util.spec_from_file_location("tennis_g1_screen_hooks", SPORT / "screen" / "hooks.py")
    H = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(H)
    _, m = _build("duel")
    raw = m.camera_job("A")[1]["view_steps"]
    H.patch_match(m, "reference", {})
    for _ in range(40):
        m.step()
        steps = m.camera_job("A")[1]["view_steps"]
        hist = [h for h in m.g.hist if h["k"] <= m.g.k - lat]          # as sim/platform_side.py selects for a level
        if hist:
            want = [int(hist[max(0, len(hist) - 1 - b)]["k"]) for b in reversed(RF.VIEW_BACK)]
            assert steps == want and steps[-1] <= m.g.k - lat, (m.g.k, steps, want)
    assert m.g.k >= 2 * lat and raw is not None


def test_trained_players_keep_their_timing():
    """Option 1 (tennis_g1-6, 2026-10-31): every trained player schedules its commands 2 control steps after the state
    it decided on, the timing its networks were fine-tuned for: the platform's levels (LEVELS delay_steps, tested in
    test_platform_levels_at_seat_parity) and our reference program on the seat (TrainedReference.DELAY_STEPS, its own
    program's choice: without a wall clock the command decided at k is the one it returns at k + 2; the seat itself
    keeps the platform's timing, L = 0). Since tennis_g1-9 the practice player (practice_player/strong.py, level 3's
    networks with its own corner aim since tennis_g1-11, in its own code and network file) keeps the same 2 steps
    (HOLD_STEPS; tests/test_npc.py test_strong_is_level3s_program); it imports no official module and loads only its own network file."""
    import inspect
    import platform_side as PS
    import builtin_players as bp
    from core import local
    assert bp.TrainedReference.DELAY_STEPS == PS.LEVELS[3]["delay_steps"] == 2
    assert bp.TrainedReference.BALL_LEAD_STEPS == PS.LEVELS[3]["ball_lead_steps"] == 2   # its ball: level 3's lead
    S, m = _build(seed=4)
    pl = local.make_players(S, m.cfg, {"A": "reference"}, plugin=str(SPORT / "plugin.py"))["A"]
    assert pl.player.lead == 2                                         # L (0) + BALL_LEAD_STEPS
    views = local.Views(S, m.cfg, m, {}, False, str(SPORT / "plugin.py"))
    decided, returned, alive = {}, [], []                             # alive: no id() reused
    for _ in range(80):
        k = m.k
        v = views.view("A", {"phase": "running", "world": "running", "step": k, "t_sim": k * m.dt, "done": False})
        before = {id(h[2]) for h in pl.held}
        body = pl.act(v)
        for h in pl.held:
            if id(h[2]) not in before:
                decided[id(h[2])] = (k, h[0])
                alive.append(h[2])
        if body is not None:
            returned.append((k, id(body)))
            assert "rejected" not in m.apply("A", body), body
        m.step()
        m.step()
    assert len(returned) >= 10
    for k, i in returned:
        kd, due = decided[i]
        assert due == kd + 2 and k == due, (kd, due, k)
    import ast
    for f in (SPORT / "practice_player").glob("*.py"):                  # the practice player: its own code only
        mods = {(a.name if isinstance(n, ast.Import) else n.module or "").split(".")[0]
                for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, (ast.Import, ast.ImportFrom))
                for a in (n.names if isinstance(n, ast.Import) else [n])}
        assert not mods & {"g1policy", "g1player", "camball", "torch", "onnxruntime"}, (f.name, mods)
    sys.path.insert(0, str(SPORT / "practice_player"))
    import strong as ST
    assert ST.StrongPartner.HOLD_STEPS == PS.LEVELS[3]["delay_steps"] == 2
    assert ST.StrongPartner.LEAD_STEPS == PS.LEVELS[3]["ball_lead_steps"] == 2
    import tomllib
    decl = tomllib.loads((SPORT / "sport.toml").read_text())
    # BLACKBOX (the maintainer 11-04): the seat's texts state the bound (never earlier than a seat's act), not the
    # levels' own delay (README.md keeps it)
    op, name = decl["spec"]["opponent"], decl["formats"]["match"]["opponent_name"]
    l3 = next(a for a in decl["asymmetry"] if a["id"] == "TG1L3")["text"]
    assert "no earlier than" in op and "no earlier than" in l3
    assert not any("2 control steps" in t or "delay" in t for t in (op, name, l3))
    assert "DELAY_STEPS" in inspect.getsource(bp.TrainedReference.play)


def test_seat_toolkit_runs_from_its_own_files():
    """The seat's low-level files (sport.toml [seat.low] files, tennis_g1-7: the nothing-given seat's toolkit manifest,
    the GPU kit's twin of the G1 with its racket and its execution chain) are complete: copied alone into an
    /opt/robot-like tree, the twin loads without the repository and has the match's joints with Unitree's armature
    per motor, as the sport's robot-only simulator builds the robot."""
    import os
    import shutil
    import subprocess
    import tempfile
    import tomllib
    decl = tomllib.loads((SPORT / "sport.toml").read_text())
    low = decl["seat"]["low"]
    assert low["policies"] == [] and not low.get("run")
    with tempfile.TemporaryDirectory() as tmp:
        for dst, src in low["files"].items():
            assert dst.startswith("/opt/robot/"), dst
            t, s_ = Path(tmp) / dst[len("/opt/robot/"):], SPORT / src
            t.parent.mkdir(parents=True, exist_ok=True)
            (shutil.copytree if s_.is_dir() else shutil.copy)(s_, t)
        twin = Path(tmp) / "g1_tennis_robot_only.xml"
        code = (f"import mujoco as mj, json; m = mj.MjModel.from_xml_path({str(twin)!r}); "
                "print(json.dumps([m.nv, [round(float(x), 6) for x in m.dof_armature]]))")
        r = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp, capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, PYTHONPATH=""))
        assert r.returncode == 0, r.stderr[-2000:]
        import json
        nv, arm = json.loads(r.stdout.strip().splitlines()[-1])
        for p in (str(SPORT / "seat" / "lib"), str(SPORT.parent.parent)):
            if p not in sys.path:
                sys.path.insert(0, p)
        import g1_robot_sim as RS
        ref = RS.RobotSim().model
        assert nv == ref.nv and np.allclose(arm, ref.dof_armature, atol=1e-6)
        assert len(set(np.round(arm[6:], 6))) == 5, arm

def test_oracle_acts_pass_the_core_checks():
    """The oracle's acts pass the core's action checks (core.sport.parse_action: the published schema, then the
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
    for _ in range(200):
        v = views.view("A", {"phase": "running", "world": "running", "step": m.k, "t_sim": m.k * m.dt, "done": False})
        body = pl.act(v)
        if body:
            cmd = parse_action(L, "A", body, m, {})
            assert "rejected" not in m.apply("A", cmd), body["type"]
            n += 1
        m.step()
        m.step()
    assert n >= 3 and plugin.SPORT


# ------------------------------------------------------------------------------------------------ the level game (D1, D8)
def _end_point_won_by(m, winner):
    """The referee's end of a point won by `winner` (the point's own bookkeeping, as at the end of a rally)."""
    g = m.g
    g._pending_point = ({"A": "B", "B": "A"}[winner], f"test: {winner} wins the point")
    g._commit_point()


def _outcome(m, draws):
    from core import outcome
    return outcome.decide(m, sides=tuple(m.cfg.seats) if m.duel else ("A", "opponent"), draw_after="game" if draws else None)


def test_level_at_10_10_is_a_draw_or_a_coin_toss():
    """D1 (the owner, 2026-10-31): 10:10 ends the game level (each player has served 10 points). In format duel a
    fixture that allows a draw (MatchConfig.draws = "game", sport.toml [tiebreaks] draw_after) ends the match as a
    draw: winner None, decided_by "draw"; any other fixture goes to the last resort, the coin toss of the match seed.
    D14 (c): in format match the platform's level wins a level game (the seat must break its serve to win), whatever
    the fixture. The record says level (final.json level_end; won False); 11:9 is still a win."""
    import dataclasses
    import tomllib
    import referee as RF
    from core import outcome
    decl = tomllib.loads((SPORT / "sport.toml").read_text())
    tb = decl["tiebreaks"]
    assert tb["order"] == ["game", "coin_toss"] and tb["draw_after"] == "game" and tb["last_resort_in_prompt"] is True
    for fmt in ("match", "duel"):
        for draws in (False, True):
            S, m = _build(fmt=fmt, seed=7)
            if draws:
                m.cfg = outcome.with_draws(m.cfg, decl, True)
                assert m.cfg.draws == "game"
            g = m.g
            g.score = {"A": 10, "B": 9}
            g._start_point(g.k)
            _end_point_won_by(m, "B")
            to = None if fmt == "duel" else "B"                       # D14 (c): format match, the platform's level
            assert g.done and g.winner == to and g.level and g.level_why == "10:10" and g.decided_by == "level"
            assert m.phase().state == "finished"
            o = _outcome(m, draws)
            names = m.side_names
            rec = m.final_fields()["level_end"]
            assert rec["score"] == {names["A"]: 10, names["B"]: 10} and rec["why"] == "10:10"
            if fmt == "match":
                assert o.winner == names["B"] and o.decided_by == "game" and not o.draw, o
                assert rec["result"] == "level_to_opponent" and rec["coin_toss_winner"] is None
            elif draws:
                assert o.winner is None and o.decided_by == outcome.DRAW and o.draw, o
            else:
                assert o.decided_by == "coin_toss" and o.winner == names[RF.coin_toss(7, "A")] and not o.draw, o
            if fmt == "duel":
                assert rec["result"] == ("draw" if draws else "coin_toss")
                assert rec["coin_toss_winner"] == (None if draws else names[RF.coin_toss(7, "A")])
            if fmt == "match":
                assert m.final_fields()["won"] is False             # a level game is never counted as won
                m.platform.close()
    S, m = _build(fmt="duel", seed=7)                                 # 10:9 -> 11:9 wins; 9:9 -> 10:9 goes on
    m.g.score = {"A": 10, "B": 9}
    _end_point_won_by(m, "A")
    assert m.g.done and m.g.winner == "A" and m.g.decided_by == "game" and not m.g.level
    assert _outcome(m, True).winner == "A"
    S, m = _build(fmt="duel", seed=7)
    m.g.score = {"A": 9, "B": 9}
    _end_point_won_by(m, "A")
    assert not m.g.done and m.g.score == {"A": 10, "B": 9}
    assert RF.match_winner({"A": 7, "B": 5}) == "A" and RF.match_winner({"A": 7, "B": 6}) is None
    assert RF.level_end({"A": 10, "B": 10}) and not RF.level_end({"A": 9, "B": 9})


def test_level_at_the_bound_is_a_draw_or_a_coin_toss():
    """D8 at a level score (the points bound and the game-time bound, inside a point too) ends the game level as at
    10:10; ahead there, the player ahead wins (decided_by guard)."""
    import referee as RF
    for draws in (False, True):
        S, m = _build(fmt="duel", seed=11)
        g = m.g
        g.score = {"A": 3, "B": 3}
        g.points = [{"let": True}] * (RF.MAX_UNITS - 1)
        g._pending_point = (None, "test: a let")
        g._commit_point()
        assert len(g.points) == RF.MAX_UNITS and g.done and g.level and g.level_why == "points"
        assert g.decided_by == "guard_level" and g.winner is None
        o = _outcome(m, draws)
        assert (o.decided_by, o.winner) == (("draw", None) if draws else ("coin_toss", RF.coin_toss(11, "A"))), o
    S, m = _build(fmt="duel", seed=11)                                # the game-time bound inside a point, level
    g = m.g
    g.score = {"A": 2, "B": 2}
    g.k = int(round(RF.MAX_SIM_S / 0.01)) - 1
    m.step()
    assert g.done and g.level and g.level_why == "game_time" and g.winner is None, (g.decided_by, g.level_why)
    assert _outcome(m, False).decided_by == "coin_toss" and _outcome(m, True).decided_by == "draw"
    S, m = _build(fmt="duel", seed=11)                                # ahead at the bound: the player ahead wins
    g = m.g
    g.score = {"A": 2, "B": 4}
    g.k = int(round(RF.MAX_SIM_S / 0.01)) - 1
    m.step()
    assert g.done and not g.level and g.winner == "B" and g.decided_by == "guard"
    assert _outcome(m, True).winner == "B"


def test_coin_toss_is_seeded_and_fair():
    """The last resort: a coin drawn from the match seed alone (its own stream): the same side for the same seed and
    first server, whatever the game did; the first server wins it about half the time over seeds (and so does the
    other), in format match and duel alike."""
    import referee as RF
    n = 20000
    first_wins = sum(RF.coin_toss(s, "A") == "A" for s in range(n))
    assert abs(first_wins / n - 0.5) < 0.015, first_wins / n
    assert sum(RF.coin_toss(s, "B") == "B" for s in range(n)) == first_wins     # relative to the first server
    for s in (1, 2, 3, 101, 2 ** 62 + 12345):                               # deterministic (hidden-seed worlds too)
        assert RF.coin_toss(s, "A") == RF.coin_toss(s, "A")
    S, m1 = _build(fmt="duel", seed=5)
    S, m2 = _build(fmt="duel", seed=5)
    for _ in range(300):                                                     # the play does not move the coin
        m2.step()
    assert m1.g.coin_toss() == m2.g.coin_toss() == RF.coin_toss(5, "A")


def test_level_texts_for_the_fixtures():
    """The players' texts (the framework requires the last resort in the prompt): the published match task's winner
    line (tasks/<id>/instruction.md, framework/task/instruction.win_sentence: a fixture without draws) names the coin
    toss and says there are no draws; the sport's texts name the level game, the draw and the coin toss. (The
    framework's own rule, prompt_lint, runs in the generator and tools/check: a sport's tests import no framework
    module, tools/ci/check-sport-isolation.sh.)"""
    import tomllib
    decl = tomllib.loads((SPORT / "sport.toml").read_text())
    instr = (SPORT.parent.parent / "tasks" / "tennis_g1-match-engineer-standard" /
             "instruction.md").read_text()
    win = [x for x in instr.splitlines() if "10:10" in x and "coin" in x]
    assert win and any("there are no draws" in x for x in win), win
    for t in (decl["tiebreaks"]["text"], decl["spec"]["game_format"]):
        assert "10:10" in t and "coin" in t and "draw" in t and "last resort" in t
    d1 = next(x for x in decl["deviations"] if x["id"] == "D1")["text"]
    d8 = next(x for x in decl["deviations"] if x["id"] == "D8")["text"]
    assert "level" in d1 and "coin" in d1 and "level" in d8 and "coin toss" in d8


def test_level_boots_before_t0_in_real_time():
    """A real-time match (cfg.slowdown set: the match service) starts the level's player process at the build, before
    t0 (PlatformSide.warm_up; booting it at the first step skipped 148-154 decisions of every x1 game, kit (a) 11-03);
    local play (no slowdown) still starts it at first use."""
    import plugin
    cfg = MatchConfig(sport="tennis_g1", format="match", seats=("A",), seed=1, first="A", level=2,
                      action_level="low", slowdown=1.0)
    m = plugin.SPORT.build(cfg)
    try:
        assert m.platform.started is not None
        m.platform.started.result(timeout=300)
        assert m.platform.impl is not None
    finally:
        m.platform.close()
    S, m2 = _build(level=2)
    assert m2.platform.started is None


PP_TABLE_PENDING = False        # [devworld.practice_player] (TP's): black-boxed with the stronger practice player (TP's
#                                 branch tennis-g1-9-pp); False once merged


def test_seat_texts_keep_the_opponent_a_black_box():
    """BLACKBOX (the maintainer 11-04): sport.toml goes into every seat as it is (the practice tree; /spec and RULES.md
    from its texts), so no line of it (comments included) names how the platform's players decide: no network or
    level-program names, aim, ball-estimate noise, act delay or training (README.md keeps them). "trained" stays only
    as the reference library's name and the private file list."""
    import re
    import tomllib
    raw = (SPORT / "sport.toml").read_text()
    bad = re.compile(r"\bF1\b|\bF2b?\b|\bF3\b|BOSS|S1C2|\bC[123]\b|aim_corner|corner aim|ball_noise|ball noise|misjudg|"
                     r"fine-tun|g1player|g1policy|camball|rally network|rally policy|trained player|trained controller|"
                     r"DELAY_STEPS|ball_lead|2 control steps after")
    lines = raw.splitlines()
    i = next(n for n, x in enumerate(lines) if x.startswith("[devworld.practice_player]"))
    j = next(n for n, x in enumerate(lines) if n > i and x.startswith("["))
    pending = range(i, j) if PP_TABLE_PENDING else range(0)    # the practice player's table: its owner rewrites it
    hits = [(n + 1, x[:120]) for n, x in enumerate(lines)
            if n not in pending and bad.search(x) or n not in pending and (re.search(r"\btrained\b", x) and
                                 not re.match(r'^(reference = "trained"|private_official = )', x))]
    assert hits == [], hits
    decl = tomllib.loads(raw)
    op = decl["spec"]["opponent"]
    assert "how it decides is not published" in op and "levels 1-3" in op
    assert [a["id"] for a in decl["asymmetry"]] == ["TG1L3"]
