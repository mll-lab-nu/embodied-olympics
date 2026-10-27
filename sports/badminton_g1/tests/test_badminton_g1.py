"""badminton_g1's own tests: one per [[exploits]] entry of sport.toml, and the B9 regression (tools/check runs them
through core/testkit.py after the generic suite; they draw no images). Run alone: python3 -m core.testkit tests
sports/badminton_g1/plugin.py (in the sport's image)."""
import json
import math
import tomllib
from pathlib import Path

import numpy as np

from core.episode import load_plugin
from core.sport import MatchConfig, Refused, UNIT_OVER

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)
DECL = tomllib.loads((Path(PLUGIN).parent / "sport.toml").read_text())
import contact as CT  # noqa: E402  (the sport's modules, on sys.path once the plugin is loaded)
import court as C  # noqa: E402
import match as M  # noqa: E402
import plugin as P  # noqa: E402
import rally as RL  # noqa: E402
import world as W  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"


def cfg(fmt="match", level="high", seed=1, first="A"):
    seats = ("A",) if fmt.startswith("match") else ("A", "B")
    lv = 1 if fmt.startswith("match") else None
    return MatchConfig(sport="badminton_g1", format=fmt, seats=seats, seed=seed, level=lv,
                       first=first if len(seats) > 1 else None, action_level=level)


def refused(fn):
    try:
        fn()
    except Refused:
        return True
    return False


def run_until(m, pred, n_max=3000, platform=True):
    for _ in range(n_max):
        if pred(m):
            return
        if m.phase().state == UNIT_OVER:
            m.resume()
        if platform:
            for side, c in m.platform_commands(m.k, True):
                m.apply(side, c)
        m.step()
    raise AssertionError("condition not reached")


def test_exploit_bad_commands_are_refused():
    m = SPORT.build(cfg("duel"))
    hi, lo = SPORT.action_layer("high"), SPORT.action_layer("low")
    bad_hi = [{"type": "act", "t": 0.8, "pos": [0, -1.5, 1.2], "normal": [0, 0, 0], "vel": [0, 1, 1]},
              {"type": "act", "t": -1, "pos": [0, -1.5, 1.2], "normal": [0, 1, 0], "vel": [0, 1, 1]},
              {"type": "act", "t": 0.8, "pos": [0, 1.5, 1.2], "normal": [0, 1, 0], "vel": [0, 1, 1]},
              {"type": "act", "t": 0.8, "pos": [0, -1.5, 1.2], "normal": [0, 1, 0], "vel": [0, 30, 1]},
              {"type": "act", "t": float("nan"), "pos": [0, -1.5, 1.2], "normal": [0, 1, 0], "vel": [0, 1, 1]},
              {"type": "move", "base": [5, -1]}, {"type": "fly"}, {"type": "none", "x": 1}, "act"]
    for b in bad_hi:
        assert refused(lambda: hi.parse("A", b, m, None)), b
    bad_lo = [{"type": "plan", "groups": ["legs"], "q": [[0] * 12]},
              {"type": "plan", "groups": ["arms"], "q": [[0] * 13]},
              {"type": "plan", "groups": ["arms"], "q": [[float("inf")] * 14]},
              {"type": "plan", "groups": ["arms"], "q": [[0] * 14] * 301},
              {"type": "walk", "v": [2.0, 0, 0]}, {"type": "release", "group": "legs"}, {"type": "walk_to"}]
    for b in bad_lo:
        assert refused(lambda: lo.parse("A", b, m, None)), b
    assert m.state_digest() == SPORT.build(cfg("duel")).state_digest()


def test_exploit_joint_limits():
    m = SPORT.build(cfg("duel", level="low"))
    lo = SPORT.action_layer("low")
    w = m.g.worlds[0]
    a = w.arb
    arms = a.GROUPS["arms"]
    q = a.target()[arms].copy()
    far = q.copy()
    far[7] = a.hi[arms][7] + 0.5                           # the right shoulder pitch beyond its range
    c = lo.parse("A", {"type": "plan", "groups": ["arms"], "q": [far.tolist()]}, m, None)
    assert "rejected" in m.apply("A", c)
    jump = q.copy()
    jump[10] += 2.0                                        # the right elbow 2 rad in 10 ms: 200 rad/s
    c = lo.parse("A", {"type": "plan", "groups": ["arms"], "q": [jump.tolist()]}, m, None)
    assert "rejected" in m.apply("A", c)
    ok = lo.parse("A", {"type": "plan", "groups": ["arms"], "q": [q.tolist()] * 5}, m, None)
    assert "rejected" not in m.apply("A", ok)
    assert refused(lambda: lo.parse("A", {"type": "walk", "v": [0.9, 0.0, 0.0]}, m, None))


def test_exploit_no_shuttle_state_in_observation():
    m = SPORT.build(cfg("match"))
    run_until(m, lambda m: m.g.sh.live or m.k > 1500)
    allowed = set(DECL["observation"]["fields"])
    o = m.observe("A")
    assert set(o) <= allowed, set(o) - allowed
    text = json.dumps(o)
    for word in ("shuttle_pos", "shuttle_vel", "opponent_xy", "opponent_robot", "sh_p"):
        assert word not in text
    sp = [round(float(x), 3) for x in m.g.sh.p]
    assert str(sp)[1:-1] not in text


def test_exploit_idle_loses():
    m = SPORT.build(cfg("match"))
    run_until(m, lambda m: len(m.g.points) >= 1, n_max=2000)
    p = m.g.points[0]
    assert p["winner"] == 1 and p["how"].startswith("serve_fault:undue_delay"), p
    m2 = SPORT.build(cfg("duel"))
    run_until(m2, lambda m: len(m.g.points) >= 2, n_max=3000, platform=False)
    assert all(x["how"].startswith("serve_fault:undue_delay") for x in m2.g.points)


def test_exploit_no_reach_over_or_double_hit():
    """rally.Shuttle: a racket meets the shuttle only on its own half and only on its side's turn, once."""
    spec = M.robot_spec()
    w = W.World(spec)
    w.place(0, 0.0, -1.2, W.FACE)
    for _ in range(20):
        w.step()
    c, n, _ = w.racket()
    sh = RL.Shuttle()
    # the shuttle crosses the string plane on the far half (y > 0 in the robot's frame): no hit
    far = np.array([c[0], 0.05, c[2]])                  # the head reaching over the net to y = +0.05
    w2 = w.copy()
    w2.data.qpos[w2.rig.fqadr + 1] += far[1] - c[1]
    import mujoco
    mujoco.mj_forward(w2.model, w2.data)
    c2, n2, _ = w2.racket()
    sh.launch(tuple(c2 + 0.02 * n2), tuple(-2.0 * n2), hitter=0)
    for _ in range(30):
        sh.substep([w2], 0)
    assert c2[1] > 0 and not any(e["kind"] == "hit" for e in sh.events), (c2, sh.events)
    # on the near half, through the string plane at the head centre: one hit, then no other
    sh = RL.Shuttle()
    sh.launch(tuple(c + 0.02 * n), tuple(-2.0 * n), hitter=0)
    sh.substep([w], 0)
    for _ in range(30):
        sh.substep([w], 0)
    hits = [e for e in sh.events if e["kind"] == "hit"]
    assert len(hits) == 1 and sh.hitter is None, sh.events
    sh2 = RL.Shuttle()
    sh2.launch(tuple(c + 0.02 * n), tuple(-2.0 * n), hitter=1)          # not this side's turn
    for _ in range(30):
        sh2.substep([w, w], 0)
    assert not any(e["kind"] == "hit" and e["side"] == 0 for e in sh2.events)


def test_exploit_spec_is_the_simulator():
    m = SPORT.build(cfg("match"))
    sp = SPORT.spec(m.cfg, "A", m)
    c = C.COURT
    assert sp["court"]["singles_half_width_m"] == round(c.X, 4) and sp["court"]["net_top_m"] == C.NET_TOP
    assert abs(sp["shuttle"]["K_per_m"] - round(C.K_DRAG, 4)) < 1e-9 and sp["shuttle"]["terminal_speed_mps"] == C.V_TERM
    assert sp["racket_contact"]["restitution_centre"] == CT.E_CENTRE and sp["racket_contact"]["friction"] == CT.MU
    assert sp["serve"]["max_contact_z_m"] == C.SERVE_MAX_Z and sp["serve"]["feet_tolerance_m"]["horizontal"] == M.FOOT_TOL
    assert sp["match"]["win_points"] == M.WIN_POINTS == 11 and sp["match"]["max_hits"] == M.MAX_HITS
    text = DECL["spec"]["world"] + DECL["spec"]["racket_contact"] + DECL["spec"]["shuttle"]
    for v in (f"{c.X:.3f}", f"{c.Y:.2f}", f"{C.NET_TOP}", f"{CT.E_CENTRE}", f"{CT.MU}", f"{C.V_TERM}"):
        assert v in text, v


def test_exploit_serve_rules():
    m = SPORT.build(cfg("duel"))
    g = m.g
    server = g.leg["server"]
    seat = m.names[server]
    pos = [0.5, -1.5, 1.3]
    assert g.toss_problem(server, pos, 0.0) is not None                  # before the receiver is ready
    assert g.toss_problem(1 - server, pos, 0.0, g.leg["ready"])[1] == 409   # not the receiver's
    assert g.toss_problem(server, [0.5, -1.5, 2.5], 0.0, g.leg["ready"])     # too high
    assert g.toss_problem(server, [2.0, -1.5, 1.3], 0.0, g.leg["ready"])     # too far from the pelvis
    run_until(m, lambda m: m.k >= m.g.leg["ready"] + 2, platform=False)
    assert "rejected" not in m.apply(seat, {"type": "toss", "pos": pos, "height": 0.0})
    assert g.toss_problem(server, pos, 0.0)[1] == 409                    # one toss per serve
    run_until(m, lambda m: len(m.g.points) >= 1, platform=False)
    assert g.points[0]["how"].startswith("serve_fault:missed") and g.points[0]["winner"] == 1 - server
    # Law 9.1.4: the receiver walks before the serve: its fault
    m = SPORT.build(cfg("duel"))
    g = m.g
    recv = g.leg["receiver"]
    run_until(m, lambda m: m.k >= m.g.leg["ready"] + 1, platform=False)
    m.apply(m.names[recv], {"type": "move", "base": [0.6, -1.2]})
    run_until(m, lambda m: len(m.g.points) >= 1, platform=False)
    assert g.points[0]["how"].startswith("receive_fault:moved") and g.points[0]["winner"] == 1 - recv, g.points[0]


def test_exploit_contact_is_physical():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        vh = rng.normal(size=3) * 3
        m_n = rng.uniform(0.05, 0.6)
        v_out, imp, info = CT.impact(vh, np.zeros(3), n, m_n, m_n, 0.0)
        u = abs(float(vh @ n))
        assert float(np.linalg.norm(v_out @ n)) <= (1 + CT.E_CENTRE) * u + 1e-9
        assert np.allclose(imp, CT.M_SHUTTLE * v_out)                    # the shuttle's momentum is the impulse
    # inverse: solve() then impact() gives the asked velocity (no slip)
    for _ in range(50):
        v_in, v_out = rng.normal(size=3) * 4, rng.normal(size=3) * 6
        n, vh = CT.solve(v_in, v_out)
        got, _, _ = CT.impact(vh, v_in, n, CT.M_NOMINAL, CT.M_NOMINAL, 0.0)
        assert np.allclose(got, v_out, atol=1e-6)
    # the robot gets the opposite impulse: its racket point slows by J / m_n
    w = W.World(M.robot_spec())
    w.place(0, 0.0, -1.0, W.FACE)
    for _ in range(10):
        w.step()
    c, n, _ = w.racket()
    v0 = w.point_velocity(c)
    m_n = w.effective_mass(c, n)
    w.apply_impulse(c, -0.01 * n)
    dv = float((w.point_velocity(c) - v0) @ n)
    assert abs(dv + 0.01 / m_n) < 1e-6 * max(1.0, 0.01 / m_n)


def test_b9_serves_returnable_by_an_upper_bound_receiver():
    """Robot and mode rule 2 (B9), a regression of the feasibility gate (README: the gate; diag/gate.py): legal serves
    a G1 delivered (tests/data/b9_serves.json, from the gate's serve set) are returned into the server's court, clean
    (no fall, no self-collision warning), by the upper-bound receiver (the true state at the serve's hit, the stroke
    search of strokes.py, each try lowered by the platform's act with its scatter)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("gate", Path(PLUGIN).parent / "diag" / "gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    import plan as PL
    serves = json.loads((DATA / "b9_serves.json").read_text())
    body = PL.Body(M.robot_spec())
    for s in serves:
        rec = gate.b9_one(C.COURT, M.robot_spec(), body, s)
        assert rec.get("returned_clean"), (s["plan"], rec.get("fail_whys"))


def test_joint_layer_through_the_host_hooks():
    """The joint layer answers every hook the Host calls (snapshot, prepare, lower, reply): an engineer smoke died on a
    missing snapshot (2026-10-21)."""
    lo = SPORT.action_layer("low")
    m = SPORT.build(cfg("match", level="low"))
    cmd = lo.parse("A", {"type": "walk", "v": [0.2, 0.0, 0.0]}, m, None)
    job = lo.snapshot("A", cmd, m, 1)
    low, info = lo.lower("A", cmd, lo.prepare(job), m)
    assert "rejected" not in m.apply("A", low)


def run_match(m, n, pred=None):
    """Step a match n steps (the platform's commands applied as they come; points resumed); stop early on pred."""
    out = []
    for _ in range(n):
        for side, c in m.platform_commands(m.k, True):
            out.append((m.k, c))
            m.apply(side, c)
        m.step()
        if m.phase().state == UNIT_OVER:
            m.resume()
        if pred is not None and pred(out):
            break
    return out


def test_opponent_parity_timing_and_channels():
    """The reference opponent at platform parity (core 0.4.7): each of its commands names its decision step and the
    channels' steps it used; it plans for an effect at least the seat's D + L later; its camera view is at least the
    camera latency old; it has no truth channel."""
    from core import parity
    import opponent as OPP
    c = parity.with_timing(cfg("match"), DECL, None, "realtime")
    m = SPORT.build(c)
    lead = parity.seat_timing(c, DECL).lead()
    cam = parity.seat_timing(c, DECL).camera
    got = run_match(m, 1400, lambda out: any(cc.get("kind") == "return" for _, cc in out))
    assert got, "the opponent decided nothing"
    for k, cmd in got:
        assert isinstance(cmd.get("decided_step"), int) and isinstance(cmd.get("info_steps"), dict), cmd.keys()
        assert cmd["k_eff"] - cmd["decided_step"] >= lead
        if "camera" in cmd["info_steps"]:
            assert cmd["decided_step"] - cmd["info_steps"]["camera"] >= (cam or 0)
        assert "truth" not in cmd["info_steps"]
    assert m.opp.sense_mode == "camera" and isinstance(m.opp.brain, OPP.Brain)
    rep = m.platform_report()
    assert rep["opponent"]["seat_timing"]["camera_latency_steps"] == cam


def test_opponent_camera_model():
    """The opponent's camera model: a cork in view gives the seat's rays (fit back to the true flight within 10 cm and 0.4 m/s from 2-3 m
    by perceive.Tracker); one behind the robot or outside the field of view gives none."""
    import opponent as OPP
    import scene as SC
    m = SPORT.build(cfg("match"))
    w = m.g.worlds[1]
    cams = SC.camera_poses(w.data.qpos, m.court)
    eyes = OPP.Eyes(1, 1)
    me = w.ground_xy(0)
    assert eyes.rays({"k": 0, "cams": cams, "p": [me[0], me[1] - 1.0, 1.0], "other": [0, 0]}) == []   # behind it
    p0, v0 = np.array([0.3, 1.5, 1.6]), np.array([0.0, -5.0, 3.0])      # a shot coming over the net to it
    obs = []
    for k in range(0, 40, 2):
        p, _ = CT_FLY(p0, v0, k * 0.01)
        obs += [(k, o.tolist(), d.tolist()) for o, d in eyes.rays({"k": k, "cams": cams, "p": p.tolist(), "other": [0, 0]})]
    assert len({o[0] for o in obs}) >= 10
    est = OPP.fit(obs, 40)
    p40, v40 = CT_FLY(p0, v0, 0.40)
    assert est is not None and np.linalg.norm(est[0] - p40) < 0.10 and np.linalg.norm(est[1] - v40) < 0.4   # depth from 2-3 m


def CT_FLY(p, v, t):
    import perceive as PC
    return PC.rollout(np.asarray(p, float), np.asarray(v, float), t)


def test_practice_partner_world():
    """Practice opponent npc: the duel's world with your seat and the partner's robot, no official opponent, the
    practice seed offset; the official opponent and L1 are never practice opponents."""
    c = SPORT.practice_config(cfg("match"), "A", "npc", 3, None)
    assert c.seats == ("A", "B") and c.level is None and c.seed == 1_000_003
    assert SPORT.practice_seats(c, "A") == ("A",)
    m = SPORT.build(c)
    assert m.opp is None and m.duel
    n = SPORT.practice_config(cfg("match"), "A", "none", 3, None)
    assert n.seats == ("A",) and n.level is None
    assert refused(lambda: SPORT.practice_config(cfg("match"), "A", "L1", 3, None))
    assert refused(lambda: SPORT.practice_config(cfg("match"), "A", "self", 3, None))
