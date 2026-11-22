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
import sys  # noqa: E402
sys.path.insert(0, str(Path(PLUGIN).parent / "practice_player"))   # the Engineer reference (the practice player)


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
    bad_lo = [{"type": "plan", "groups": ["legs"], "q": [[0] * 11]},
              {"type": "plan", "groups": ["arms", "legs"], "q": [[0] * 26]},
              {"type": "plan", "groups": ["arms"], "q": [[0] * 13]},
              {"type": "plan", "groups": ["arms"], "q": [[float("inf")] * 14]},
              {"type": "plan", "groups": ["arms"], "q": [[0] * 14] * 301},
              {"type": "walk", "v": [2.0, 0, 0]}, {"type": "release", "group": "legs"}, {"type": "walk_to"}]
    for b in bad_lo:
        assert refused(lambda: lo.parse("A", b, m, None)), b
    assert m.state_digest() == SPORT.build(cfg("duel")).state_digest()


def test_exploit_joint_limits():
    """The joint layer (nothing given, world.JointArbiter): rows beyond a joint's range or faster than its speed limit
    are saturated, never executed as sent (the target stays in the range, moves at most speed x 10 ms a step) and
    reported (joint_layer.saturated); gains beyond the drivers' caps are refused; there is no walking command."""
    m = SPORT.build(cfg("duel", level="low"))
    lo = SPORT.action_layer("low")
    w = m.g.worlds[0]
    a = w.arb
    arms = a.GROUPS["arms"]
    q = a.target()[arms].copy()
    far = q.copy()
    far[7] = a.hi[arms][7] + 0.5                           # the right shoulder pitch beyond its range
    c = lo.parse("A", {"type": "plan", "groups": ["arms"], "q": [far.tolist()]}, m, None)
    assert "rejected" not in m.apply("A", c)
    m.step()
    j = arms[7]
    assert a.target()[j] <= a.hi[j] + 1e-12 and abs(a.target()[j] - q[7]) <= a.speed[j] * a.dt + 1e-9
    assert any(x.startswith("right_shoulder_pitch_joint:") for x in w.joint_view()["saturated"]), w.joint_view()
    jump = a.target()[arms].copy()
    jump[10] += 2.0                                        # the right elbow 2 rad in 10 ms: 200 rad/s
    c = lo.parse("A", {"type": "plan", "groups": ["arms"], "q": [jump.tolist()]}, m, None)
    before = a.target()[arms[10]]
    assert "rejected" not in m.apply("A", c)
    m.step()
    assert abs(a.target()[arms[10]] - before) <= a.speed[arms[10]] * a.dt + 1e-9
    assert refused(lambda: lo.parse("A", {"type": "plan", "groups": ["legs"], "q": [a.target()[:12].tolist()],
                                          "kp": -1}, m, None))                 # a negative gain: malformed
    c = lo.parse("A", {"type": "plan", "groups": ["legs"], "q": [a.target()[:12].tolist()], "kp": 900}, m, None)
    assert "rejected" not in m.apply("A", c)              # #417 4': any gain within the stability bound
    c = lo.parse("A", {"type": "plan", "groups": ["arms"], "q": [a.target()[arms].tolist()], "kp": 900}, m, None)
    assert "rejected" not in m.apply("A", c)              # (the drivers' caps of 1000 / 500 / 400 are gone)
    kmax = float(a.kp_max[arms].min())
    c = lo.parse("A", {"type": "plan", "groups": ["arms"], "q": [a.target()[arms].tolist()], "kp": 2 * kmax}, m, None)
    assert "rejected" in m.apply("A", c)                  # beyond the simulator's stability bound
    for b in ({"type": "walk", "v": [0.3, 0.0, 0.0]}, {"type": "walk_to", "goal": [0.0, -1.2]},
              {"type": "release", "group": "arms"}):
        assert refused(lambda: lo.parse("A", b, m, None)), b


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


def test_strings_are_the_frames_oval():
    """The hittable area is the strings' oval inside the frame: half axes contact.HEAD_W across the face
    and HEAD_H along the shaft, the strings geom an ellipsoid of the same half axes inside the frame's ellipsoid. A
    shuttle crossing the string plane 0.09 m across the face or at (0.07, 0.07) (both inside the old 0.10 m circle)
    passes; one 0.095 m along the shaft is hit."""
    import mujoco
    w = W.World(M.robot_spec())
    w.place(0, 0.0, -1.2, W.FACE)
    for _ in range(20):
        w.step()
    m = w.model
    g, fr = m.geom(f"{W.PRE}hand_strings"), m.geom(f"{W.PRE}hand_frame")
    assert g.type[0] == mujoco.mjtGeom.mjGEOM_ELLIPSOID and fr.type[0] == mujoco.mjtGeom.mjGEOM_ELLIPSOID
    assert np.allclose(g.size, [CT.HEAD_W, 0.002, CT.HEAD_H]) and np.all(g.size < fr.size)
    c, n, h = w.racket_face()
    assert abs(float(n @ h)) < 1e-9
    a = np.cross(n, h)                                   # across the face
    res = {}
    for name, off in (("w0.08", 0.08 * a), ("w0.09", 0.09 * a), ("h0.095", 0.095 * h), ("h0.105", 0.105 * h),
                      ("diag0.07", 0.07 * (a + h))):
        sh = RL.Shuttle()
        sh.launch(tuple(c + off + 0.02 * n), tuple(-2.0 * n), hitter=0)
        for _ in range(30):
            sh.substep([w], 0)
        hits = [e for e in sh.events if e["kind"] == "hit"]
        res[name] = hits[0]["rim"] if hits else None
    assert res["w0.08"] is not None and abs(res["w0.08"] - 0.08 / CT.HEAD_W) < 0.02, res
    assert res["h0.095"] is not None and abs(res["h0.095"] - 0.95) < 0.02, res
    assert res["w0.09"] is None and res["h0.105"] is None and res["diag0.07"] is None, res
    assert CT.restitution(rho=1.0) == CT.restitution(CT.R_HEAD)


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


def test_a_planted_heel_or_toe_keeps_the_foot_in_place():
    """Law 9.1.4 (badminton-g1-17): some part of both feet in contact with the court in a stationary position. A heel
    raise or a toe raise with the rest of the sole planted is no fault (the released rule called it whenever the ankle
    rose 3 cm, e.g. a robot toppling over its planted toes); a foot lifted off the court or sliding is."""
    m = SPORT.build(cfg("duel"))
    w = m.g.worlds[0]
    s0 = w.soles()
    assert all(len(f) == 4 for f in s0)                      # heel and toe, two each, under each sole
    assert all(np.all(f[:, 2] - f[:, 3] <= M.FOOT_CONTACT) for f in s0)      # standing: every point touches
    ys = [np.argsort(f[:, 1]) for f in s0]                   # the robot faces +y: heel points first, toe points last
    def raise_part(part, dz):                                # lift the heel (lowest y) or toe (highest y) points by dz
        out = []
        for f, o in zip(s0, ys):
            g = f.copy()
            idx = o[:2] if part == "heel" else o[2:]
            g[idx, 2] += dz
            out.append(g)
        return out
    assert M.sole_fault(s0, raise_part("heel", 0.05)) is None          # heel raise 5 cm, toes planted
    assert M.sole_fault(s0, raise_part("toe", 0.12)) is None           # toes up 12 cm, heels planted
    lifted = [f + np.array([0.0, 0.0, 0.015, 0.0]) for f in s0]        # the whole foot 1.5 cm off the court
    assert M.sole_fault(s0, lifted) is not None
    slid = [f + np.array([0.04, 0.0, 0.0, 0.0]) for f in s0]           # planted but slid 4 cm
    assert M.sole_fault(s0, slid) is not None
    one = [s0[0], s0[1] + np.array([0.0, 0.0, 0.05, 0.0])]             # one foot lifted, the other planted
    assert M.sole_fault(s0, one)[0] == "right"


def test_a_foot_off_the_court_at_the_ready_step_is_judged():
    """Law 9.1.4: both feet in contact with the court from the moment the players are in position (the ready step)
    until the serve is delivered. A foot that touches the court nowhere at the ready step is a fault, held still or
    moved (before this check such a foot was skipped and could move freely until the serve, e.g. 1 m towards where
    the serve will land); a world without feet (Absent) is never one."""
    m = SPORT.build(cfg("duel"))
    s0 = m.g.worlds[0].soles()
    up = [s0[0], s0[1] + np.array([0.0, 0.0, 0.05, 0.0])]             # right foot 5 cm off the court at the ready step
    assert M.sole_fault(up, up)[0] == "right"                          # held there
    moved = [up[0], up[1] + np.array([1.0, 0.0, 0.0, 0.0])]            # then moved 1 m
    assert M.sole_fault(up, moved)[0] == "right"
    down = [up[0], s0[1] + np.array([1.0, 0.0, 0.0, 0.0])]             # or put down 1 m away
    assert M.sole_fault(up, down)[0] == "right"
    assert M.sole_fault(s0, s0) is None                                # both feet standing: no fault
    ys = [np.argsort(f[:, 1]) for f in s0]                             # heel points first, toe points last
    def rock(heel_up, toe_up):                                         # heel and toe points this high off the court
        out = []
        for f, o in zip(s0, ys):
            g = f.copy()
            g[o[:2], 2] = g[o[:2], 3] + heel_up
            g[o[2:], 2] = g[o[2:], 3] + toe_up
            out.append(g)
        return out
    a, b = rock(0.013, 0.003), rock(0.003, 0.013)                     # rocking a few mm across the contact band:
    assert M.sole_fault(a, b) is None                                  # the toes touched at the ready step, the heels now
    empty = M.Absent().soles()
    assert M.sole_fault(empty, empty) is None


def _turn(points, centre, axis, deg):
    """Points (rows x, y, z, radius) turned by deg about the axis through centre (Rodrigues)."""
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    t = math.radians(deg)
    p = points[:, :3] - centre
    q = p * math.cos(t) + np.cross(k, p) * math.sin(t) + np.outer(p @ k, k) * (1 - math.cos(t))
    return np.column_stack([q + centre, points[:, 3]])


def test_a_dragged_or_swivelled_sole_is_judged():
    """Law 9.1.4 (badminton-g1-17): the part of each foot in contact with the court stays STATIONARY until the serve is
    delivered. Every sole point on the court must stay within FOOT_TOL of its ready-step place, and at least one must
    be on the court: a sole dragged or swivelled across the court about one planted point is a fault (as a service
    judge calls a dragged foot), while a heel or toe raise, or a robot toppling forward over its planted toes, is not
    (the raised points are off the court). Positive controls at 2.9 / 3.1 cm."""
    import mujoco
    m = SPORT.build(cfg("duel"))
    s0 = m.g.worlds[0].soles()
    o = [np.argsort(f[:, 1]) for f in s0]                    # the robot faces +y: heel points first, toe points last
    heel = [f[i[:2]] for f, i in zip(s0, o)]
    toe = [f[i[2:]] for f, i in zip(s0, o)]
    left_only = lambda g: [g, s0[1]]                         # noqa: E731  (the left foot changed, the right planted)
    # swivelled 15 deg about its outer toe point (both ends of the foot flat on the court): the far points move 4-5 cm
    piv = toe[0][np.argmin(toe[0][:, 0]), :3]
    sw = _turn(s0[0], piv, (0, 0, 1), 15.0)
    d = np.hypot(*(sw[:, :2] - s0[0][:, :2]).T)
    assert d.min() < 1e-9 and d.max() > M.FOOT_TOL           # one point stays put (the rule before the tightening passed it)
    f = M.sole_fault(s0, left_only(sw))
    assert f is not None and f[0] == "left" and f[1] > M.FOOT_TOL, f
    # dragged: the heel points slide across the court, the toe points stay
    def drag(dx):
        g = s0[0].copy()
        g[o[0][:2], 0] += dx
        return left_only(g)
    assert M.sole_fault(s0, drag(0.04))[0] == "left"
    assert M.sole_fault(s0, drag(0.029)) is None                 # positive controls: 2.9 cm in, 3.1 cm out
    f = M.sole_fault(s0, drag(0.031))
    assert f is not None and f[0] == "left" and abs(f[1] - 0.031) < 1e-6, f
    slid = lambda dx: [g + np.array([dx, 0.0, 0.0, 0.0]) for g in s0]    # noqa: E731  (the whole feet slide)
    assert M.sole_fault(s0, slid(0.029)) is None
    assert M.sole_fault(s0, slid(0.031))[0] == "left"
    # heel raise: the foot turned about its toe points' axis (the heels rise 6 cm and move 1 cm): no fault
    ax = toe[0][1, :3] - toe[0][0, :3]
    up = [_turn(s0[0], toe[0][0, :3], ax, a) for a in (20.0, -20.0)]
    hr = max(up, key=lambda g: g[o[0][0], 2])                # the sign that lifts the heel
    assert hr[o[0][0], 2] - s0[0][o[0][0], 2] > 0.05
    assert M.sole_fault(s0, left_only(hr)) is None
    # toe raise: the foot turned about its heel points' axis: no fault
    ax = heel[0][1, :3] - heel[0][0, :3]
    up = [_turn(s0[0], heel[0][0, :3], ax, a) for a in (15.0, -15.0)]
    tr = max(up, key=lambda g: g[o[0][3], 2])
    assert tr[o[0][3], 2] - s0[0][o[0][3], 2] > 0.04
    assert M.sole_fault(s0, left_only(tr)) is None
    # toppling forward over the planted toes: both feet turned 45 deg about their toe axes, the heels high and 5 cm on
    top = []
    for g, t, i in zip(s0, toe, o):
        up = [_turn(g, t[0, :3], t[1, :3] - t[0, :3], a) for a in (45.0, -45.0)]
        top.append(max(up, key=lambda h: h[i[0], 2]))
    assert all(np.hypot(*(h[i[0], :2] - g[i[0], :2])) > M.FOOT_TOL for h, g, i in zip(top, s0, o))
    assert M.sole_fault(s0, top) is None
    # the referee's own path (G1Match._feet, after the ready step): the robot turned 12 deg about its pelvis (its sole
    # points move 2-4 cm, some of them less than FOOT_TOL) is called; turned 5 deg it is not
    g = M.G1Match(first=0, modes=("falcon", "falcon"))
    while g.k <= g.leg["ready"]:
        g.step()
    w = g.worlds[0]
    q0 = w.data.qpos.copy()

    def turned(deg):
        w.data.qpos[:] = q0
        h = math.radians(deg) / 2
        a, b = np.array([math.cos(h), 0.0, 0.0, math.sin(h)]), q0[3:7]     # about z, after the pelvis's orientation
        w.data.qpos[3:7] = [a[0] * b[0] - a[1:] @ b[1:], *(a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]))]
        mujoco.mj_kinematics(w.model, w.data)
        return g._feet()
    bad = turned(12.0)
    dd = np.concatenate([np.hypot(*(b[:, :2] - a[:, :2]).T) for a, b in zip(g.soles0[0], w.soles())])
    assert dd.min() < M.FOOT_TOL < dd.max(), dd
    assert [b[0] for b in bad] == [0] and bad[0][2] > M.FOOT_TOL, bad
    assert turned(5.0) == []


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
    q = m.g.worlds[0].arb.target()[:12].tolist()
    cmd = lo.parse("A", {"type": "plan", "groups": ["legs"], "q": [q], "kp": 300, "kd": 6}, m, None)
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
    channels' steps it used; it plans for an effect at least the seat's L later; its camera view is at least the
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
    """Practice opponent practice_player: the duel's world with your seat and the partner's robot, no official opponent, the
    practice seed offset; the official opponent and L1 are never practice opponents."""
    c = SPORT.practice_config(cfg("match"), "A", "practice_player", 3, None)
    assert c.seats == ("A", "B") and c.level is None and c.seed == 1_000_003
    assert SPORT.practice_seats(c, "A") == ("A",)
    m = SPORT.build(c)
    assert m.opp is None and m.duel
    n = SPORT.practice_config(cfg("match"), "A", "none", 3, None)
    assert n.seats == ("A",) and n.level is None
    assert refused(lambda: SPORT.practice_config(cfg("match"), "A", "L1", 3, None))
    assert refused(lambda: SPORT.practice_config(cfg("match"), "A", "self", 3, None))
    # the first server alternates with the practice seed (you on even seeds), or /new's "first"
    assert c.first == "B" and SPORT.practice_config(cfg("match"), "A", "practice_player", 4, None).first == "A"
    assert SPORT.build(c).g.first == 1
    assert SPORT.practice_config(cfg("match"), "A", "practice_player", 3, None, first="you").first == "A"
    assert SPORT.practice_config(cfg("match"), "A", "practice_player", 4, None, first="opponent").first == "B"
    assert refused(lambda: SPORT.practice_config(cfg("match"), "A", "practice_player", 4, None, first="C"))


# ---------------------------------------------------------------------------------------------- nothing given (10-30)
def test_joint_layer_nothing_given():
    """10-30: the Engineer track's robot has no walking policy, walking service, hold service or get-up; the
    platform's robots (the reference opponent) keep FALCON, the practice player (the Engineer reference) is at the joint layer; robot B of the practice machine at the
    joint layer is a prop; a joint-layer world never asks FALCON's module for its weights."""
    import robot as RB
    import bodies.unitree_g1.falcon as FM
    m = SPORT.build(cfg("match", level="low"))
    assert m.g.modes == ("joint", "joint")             # the Engineer track's levels: joint-layer programs (LEVELS-A)
    w = m.g.worlds[0]
    assert isinstance(w.rig.policy, RB.NoWalker) and isinstance(w.arb, W.JointArbiter) and w.rig.walker == "none"
    assert isinstance(SPORT.build(cfg("match", level="high")).g.worlds[1].rig.policy, FM.Falcon)
    assert set(w.arb.owner.values()) == {"plan"}
    for c in ({"type": "walk", "v": [0.3, 0.0, 0.0]}, {"type": "walk_to", "goal": [0.0, -1.2]},
              {"type": "release", "group": "arms"}, {"type": "plan", "groups": ["legs"], "q": [[0.0] * 12],
                                                       "goal": [0.0, -1.2, 0.5]}):
        assert m.g.command(0, c), c
    assert SPORT.build(cfg("match", level="high")).g.modes == ("falcon", "falcon")
    assert SPORT.build(cfg("duel", level="low")).g.modes == ("joint", "joint")
    pn = SPORT.practice_config(cfg("match", level="low"), "A", "none", 3, None)
    assert SPORT.build(pn).g.modes == ("joint", "absent")       # robot B off the field (10-30)
    pp = SPORT.practice_config(cfg("match", level="low"), "A", "practice_player", 3, None)
    assert SPORT.build(pp).g.modes == ("joint", "joint")      # the practice player is the Engineer reference
    hp = SPORT.practice_config(cfg("match", level="high"), "A", "practice_player", 3, None)
    assert SPORT.build(hp).g.modes == ("falcon", "joint")     # (the joint layer) on either track
    real = FM.Falcon

    class NoWeights:
        def __init__(self, *a, **k):
            raise AssertionError("FALCON's weights were asked for")
    FM.Falcon = NoWeights
    try:
        W.World(M.robot_spec(), "joint")
        W.World(M.robot_spec(), "frozen")
        g = M.G1Match(modes=("joint", "joint"))
        for _ in range(5):
            g.step()
    finally:
        FM.Falcon = real
    o = m.observe("A")
    jl = o["robot"]["joint_layer"]
    assert "joint_layer" not in SPORT.build(cfg("match", level="high")).observe("A")["robot"]
    assert len(jl["targets"]) == 29 and len(jl["imu"]["quat"]) == 4 and jl["placed"] >= 1 and jl["down"] is False


def test_joint_layer_needs_no_walker_files():
    """An Engineer seat's practice sandbox holds bodies/unitree_g1/body.toml but no walker's file (falcon.toml,
    unitree_walk.toml: bodies/policies.toml, sport.toml [seat.low] policies = []): the joint-layer robot (NoWalker),
    the robot's spec and a joint-layer world are built from body.toml alone (11-01: the G1 Engineer duel aborted at the
    practice world's import, KeyError 'falcon'), with the same stance and gains as before."""
    import robot as RB
    import bodies.unitree_g1.body as G1
    full = RB.B.decl
    assert RB.stance29(full) == [float(x) for x in full["walk"]["falcon"]["default_angles"]]
    assert list(full["legs"]["kp"]) == list(full["walk"]["kp"]) and list(full["legs"]["kd"]) == list(full["walk"]["kd"])
    before = RB.NoWalker(full)
    spec = RB.spec()
    bare = tomllib.loads((G1.HERE / "body.toml").read_text())
    assert not {"falcon", "agile", "kp", "kd", "default_angles"} & set(bare["walk"])
    RB.B.decl = bare
    try:
        nw = RB.NoWalker(bare)
        for k in ("default_all", "default", "kp", "kd"):
            assert np.array_equal(getattr(nw, k), getattr(before, k)), k
        assert RB.spec() == spec
        w = W.World(spec, "joint")
        assert isinstance(w.rig.policy, RB.NoWalker)
        for _ in range(5):
            w.step()
    finally:
        RB.B.decl = full


def test_falls_rule_d():
    """D10, rule D (10-30) in a match with a joint-layer robot: within a rally nobody lifts a fallen robot, on
    either side (the platform's FALCON opponent too); at the start of the next rally every robot is stood up and placed
    at its spot; a fall is counted once. A FALCON-only match (the Athlete track) still stands a fallen robot up at once.
    Side A sends nothing (it sinks and falls on the default gains), side B holds itself up with one stiff row after
    every placement."""
    import builtin_players as bp
    m = SPORT.build(cfg("duel", level="low"))
    g = m.g
    assert not g.lift
    g.leg["ready"] = g.leg["deadline"] = 10 ** 9           # this drill: the serve never opens, the rally stays live
    wa, wb = g.worlds
    assert g.command(1, dict(bp.stand_plan(wb.robot_state(0)["joints"]), k0=g.k)) is None
    for _ in range(600):                                   # 6 s: A falls (about 1.5 s) and is not lifted
        m.step()
    assert g.down[0] and g.falls[0] == 1 and wa.fallen(0) and wa.placed[0] == 1, (g.down, g.falls, wa.placed)
    assert not g.down[1] and wb.upright(0)
    ff = m.final_fields()
    assert ff["control"] == {"A": "joint", "B": "joint"} and ff["getting_up"]["A"]["down_s"] > 4.0
    g._end_point(1, "test")
    g.next_point()                                         # the next rally: both placed standing
    assert wa.placed[0] == 2 and wa.upright(0) and not g.down[0] and wb.placed[0] == 2
    # the platform's FALCON opponent in an Engineer match: not lifted within the rally either
    g = M.G1Match(modes=("joint", "falcon"))
    g.leg["deadline"] = 10 ** 9
    w1 = g.worlds[1]
    for _ in range(20):
        g.step()
    j = w1.rig.fqadr
    w1.data.qpos[j + 2] = 0.2                                 # knocked down: the pelvis at 0.2 m
    w1.data.qpos[j + 3:j + 7] = [0.7071068, 0.7071068, 0.0, 0.0]
    w1.data.qvel[:] = 0.0
    for _ in range(100):
        g.step()
    assert g.down[1] and g.falls[1] == 1 and w1.placed[0] == 1 and w1.fallen(0)
    g.next_point() if g.leg.get("state") == "done" else g._end_point(0, "test")
    g.next_point()
    assert w1.placed[0] == 2 and w1.upright(0) and not g.down[1]
    # the Athlete track (FALCON only): stood up at once
    g = M.G1Match(modes=("falcon", "falcon"))
    assert g.lift
    w0 = g.worlds[0]
    j = w0.rig.fqadr
    w0.data.qpos[j + 2] = 0.2
    g.step()
    assert g.falls[0] == 1 and w0.placed[0] == 2


def test_scripted_joint_program_stands_and_moves():
    """A scripted joint-level program (no walking policy) keeps the G1 up for 6 s of play: a stiff hold, a squat of
    6 cm and back (hips, knees, ankles together), the waist turned and the canned forehand swung."""
    import builtin_players as bp
    g = M.G1Match(modes=("joint", "falcon"))
    g.leg["deadline"] = 10 ** 9                            # no undue delay in this drill: the point stays open
    w = g.worlds[0]
    a = w.arb
    q0 = a.target().copy()
    assert g.command(0, dict(bp.stand_plan(q0), k0=g.k)) is None
    z0 = float(w.data.xpos[w.pelvis[0]][2])
    rows = []
    for k in range(200):                                   # a squat: down over 1 s, up over 1 s
        s_ = 0.5 - 0.5 * math.cos(2 * math.pi * k / 200)
        q = q0[:12].copy()
        for leg in (0, 6):
            q[leg + 0] -= 0.25 * s_                        # hip pitch
            q[leg + 3] += 0.5 * s_                         # knee
            q[leg + 4] -= 0.25 * s_                        # ankle pitch
        rows.append(q.tolist())
    zmin = z0
    for k in range(600):
        if k == 50:
            assert g.command(0, {"type": "plan", "groups": ["legs"], "q": rows, "kp": bp.STAND_KP, "kd": bp.STAND_KD,
                                 "k0": g.k}) is None
        if k == 300:
            wq = q0[12:15].copy()
            assert g.command(0, {"type": "plan", "groups": ["waist"], "q": [[wq[0] + 0.004 * i, wq[1], wq[2]]
                                                                             for i in range(60)], "k0": g.k}) is None
        if k == 400:
            assert g.command(0, {"type": "plan", "groups": ["arms"], "q": bp.CANNED["q"], "k0": g.k}) is None
        g.step()
        zmin = min(zmin, float(w.data.xpos[w.pelvis[0]][2]))
        if g.leg.get("state") == "done":
            break
    assert w.upright(0) and not g.down[0] and g.falls[0] == 0, (w.robot_state(0)["z"], g.falls)
    assert z0 - zmin > 0.04, (z0, zmin)                    # it did squat


def test_joint_practice_machine_world():
    """The practice machine (opponent none) at the joint layer: robot B is off the field (10-30: no robot is built
    for it, nothing of it in the state, the truth or the images), the shuttle machine feeds, and a scripted joint-level
    stand keeps the seat's G1 up across points."""
    import builtin_players as bp
    import match as MM
    c = SPORT.practice_config(cfg("match", level="low"), "A", "none", 3, None)
    m = SPORT.build(c)
    g = m.g
    assert g.modes == ("joint", "absent") and m.machine is not None and isinstance(g.worlds[1], MM.Absent)
    assert "r1_" not in SPORT.scene(c).xml and "r1_" in SPORT.scene(cfg("match", level="low")).xml
    assert SPORT.practice_truth(m, "A")["qpos"][1] == []
    placed = None
    lo = SPORT.action_layer("low")
    for _ in range(2500):
        w = g.worlds[0]
        if w.placed[0] != placed:
            placed = w.placed[0]
            assert "rejected" not in m.apply("A", lo.parse("A", bp.stand_plan(w.robot_state(0)["joints"]), m, None))
        m.step()
        if m.phase().state == UNIT_OVER:
            m.resume()
    assert len(g.points) >= 2 and g.falls[0] == 0 and g.worlds[0].upright(0), (len(g.points), g.falls)
    assert g.falls[1] == 0 and len(g.worlds[1].data.qpos) == 0               # nobody on the other side
    import scene as SC                                                     # the seat's images: one robot only
    png = SPORT.worker_call(None, "render", {"snaps": [g.snapshot_view()], "side": 0})["png"]
    assert len(png) > 1000 and SC.Eyes(robots=1).m.nq == len(g.worlds[0].data.qpos)
    ca = SPORT.practice_config(cfg("match"), "A", "none", 3, None)          # the Athlete track's machine world too
    ma = SPORT.build(ca)
    assert ma.g.modes == ("falcon", "absent")


def test_practice_player_gets_no_images_in_a_stepped_world():
    """BDMPP 11-06: the practice player plays from its state and its declared truth in every practice world: images_every
    = 0 for the stepped worlds (realtime_images = false for the realtime ones). Drawing its two head-camera tiles at every
    control step (every = 1) took 85 % of a stepped world's wall time (0.46 x real time; 4.1 x without), and four
    200 s games on seeds 1-4 (seat A a second TwinStrokePartner on the true state) were identical with and without the
    images (scores, points, hits, every act)."""
    from core import practice as PR
    nd = PR.practice_player_decl(DECL)
    assert nd["every"] == 1 and nd["images_every"] == 0 and nd["realtime_images"] is False and nd["truth_state"] is True
    assert DECL["devworld"]["practice_player"]["resources"]["cpus"] == 1       # MIGLOAD 11-05: 0.03 core measured


def test_planners_run_on_the_platform_seat_cpus():
    """Format match declares a platform seat of its measured size (sport.toml [platform_seat]
    cpus = 2); the reference G1's planning processes pin themselves to its CPUs (RO_PLATFORM_CPUS), which the world's
    other threads leave; without them they keep the CPUs they inherited."""
    import concurrent.futures as cf
    import multiprocessing as mp
    import os
    import opponent as OP
    d = tomllib.loads((Path(PLUGIN).parent / "sport.toml").read_text())
    ps = d["platform_seat"]
    assert ps["cpus"] == 2 and ps["measured"].strip() and "formats" not in ps     # the formats with opponent = true
    assert [f for f, v in d["formats"].items() if v.get("opponent")] == ["match"]
    have = sorted(os.sched_getaffinity(0))
    if len(have) < 3:
        print("skip: fewer than 3 CPUs")
        return
    keys = ("RO_PLATFORM_CPUS", "RO_CPUS_ALL")
    old = {k: os.environ.get(k) for k in keys}
    try:
        os.environ["RO_CPUS_ALL"] = ",".join(map(str, have))
        os.environ["RO_PLATFORM_CPUS"] = f"{have[-2]},{have[-1]}"
        with cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"),
                                    initializer=OP._worker_init) as pool:
            assert sorted(pool.submit(os.sched_getaffinity, 0).result(timeout=120)) == have[-2:]
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
# ------------------------------------------------ serves, receives, Law 9.1.3 / 13 calls, the practice player
def _toss_rays(p_toss, ts, cams=((0.27, -1.6, 1.25), (0.32, -1.6, 1.25)), noise=0.0, seed=0):
    """Rays (t, origin, direction) of a cork released from rest at p_toss (straight down, the real drag) seen by
    two cameras, at the times ts after the release."""
    rng = np.random.default_rng(seed)
    out = []
    z, v, t, k = p_toss[2], 0.0, 0.0, 0
    for tt in ts:
        while t < tt - 1e-9:
            v -= (C.GRAV + C.K_DRAG * abs(v) * v) * 0.001
            z += v * 0.001
            t += 0.001
        q = np.array([p_toss[0], p_toss[1], z])
        for o in cams:
            o = np.asarray(o, float)
            d = q - o + rng.normal(0.0, noise, 3)
            out.append((float(tt), o, d / np.linalg.norm(d)))
    return out


def test_engref_toss_track_fixes_the_serve_start():
    """The Engineer reference tracks the other's toss (a straight fall from rest) and finds where the serve starts
    to about a centimetre from a few frames (the serve receive planned earlier)."""
    import engref as E
    p = np.array([-0.9, 0.95, 1.2])
    tt = E.TossTrack((1, 100), 1.0)
    for t, o, d in _toss_rays(p, [0.04 + 0.02 * i for i in range(8)], noise=0.002):
        tt.add(1.0 + t, [(o, d)])
    q = tt.at(1.0 + 0.27)
    assert q is not None and abs(q[0] - p[0]) < 0.02 and abs(q[1] - p[1]) < 0.03
    assert 0.85 < q[2] < 0.97                     # 0.35 m below the release after 0.27 s
    eye = E.Eye(325.0, __import__("builtin_players").Court({}))
    eye.toss = tt
    pr, src = eye.launch_prior(1, 1.27, True)
    assert src == "toss" and abs(pr["y"][0] - p[1]) < 0.03
    pr, src = eye.launch_prior(2, 1.27, True)     # another point: the service law's prior
    assert src == "spot" and abs(pr["x"][0] - (-0.268 - 0.4)) < 0.05


def test_practice_player_toss_and_serve_timing():
    """The practice player's own toss fit, and its serve: the toss goes out on its own call grid (every 4 steps),
    TOSS_LEAD steps after the serve act's effect, and the act's contact time matches the toss's fall."""
    import importlib.util
    spec_ = importlib.util.spec_from_file_location("partner_t", Path(PLUGIN).parent / "practice_player" / "partner.py")
    PP = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(PP)
    pl = PP.Partner({"court": C.COURT.describe(), "action": {"layer_delay_steps": 11}}, "B", 1)
    p = np.array([0.7, 1.2, 1.1])
    pl.toss = {"key": (1, 100), "point": 1, "t0": 1.0, "rays": _toss_rays(p, [0.04 + 0.04 * i for i in range(5)]),
               "seen": set(), "fit": None}
    pl.toss["rays"] = [(1.0 + t, o, d) for t, o, d in pl.toss["rays"]]
    pl.toss["fit"] = pl._toss_fit()
    q = pl._toss_at(1.0)
    assert q is not None and np.allclose(q, p, atol=0.02)
    act = pl._serve({"phase": "open", "deadline_in_s": 2.5, "court": "right"}, 3, np.array([0.268, -1.6]), 400)
    assert act["type"] == "act" and act["base"] == [0.268, -1.6]
    n_fall = pl._fall(PP.SERVES["0.4"]["right"][0]["drop"])
    assert abs(act["t"] - (PP.TOSS_LEAD + n_fall) * 0.01) < 1e-9 and PP.TOSS_LEAD % pl.EVERY == 0
    assert pl._serve({"phase": "open", "court": "right"}, 3, np.array([0.268, -1.6]), 460) is None
    toss = pl._serve({"phase": "open", "court": "right"}, 3, np.array([0.268, -1.6]), 464)
    assert toss["type"] == "toss" and toss["height"] == 0.0
    assert pl._serve({"phase": "open", "deadline_in_s": 2.5, "court": "right"}, 4, np.array([0.268, -1.6]),
                     900)["normal"] == PP.SERVES["0.4"]["right"][1]["normal"]     # normal, then hard


def test_referee_net_post_and_service_positions():
    """A shuttle crossing the net plane outside the posts does not pass over the net
    (BWF Law 13.3.2), and at the ready step both robots must stand in their service courts (Law 9.1.3)."""
    c = C.COURT
    x = C.net_cross((c.POST_X + 0.05, -0.05, 0.8), (c.POST_X + 0.05, 0.05, 0.8))
    assert x is not None and x[2] is True
    assert C.net_cross((0.3, -0.05, 1.9), (0.3, 0.05, 1.9)) is None          # over the net between the posts
    assert C.net_cross((0.3, -0.05, 1.0), (0.3, 0.05, 1.0))[2] is False      # into the net
    for side, place, who in ((0, (-0.6, -1.6), "serve_fault:position"), (1, (0.268, -3.0), "receive_fault:position")):
        g = M.G1Match(first=0, modes=("falcon", "falcon"))
        g.worlds[side].place(0, place[0], place[1], W.FACE)
        for _ in range(130):
            g.step()
            if g.points:
                break
        assert g.points and g.points[0]["how"].startswith(who) and g.points[0]["winner"] == 1 - side, g.points
    g = M.G1Match(first=0, modes=("falcon", "falcon"))
    for _ in range(130):
        g.step()
    assert not g.points                          # both at their spots: no call


def test_shuttle_touching_a_body_is_that_sides_fault():
    """BWF Law 13: a shuttle that meets a robot's body (any link but the racket) stops there and
    the point goes to the other side; a planning copy's shuttle (rehearsals) does not check bodies."""
    g = M.G1Match(first=0, modes=("falcon", "falcon"))
    while g.k < g.leg["ready"] + 5:
        g.step()
    g.toss(0, [0.6, -1.5, 1.2], 0.0)
    g.sh.launch((-0.268, 0.5, 1.0), (0.0, 7.0, 0.9), hitter=1)   # straight at B's trunk (B's spot, A's frame)
    g.leg.update(state="served", turn=1, last_hitter=0, last_k=g.k, delivered_k=g.k)
    for _ in range(100):
        g.step()
        if g.points:
            break
    p = g.points[0]
    assert p["how"].startswith("receive_fault:body") and p["winner"] == 0 and p["fault"] == 1, p
    assert not g.sh.live and 1.0 < g.sh.p[1] < 1.9                     # stopped at B's body, not behind it
    assert g.sh.stopped and g.snapshot_view()["live"]                   # and shown there in the frames
    assert RL.Shuttle().body_sides == ()


def test_engref_serves_a_random_legal_serve():
    """D-exg1-a (11-02): the Engineer reference draws each point's serve from its legal set (the canned serve and
    the measured legal ones of the court), seeded: the same seed draws the same sequence, another seed another one."""
    import engref as E
    c = cfg("duel", level="low")
    m = SPORT.build(c)
    spec = SPORT.spec(c, "A", m)

    def draws(seed):
        r = E.EngReference(spec, "A", seed)
        assert r.SERVE_AIM == "random" and r.serves is not None
        return [(right, None if (o := r.serve_option(np.zeros(2), right)) is None else (o["scale"], o["row"], o["yaw"]))
                for right in (True, False) * 300]
    a, b = draws(1), draws(1)
    assert a == b and draws(2) != a
    left = {o for right, o in a if not right}
    right = {o for right, o in a if right}
    # D-g1fix-d (11-02, "a real player has many serve types"): the canned serve and the measured ones (>= 95 %
    # legal over 20 perturbed serves, the mean >= 10 cm and every serve >= 3 cm inside the lines, hit <= 1.13 m):
    # 12 right / 18 left, with the waist's yaw
    assert None in left and len(left) == 19 and None in right and len(right) == 13
    assert len({o[2] for o in left | right if o}) >= 5
    tab = E.EngReference(spec, "A", 1).serves_measured
    assert all(x["legal_n"][0] >= 0.95 * x["legal_n"][1] and x["margin_m"] >= 0.10 and x["worst_margin_m"] >= 0.03
               and x["hit_z_max"] <= 1.13 for x in tab)
    assert {x["kind"] for x in tab} >= {"high", "flick", "short"}


def test_hard_serve_practice_player_variant():
    """PPTRAIN-G1 (11-02): the practice player variant hardserve:HardServePartner draws from the same legal serves as
    the Engineer reference, seeded, every serve possible, the ones that won reference duels outright more often."""
    import collections
    import json as _json
    import hardserve as HS
    import engref as E
    c = cfg("duel", level="low")
    m = SPORT.build(c)
    spec = SPORT.spec(c, "A", m)

    def draws(cls, seed, n=600):
        r = cls(spec, "A", seed)
        return [(right, None if (o := r.serve_option(np.zeros(2), right)) is None else (o["scale"], o["row"], o["yaw"]))
                for right in (True, False) * n]
    a, b = draws(HS.HardServeReference, 1), draws(HS.HardServeReference, 1)
    assert a == b and draws(HS.HardServeReference, 2) != a
    base = draws(E.EngReference, 1)
    assert {o for _, o in a} <= {o for _, o in base}            # only the reference's legal serves
    aces = _json.load(open(Path(PLUGIN).parent / "practice_player" / "rl" / "g1_serve_aces.json"))["serves"]

    def rate(right, o):
        key = "%s|None|%d|0.0" % (right, 78 if right else 75) if o is None else "%s|%s|%s|%s" % (right, o[0], o[1], float(o[2]))
        return (aces.get(key) or {}).get("rate", 0.3)
    mean = lambda d: sum(rate(r, o) for r, o in d) / len(d)  # noqa: E731
    assert mean(a) > mean(base) + 0.1                           # harder serves on average
    cnt = collections.Counter(o for _, o in a)
    assert len(cnt) >= 20                                       # still many serve types
    import hardserve
    pp = hardserve.HardServePartner(spec, "B", 3)
    assert isinstance(pp.ref, HS.HardServeReference)


def test_practice_player_is_the_engineer_reference():
    """The practice player is the Engineer reference (practice_player/refpartner.py) at the joint
    layer, in its own directory with no official import; it serves (toss, then a plan) in a practice world."""
    import ast
    d = Path(PLUGIN).parent / "practice_player"
    official = {Path(x).stem for x in DECL["package"]["private_official"]} | {"opponent", "builtin_players"}
    for f in d.glob("*.py"):
        mods = {n.name.split(".")[0] for x in ast.walk(ast.parse(f.read_text())) if isinstance(x, ast.Import)
                for n in x.names} | {x.module.split(".")[0] for x in ast.walk(ast.parse(f.read_text()))
                                       if isinstance(x, ast.ImportFrom) and x.module}
        assert not mods & official, (f.name, mods & official)
    assert DECL["devworld"]["practice_player"]["player"] in ("refpartner:RefPartner", "truthpartner:TruthPartner",
                                                             "twinstroke:TwinStrokePartner")
    import refpartner
    c = SPORT.practice_config(cfg("match", level="low"), "A", "practice_player", 3, None)   # odd seed: it serves first
    m = SPORT.build(c)
    spec = SPORT.spec(dataclasses_replace(c, action_level="low"), "B", m)
    pl = refpartner.RefPartner(spec, "B", 3)
    layer = SPORT.action_layer("low")
    import builtin_players as BPL
    kinds, placed = [], None
    for _ in range(400):
        jl = (m.observe("A")["robot"].get("joint_layer") or {})
        if jl.get("placed") != placed:          # the seat stands still (else its feet move: a receive fault)
            placed = jl.get("placed")
            m.apply("A", layer.parse("A", BPL.stand_plan(m.observe("A")["robot"]["joints"]), m, None))
        if m.k % 2 == 0:
            o = m.observe("B")
            body = pl.act({"state": {**o, "step": m.k}, "observation": {}})
            if body is not None:
                kinds.append(body["type"])
                m.apply("B", layer.parse("B", body, m, None))
        m.step()
        if m.g.shots:
            break
    assert "toss" in kinds and "plan" in kinds and m.g.shots and m.g.shots[0]["serve"], (kinds[-5:], m.g.points[-1:])


def test_practice_player_truth_state_is_its_own_only():
    """PPTRAIN-G1 (11-02): with [devworld.practice_player] truth_state (or RO_PP_TRUTH=1) the practice player's seat in a
    practice world against it reads the shuttle's true state; your seat never does, nor any seat outside such a world;
    the truth variant plans a shot from it."""
    import truthpartner as TP
    G = type(SPORT).spec.__globals__                         # the loaded plugin module's globals
    c = SPORT.practice_config(cfg("match", level="low"), "A", "practice_player", 3, None)
    old = G["PP_TRUTH"]
    try:
        G["PP_TRUTH"] = True
        m = SPORT.build(c)
        assert "practice_truth" in m.observe("B")["robot"] and "practice_truth" not in m.observe("A")["robot"]
        d = SPORT.build(cfg("duel", level="low"))
        assert all("practice_truth" not in d.observe(s)["robot"] for s in ("A", "B"))
        spec = SPORT.spec(dataclasses_replace(c, action_level="low"), "B", m)
        pl = TP.TruthHardPartner(spec, "B", 3)
        st = {"point": 4, "step": 900, "t_since_played": 0.1, "ball_state": "coming to you", "heard": [],
              "robot": {"x": 0.268, "y": -1.6, "practice_truth": {"shuttle_pos": [-0.6, 1.0, 1.4],
                                                                  "shuttle_vel": [0.6, -6.0, 3.0], "live": True}}}
        assert pl._truth_plan(st)
        assert pl.ref.plan is not None and pl.ref.plan.get("k_c") is not None and pl.ref.plan["k_c"] > 900
        st["robot"]["practice_truth"]["live"] = False
        assert not pl._truth_plan(st)
    finally:
        G["PP_TRUTH"] = old
    assert DECL["devworld"]["practice_player"]["truth_state"] is (DECL["devworld"]["practice_player"]["player"] in
                                                                   ("truthpartner:TruthPartner",
                                                                    "twinstroke:TwinStrokePartner"))


def dataclasses_replace(c, **kw):
    import dataclasses
    return dataclasses.replace(c, **kw)


def test_practice_set_drills_50_receives():
    """/set in the practice world (opponent none, the shuttle machine) queues receive scenes: the
    opponent's serve of a kind (high, flick, drive, short) to a service court or a landing, or any shuttle state (a
    mid-rally shot), with the seat's robot at a stance; a scripted seat (a joint-level stand) drills 50 of them through
    core/practice.py, one point each, without serving or playing whole points; the time per drill is printed."""
    import time
    import builtin_players as bp
    from core import practice, taskspec
    taskspec.reset()
    w = practice.PracticeWorld(PLUGIN, cfg("match", level="low"), "A", "none", 5)
    try:
        sc = [{"serve": k, "court": ct, "stance": [0.35 if ct == "right" else -0.35, -1.9]}
              for k in ("high", "flick", "drive", "short") for ct in ("right", "left")] * 6
        sc.append({"launch": {"pos": [0.2, 1.5, 2.0], "vel": [0.0, -6.0, 2.0]}, "stance": [0.0, -1.5, 0.2]})
        sc.append({"serve": "short", "land": [0.4, -1.0], "delay_s": 0.0})
        r = w.set({"id": "w", "scenes": sc})
        assert r["ok"] and r["queued"] == 50 and "shuttle" not in json.dumps(r), r
        for bad in ({"serve": "smash"}, {"serve": "high", "launch": {"pos": [0, 1, 2], "vel": [0, -5, 1]}},
                    {"serve": "high", "stance": [0.0, 1.0]}, {"launch": {"pos": [0, 1, 2], "vel": [0, -500, 0]}},
                    {"serve": "high", "land": [0.0, 1.0]}, {"serve": "high", "speed": 3}):
            try:
                w.set({"id": "w", **bad})
                raise AssertionError(f"accepted {bad}")
            except Refused:
                pass
        m, g = w.m, w.m.g
        placed, t0, k0 = None, time.time(), g.k
        while len(g.points) < 50 and g.k < k0 + 50 * 600:
            acts = []
            if g.worlds[0].placed[0] != placed:
                placed = g.worlds[0].placed[0]
                acts = [bp.stand_plan(g.worlds[0].robot_state(0)["joints"])]
            w.step({"acts": acts, "n": 10})
        wall = time.time() - t0
        L = m.machine.launches
        assert len(g.points) >= 50 and len(L) >= 50, (len(g.points), len(L))
        assert [x["scene"] for x in L[:48]] == [k for k in ("high", "flick", "drive", "short") for _ in (0, 1)] * 6
        assert L[48]["scene"] == "launch" and L[48]["v0"] == [0.0, -6.0, 2.0] and L[49]["target"] == [0.4, -1.0]
        lands = [p for p in g.points[:48] if "landed in" in p["how"] or "touched" in p["how"]]
        assert len(lands) >= 44, [p["how"] for p in g.points[:48]]           # the serves arrive in your court
        assert g.falls[0] == 0 and not any(sh["side"] == 0 and sh["serve"] for sh in g.shots)   # it never served
        print(f"50 receive drills: {wall:.1f} s wall, {wall / 50:.2f} s per drill, "
              f"{(g.k - k0) * W.DT / 50:.2f} s simulated per drill")
    finally:
        w.close()
        taskspec.reset()


def test_receiver_chooses_its_stance():
    """BWF Law 9.1.3 (the receiver stands anywhere within its service court): the
    stance command, at both layers, sets the pelvis point where a side is placed when it receives in each service
    court (at once when that side receives in that court this point and the serve opens >= 0.5 s later, else from the
    next point it receives there); points outside the service court are refused; the feet are judged at the ready
    step wherever the robot stands; the server stays at its spot."""
    hi, lo = SPORT.action_layer("high"), SPORT.action_layer("low")
    m = SPORT.build(cfg("duel"))
    for layer in (hi, lo):
        for bad in ({"type": "stance"}, {"type": "stance", "right": [0.3]}, {"type": "stance", "right": [0.3, -1.6],
                                                                              "speed": 1}):
            assert refused(lambda: layer.parse("A", bad, m, None)), bad
        assert layer.parse("B", {"type": "stance", "right": [0.5, -1.4]}, m, None)["type"] == "stance"
    g = m.g                                      # first server A (side 0): B (side 1) receives in its right court
    assert g.leg["receiver"] == 1 and g.leg["right"]
    r = m.apply("B", hi.parse("B", {"type": "stance", "right": [0.5, -1.4], "left": [-0.6, -2.0]}, m, None))
    assert r.get("placed_now") and r["stance"] == {"right": [0.5, -1.4], "left": [-0.6, -2.0]}, r
    st = g.worlds[1].robot_state(0)
    assert abs(st["x"] - 0.5) < 0.03 and abs(st["y"] + 1.4) < 0.03, st
    sp = g.worlds[0].robot_state(0)
    assert abs(sp["x"] - C.COURT.spot(True)[0]) < 0.03                     # the server at its spot
    for bad in ({"right": [-0.2, -1.6]}, {"left": [0.3, -1.6]}, {"right": [0.5, -0.6]}, {"left": [-0.5, -2.9]}):
        assert "rejected" in g.set_stance(1, bad), bad
    assert g.stance[1] == {"right": (0.5, -1.4), "left": (-0.6, -2.0)}     # a refused command changes nothing
    while g.k < g.leg["ready"] + 20:
        g.step()
    assert not g.points                          # inside its service court, feet still: no call
    late = g.set_stance(1, {"right": [0.6, -1.5]})
    assert not late.get("placed_now") and g.receive_spot(1, True).tolist() == [0.6, -1.5]
    g.set_stance(1, {"right": None})
    assert g.receive_spot(1, True).tolist() == C.COURT.spot(True).tolist()
    g2 = M.G1Match(first=0, modes=("falcon", "falcon"))     # a stance with a foot on the side line: the receiver's
    assert "placed_now" in g2.set_stance(1, {"right": [C.COURT.X - 0.05, -1.6]})   # fault at the ready step
    for _ in range(130):
        g2.step()
        if g2.points:
            break
    assert g2.points and g2.points[0]["how"].startswith("receive_fault:position"), g2.points
    g3 = M.G1Match(first=0, modes=("falcon", "falcon"))     # the next point it receives there: placed at its stance
    g3.set_stance(1, {"left": [-0.6, -2.0]})
    g3.score = [1, 0]
    g3.leg["state"] = "done"
    g3.points.append({"server": 0, "winner": 0})
    g3.next_point()
    assert g3.leg["receiver"] == 1 and not g3.leg["right"]
    st = g3.worlds[1].robot_state(0)
    assert abs(st["x"] + 0.6) < 0.03 and abs(st["y"] + 2.0) < 0.03, st


def test_engref_receives_serves_with_short_swings():
    """The Engineer reference receives the other's serve standing still at its chosen
    stance with a short swing of its library (rl/g1_recv.npz: demonstrated swings, 0.14-0.55 s), timed to the
    flight (here the true flight given as its fit), and returns it into the other court without falling; it asks for
    its stance with the stance command."""
    import engref as E
    serves = json.loads((DATA / "recv_serves.json").read_text())
    lo = SPORT.action_layer("low")
    L = E.RecvLib()
    assert L.n >= 300 and 0.13 <= float(L.D.min()) and float(L.D.max()) <= 0.56 and len(L.kp) == 29
    for f in serves:
        right = bool(f["right"])
        m = SPORT.build(cfg("duel", level="low", seed=3, first="B"))   # B serves the first point: A receives
        g = m.g
        g.score[1] = 0 if right else 1
        g.leg["state"] = "done"
        g.points.append({"point": 0, "server": 1, "winner": 1, "how": "test setup", "score": list(g.score), "step": 0})
        g.next_point()
        assert g.leg["receiver"] == 0 and g.leg["right"] == right
        ref = E.EngReference(SPORT.spec(m.cfg, "A", m), "A", 3)
        assert ref.recv_lib is not None
        k_serve, won = None, None
        for _ in range(600):
            st = {**m.observe("A"), "step": m.k}
            if k_serve is not None:
                sk = ref.shot_key(st)
                if sk is not None:
                    ref.take_plan({"key": sk[0], "est": [k_serve * W.DT, f["p0"], f["v0"]], "in": True, "k_c": None})
            body = ref.decide(st)
            if body is not None:
                r = m.apply("A", lo.parse("A", body, m, None))
                assert "rejected" not in r, r
            if k_serve is None and g.leg["state"] == "held" and g.k >= g.leg["ready"] + 10:
                k_serve = g.k
                g.sh.launch(np.array(f["p0"], float), np.array(f["v0"], float), hitter=1)
                g.leg.update(state="served", turn=0, last_hitter=1, last_k=g.k, delivered_k=g.k)
                g.sh.hitter = 0
                m.heard[0].append({"k": g.k, "who": "opponent", "what": "serve"})
            n0 = len(g.points)
            m.step()
            if len(g.points) > n0:
                won = g.points[-1]
                break
        st0 = g.worlds[0].robot_state(0)
        assert ref.stats["recv_swings"] == 1 and ref.stats["recv_fallback"] == 0, ref.stats["recv_log"]
        assert won is not None and won["winner"] == 0 and "landed in" in won["how"], (f["cls"], won)
        assert g.falls[0] == 0 and st0["z"] > 0.6


def test_a_net_or_floor_contact_in_the_hits_own_step_is_judged():
    """A shot that meets the net, or the floor, within the same 10 ms control step as its hit (a net shot struck at
    the tape, a pick-up just above the floor) ends the rally there: the hitter's fault. Before badminton-g1-17 the
    referee took the step's hit and dropped its net / floor event; the shuttle was dead, nobody could play it, and
    6 s later the point went to the HITTER ("did not play the shuttle within 6 s")."""
    def play(state, events):
        g = M.G1Match(first=0, modes=("falcon", "falcon"))
        while g.k < g.leg["ready"] + 5:
            g.step()
        if state == "tossed":
            g.leg.update(state="tossed", last_k=g.k)
        else:
            g.leg.update(state="rally", turn=1, last_hitter=0, last_k=g.k, delivered_k=g.k)
        g.sh.events = [dict(e, k=g.k) for e in events]
        g._referee()
        return g
    serve = {"kind": "hit", "side": 0, "pos": [0.3, -0.4, 0.9], "v_out": [0.0, 6.0, 2.0], "speed": 6.3,
             "racket_speed": 5.0, "offcentre": 0.0, "m_eff": 0.1}
    shot = {"kind": "hit", "side": 1, "pos": [0.2, -0.2, 1.2], "v_out": [0.0, 8.0, 0.5], "speed": 8.0,
            "racket_speed": 6.0, "offcentre": 0.0, "m_eff": 0.1}
    net = {"kind": "net", "x": 0.1, "z": 1.3, "outside": False}
    g = play("tossed", [serve, net])                                   # the serve into the net in its own step
    p = g.points[-1]
    assert p["how"].startswith("serve_fault:net") and p["winner"] == 1 and p["fault"] == 0, p
    g = play("rally", [shot, net])                                     # side 1's shot into the net in its own step
    p = g.points[-1]
    assert "hit the net" in p["how"] and p["winner"] == 0 and p["fault"] == 1, p
    g = play("rally", [shot, {"kind": "land", "x": -0.2, "y": 0.3}])   # onto side 1's own half (A's frame y > 0)
    p = g.points[-1]
    assert "own half" in p["how"] and p["winner"] == 0 and p["fault"] == 1, p
    g = play("rally", [shot])                                          # a hit alone: the rally goes on
    assert not g.points and g.leg["state"] == "rally" and g.leg["turn"] == 0


def test_match_ends_at_its_400th_hit_within_the_rally():
    """badminton-g1-7 (OURGAPS 11-03): the match's MAX_HITS-th hit ends the rally at once (a let) and the match with
    it, so a rally has a finite length ([termination] max_unit_sim_s); a hit before it lets the rally go on."""
    def rally(hits_before):
        g = M.G1Match(first=0, modes=("falcon", "falcon"))
        while g.k < g.leg["ready"] + 5:
            g.step()
        g.leg.update(state="rally", turn=1, last_hitter=0, last_k=g.k, delivered_k=g.k)
        g.hits = hits_before
        g.sh.events = [{"kind": "hit", "side": 1, "k": g.k, "pos": [0.0, 1.0, 1.0], "speed": 5.0,
                        "racket_speed": 5.0, "offcentre": 0.0, "m_eff": 0.1}]
        g._referee()
        return g
    g = rally(M.MAX_HITS - 2)
    assert not g.done and not g.points and g.hits == M.MAX_HITS - 1 and g.leg["state"] == "rally"
    g = rally(M.MAX_HITS - 1)
    p = g.points[-1]
    assert g.done and g.hits == M.MAX_HITS and p["cap"] and p["winner"] is None and p["let"], p
    assert p["how"].startswith("match_limit") and g.winner == 1      # 0-0, no point won: 1 - first (match.py)
    t, leg = DECL["termination"], M.LEG_STEPS * W.DT                 # the declared bounds are the rules' (sport.toml)
    point = (C.READY_STEPS + C.SERVE_WINDOW_STEPS) * W.DT + leg
    assert t["max_units"] == M.MAX_POINTS
    assert math.isclose(t["max_unit_sim_s"], point + M.MAX_HITS * leg)
    assert math.isclose(t["max_sim_s"], M.MAX_POINTS * point + M.MAX_HITS * leg)


def test_twinstroke_practice_player():
    """G1PPTWIN (11-03): the practice player's learned rally controller (twinstroke.TwinStrokePartner): the shipped
    weights match its observation, the true descent it plans from is court.py's flight, it takes over from the serve's
    delivery with whole-body joint rows every control step (the walker's legs every 2), and one control call fits well
    inside the 10 ms control step on a CPU."""
    import time as _time
    import twinstroke as TS
    pol = TS.MLP(TS.POLICY_PATH)
    assert pol.mean.shape == (TS.OBS_DIM,) and pol.W[-1][0].shape[0] >= TS.ACT_DIM
    p, v = np.array([-0.5, 1.6, 1.0]), np.array([1.5, -5.0, 6.0])
    thr = TS.through_points(p, v)
    P_, V_, how = C.predict(tuple(p), tuple(v))
    for i, z in enumerate(TS.THROUGH_Z):                  # court.py's own flight: the first step below z on the way down
        j = next(n for n in range(1, len(P_)) if P_[n][2] <= z < P_[n - 1][2] and P_[n][2] < P_[n - 1][2])
        assert np.linalg.norm(np.asarray(P_[j][:2]) - thr[i, :2]) < 0.02 and abs(thr[i, 2] - j * C.SHUTTLE_DT) < 0.002
    c = SPORT.practice_config(cfg("match", level="low"), "A", "practice_player", 3, None)
    m = SPORT.build(c)
    spec = SPORT.spec(dataclasses_replace(c, action_level="low"), "B", m)
    pl = TS.TwinStrokePartner(spec, "B", 3)
    rb = {"x": 0.42, "y": -1.3, "yaw": math.pi / 2, "vx": 0.0, "vy": 0.0, "joints": list(TS.REST_Q),
          "joint_speeds": [0.0] * 29, "joint_layer": {"imu": {"quat": [0.7071, 0, 0, 0.7071], "gyro": [0, 0, 0],
                                                              "gravity": [0, 0, -1]}, "targets": list(TS.REST_Q),
                                                      "placed": 1, "down": False},
          "practice_truth": {"shuttle_pos": [-0.6, 1.0, 1.4], "shuttle_vel": [0.6, -6.0, 3.0], "live": True}}
    st = {"point": 2, "step": 500, "t_since_played": 0.02, "ball_state": "coming to you", "you_serve": False,
          "heard": [], "robot": rb, "racket_pos": [1.1, -1.3, 1.0], "racket_vel": [0, 0, 0]}
    ts = []
    for k in range(6):
        st["step"] = 500 + k
        t0 = _time.perf_counter()
        body = pl.act({"state": dict(st), "observation": {}})
        ts.append(_time.perf_counter() - t0)
        assert body["type"] == "plan" and body["groups"] == ["legs", "waist", "arms"] and len(body["q"][0]) == 29
        assert all(np.isfinite(body["q"][0]))
    assert pl.active and pl.tstats["takeovers"] == 1 and pl.thr[TS.PLAN_Z, 2] > 0
    assert sorted(ts)[len(ts) // 2] < 0.005             # the median control call (the first holds the descent)


def test_toss_for_service_follows_law_6():
    """badminton-g1-8 (BWF Law 6, D7): the toss is drawn from the match seed, not the seat: over seeds each side wins
    it, the same seed gives the same toss, the two orders of a seed mirror it; the winner serves unless it chooses to
    receive (service, before the first serve opens; once; only the winner); practice worlds have no toss."""
    for fmt, named in (("duel", "A"), ("match", "A")):
        won = {}
        for seed in range(1, 41):
            m = SPORT.build(cfg(fmt, seed=seed))
            w = m.names[m.g.coin["winner"]]
            won[seed] = w
            assert m.g.first == m.g.coin["winner"] and m.g.leg["server"] == m.g.coin["winner"]   # default: it serves
            assert m.names[m.g.coin["winner"]] == SPORT.build(cfg(fmt, seed=seed)).names[
                SPORT.build(cfg(fmt, seed=seed)).g.coin["winner"]]                               # same seed, same toss
            if fmt == "duel":                                        # the other order of the seed: the other side
                assert SPORT.build(cfg(fmt, seed=seed, first="B")).names[
                    SPORT.build(cfg(fmt, seed=seed, first="B")).g.coin["winner"]] != w
        assert len(set(won.values())) == 2, (fmt, won)               # both outcomes over seeds
        assert 10 <= sum(v == named for v in won.values()) <= 30, (fmt, won)
    # the winner chooses to receive: the other side serves, both robots placed again (the first point anew)
    seed = next(s for s in range(1, 41) if SPORT.build(cfg("duel", seed=s)).g.coin["winner"] == 0)
    m = SPORT.build(cfg("duel", seed=seed))
    g = m.g
    assert g.serve_view(0)["toss"]["won"] and not g.serve_view(1)["toss"]["won"]
    assert "rejected" in m.apply("B", {"type": "service", "choice": "serve"})           # not the winner's
    run_until(m, lambda m: m.k >= 20, platform=False)
    r = m.apply("A", {"type": "service", "choice": "receive"})
    assert r["toss"]["first_server"] == "opponent" and g.first == 1 and g.leg["server"] == 1, r
    assert len(g.legs) == 1 and g.leg["ready"] == g.k + C.READY_STEPS                    # the first point anew
    assert "rejected" in m.apply("A", {"type": "service", "choice": "serve"})           # once
    assert g.serve_view(1)["toss"] == {"won": False, "choice": "receive", "first_server": "you"}
    # too late: once the first point's serve opened, the winner serves
    m = SPORT.build(cfg("duel", seed=seed))
    run_until(m, lambda m: m.k >= m.g.leg["ready"] + 1, platform=False)
    assert "rejected" in m.apply("A", {"type": "service", "choice": "receive"}) and m.g.first == 0
    # parsing at both layers; practice worlds (they name who serves first) have no toss
    for level in ("high", "low"):
        m = SPORT.build(cfg("duel", level=level, seed=seed))
        layer = SPORT.action_layer(level)
        assert layer.parse("A", {"type": "service", "choice": "receive"}, m, None)["choice"] == "receive"
        assert refused(lambda: layer.parse("A", {"type": "service", "choice": "end"}, m, None))
    pc = SPORT.practice_config(cfg("duel"), "A", "practice_player", 4, None)
    assert SPORT.build(pc).g.coin is None


def test_practice_world_draws_the_match_camera():
    """core 0.5.21 (PCAM 11-03): with the task's every-step camera (sensors.delivery every_step) a practice world serves
    the match's observation: one frame of the two head cameras side by side (2 x 480 x 360, the match's image), the
    frame of step k - L (L = the declared latency, 2) with its available step k. Before, it drew the request model's
    4 frames per camera (1920 x 720). A duel task's machine world (opponent none: one seat) keeps the duel's keys."""
    import base64
    import io
    import os
    from PIL import Image
    from core import practice, taskspec
    ts = Path(PLUGIN).parents[2] / "tasks" / "badminton_g1-duel-engineer-standard" / "taskspec.json"
    old = os.environ.get("RO_TASKSPEC")
    os.environ["RO_TASKSPEC"] = str(ts)
    taskspec.reset()
    try:
        cams = json.loads(ts.read_text())["sensors"]["cameras"]
        L = int(cams[0]["latency_steps"])
        for opp, c in (("none", cfg("match", level="low")), ("none", cfg("duel", level="low")),
                       ("self", cfg("duel", level="low"))):
            w = practice.PracticeWorld(PLUGIN, c, "A", opp, 3)
            try:
                assert w.m.camera_model == "stream"
                w.step({"n": 7})
                r = w.observe({"seat": "A"})
                o = r["observation"]
                assert ("opponent_level" in r["now"]) == (c.format == "match"), (opp, c.format)   # the format's keys
                img = Image.open(io.BytesIO(base64.b64decode(o["image_png_b64"])))
                assert img.size == (sum(x["width"] for x in cams), cams[0]["height"]), (opp, img.size)
                k = w.m.k
                assert o["view_steps"] == [k - L] and o["latency_steps"] == L, (opp, o["view_steps"], k)
                assert [f["available_step"] for f in o["frames"]] == [k, k] and o["image_layout"] == P.IMAGE_LAYOUT_STREAM
            finally:
                w.close() if hasattr(w, "close") else None
        for fmt in ("match", "duel"):            # a practice-player world (two robots) keeps its task format's keys
            m = SPORT.build(SPORT.practice_config(cfg(fmt, level="low"), "A", "practice_player", 4, None))
            assert ("opponent_level" in m.observe("A")) == (fmt == "match"), fmt
    finally:
        if old is None:
            os.environ.pop("RO_TASKSPEC", None)
        else:
            os.environ["RO_TASKSPEC"] = old
        taskspec.reset()


# -------------------------------------------------------------------------------- retest-only opponent levels
def _retest_point(m, serve=None, n=900):
    """Play one point of a retest-level match (the platform's commands as the Host gives them); serve: (p, v) of a
    serve A delivers 10 steps after the point's ready step (A's frame). -> the point."""
    g = m.g
    for _ in range(n):
        for side, c in m.platform_commands(m.k, True):
            assert side == "opponent" and c["type"] in ("plan", "toss", "stance", "service", "none"), c
            m.apply(side, {k: v for k, v in c.items() if k not in ("decided_step", "info_steps")})
        if serve is not None and g.leg["state"] == "held" and g.k >= g.leg["ready"] + 10:
            g.sh.launch(np.array(serve[0], float), np.array(serve[1], float), hitter=0)
            g.leg.update(state="served", turn=1, last_hitter=0, last_k=g.k, delivered_k=g.k)
            g.sh.hitter = 1
            m.heard[1].append({"k": g.k, "who": "opponent", "what": "serve"})
            serve = None
        n0 = len(g.points)
        m.step()
        if len(g.points) > n0:
            return g.points[-1]
    raise AssertionError("the point did not end")


def _retest_match(level, server, action_level="high", seed=1):
    """A format-match world at a retest level whose next point `server` serves (A at the skill layer stands on its
    walking policy and sends nothing)."""
    m = SPORT.build(MatchConfig(sport="badminton_g1", format="match", seats=("A",), seed=seed, level=level,
                                action_level=action_level))
    g = m.g
    g.leg["state"] = "done"
    g.points.append({"point": 0, "server": server, "winner": server, "how": "test setup", "score": list(g.score),
                     "step": 0})
    m.reviewed = 1
    g.next_point()
    return m


def test_retest_levels_play_the_practice_player():
    """Format match's retest-only levels 21 / 22 put the practice player (the truth practice player /
    twinstroke, opponent.PARTNERS) on robot B at the joint layer, as its practice world runs it: it reads its own
    seat's view with the shuttle's true state (never A's), serves legally and returns A's serve; at the Engineer
    track (the seat's L 0) its commands carry their decision step and take effect at once."""
    import opponent as OP
    serve = json.loads((DATA / "recv_serves.json").read_text())
    f = next(s for s in serve if s["cls"] == "ref27_R_short")      # a serve both practice players return
    p, v = RL.to_side(1, f["p0"]), RL.to_side(1, f["v0"])          # B's serve to A, turned into A's serve to B
    for lv in (21, 22):
        m = _retest_match(lv, server=1)
        assert m.partner and m.g.modes == ("falcon", "joint") and isinstance(m.opp, OP.PartnerOpponent)
        assert m.opp.ref == OP.PARTNERS[lv]
        assert "practice_truth" in m.partner_view()["state"]["robot"] and "practice_truth" not in m.observe("A")["robot"]
        pt = _retest_point(m)
        assert [(s["side"], s["serve"]) for s in m.g.shots] == [(1, True)] and pt["winner"] == 1 and \
            "serve landed in" in pt["how"], (lv, pt)
        assert m.opp.stats["acts"] > 0 and m.opp.stats["refused"] == 0 and m.opp.stats["faults"] == 0
        m = _retest_match(lv, server=0)
        pt = _retest_point(m, (p.tolist(), v.tolist()))
        assert any(s["side"] == 1 and not s["serve"] for s in m.g.shots), (lv, pt, m.g.shots)
        assert m.opp.every == (2 if lv == 21 else 1)
        m = _retest_match(lv, server=1, action_level="low")
        assert m.g.modes == ("joint", "joint") and m.opp.timed
        cmds = []
        for _ in range(80):
            for side, c in m.platform_commands(m.k, True):
                assert c["decided_step"] == m.k and c["info_steps"]["truth"] == m.k
                cmds.append(c)
                m.apply(side, {k: v for k, v in c.items() if k not in ("decided_step", "info_steps")})
            m.step()
        assert cmds and m.opp.report()["partner"] == OP.PARTNERS[lv]


def test_weak_level_l1w():
    """BADL1 11-15: retest-only level 11 (L1W, below the official ladder's level 1) is level 1's program reading the
    shuttle's true state (practice_player/weakpartner.py) with a reaction time, a seeded swing-timing error, slower
    walking and the easy-serve draw: on robot B at the joint layer, its commands carry their decision step and the
    truth step; its timing errors repeat for a seed and differ between seeds; every serve it draws is legal."""
    import opponent as OP
    import weakpartner as WP
    assert OP.WEAK_LEVELS == {11: ("weakpartner:WeakTruthPartner", None, {})}
    m = _retest_match(11, server=1, action_level="low")
    assert m.partner and m.partner_truth and m.g.modes == ("joint", "joint") and m.opp.timed and not m.opp.camera
    cmds = []
    for _ in range(80):
        for side, c in m.platform_commands(m.k, True):
            assert c["decided_step"] == m.k and c["info_steps"]["truth"] == m.k
            cmds.append(c)
            m.apply(side, {k: v for k, v in c.items() if k not in ("decided_step", "info_steps")})
        m.step()
    assert cmds and m.opp.report()["partner"] == "weakpartner:WeakTruthPartner"
    p = m.opp.player
    assert isinstance(p, WP.WeakTruthPartner) and p.ref.recv_lib is None and p.ref.REACT_S > 0
    a, b = WP.WeakReference(m.partner_spec(), "B", 7), WP.WeakReference(m.partner_spec(), "B", 8)
    keys = [(pt, 100 + 37 * pt) for pt in range(40)]
    da = [a.shot_dk(k) for k in keys]
    assert da == [WP.WeakReference(m.partner_spec(), "B", 7).shot_dk(k) for k in keys] != [b.shot_dk(k) for k in keys]
    assert max(abs(x) for x in da) <= math.ceil(2.5 * a.TIMING_SD / 0.01) and any(da)
    assert a.V_MAX < 1.4 and a.eye.SPEED[0] < WP.E.Eye.SPEED[0]
    for right in (True, False):
        for _ in range(20):
            o = a.serve_random(right)
            assert o is None or any(x["legal"] and x["scale"] == o["scale"] and x["row"] == o["row"]
                                    for x in a.serves_measured if x["right"] == right)


def _stiff(m):
    """A at the joint layer stands stiff where it was placed (else it sinks and moves a foot before the serve)."""
    q = [float(x) for x in m.g.worlds[0].arb.target()]
    assert "rejected" not in m.apply("A", {"type": "plan", "groups": ["legs", "waist", "arms"], "q": [q], "kp": 300,
                                           "kd": 6})
    return m


def _engineer_read(monkeypatch, how):
    """BMFIX 11-13: set what the Engineer track's official levels read ([platform_seat] engineer_levels_read) for one
    test, in the loaded plugin (core.episode.load_plugin's ro_plugin), the plugin module and opponent.py."""
    import opponent as OP
    monkeypatch.setitem(type(SPORT).build.__globals__, "ENGINEER_LEVELS_READ", how)
    monkeypatch.setattr(P, "ENGINEER_LEVELS_READ", how)
    monkeypatch.setattr(OP, "ENGINEER_LEVELS_READ", how)


def test_official_levels_read_the_truth_under_op3():
    """BMFIX 11-13: sport.toml [platform_seat] engineer_levels_read = "truth": at the Engineer track every
    official level is the same program with the same weights (opponent.CAMERA_LEVELS: the planner without / with its
    receive library and hard serves, L3's own opp_l3_policy.npz) reading the shuttle's true state at its decision step,
    as levels 21 / 22 read it (declared asymmetry OP3, the Engineer track only); its commands carry their decision step
    and the truth step. The Athlete track's levels and the retest levels are unchanged."""
    import opponent as OP
    assert DECL["platform_seat"]["engineer_levels_read"] == "truth" == OP.ENGINEER_LEVELS_READ
    op3 = next(a for a in DECL["asymmetry"] if a["id"] == "OP3")
    assert op3["channel"] == "truth" and op3["levels"] == [1, 2, 3] and op3["tracks"] == ["engineer"]
    assert "OP3" in DECL["spec"]["opponent"]
    assert OP.PARTNERS == {21: "truthpartner:TruthPartner", 22: "twinstroke:TwinStrokePartner"}
    serve = json.loads((DATA / "recv_serves.json").read_text())
    f = next(s for s in serve if s["cls"] == "ref27_R_short")
    p, v = RL.to_side(1, f["p0"]), RL.to_side(1, f["v0"])
    for lv in (1, 2, 3):
        m = _retest_match(lv, server=1)                 # the Athlete track: unchanged (the reference G1's style)
        assert not m.partner and not m.partner_truth and isinstance(m.opp, OP.Opponent)
        m = _retest_match(lv, server=1, action_level="low")
        assert m.partner and m.partner_truth and isinstance(m.opp, OP.PartnerOpponent) and not m.opp.camera
        assert (m.opp.ref, m.opp.policy) == OP.CAMERA_LEVELS[lv][:2] and m.opp.timed
        assert "practice_truth" in m.partner_view()["state"]["robot"]
        cmds = []
        for _ in range(80):
            for side, c in m.platform_commands(m.k, True):
                assert c["decided_step"] == m.k and c["info_steps"].get("truth") == m.k
                cmds.append(c)
                m.apply(side, {k: x for k, x in c.items() if k not in ("decided_step", "info_steps")})
            m.step()
        assert cmds
        m = _stiff(_retest_match(lv, server=0, action_level="low"))
        pt = _retest_point(m, (p.tolist(), v.tolist()))
        if lv > 1:
            assert any(s["side"] == 1 and not s["serve"] for s in m.g.shots), (lv, pt, m.g.shots)
        r = m.opp.report()
        assert r["acts"] > 0 and r["refused"] == 0 and r["faults"] == 0 and "camera_fits" not in r


def test_official_levels_play_at_the_camera(monkeypatch):
    _engineer_read(monkeypatch, "camera")             # BMFIX: the camera reading ([platform_seat] engineer_levels_read)
    """Format match's three official levels (LEVELS-A 11-06). At the Engineer track (the joint layer, x1) each is a
    joint-layer program of the platform on robot B (opponent.CAMERA_LEVELS) that reads the camera model's fit where the
    practice player reads the truth: its view from the match holds no true shuttle state, it fits the shot coming to it
    from the camera channel, serves legally and returns A's serve; its commands carry their decision step and the camera
    step. Level 3's weights are its own (opp_l3_policy.npz, a private official file), never the practice player's.
    At the Athlete track (the skill layer, x20) each level is a style of the reference G1 (opponent.LEVELS)."""
    import hashlib
    import opponent as OP
    assert sorted(OP.CAMERA_LEVELS) == list(P.JOINT_LEVELS) == sorted(OP.LEVELS) == [1, 2, 3]
    assert DECL["formats"]["match"]["levels"] == DECL["official"]["levels"] == [1, 2, 3]
    assert "opp_l3_policy.npz" in DECL["package"]["private_official"]
    h = lambda f: hashlib.sha256((Path(PLUGIN).parent / f).read_bytes()).hexdigest()
    assert h(OP.CAMERA_LEVELS[3][1]) != h("practice_player/rl/g1_twinstroke.npz")
    serve = json.loads((DATA / "recv_serves.json").read_text())
    f = next(s for s in serve if s["cls"] == "ref27_R_short")
    p, v = RL.to_side(1, f["p0"]), RL.to_side(1, f["v0"])
    for lv in (1, 2, 3):
        m = _retest_match(lv, server=1)                 # the Athlete track: the reference G1's style
        assert not m.partner and isinstance(m.opp, OP.Opponent) and m.opp.style == OP.LEVELS[lv]
        assert m.g.modes == ("falcon", "falcon")
        m = _retest_match(lv, server=1, action_level="low")
        assert m.partner and not m.partner_truth and m.g.modes == ("joint", "joint")
        assert isinstance(m.opp, OP.PartnerOpponent) and m.opp.camera and m.opp.timed
        assert "practice_truth" not in m.partner_view()["state"]["robot"]
        cmds = []
        for _ in range(80):
            for side, c in m.platform_commands(m.k, True):
                assert c["decided_step"] == m.k and "truth" not in c["info_steps"]
                cmds.append(c)
                m.apply(side, {k: v for k, v in c.items() if k not in ("decided_step", "info_steps")})
            m.step()
        assert cmds
        m = _stiff(_retest_match(lv, server=1, action_level="low"))
        pt = _retest_point(m)
        assert [(s["side"], s["serve"]) for s in m.g.shots][:1] == [(1, True)], (lv, pt)
        m = _stiff(_retest_match(lv, server=0, action_level="low"))
        pt = _retest_point(m, (p.tolist(), v.tolist()))
        assert m.opp.n_fits > 0, (lv, pt)
        if lv > 1:                                      # (level 1, without the receive library, misses this one)
            assert any(s["side"] == 1 and not s["serve"] for s in m.g.shots), (lv, pt, m.g.shots)
        r = m.opp.report()
        assert r["acts"] > 0 and r["refused"] == 0 and r["faults"] == 0 and r["policy"] == OP.CAMERA_LEVELS[lv][1]


def test_retest_levels_are_never_offered(monkeypatch):
    """The retest-only levels are declared for the platform only (sport.toml [devworld.practice_player]
    platform_levels: the simulator directory then holds practice_player/, a private_official directory): not in format
    match's levels, the official ladder, the hidden seed cells or a seat's /spec; the duel refuses them; level 1 at the
    Engineer track is a joint-layer program on the camera model."""
    import opponent as OP
    _engineer_read(monkeypatch, "camera")             # BMFIX: level 1 at the camera ([platform_seat] engineer_levels_read)
    lv = DECL["devworld"]["practice_player"]["platform_levels"]
    assert sorted(lv) == sorted([*OP.PARTNERS, *OP.WEAK_LEVELS]) == [11, 21, 22] and tuple(lv) == P.RETEST_LEVELS
    assert not set(lv) & set(DECL["formats"]["match"]["levels"]) and not set(lv) & set(DECL["official"]["levels"])
    assert not any(k.endswith(("L11", "L21", "L22")) for k in DECL["official"]["hidden_seeds"]["counts"])
    assert "practice_player" in DECL["package"]["private_official"]
    for x in lv:
        try:
            SPORT.build(MatchConfig(sport="badminton_g1", format="duel", seats=("A", "B"), seed=1, level=x,
                                    first="A", action_level="low"))
            raise AssertionError(f"the duel took level {x}")
        except ValueError:
            pass
    m = SPORT.build(cfg("match", level="low"))
    assert m.partner and isinstance(m.opp, OP.PartnerOpponent) and m.opp.camera and m.g.modes == ("joint", "joint")
    spec = json.dumps(SPORT.spec(m.cfg, "A", m))
    assert "platform_levels" not in spec and "practice_truth" not in spec and "PartnerOpponent" not in spec


def test_retest_opponent_in_real_time():
    """In a real-time world (slowdown set, the core never waits for the platform) the retest
    opponent and an official joint-layer level's (3) run in one process of their own (on the platform seat's CPUs where the deployment reserves them), started
    before t0; its acts come back while the world runs and take effect at the first boundary after they are back."""
    import time as _time
    for lv in (22, 3):                                  # a retest level and an official joint-layer level
        _real_time_opponent(lv, _time)


def test_official_level_fits_in_its_process(monkeypatch):
    """BMFIX 11-13: in a real-time world an official level's camera fit (about 0.1 s of CPU per fit) runs in the
    player's own process with each decision, never in the world thread: while A's serve comes to it the world's steps
    stay short, the fits are counted and timed in its report (fit_in_player_process, fit_ms), and the in-world fit
    path stays the one of the worlds without a clock (test_official_levels_play_at_the_camera)."""
    import time as _time
    _engineer_read(monkeypatch, "camera")
    serve = json.loads((DATA / "recv_serves.json").read_text())
    f = next(s for s in serve if s["cls"] == "ref27_R_short")
    p, v = RL.to_side(1, f["p0"]), RL.to_side(1, f["v0"])
    for lv in (2, 3):
        m = SPORT.build(MatchConfig(sport="badminton_g1", format="match", seats=("A",), seed=1, level=lv,
                                    action_level="low", slowdown=1.0))
        try:
            assert m.opp.proc is not None and m.opp.camera
            g = m.g
            g.leg["state"] = "done"
            g.points.append({"point": 0, "server": 0, "winner": 0, "how": "test setup", "score": list(g.score),
                             "step": 0})
            m.reviewed = 1
            g.next_point()
            _stiff(m)
            sv, worst = (p.tolist(), v.tolist()), 0.0
            for _ in range(400):
                for side, c in m.platform_commands(m.k, False):
                    m.apply(side, {k: x for k, x in c.items() if k not in ("decided_step", "info_steps")})
                if sv is not None and g.leg["state"] == "held" and g.k >= g.leg["ready"] + 10:
                    g.sh.launch(np.array(sv[0], float), np.array(sv[1], float), hitter=0)
                    g.leg.update(state="served", turn=1, last_hitter=0, last_k=g.k, delivered_k=g.k)
                    g.sh.hitter = 1
                    m.heard[1].append({"k": g.k, "who": "opponent", "what": "serve"})
                    sv = None
                n0 = len(g.points)
                t0 = _time.monotonic()
                m.step()
                worst = max(worst, _time.monotonic() - t0)
                _time.sleep(max(0.0, 0.01 - (_time.monotonic() - t0)))
                if len(g.points) > n0:
                    break
            assert sv is None
            r = m.opp.report()
            assert r.get("fit_in_player_process") and r["fit_ms"]["n"] > 0 and r["camera_fits"] > 0, r
            assert worst < 0.05, (lv, worst)               # the in-world fit held a step for ~0.12 s
            assert r["faults"] == 0, r
        finally:
            m.opp.close()


def _real_time_opponent(lv, _time):
    m = SPORT.build(MatchConfig(sport="badminton_g1", format="match", seats=("A",), seed=1, level=lv,
                                action_level="low", slowdown=1.0))
    try:
        assert m.opp.proc is not None and m.opp.proc.is_alive() and m.opp.every == 1
        n = 0
        for _ in range(300):
            for side, c in m.platform_commands(m.k, False):
                assert c["decided_step"] <= m.k
                m.apply(side, {k: v for k, v in c.items() if k not in ("decided_step", "info_steps")})
                n += 1
            t0 = _time.monotonic()
            m.step()
            _time.sleep(max(0.0, 0.01 - (_time.monotonic() - t0)))
        r = m.opp.report()
        assert n > 0 and r["acts"] == n and r["faults"] == 0 and r["decisions"] > 100, r
    finally:
        m.opp.close()
    assert m.opp.proc is None
