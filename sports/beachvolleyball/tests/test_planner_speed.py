"""The scripted pair's planner made faster for real time (task 30, v0.1 1.4: the platform seat at x1): each speed-up
against the code it replaced (kept here as the reference), on random inputs. Bit for bit where the speed-up claims it."""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tactics  # noqa: E402

BALL = {"diameter_m": 0.21, "mass_kg": 0.27, "air_density_kg_m3": 1.2, "cd": 0.47, "restitution_hand": 0.6}


def fly_before(f, p, V, t_max=4.0, dt=0.01):
    """tactics.Flight.fly before the speed-up (every step on the flights still up by index)."""
    V = np.array(V, float)
    P = np.broadcast_to(np.asarray(p, float), V.shape).copy()
    land, cross = np.full((len(V), 3), np.nan), np.full((len(V), 2), np.nan)
    top, alive, t = P[:, 2].copy(), np.ones(len(V), bool), 0.0
    while t < t_max and alive.any():
        ix = np.flatnonzero(alive)
        u = V[ix] - f.wind
        a = tactics.G - f.k * np.linalg.norm(u, axis=1, keepdims=True) * u
        P1 = P[ix] + V[ix] * dt + 0.5 * a * dt * dt
        c = (np.sign(P[ix, 0]) != np.sign(P1[:, 0])) & np.isnan(cross[ix, 0])
        s = P[ix[c], 0] / (P[ix[c], 0] - P1[c, 0])
        cross[ix[c]] = (P[ix[c]] + s[:, None] * (P1[c] - P[ix[c]]))[:, 1:][:, ::-1]
        top[ix] = np.maximum(top[ix], P1[:, 2])
        down = P1[:, 2] < f.r
        s = (P[ix[down], 2] - f.r) / (P[ix[down], 2] - P1[down, 2])
        land[ix[down]] = np.c_[(P[ix[down]] + s[:, None] * (P1[down] - P[ix[down]]))[:, :2], t + s * dt]
        alive[ix[down]] = False
        P[ix], V[ix] = P1, V[ix] + a * dt
        t += dt
    return land, top, cross


def test_fly_is_bit_identical():
    """Flight.fly packs the flights still up (no index per step): the same landings, apexes and net crossings."""
    g = np.random.default_rng(0)
    for _ in range(200):
        f = tactics.Flight(BALL, g.normal(0, 3, 2))
        p = np.array([g.uniform(-4, 4), g.uniform(-2, 2), g.uniform(0.5, 2.5)])
        V = g.normal(0, 6, (int(g.integers(1, 150)), 3))
        t_max = float(g.choice([1.0, 5.0]))
        for a, b in zip(fly_before(f, p, V, t_max), f.fly(p, V, t_max)):
            assert np.array_equal(a, b, equal_nan=True)


def test_pmap_in_processes_is_the_same():
    """planproc.pmap in the planner's processes (a platform seat live: scripted.Team.rx_stances's stances of each arm
    and angle at once) gives what it gives in turn, in order."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    import plan as P
    import planproc
    import scripted
    from core.episode import load_plugin
    sport = load_plugin(str(Path(__file__).resolve().parents[1] / "plugin.py"))
    body = type(sport).spec.__globals__["planner_body"]()
    f = tactics.Flight(BALL, (1.0, -0.5))
    g = np.random.default_rng(3)
    jobs = []
    for _ in range(6):
        p0 = np.array([-3.5, g.uniform(-1.5, 1.5), 2.6])
        v0 = np.array([g.uniform(6.0, 9.0), g.uniform(-1.0, 1.0), g.uniform(2.0, 5.0)])
        path = f.path(p0, v0)
        for arm, az in (("right", scripted.BEST_AZ[0]), ("left", scripted.BEST_AZ[2])):
            jobs.append((body, f, path, 1, arm, (scripted.SET[0], scripted.SET[1]), scripted.COURT[:4], 0.75, False,
                         scripted.RISE, az, 60, 2.0, (1.0,)))
    alone = planproc.pmap(P.block_plan, jobs)
    planproc._POOL = ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn"))
    try:
        many = planproc.pmap(P.block_plan, jobs)
    finally:
        planproc._POOL.shutdown()
        planproc._POOL = None
    assert sum(x is not None for x in alone) >= 2
    for a, b in zip(alone, many):
        assert (a is None) == (b is None)
        if a is not None:
            for x, y in zip(a, b):
                assert np.array_equal(np.asarray(x), np.asarray(y))


def test_arm_ik_derivatives_match_finite_differences():
    """plan.block_arm and plan.push_arm give arm_lm their residual's derivatives (each joint turns what lies past it
    about its axis) in place of finite differences: the derivatives agree within the differences' error, and the
    postures they find are the same within 1e-5 rad (not bit for bit: a round's step differs by ~1e-6)."""
    import math

    import plan as P
    from core.episode import load_plugin
    sport = load_plugin(str(Path(__file__).resolve().parents[1] / "plugin.py"))
    body = type(sport).spec.__globals__["planner_body"]()
    lm, errs = P.arm_lm, []

    def checked(res, q, free, lo, hi, iters, jac=None):
        r = res(q)
        J = np.empty((len(r), len(free)))
        for c, k in enumerate(free):
            dq = q.copy()
            dq[k] += 1e-6
            J[:, c] = (res(dq) - r) / 1e-6
        errs.append(float(np.abs(jac(q) - J).max()))
        return lm(res, q, free, lo, hi, iters, jac)

    def by_differences(res, q, free, lo, hi, iters, jac=None):
        return lm(res, q, free, lo, hi, iters)
    g = np.random.default_rng(1)
    seed = np.r_[P.READY, np.array(P.READY) * body.mirror("right")]
    for _ in range(40):
        arm = "right" if g.random() < 0.5 else "left"
        el, az = math.radians(g.uniform(0, 85)), math.radians(g.uniform(20, 80)) * (-1 if arm == "right" else 1)
        n = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        got = []
        for fn in (checked, by_differences):
            P.arm_lm = fn
            try:
                q = P.block_posture(body, arm, n, seed)
                c = body.fk(np.zeros(3), np.eye(3), arm, q)[0] if q is not None else None
                qp = None if q is None else P.push_arm(body, arm, c - 0.05 * n, n, q - 0.6 * (np.arange(7) == 3))
            finally:
                P.arm_lm = lm
            got.append((q, qp))
        for a, b in zip(*got):
            assert (a is None) == (b is None)
            if a is not None:
                assert np.abs(a - b).max() < 1e-5
    assert max(errs) < 1e-5


def test_snapshot_pickle_is_the_same():
    """planproc._Out passes the plain objects (most of a snapshot's) at once: the same bytes as before (every object
    asked for a persistent id), the first time (the shared objects sent once) and after."""
    import io
    import types

    import mujoco
    import planproc
    import scripted
    from core.episode import load_plugin
    from core.sport import MatchConfig
    sport = load_plugin(str(Path(__file__).resolve().parents[1] / "plugin.py"))
    pin = type(sport).spec.__globals__["PIN"]
    m = sport.build(MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=1, first="A",
                                action_level="low", level=4, params=pin))
    for _ in range(30):
        m.W.step()

    class Before(planproc._Out):
        def persistent_id(self, o):
            if isinstance(o, types.ModuleType):
                return ("mod", o.__name__)
            if isinstance(o, mujoco.MjModel):
                return ("model",)
            if isinstance(o, mujoco.MjData):
                if id(o) in self.datas:
                    return ("data",)
                self.datas.add(id(o))
                return ("data", {k: getattr(o, k) for k in planproc.fields(o.model)}, float(o.time))
            if id(o) in self.shared:
                if id(o) in self.sent:
                    return ("once", id(o))
                self.sent[id(o)] = o
                return ("once", id(o), pickle.dumps(o, protocol=5))
            return None

    def dump(cls, sent):
        f = io.BytesIO()
        cls(f, sent, {id(o): o for o in [*m.W.weights(), m.body, m.W.xml]}).dump(scripted.Ahead(m))
        return f.getvalue()
    a, b = {}, {}
    for _ in range(2):
        assert dump(Before, a) == dump(planproc._Out, b)


def test_planner_process_has_the_worlds_actuators():
    """The planner process compiles the scene XML itself (planproc.serve); the world changes its actuators after
    compiling (bodies/servo.py implicit_actuators: affine bias, no ctrl clamp, for the implicit PD damping). The worker
    takes them with the scene (planproc.actuators): its model's actuators are the world's, so a snapshot stepped on
    there moves as the world does (without them the damping was cancelled there: ctrl = tau + kd qd, a plain torque)."""
    import planproc
    from core.episode import load_plugin
    from core.sport import MatchConfig
    sport = load_plugin(str(Path(__file__).resolve().parents[1] / "plugin.py"))
    pin = type(sport).spec.__globals__["PIN"]
    m = sport.build(MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=1, first="A",
                                action_level="low", level=4, params=pin))
    w = planproc.Worker(m.W.xml, m.W.n, m.W.model)
    try:
        got = w.submit(planproc.actuators, (m.W.model,)).result(timeout=300)
    finally:
        w.close()
    want = planproc.actuators(m.W.model)
    assert got.keys() == want.keys()
    for k, v in want.items():
        assert np.array_equal(got[k], v), k


def test_fork_preview_is_the_same():
    """planproc.fork (a receive play's walks tried at once: scripted.Team.rx_grid) gives what the call gives in this
    process, bit for bit (the fork copies the process as it is: the world, its solo copies)."""
    import planproc
    from core.episode import load_plugin
    from core.sport import MatchConfig
    sport = load_plugin(str(Path(__file__).resolve().parents[1] / "plugin.py"))
    pin = type(sport).spec.__globals__["PIN"]
    m = sport.build(MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=1, first="A",
                                action_level="low", level=4, params=pin))
    for _ in range(30):
        m.step()
    p = m.W.robot_state(2)
    walk = {"type": "walk_plan", "goal": [p["x"] + 0.6, p["y"] - 0.4, m.W.walking[2]["vx_max_m_s"]],
            "face": float(p["yaw"]), "hold_face": True}
    h = planproc.fork(m.W.preview, 2, walk, 80)
    want = m.W.preview(2, walk, 80)
    got = planproc.joined(h)
    for a, b in zip(want["trunk"] + tuple(x for palm in want["palms"] for x in palm),
                    got["trunk"] + tuple(x for palm in got["palms"] for x in palm)):
        assert np.array_equal(a, b)


def test_live_lead_follows_the_plans_seconds():
    """scripted.Team.live_lead: without a clock 0 (the match a function of its inputs); live, a receive play's kind
    planned as far ahead as LIVE_S (before 3 of its kind), then as LIVE_Q of its last LIVE_N, at the match's pace."""
    from types import SimpleNamespace

    import scripted
    T = SimpleNamespace(clock=None, timing={"live_s": {}})
    assert scripted.Team.live_lead(T, "rx1") == 0
    T.clock = (0, 0.0, 50.0)                                     # (x2: 50 control steps a wall second)
    assert scripted.Team.live_lead(T, "rx1") == int(np.ceil(scripted.LIVE_S["rx1"] * 50))
    T.timing["live_s"]["rx1"] = [0.2, 0.2]
    assert scripted.Team.live_lead(T, "rx1") == int(np.ceil(scripted.LIVE_S["rx1"] * 50))
    T.timing["live_s"]["rx1"] = [0.2] * 10 + [0.4]
    assert scripted.Team.live_lead(T, "rx1") == int(np.ceil(np.quantile([0.2] * 7 + [0.4], scripted.LIVE_Q) * 50))
