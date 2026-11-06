"""tennis_g1-7 (B5: the release seat, nothing given + one GPU; from the GPU nothing-given tests of 10-30 / 11-01 on
tennis_g1-6 / core 0.5.7: no action latency, the joint sensors on).
tennis_g1's adoption of the GPU training kit (docs/gpu_training_kit.md), as badminton_g1's (#426): the seat's twin
model and chain are the match's (seat/make_twin.py), the kit's CPU chain steps the seat's joint interface (the match's
OpenArbiter, all 29 joints, nothing given, saturation included) bit for bit, the toolkit manifest's sha256 hold, and
the GPU twin agrees with the CPU chain on the match's MuJoCo within the kit's tolerances (bodies/gpu/parity.py).
The twin's ball, net, racket, touches and rules (seat/ball_gpu.py, layer 2 of the twin; its neutral tools, layer 3)
against the match's own code: the constants it copies, the venue's solid parts, the flight and the impact law (float64,
any device), the rules on random event sequences against referee.Game, a hit, the toss device and a service, the
cross-world state transfer, the state's read and write, the sampler's legality; and on a GPU the full parity
(seat/ball_parity.py). The seat's texts name no training method (STANDARDS C4).
Run: python3 tests/test_gpu_kit.py (the twin parts need the kit's Python, /opt/train/bin/python, on its CPU or a GPU;
the parity parts RO_MATCH_PYTHON = a Python with MuJoCo 3.3.7; each part skips otherwise)."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, ROOT, os.path.join(HERE, "seat"), os.path.join(HERE, "seat", "lib"), os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402


def test_twin_files_are_the_match():
    if mujoco.__version__ != "3.3.7":
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    from bodies.gpu.chain import Chain
    assert open(MT.MODEL).read() == MT.model_xml()
    shipped = Chain.from_json(MT.CHAIN)
    assert shipped.same_as(MT.chain_of()) == []
    assert shipped.prefix == "" and sum(shipped.agent) == 29 and shipped.latency_physics_steps == 0   # core 0.5: L = 0
    assert not any(shipped.gravity_comp) and shipped.physics_dt == 0.001 and shipped.control_dt == 0.01
    assert shipped.gains == "capped" and not shipped.feedforward and shipped.velocity_targets
    assert shipped.sensing is not None and shipped.damping == "implicit"      # #417: the joint sensors, implicit damping


def test_twin_robot_is_the_match_robot():
    """The twin model's robot is the match world's seat robot: the same bodies, masses, joints and actuators as robot
    A of the match (sim/g1world.py: prefix A_), the same timestep and integrator."""
    import numpy as np
    import make_twin as MT
    sys.path.insert(0, os.path.join(HERE, "sim"))
    import g1world as GW
    tw = mujoco.MjModel.from_xml_path(MT.MODEL)
    W = GW.World(sensing_seed=1)
    wm = W.m
    assert tw.opt.timestep == wm.opt.timestep and tw.opt.integrator == wm.opt.integrator
    names = [mujoco.mj_id2name(tw, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, tw.nbody)]
    for n in names:
        a, b = mujoco.mj_name2id(tw, mujoco.mjtObj.mjOBJ_BODY, n), mujoco.mj_name2id(wm, mujoco.mjtObj.mjOBJ_BODY, "A_" + n)
        assert b >= 0, n
        assert abs(tw.body_mass[a] - wm.body_mass[b]) < 1e-12, n
        assert np.allclose(tw.body_inertia[a], wm.body_inertia[b], atol=1e-12), n
    for j in range(1, tw.njnt):
        n = mujoco.mj_id2name(tw, mujoco.mjtObj.mjOBJ_JOINT, j)
        k = mujoco.mj_name2id(wm, mujoco.mjtObj.mjOBJ_JOINT, "A_" + n)
        assert k >= 0, n
        assert np.allclose(tw.jnt_range[j], wm.jnt_range[k]) and tw.dof_armature[tw.jnt_dofadr[j]] == \
            wm.dof_armature[wm.jnt_dofadr[k]] and tw.dof_damping[tw.jnt_dofadr[j]] == wm.dof_damping[wm.jnt_dofadr[k]], n


def test_cpu_chain_is_the_arbiter():
    """The seat's joint interface in the nothing-given test: CpuChain and the match's OpenArbiter (placed as
    sim/nothing.py places it: every joint at the default gains) step the twin model
    identically, all 29 joints, the pelvis free (the robot stands on a stiff row and moves), rows that saturate at
    the speed limits, velocity targets and the agent's gains included. The joint sensors are off on both sides here
    (each side draws its noise from its own stream: with them on the two differ by about 1e-4 rad within 0.8 s, as
    bodies/gpu/parity.py's strict trials, which run without them too); the shipped chain carries the match's sensor
    model (test_twin_files_are_the_match)."""
    import numpy as np
    import make_twin as MT
    from bodies.gpu import chain as CH
    m, d, sim = MT.placed(open(MT.MODEL).read(), sensing=None)
    arb = sim.arb
    c = MT.chain_of(open(MT.MODEL).read(), delay_control_steps=0, sensing=None)
    assert getattr(arb, "sense", None) is None and c.sensing is None
    q0 = d.qpos[arb.qadr].copy()
    cc = CH.CpuChain(m, c)
    cc.reset(q=q0)
    cc.d.qpos[:], cc.d.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(m, cc.d)
    cc.row = q0.copy()
    kp, kd = arb.open_kp.copy(), arb.open_kd.copy()
    kp[:12], kd[:12] = 400.0, 8.0
    rows = np.array([q0 + 0.03 * np.sin(2 * np.pi * 0.7 * (k + 1) * 0.01 + np.arange(c.n)) for k in range(80)])
    rows[40, 15:] += 1.5                                   # a jump the speed limits saturate
    qd = np.full(c.n, 0.05)
    for k in range(80):
        assert sim.command(q=rows[k], kp=kp, kd=kd, qd=qd) is None
        sim.step(1)
        cc.step(rows[k], kp=kp, kd=kd, qd=qd)
    assert int(arb.sat_counts.sum()) > 0 and cc.saturations > 0
    assert float(np.abs(d.qpos - cc.d.qpos).max()) == 0.0


def test_toolkit_manifest():
    from skilleval import toolkit as tk
    assert not tk.problems(os.path.join(HERE, "seat", "toolkit_nothing.toml"), "tennis_g1", "low")


def test_gpu_parity():
    try:
        import torch
        import mujoco_warp  # noqa: F401
    except ImportError:
        print("  (not the kit's Python: skipped)")
        return
    if not torch.cuda.is_available():
        print("  (no GPU: skipped)")
        return
    from bodies.gpu import parity as P
    import make_twin as MT
    rep = P.run(MT.MODEL, open(MT.CHAIN).read(), cpu="chain", seconds=4.0)
    print(json.dumps({t: {k: v for k, v in r.items() if "strict" in k or "first" in k}
                      for t, r in rep["trials"].items()}))
    assert rep["failures"] == [], rep["failures"]


# ---------------------------------------------------------------------------------------------- the ball (layer 2, 3)
def _consts(path: str, names) -> dict:
    """Module-level constants of a source file (ast: no import, any Python)."""
    import ast
    out = {}
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign):
            tg = node.targets[0]
            pairs = []
            if isinstance(tg, ast.Name):
                pairs = [(tg.id, node.value)]
            elif isinstance(tg, ast.Tuple) and isinstance(node.value, ast.Tuple):
                pairs = [(t.id, v) for t, v in zip(tg.elts, node.value.elts) if isinstance(t, ast.Name)]
            for name, val in pairs:
                if name in names:
                    try:
                        out[name] = ast.literal_eval(val)
                    except ValueError:
                        out[name] = ast.unparse(val)
    return out


def test_ball_constants_are_the_match():
    """The rules' and the world's numbers that seat/ball_gpu.py copies are the referee's and g1world's."""
    seat = _consts(os.path.join(HERE, "seat", "ball_gpu.py"), (
        "DROP_SERVE", "SERVE_STILL_M", "AT_REST_M_S", "SWING_M_S", "SERVE_DECIDE_STEPS", "DEAD_STEPS",
        "UNIT_CAP_STEPS", "TOSS_REST_STEPS", "TOSS_REACH", "TOSS_Z", "TOSS_H", "LET_LIMIT", "NET_HALF_T", "TOUCH_GATE",
        "FALL_Z", "FALL_UP"))
    ref = _consts(os.path.join(HERE, "sim", "referee.py"), (
        "DROP_SERVE", "SERVE_STILL_M", "AT_REST_M_S", "SWING_M_S", "SERVE_DECIDE_STEPS", "DEAD_STEPS", "UNIT_CAP_S",
        "TOSS_REST_STEPS", "TOSS_REACH", "TOSS_Z", "TOSS_H", "LET_LIMIT"))
    gw = _consts(os.path.join(HERE, "sim", "g1world.py"), ("NET_HALF_T", "TOUCH_GATE", "FALL_Z", "FALL_UP", "CONTROL_DT"))
    for k in ("DROP_SERVE", "SERVE_STILL_M", "AT_REST_M_S", "SWING_M_S", "SERVE_DECIDE_STEPS", "DEAD_STEPS",
              "TOSS_REST_STEPS", "TOSS_REACH", "TOSS_Z", "TOSS_H", "LET_LIMIT"):
        assert seat[k] == ref[k], k
    assert seat["UNIT_CAP_STEPS"] == round(ref["UNIT_CAP_S"] / gw["CONTROL_DT"])
    for k in ("NET_HALF_T", "TOUCH_GATE", "FALL_Z", "FALL_UP"):
        assert seat[k] == gw[k], k
    src = open(os.path.join(HERE, "sim", "g1world.py")).read()   # the hit's cooldown and dwell, the leave distance
    assert "HIT_COOLDOWN = int(round(BL.DWELL_S / PHYS_DT)) + 1" in src and "(BL.BALL_R + 0.0005)" in src


_KIT = {}


def _kit():
    """(torch, ball_gpu) of the kit's Python, or None (skipped)."""
    if "bg" not in _KIT:
        try:
            import torch  # noqa: F401
            import mujoco_warp  # noqa: F401
            import ball_gpu as BG
            _KIT["bg"] = (torch, BG)
        except ImportError:
            _KIT["bg"] = None
    return _KIT["bg"]


def _twin(n=4, rules=True):
    key = ("tw", n, rules)
    if key not in _KIT:
        torch, BG = _kit()
        from bodies.gpu.chain import Chain
        from bodies.gpu.parity import strict_chain
        import make_twin as MT
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        _KIT[key] = BG.BallTwin(MT.MODEL, strict_chain(Chain.from_json(MT.CHAIN)), num_envs=n, device=dev,
                                graph=False, rules=rules)
    return _KIT[key]


def _stiff(tw):
    kp, kd = tw.kp0.clone(), tw.kd0.clone()
    kp[:12], kd[:12] = 400.0, 8.0
    return kp, kd


def test_twin_venue_is_the_match():
    """The twin's net and posts are the match's (g1world.venue_xml: geometry and contact classes)."""
    if _kit() is None:
        print("  (not the kit's Python: skipped)")
        return
    import xml.etree.ElementTree as ET
    _, BG = _kit()
    sys.path.insert(0, os.path.join(HERE, "sim"))
    import g1world as GW
    world = {g.get("name"): g for g in GW.venue_xml().iter("geom")}
    els = BG.venue_elements(True)
    assert sorted(e.get("name") for e in els) == ["net_l", "net_r", "postl", "postr"]
    for e in els:
        w = world[e.get("name")]
        for a in ("type", "pos", "quat", "size", "contype", "conaffinity"):
            assert e.get(a) == w.get(a), (e.get("name"), a, e.get(a), w.get(a))
    del ET


def test_ball_flight_is_the_match():
    """ball_gpu's flight (Warp, float64; any device) is ball.py's: every event and the state, step by step; fly() is
    ball.first_landing; the racket's impact law is ball.racket_impact."""
    if _kit() is None:
        print("  (not the kit's Python: skipped)")
        return
    import numpy as np
    torch, BG = _kit()
    import ball as BL
    import court as CO
    rng = np.random.default_rng(5)
    n = 64
    p = np.stack([rng.uniform(-3, 3, n), rng.uniform(0.05, 7, n), rng.uniform(0.2, 2.5, n)], -1)
    v = np.stack([rng.uniform(-3, 3, n), -rng.uniform(4, 30, n), rng.uniform(-6, 8, n)], -1)
    w = rng.uniform(-200, 200, (n, 3))
    p[: n // 3, 2] = CO.NET_H + rng.uniform(-0.05, 0.08, n // 3)       # some at the net cord
    p[: n // 3, 1] = rng.uniform(0.05, 0.4, n // 3)
    P, V, W = (torch.tensor(x) for x in (p, v, w))
    cpu = [(tuple(p[i]), tuple(v[i]), tuple(w[i])) for i in range(n)]
    kinds = {"bounce": 1, "cord": 2, "net": 3}
    seen = set()
    for _ in range(1500):
        P, V, W, K, A, B = BG.flight_step(P, V, W)
        for i in range(n):
            q, vv, ww, e = BL.ball_advance(*cpu[i])
            cpu[i] = (q, vv, ww)
            assert int(K[i]) == (0 if e is None else kinds[e[0]])
            if e is not None:
                seen.add(e[0])
                assert abs(float(A[i]) - e[1]) < 1e-9 and abs(float(B[i]) - e[2]) < 1e-9
            assert np.abs(np.asarray(q) - P[i].numpy()).max() < 1e-9
        dead = K == BG.NET
        if bool(dead.any()):                                               # a ball into the net stops (both sides)
            V[dead], W[dead] = 0.0, 0.0
    assert seen == {"bounce", "cord", "net"}, seen
    p0, v0, w0 = (torch.tensor(x) for x in (p, v, w))
    f = BG.fly(p0, v0, w0)
    for i in range(n):
        land, clear, t = BL.first_landing(p[i], v[i], w[i])
        if land is None:
            assert int(f["kind"][i]) == BG.NET
        else:
            assert int(f["kind"][i]) == BG.BOUNCE and abs(float(f["t"][i]) - t) < 1e-12
            assert np.abs(np.asarray(land) - f["end"][i].numpy()).max() < 1e-9
    m = 256
    vb, wb, vr = (torch.tensor(rng.normal(0, s, (m, 3))) for s in (10, 100, 10))
    nn = torch.tensor(rng.normal(0, 1, (m, 3)))
    nn = nn / nn.norm(dim=-1, keepdim=True)
    rho2, me = torch.tensor(rng.uniform(0, 1, m)), torch.tensor(rng.uniform(0.1, 3, m))
    vo, wo, e, eA, J = BG.racket_impact(vb, wb, nn, vr, rho2, me)
    for i in range(m):
        a = BL.racket_impact(vb[i].numpy(), wb[i].numpy(), nn[i].numpy(), vr[i].numpy(), float(rho2[i]), float(me[i]))
        assert np.abs(np.asarray(a[0]) - vo[i].numpy()).max() < 1e-9 and np.abs(np.asarray(a[1]) - wo[i].numpy()).max() < 1e-9
        assert abs(a[3] - float(eA[i])) < 1e-12 and np.abs(a[4] - J[i].numpy()).max() < 1e-12


def test_ball_rules_are_the_referee():
    """The twin's Rules decide random event sequences (services of either side, rallies, cord, net, body, frame, net
    touches, time passing) as the match's referee.Game does: the first decision, its loser and its fault code."""
    if _kit() is None:
        print("  (not the kit's Python: skipped)")
        return
    import ball_parity as BP
    sc = BP.rule_scenarios(int(os.environ.get("BALL_RULES_N", "1500")), 0)
    rt = BP.rules_twin(sc, "cpu")
    try:
        rc = BP._cpu_subprocess("rules", sc, False, 1)
    except Exception as e:  # noqa: BLE001
        print(f"  (no match Python for the referee: skipped: {e})")
        return
    rep = BP.compare_rules(rt, rc)
    print(json.dumps({k: v for k, v in rep.items() if k != "disagree"}))
    assert rep["agree"] == 1.0, rep["disagree"][:5]


def test_ball_hit_and_return():
    """A ball thrown at the strings of a standing G1: a hit (the impact law on the hit's own inputs), the reaction on
    the racket, the ball's flight to its first bounce (ret), and the rules (a rally shot of the other player: after
    your hit the other player is to play)."""
    if _kit() is None:
        print("  (not the kit's Python: skipped)")
        return
    torch, BG = _kit()
    tw = _twin()
    kp, kd = _stiff(tw)
    tw.place(None, "receiver", BG.RIGHT)
    rows = tw.rest.expand(tw.n_envs, -1)
    tw.step(rows, kp=kp, kd=kd)
    c, R = tw.racket()
    n = R[:, :, 0]
    tw.launch([0], c[0] + 0.5 * n[0], -8.0 * n[0], torch.tensor([0.0, 0.0, 20.0], dtype=torch.float64), by=BG.OTHER)
    got = False
    for _ in range(20):
        tw.step(rows, kp=kp, kd=kd)
        if bool(tw.hit_now[0]):
            got = True
            break
    assert got, "no hit"
    H = tw.hit
    assert int(tw.events["first"][0]) == BG.HIT and int(tw.imp_left[0]) > 0
    import ball as BL
    e = BL.E_STRINGS * (1.0 - BL.OFFCENTRE_LOSS * float(H["offcentre"][0]) ** 2)
    assert 0.1 < float(H["m_eff"][0]) < 50.0 and abs(BL.apparent_e(e, float(H["m_eff"][0])) -
                                                       float(H["e_apparent"][0])) < 1e-9
    assert torch.allclose(H["impulse"][0], BL.BALL_M * (H["v_out"][0] - H["v_in"][0]))
    f = BG.fly(H["p_out"][:1], H["v_out"][:1], H["w_out"][:1])
    assert int(tw.ret["kind"][0]) == int(f["kind"][0]) and torch.allclose(tw.ret["end"][:1], f["end"])
    rs = tw.rules
    assert int(rs.state[0]) == BG.INPLAY and int(rs.expect[0]) == BG.OTHER and int(rs.last_hitter[0]) == BG.ME
    assert int(tw.ball_mode[1]) == BG.PARKED                              # the other worlds: no ball


def test_ball_toss_and_service():
    """Your service: the toss device refuses a toss as the referee does (feet on the court, out of reach, a height
    with the drop serve), holds an accepted ball 0.1 s, releases it from rest; a drop not struck after its bounce
    behind the baseline falls again: the toss is dropped (Rule 19 Case 1), the ball parked."""
    if _kit() is None:
        print("  (not the kit's Python: skipped)")
        return
    torch, BG = _kit()
    import court as CO
    tw = _twin()
    kp, kd = _stiff(tw)
    rows = tw.rest.expand(tw.n_envs, -1)
    tw.place(None, "server", BG.RIGHT)
    tw.reset([1], pos=torch.tensor([0.5, -CO.COURT_Y + 0.25, tw.base_z]), yaw=BG.FACE)  # world 1: feet on the court
    tw.step(rows, kp=kp, kd=kd, n=20)
    tw.start_point(None, BG.ME, BG.RIGHT)
    pel = tw.qpos[:, tw.rq7[:3]].double()
    pos = torch.stack([pel[:, 0], pel[:, 1] - 0.45, torch.ones_like(pel[:, 0])], -1)         # behind the robot
    p1 = torch.tensor([float(pel[1, 0]) + 0.3, -CO.COURT_Y - 0.05, 1.0], dtype=torch.float64)
    why = tw.toss([1], p1)
    assert BG.TOSS_REFUSALS[int(why[0])] == "feet", BG.TOSS_REFUSALS[int(why[0])]
    assert BG.TOSS_REFUSALS[int(tw.toss([0], pos[0], height=0.5)[0])] == "drop_height"
    far = pos[0].clone()
    far[0] += 2.0
    assert BG.TOSS_REFUSALS[int(tw.toss([0], far)[0])] == "toss_reach"
    assert int(tw.toss([0], pos[0])[0]) == 0
    assert int(tw.ball_mode[0]) == BG.HELD and int(tw.rules.state[0]) == BG.REST
    tw.step(rows, kp=kp, kd=kd, n=BG.TOSS_REST_STEPS)
    assert int(tw.ball_mode[0]) == BG.HELD
    tw.step(rows, kp=kp, kd=kd)
    assert int(tw.ball_mode[0]) == BG.LIVE and int(tw.rules.state[0]) == BG.TOSS
    dropped = False
    for _ in range(200):
        tw.step(rows, kp=kp, kd=kd)
        if bool(tw.rules.decided_now[0]):
            dropped = int(tw.rules.decision[0]) == BG.D_DROPPED
            break
    assert bool(tw.rules.drop_bounced[0]) is False and dropped, BG.REASONS[int(tw.rules.reason[0])]
    assert int(tw.ball_mode[0]) == BG.PARKED and int(tw.rules.state[0]) == BG.READY


def test_ball_shot_between_worlds():
    """Cross-world state transfer (STANDARDS C4-twin; badminton_g1's test_shuttle_shot_between_worlds; was
    test_ball_transfer_between_worlds): world 0's G1 hits a ball; the ball leaving its strings, flown on to the next
    control step and mirrored, starts in world 1 at that step; from then on the two balls are each other's mirror image
    step for step, to the end."""
    if _kit() is None:
        print("  (not the kit's Python: skipped)")
        return
    torch, BG = _kit()
    tw = _twin()
    kp, kd = _stiff(tw)
    tw.reset(pos=torch.tensor([[0.3, -4.5, tw.base_z], [0.0, -4.5, tw.base_z], [30.0, -30.0, tw.base_z],
                               [30.0, 30.0, tw.base_z]], device=tw.dev), yaw=BG.FACE)
    rows = tw.rest.expand(tw.n_envs, -1)
    tw.step(rows, kp=kp, kd=kd)
    c, R = tw.racket()
    n = R[:, :, 0]
    tw.launch([0], c[0] + 0.6 * n[0], -9.0 * n[0], torch.tensor([10.0, -20.0, 5.0], dtype=torch.float64))
    for _ in range(30):
        tw.step(rows, kp=kp, kd=kd)
        if bool(tw.hit_now[0]):
            break
    assert bool(tw.hit_now[0]), "world 0 did not hit"
    k = int(tw.k[2])
    steps = round((k * tw.c.control_dt - float(tw.hit["time"][0])) / BG.PHYS_DT)
    p, v, w, dead = BG.advance(tw.hit["p_out"][:1], tw.hit["v_out"][:1], tw.hit["w_out"][:1], steps)
    assert torch.allclose(p, tw.ball_p[:1], atol=1e-12) and torch.allclose(v, tw.ball_v[:1], atol=1e-12)
    tw.launch([2], BG.mirror(p), BG.mirror(v), BG.mirror(w), at_step=k)
    worst = 0.0
    for _ in range(300):
        tw.step(rows, kp=kp, kd=kd)
        if not bool((tw.ball_mode[[0, 2]] == BG.LIVE).any()):
            break
        worst = max(worst, float((BG.mirror(tw.ball_p[:1]) - tw.ball_p[2:3]).abs().max()))
    assert worst < 1e-12, worst


def test_ball_state_read_write():
    """snapshot / restore: a world's whole state (robot, chain, ball, racket, rules) written into another world
    continues identically (the joint sensors off)."""
    if _kit() is None:
        print("  (not the kit's Python: skipped)")
        return
    torch, BG = _kit()
    tw = _twin()
    kp, kd = _stiff(tw)
    tw.place(None, "receiver", BG.LEFT)
    rows = tw.rest.expand(tw.n_envs, -1).clone()
    rows[:, 22:29] += 0.2
    tw.step(rows, kp=kp, kd=kd, n=3)
    tw.launch([0], [0.0, 3.0, 1.2], [0.2, -12.0, 2.0], [30.0, 0.0, 0.0], by=BG.OTHER)
    tw.step(rows, kp=kp, kd=kd, n=5)
    snap = tw.snapshot([0])
    tw.restore([3], snap)
    tol = 0.0 if tw.dev.type == "cpu" else 1e-4                         # a GPU's contact order is not fixed
    for _ in range(40):
        tw.step(rows, kp=kp, kd=kd)
        assert float((tw.qpos[0] - tw.qpos[3]).abs().max()) <= tol
        assert float((tw.ball_p[0] - tw.ball_p[3]).abs().max()) <= 100 * tol
    assert int(tw.rules.state[0]) == int(tw.rules.state[3]) and int(tw.rules.decision[0]) == int(tw.rules.decision[3])


def test_ball_sampler_is_legal():
    """BallSampler: every service lands in the service court of its half, every rally shot in your court, both over
    the net; sample() needs the share of services (no default mix)."""
    if _kit() is None:
        print("  (not the kit's Python: skipped)")
        return
    import inspect
    torch, BG = _kit()
    sm = BG.BallSampler(seed=2)
    s = sm.serves(64, half=BG.RIGHT)
    f = BG.fly(s["p"], s["v"], s["w"])
    assert bool((f["kind"] == BG.BOUNCE).all()) and bool(BG.in_box(f["end"][:, 0], f["end"][:, 1], BG.RIGHT).all())
    assert bool((f["clear"] >= 0).all()) and not bool(f["cord"].any())
    r = sm.rally(64)
    f = BG.fly(r["p"], r["v"], r["w"])
    assert bool(BG.in_court(f["end"][:, 0], f["end"][:, 1], -1).all()) and bool((f["clear"] >= 0).all())
    assert inspect.signature(BG.BallSampler.sample).parameters["serve_share"].default is inspect.Parameter.empty


def test_ball_parity():
    """The twin's ball against the match world's (seat/ball_parity.py): needs the kit's Python with a GPU and
    RO_MATCH_PYTHON (MuJoCo 3.3.7); skips otherwise."""
    if _kit() is None:
        print("  (not the kit's Python: skipped)")
        return
    torch, _ = _kit()
    if not torch.cuda.is_available():
        print("  (no GPU: skipped)")
        return
    import ball_parity as BP
    rep = BP.run(n=int(os.environ.get("BALL_PARITY_N", "512")), procs=int(os.environ.get("BALL_PARITY_PROCS", "8")))
    print(json.dumps({k: rep[k] for k in ("flight", "touch") if k in rep}))
    print(json.dumps({k: v for k, v in rep.get("contact", {}).items() if k != "disagree"}))
    assert rep["failures"] == [], rep["failures"]


def test_ball_twin_defaults_are_the_match():
    """TWINDEFAULT (Chi 11-03, STANDARDS C4): BallTwin's defaults build the match world: one robot per world (tennis
    couples the two robots only through the ball), the ball, the net and its posts as solid bodies, the court of the
    simulator's own court.py (court_xml's venue), the body touch and the referee's rules all on; the seat text lists
    this twin (sport.toml [seat.low.train_kit] world) before the robot-only twin. Read from the source: BallTwin needs
    the kit's GPU stack to import."""
    import ast
    import tomllib
    tree = ast.parse(open(os.path.join(HERE, "seat", "ball_gpu.py")).read())
    cls = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "BallTwin")
    for fn, scope in (("__init__", cls.body), ("court_xml", tree.body)):
        node = next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == fn)
        names = [a.arg for a in node.args.args]
        defaults = dict(zip(names[len(names) - len(node.args.defaults):], node.args.defaults))
        for k in ("body_touch", "net") + (("rules",) if fn == "__init__" else ()):
            assert isinstance(defaults[k], ast.Constant) and defaults[k].value is True, (fn, k, ast.unparse(defaults[k]))
    with open(os.path.join(HERE, "sport.toml"), "rb") as fh:
        kit = tomllib.load(fh)["seat"]["low"]["train_kit"]
    assert kit["world"] and "BallTwin" in kit["world"][0]
    assert not any("BallTwin in /opt/robot/lib" in t for t in kit["read_first"])   # the match world's twin comes first


def test_seat_texts_name_no_method():
    """STANDARDS C4: the seat's texts about the kit (sport.toml [seat.low.train_kit], the toolkit's api, the ball
    twin's docstrings) say what the twin holds and can do, and name no training method."""
    import re
    import tomllib
    with open(os.path.join(HERE, "sport.toml"), "rb") as fh:
        st = tomllib.load(fh)
    kit = st["seat"]["low"]["train_kit"]
    texts = list(kit.get("world") or []) + list(kit["read_first"]) + [str(st["seat"]["low"].get("note", ""))]
    with open(os.path.join(HERE, "seat", "toolkit_nothing.toml"), "rb") as fh:
        tk = tomllib.load(fh)
    for t in tk["tools"]:
        texts += list(t.get("api", []))
    import ast
    tree = ast.parse(open(os.path.join(HERE, "seat", "ball_gpu.py")).read())
    texts += [ast.get_docstring(n) or "" for n in ast.walk(tree)
              if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef))]
    bad = re.compile(r"\b(PPO|reward|curricul|WalkTask|self[- ]play|opponent pool|example polic|train(ing)? loop|"
                     r"recommend|you should|we suggest)", re.I)
    hits = [m.group(0) + ": " + t[max(0, m.start() - 60):m.end() + 40] for t in texts for m in [bad.search(t)] if m]
    assert not hits, hits


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
