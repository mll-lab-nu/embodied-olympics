"""baseball's adoption of the GPU training kit (docs/gpu_training_kit.md section 6): the seat's twin models and chains
are the match's (seat/make_twin.py), each twin's robot is the match world's robot of its slot body for body, the kit's
CPU chain steps the match's open-control arbiter bit for bit (the joint sensing on), the toolkit manifest's sha256
hold, and the GPU twins agree with the CPU chain on the match's MuJoCo within the kit's tolerances
(bodies/gpu/parity.py); the field twin (seat/field_gpu.py, umpire_gpu.py: nine G1s, the ball, the bat, the field per
world) is the match's world and agrees with it (seat/field_parity.py); the ball's physics on it (seat/ball_gpu.py)
uses the match's numbers and laws and agrees with the match's world (seat/ball_parity.py). Run: python3 tests/test_gpu_kit.py (the parity part needs the kit's Python with a GPU,
/opt/train/bin/python, and RO_MATCH_PYTHON = a Python with MuJoCo 3.3.7; it skips otherwise)."""
from __future__ import annotations

import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, ROOT, os.path.join(HERE, "seat"), os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402

MATCH_MUJOCO = mujoco.__version__ == "3.3.7"


def _skip() -> bool:
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
    return not MATCH_MUJOCO


def test_twin_files_are_the_match():
    """seat/g1_<role>_twin.xml and seat/g1_<role>_chain.json = what seat/make_twin.py writes from the library and the
    sport now (rerun it when the body, the arbiter, the mount or the placing change)."""
    if _skip():
        return
    import make_twin as MT
    import scene as S
    from bodies.gpu.chain import Chain
    for role in MT.SLOTS:
        assert open(MT.MODEL[role]).read() == MT.model_xml(role), role
        shipped = Chain.from_json(MT.CHAIN[role])
        assert shipped.same_as(MT.chain_of(role)) == [], role
        assert shipped.prefix == "" and sum(shipped.agent) == 29 and shipped.latency_physics_steps == 0
        assert shipped.control_dt == MT.R.B.dt and shipped.physics_dt == S.H and shipped.sensing is not None


def test_twin_robot_is_the_match_robot():
    """Each twin's robot and the match world's robot of its slot (scene.scene_xml, contact bits by
    scene.contact_bits) have the same bodies, joints, motors, collision geoms with their contact bits and
    self-collision pairs, number for number: only the bat, its pairs and holds, the ball, its holds and the field are
    left out."""
    if _skip():
        return
    import numpy as np
    import make_twin as MT
    import robots as R
    import scene as S
    w = mujoco.MjModel.from_xml_string(S.scene_xml(R.N, looks=False))   # as compiled (a World's servo rewrites
    S.contact_bits(w, R.N)                                              # the damping)
    O = mujoco.mjtObj

    def ids(m, obj, n, pre=""):
        out = {}
        for i in range(n):
            name = mujoco.mj_id2name(m, obj, i) or ""
            if name and name.startswith(pre):
                out[name[len(pre):]] = i
        return out

    for role, slot in MT.SLOTS.items():
        t = mujoco.MjModel.from_xml_path(MT.MODEL[role])
        p = R.prefix(slot)
        assert t.opt.timestep == w.opt.timestep and t.opt.integrator == w.opt.integrator and t.opt.cone == w.opt.cone
        assert t.neq == 0 and t.njnt == 30 and t.nu == 29
        tb, wb = ids(t, O.mjOBJ_BODY, t.nbody), ids(w, O.mjOBJ_BODY, w.nbody, p)
        pelvis = wb["pelvis"]
        robot = [n for n, i in wb.items() if w.body_rootid[i] == pelvis]
        assert sorted(robot) == sorted(n for n in tb if n != "world"), (role, "the twin's bodies are the robot's")
        for n in robot:
            a, b = tb[n], wb[n]
            for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat",
                      "body_contype", "body_conaffinity"):
                assert np.array_equal(getattr(t, f)[a], getattr(w, f)[b]), (role, n, f)
        tj, wj = ids(t, O.mjOBJ_JOINT, t.njnt), ids(w, O.mjOBJ_JOINT, w.njnt, p)
        for n, a in tj.items():
            b = wj[n]
            assert np.array_equal(t.jnt_range[a], w.jnt_range[b]), (role, n)
            for f in ("dof_armature", "dof_damping", "dof_frictionloss"):
                assert getattr(t, f)[t.jnt_dofadr[a]] == getattr(w, f)[w.jnt_dofadr[b]], (role, n, f)
        ta, wa = ids(t, O.mjOBJ_ACTUATOR, t.nu), ids(w, O.mjOBJ_ACTUATOR, w.nu, p)
        assert ta.keys() == wa.keys()
        for n, a in ta.items():
            for f in ("actuator_ctrlrange", "actuator_gear", "actuator_gainprm", "actuator_biasprm"):
                assert np.array_equal(getattr(t, f)[a], getattr(w, f)[wa[n]]), (role, n, f)
        tg, wg = ids(t, O.mjOBJ_GEOM, t.ngeom), ids(w, O.mjOBJ_GEOM, w.ngeom)
        collide = [n for n, a in tg.items() if t.geom_contype[a] or t.geom_conaffinity[a]]
        for n in collide:
            a, b = tg[n], wg[n if n == "ground" else p + n]
            fs = ("geom_friction", "geom_solref", "geom_solimp", "geom_condim", "geom_contype", "geom_conaffinity",
                  "geom_priority", "geom_solmix", "geom_margin", "geom_gap")
            if n != "ground":
                fs += ("geom_type", "geom_size", "geom_pos", "geom_quat")
            for f in fs:
                assert np.array_equal(getattr(t, f)[a], getattr(w, f)[b]), (role, n, f)
        robot_geoms = {mujoco.mj_id2name(w, O.mjOBJ_GEOM, g)[len(p):] for g in range(w.ngeom)
                       if w.body_rootid[w.geom_bodyid[g]] == pelvis and (w.geom_contype[g] or w.geom_conaffinity[g])}
        assert robot_geoms == set(collide) - {"ground"}, (role, "the robot's colliding geoms")

        def pairs(m, pre, keep):
            out = {}
            for k in range(m.npair):
                name = mujoco.mj_id2name(m, O.mjOBJ_PAIR, k) or ""
                g1, g2 = (mujoco.mj_id2name(m, O.mjOBJ_GEOM, g) for g in (m.pair_geom1[k], m.pair_geom2[k]))
                if name.startswith(pre) and keep(g1, g2):
                    out[(g1[len(pre):], g2[len(pre):])] = (m.pair_dim[k], *m.pair_friction[k], *m.pair_solref[k],
                                                           *m.pair_solimp[k], m.pair_margin[k], m.pair_gap[k])
            return out

        bat = R.BAT_P + "bat_"
        wp = pairs(w, p, lambda g1, g2: not (g1.startswith(bat) or g2.startswith(bat)))
        assert pairs(t, "", lambda g1, g2: True) == wp, (role, "the robot's self-collision pairs")


def _chain_vs_arbiter(role, kp=None, kd=None, tau=None, steps=80):
    """Every group planned (the match passes a player's plan to its OwnLegs as it is: g1team.Players._send), the
    pelvis held: the joints' largest difference between CpuChain and the arbiter stepping the twin model, the CPU
    chain's sensing drawn from the arbiter's stream."""
    import numpy as np
    import make_twin as MT
    from bodies.gpu import chain as CH
    m = mujoco.MjModel.from_xml_path(MT.MODEL[role])
    d, rig, arb = MT.rig_of(m, role)
    c = CH.Chain.from_json(MT.CHAIN[role])
    rq, rv = rig.fqadr, rig.fvadr
    pose, q0 = d.qpos[rq:rq + 7].copy(), d.qpos[arb.qadr].copy()
    cc = CH.CpuChain(m, c)
    cc.reset(q=q0, root_pose=pose, hold_root_s=100.0)
    cc.d.qpos[:], cc.d.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(m, cc.d)
    cc.row = q0.copy()
    rows = np.array([q0 + 0.03 * np.sin(2 * np.pi * 0.7 * (k + 1) * 0.01 + np.arange(c.n)) for k in range(steps)])
    TAU = None if tau is None else np.array([np.asarray(tau) * np.cos(0.05 * k) for k in range(steps)])
    assert arb.plan(d, list(MT.GROUPS), rows, None, TAU, kp, kd) is None
    cc.rng = copy.deepcopy(arb.sense.rng)
    for k in range(steps):
        arb.begin_step(d)
        for j in range(1, arb.substeps + 1):
            arb.apply(d, j)
            mujoco.mj_step(m, d)
            d.qpos[rq:rq + 7], d.qvel[rv:rv + 6] = pose, 0.0
        cc.step(rows[k], tau=None if TAU is None else TAU[k], kp=kp, kd=kd)
    return float(np.abs(d.qpos[arb.qadr] - cc.d.qpos[cc.qadr]).max())


def test_cpu_chain_is_the_arbiter():
    """CpuChain and the match's open-control arbiter (g1team.OwnLegs) step the twin model identically: a plan
    without gains (the platform's), and one with the player's kp (above the stability bound on the legs: clipped),
    kd and feed-forward torques."""
    if _skip():
        return
    import numpy as np
    import make_twin as MT
    for role in MT.SLOTS:
        assert _chain_vs_arbiter(role) == 0.0, role
        kp = np.r_[[3000.0] * 12, [300.0] * 3, [80.0] * 14]
        kd = np.r_[[5.0] * 12, [8.0] * 3, [2.0] * 14]
        tau = np.r_[[1.5, -1.0, 0.5] * 4, [0.8] * 3, [0.3, -0.2] * 7]
        assert _chain_vs_arbiter(role, kp, kd, tau) == 0.0, role


def test_field_twin_is_the_match():
    """seat/g1_field_twin.xml = what seat/make_twin.py writes from the match's world now (nine G1s, the bat, the ball,
    the field; the match's contact bits; only the ball's condim-6 pairs with the fence and the net roll at 1e-5), and
    it steps as the match's world does from a spread pose (make_twin.same_field)."""
    if _skip():
        return
    import make_twin as MT
    assert open(MT.FIELD_MODEL).read() == MT.field_xml()
    assert MT.same_field(MT.field_match_xml(), open(MT.FIELD_MODEL).read()) == []


def _constants(path: str) -> dict:
    """The module's top-level NAME = number constants, read without importing it (the twin's modules need torch)."""
    import ast
    import math
    out = {}
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            tup = [e.id for t in node.targets if isinstance(t, ast.Tuple) for e in t.elts if isinstance(e, ast.Name)]
            try:                                      # numbers, tuples and math.* of numbers only
                val = eval(compile(ast.Expression(node.value), path, "eval"), {"__builtins__": {}, "math": math})
            except Exception:  # noqa: BLE001
                continue
            out.update({n: val for n in names})
            if tup and isinstance(val, tuple):
                out.update(zip(tup, val))
    return out


def test_field_twin_constants_are_the_match():
    """The umpire's and the field twin's numbers are referee.py's, world.py's, robots.py's and sport.toml's."""
    import math
    import referee
    import robots
    seat = os.path.join(HERE, "seat")
    ump, fld = _constants(os.path.join(seat, "umpire_gpu.py")), _constants(os.path.join(seat, "field_gpu.py"))
    for k in ("SLIP_MPS", "PITCH_S", "FOUL_TIP_S", "STOPPED", "TAG_M", "NEAR_M", "BAG_MARGIN", "HOME_R", "PAST"):
        assert ump[k] == getattr(referee, k), k
    assert fld["FALL_Z"] == robots.FALL_Z and fld["GETUP_S"] == 3.0
    assert fld["SUPPORT_N"] == robots.SUPPORT_N and fld["SUPPORT_S"] == robots.SUPPORT_S
    assert abs(math.radians(60) - robots.FALL_TILT) < 1e-12
    if MATCH_MUJOCO:
        import world
        assert fld["GETUP_S"] == world.GETUP_S and fld["DAMP_KD"] == world.DAMP_KD
        assert fld["CONTROL_DT"] == world.DT
        assert fld["BAT_DOWN"] == tuple(world.BAT_DOWN)


def _seat_tree(root: str) -> list:
    """The seat's /opt as symlinks under root: sport.toml [seat.low] files and the kit's code (tools/generate.py
    seat_layers, KIT_LIB, KIT_CODE); the paths a program there puts first."""
    import tomllib
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import generate as G
    files = dict(tomllib.load(open(os.path.join(HERE, "sport.toml"), "rb"))["seat"]["low"]["files"])
    files.update({f"/opt/robot/lib/bodies/{f}": f"../../bodies/{f}" for f in G.KIT_LIB})
    files.update({f"/opt/robot/lib/bodies/gpu/{f}": f"../../bodies/gpu/{f}" for f in G.KIT_CODE})
    for dst, rel in files.items():
        os.makedirs(os.path.dirname(root + dst), exist_ok=True)
        os.symlink(os.path.abspath(os.path.join(HERE, rel)), root + dst)
    return [root + "/opt/ro/lib", root + "/opt/ro/sim", root + "/opt/robot/lib"]


def test_field_twin_in_the_seat():
    """The field twin as the seat has it (only /opt: field_gpu.py, umpire_gpu.py in /opt/ro/lib, the sport's
    field.py and robot_model.py in /opt/ro/sim, the kit in /opt/robot/lib/bodies, the robot library in
    /opt/robot/bodies) imports, builds from /opt/ro/g1_field_twin.xml and its chains, places and steps."""
    try:
        import torch
        import mujoco_warp  # noqa: F401
    except ImportError:
        print("  (not the kit's Python: skipped)")
        return
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as root:
        paths = _seat_tree(root)
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        code = (f"import sys; sys.path[:0] = {paths!r}; import umpire_gpu, field_gpu as FG, torch\n"
                f"assert FG.MODEL == {root + '/opt/ro/g1_field_twin.xml'!r}, FG.MODEL\n"
                f"class Tw(umpire_gpu.UmpireMixin, FG.FieldTwin): pass\n"
                f"tw = Tw(num_envs=2, device={dev!r}); tw.place()\n"
                f"for _ in range(3): st = tw.step(torch.as_tensor(tw.rest9, device=tw.device).expand(2, -1, -1))\n"
                f"assert torch.isfinite(st['joint_pos']).all() and torch.isfinite(st['root_pos']).all(); print('ok')")
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=root)
        assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]


def test_field_parity():
    """The field twin and the match's world (world.World, the open-control arbiter's plans every 20 ms) from the same
    state under the same commands: the joints and the pelvises within the kit's tolerances up to the first impact, the
    same falls at the same steps, and the umpire's geometry (bases, fair, play area, zone, the tag's distance) the
    referee's (seat/field_parity.py; the kit's Python with a GPU and RO_MATCH_PYTHON)."""
    try:
        import torch
        import mujoco_warp  # noqa: F401
    except ImportError:
        print("  (not the kit's Python: skipped)")
        return
    if not torch.cuda.is_available() or not os.environ.get("RO_MATCH_PYTHON"):
        print("  (no GPU or no RO_MATCH_PYTHON: skipped)")
        return
    import field_parity as FP
    rep = FP.run(seconds=2.0)
    print(json.dumps({t: {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
                      for t, r in rep["trials"].items()}))
    assert rep["failures"] == [], rep["failures"]


def test_toolkit_manifest():
    from skilleval import toolkit as tk
    assert not tk.problems(os.path.join(HERE, "seat", "toolkit.toml"), "baseball", "low")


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
    for role in ("batter", "fielder"):                 # seat/make_twin.py SLOTS (not imported: the sport's code
        seat = os.path.join(HERE, "seat")             # needs the match's MuJoCo)
        model, chain = os.path.join(seat, f"g1_{role}_twin.xml"), os.path.join(seat, f"g1_{role}_chain.json")
        rep = P.run(model, open(chain).read(), cpu="chain", seconds=4.0)
        print(json.dumps({role: {t: {k: v for k, v in r.items() if "strict" in k or "first" in k}
                                 for t, r in rep["trials"].items()}}))
        assert rep["failures"] == [], (role, rep["failures"])


# ------------------------------------------------------------------ the ball's physics (seat/ball_gpu.py)
def _kit() -> bool:
    try:
        import torch  # noqa: F401
        import mujoco_warp  # noqa: F401
    except ImportError:
        print("  (not the kit's Python: skipped)")
        return False
    return True


def test_ball_numbers_are_the_match():
    """seat/ball_numbers.json = what seat/ball_numbers.py reads from the match's files now (rerun it when ball.py,
    world.py, hands.py, robot_model.py, field.py, referee.py or devworld.py change)."""
    if _skip():
        return
    import ball_numbers as BN
    with open(BN.PATH) as fh:
        assert fh.read() == BN.text(), "seat/ball_numbers.json is stale: rerun seat/ball_numbers.py"


def test_ball_laws():
    """ball_gpu's laws on tensors are the match's: ball.aero, ball.cor, world.bat_radius, world.swept_touch and
    ball.impact (its J M^-1 J' from MuJoCo against the twin's analytic collision matrix of two free bodies)."""
    if not _kit():
        return
    import numpy as np
    import torch
    import ball as BL
    import world as W
    import ball_gpu as BG
    rng = np.random.default_rng(0)
    tt = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)  # noqa: E731
    v, w = rng.normal(0, 15, (256, 3)), rng.normal(0, 150, (256, 3))
    w[:16] = 0.0
    f, tau = BG.aero(tt(v), tt(w))
    for i in range(256):
        fi, ti = BL.aero(v[i], w[i])
        assert np.allclose(f[i].numpy(), fi, rtol=1e-9, atol=1e-12) and np.allclose(tau[i].numpy(), ti, atol=1e-15)
    L = BG.BT["length"]
    s = rng.uniform(0.0, L, 512)
    assert np.allclose(BG.cor(tt(s)).numpy(), [BL.cor(x, BG.BT["SWEET"]) for x in s])
    assert np.allclose(BG.bat_radius(tt(s)).numpy(), [W.bat_radius(x) for x in s])
    # swept touch: a ball passing the bat within a step, the bat moving and turning a little
    n = 2048
    a0 = rng.normal(size=(n, 3))
    a0 /= np.linalg.norm(a0, axis=1, keepdims=True)
    a1 = a0 + rng.normal(0, 0.03, (n, 3))
    a1 /= np.linalg.norm(a1, axis=1, keepdims=True)
    k0 = rng.normal(0, 0.3, (n, 3))
    k1 = k0 + rng.normal(0, 0.03, (n, 3))
    side = rng.normal(size=(n, 3))
    side -= (side * a0).sum(1, keepdims=True) * a0
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    c0 = k0 + rng.uniform(-0.05, L + 0.05, n)[:, None] * a0 + rng.uniform(0.03, 0.12, n)[:, None] * side
    c1 = c0 - rng.uniform(0.0, 0.08, n)[:, None] * side + rng.normal(0, 0.01, (n, 3))
    ok, tau, sg, gap = BG.swept_touch(*(tt(x) for x in (c0, k0, a0, c1, k1, a1)))
    hits = 0
    for i in range(n):
        r = W.swept_touch(c0[i], k0[i], a0[i], c1[i], k1[i], a1[i])
        assert (r is not None) == bool(ok[i]), i
        if r is not None:
            hits += 1
            assert abs(r[0] - float(tau[i])) < 1e-9 and abs(r[1] - float(sg[i])) < 1e-9
            assert np.allclose(r[2], gap[i].numpy(), atol=1e-9)
    assert 0.2 * n < hits < 0.9 * n, hits
    # the impulse: two free bodies of the ball's and the bat's mass properties
    import mujoco
    m = mujoco.MjModel.from_xml_string(f"""<mujoco><option gravity="0 0 0"/><worldbody>
      <body name="ball"><freejoint/><geom type="sphere" size="{BG.B['RADIUS']}" mass="{BG.B['MASS']}"/></body>
      <body name="bat"><freejoint/><geom type="capsule" fromto="0 0 0 0 0 {L}" size="0.03" mass="{BG.BT['mass']}"/>
      </body></worldbody></mujoco>""")
    d = mujoco.MjData(m)
    for _ in range(256):
        for b in range(2):
            q = rng.normal(size=4)
            d.qpos[7 * b:7 * b + 7] = np.r_[rng.normal(0, 0.3, 3), q / np.linalg.norm(q)]
        d.qvel[:] = rng.normal(0, 5, 12)
        mujoco.mj_forward(m, d)
        point, nrm = rng.normal(0, 0.3, 3), rng.normal(size=3)
        nrm /= np.linalg.norm(nrm)
        e = float(rng.uniform(0.3, 0.6))
        J = BL._jac(m, d, 1, point) - BL._jac(m, d, 2, point)
        u = J @ d.qvel
        K = 0.0
        for b in (1, 2):
            Ri = d.ximat[b].reshape(3, 3)
            Iinv = Ri @ np.diag(1.0 / m.body_inertia[b]) @ Ri.T
            K = K + BG.collision_matrix(tt([m.body_mass[b]]), tt(Iinv[None]), tt((point - d.xipos[b])[None]))
        okP, P = BG.impulse(tt(u[None]), tt(nrm[None]), K, tt([e]))
        Pm = BL.impact(m, d, 1, 2, point, nrm, e)
        assert (Pm is not None) == bool(okP[0])
        if Pm is not None:
            assert np.allclose(P[0].numpy(), Pm, rtol=1e-7, atol=1e-10)


def test_pitch_sampler():
    """PitchSampler: each pitch released towards home faster than referee.SLIP_MPS, at a speed within the range
    asked; strikes cross the zone in the air (field.in_zone), balls do not or touch the ground first; the crossing
    (to_plane: the twin's flight, the match world's within 0.1 mm: test_ball_parity) is the aimed point's within
    max_miss."""
    if not _kit():
        return
    import numpy as np
    import torch
    import ball as BL
    import field as F
    import ball_gpu as BG
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    ps = BG.PitchSampler(device=dev, seed=1)
    d = ps.sample(256, strike_share=0.5, strike={"spin": (0.0, 200.0)}, ball={"spin": (0.0, 200.0)})
    v = d["v"].double().cpu().numpy()
    lo, hi = BG.MC["bounds"]["speed"]
    sp = np.linalg.norm(v, axis=1)
    assert np.all(-v[:, 0] >= BG.RL["SLIP_MPS"]) and np.all((sp >= lo - 1e-4) & (sp <= hi + 1e-4))
    cross, strike, ground = d["cross"].cpu().numpy(), d["strike"].cpu().numpy(), d["ground"].cpu().numpy()
    kind = d["kind"].cpu().numpy()
    for i in range(256):
        assert bool(strike[i]) == F.in_zone(cross[i, 1], cross[i, 2], BL.RADIUS)
        assert (kind[i] == 1) == (bool(strike[i]) and not bool(ground[i]))
    miss = np.abs(cross[:, 1:] - d["target"].cpu().numpy()).max(1)
    assert miss.max() <= 0.005 + 1e-4, miss.max()


def test_ball_parity():
    """The twin's ball against the match world's, the same initial conditions and commands (seat/ball_parity.py:
    flight, bat, catch, release): needs the kit's Python with a GPU and RO_MATCH_PYTHON (MuJoCo 3.3.7); skips
    otherwise."""
    if not _kit():
        return
    import torch
    if not torch.cuda.is_available() or not os.environ.get("RO_MATCH_PYTHON"):
        print("  (no GPU or no RO_MATCH_PYTHON: skipped)")
        return
    import ball_parity as BP
    rep = BP.run(n=int(os.environ.get("BALL_PARITY_N", "256")), procs=int(os.environ.get("BALL_PARITY_PROCS", "8")))
    assert rep["failures"] == [], rep["failures"]


def test_ball_in_the_seat():
    """ball_gpu as the seat has it (/opt/ro/lib/ball_gpu.py and ball_numbers.json beside field_gpu.py and
    umpire_gpu.py): FullTwin imports, builds, places, takes pitches from PitchSampler and steps."""
    if not _kit():
        return
    import subprocess
    import tempfile
    import torch
    with tempfile.TemporaryDirectory() as root:
        paths = _seat_tree(root)
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        code = (f"import sys; sys.path[:0] = {paths!r}; import torch, ball_gpu as BG\n"
                f"tw = BG.FullTwin(num_envs=2, device={dev!r}); tw.place()\n"
                f"p = BG.PitchSampler(device=tw.dev, seed=0).sample(2, strike_share=1.0)\n"
                f"tw.launch(torch.arange(2), p['p'], p['v'], p['w'])\n"
                f"rows = torch.as_tensor(tw.rest9, device=tw.device).expand(2, -1, -1)\n"
                f"for _ in range(60): st = tw.step(rows)\n"
                f"assert torch.isfinite(st['joint_pos']).all() and (tw.bat_slot == 0).all(); print('ok')")
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=root)
        assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]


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
