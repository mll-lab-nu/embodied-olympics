"""basketball3x3's GPU training kit (docs/gpu_training_kit.md; sport.toml [seat.low.train_kit]): the twin's files are
the match's (seat/make_basketball_twin.py: the model compiles to the match world's physics step for step, the chain is
the match's arbiter's, the rules' numbers are the world's), the kit's CPU chain steps the joints command's rows as the
match's arbiter does bit for bit, the twin's court geometry and joint mirror are the match's, and (the kit's Python)
the twin's hands, ball and rule events behave as the match's on the CPU device; with a GPU, the twin agrees with the
match world within the stated tolerances (seat/basketball_twin_parity.py). Run: python3 tests/test_gpu_kit.py (the
match's MuJoCo 3.3.7 parts; the kit parts need /opt/train/bin/python or a Python with torch, warp, mujoco_warp and
RO_MATCH_PYTHON = a Python with MuJoCo 3.3.7; they skip otherwise)."""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, ROOT, os.path.join(HERE, "seat"), os.path.join(HERE, "seat", "lib"), os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)

try:                                   # the kit's Python: torch and torch._dynamo first (bodies/gpu/_imports.py)
    import torch  # noqa: F401,E402
    import torch._dynamo  # noqa: F401,E402
except ImportError:                    # the match's python3: no torch
    pass
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

MATCH = mujoco.__version__ == "3.3.7"


def _kit():
    try:
        import mujoco_warp  # noqa: F401
        import torch  # noqa: F401
        import warp  # noqa: F401
        return True
    except ImportError:
        return False


def test_twin_files_are_the_match():
    """seat/basketball_twin.xml, g1_basketball_chain.json and basketball_twin_rules.json are what
    seat/make_basketball_twin.py writes from the match's modules (rerun it when the world changes)."""
    if not MATCH:
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_basketball_twin as MT
    from bodies.gpu.chain import Chain
    assert open(MT.MODEL).read() == MT.model_xml()
    assert open(MT.ROBOT_ONLY).read() == MT.robot_only_xml()
    shipped = Chain.from_json(MT.CHAIN)
    assert shipped.same_as(MT.chain_of()) == []
    assert sum(shipped.agent) == 29 and shipped.latency_physics_steps == 0 and not any(shipped.gravity_comp)
    assert shipped.physics_dt == 0.001 and shipped.control_dt == 0.01 and shipped.damping == "implicit"
    assert shipped.gains == "capped" and shipped.feedforward and shipped.sensing is not None
    assert json.load(open(MT.RULES)) == json.loads(json.dumps(MT.rules()))
    for f in (MT.MODEL, MT.ROBOT_ONLY):
        assert os.path.getsize(f) < 5 * 2 ** 20                     # STANDARDS P.6: no data file above 5 MB


def test_robot_twin_is_the_match_robot():
    """g1_basketball_robot_only.xml (the kit's robot twin) holds A1 exactly as the match world's model does (its bodies'
    masses and inertias, joints, motors, colliding geoms and their contact bits, its self-collision pairs) on the
    match's floor, and nothing of the court, the hoop or the ball."""
    if not MATCH:
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_basketball_twin as MT
    a, b = MT.match_model(), mujoco.MjModel.from_xml_path(MT.ROBOT_ONLY)
    ba = [i for i in range(a.nbody) if a.body(i).name.startswith("A1_")]
    bb = [i for i in range(b.nbody) if b.body(i).name.startswith("A1_")]
    assert len(ba) == len(bb) == b.nbody - 1 and b.nu == 29 and b.neq == 0
    for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_quat"):
        assert np.array_equal(getattr(a, f)[ba], getattr(b, f)[bb]), f
    ja = [a.joint(b.joint(j).name).id for j in range(b.njnt)]
    assert np.array_equal(a.jnt_range[ja], b.jnt_range)
    assert np.array_equal(a.dof_armature[[a.jnt_dofadr[j] for j in ja]], b.dof_armature[b.jnt_dofadr])
    col = lambda m, bs: [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bs and (m.geom_contype[g] or  # noqa: E731
                                                                                      m.geom_conaffinity[g])]
    ga, gb = col(a, set(ba)), col(b, set(bb))
    for f in ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_solref", "geom_contype",
              "geom_conaffinity"):
        assert np.array_equal(getattr(a, f)[ga], getattr(b, f)[gb]), f
    pa = {(a.geom(int(x)).name, a.geom(int(y)).name) for x, y in zip(a.pair_geom1, a.pair_geom2)}
    pb = {(b.geom(int(x)).name, b.geom(int(y)).name) for x, y in zip(b.pair_geom1, b.pair_geom2)}
    assert pb == {p for p in pa if p[0].startswith("A1_") and p[1].startswith("A1_")}
    assert [b.geom(g).name for g in range(b.ngeom) if int(b.geom_bodyid[g]) == 0] == ["floor"]
    assert tuple(b.body("A1_pelvis").pos[:2]) == (0.0, 0.0)


def test_twin_model_steps_as_the_match():
    """The twin's model compiles to the match world's (world.scene_xml + world.contact_bits): the same bodies, joints,
    inertias, actuators, grips, contact pairs and colliding geoms with the same contact bits, and from a state with the
    robots on the floor and the ball on the ring both step identically (MuJoCo C) for 400 physics steps."""
    if not MATCH:
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_basketball_twin as MT
    a, b = MT.match_model(), mujoco.MjModel.from_xml_path(MT.MODEL)
    for f in ("nq", "nv", "nu", "nbody", "njnt", "npair", "neq", "nexclude"):
        assert getattr(a, f) == getattr(b, f), f
    for f in ("body_mass", "body_inertia", "body_ipos", "body_pos", "body_quat", "body_contype", "body_conaffinity",
              "jnt_range", "dof_armature", "dof_damping", "dof_frictionloss", "actuator_ctrlrange", "eq_data",
              "pair_solref", "pair_solreffriction", "pair_friction", "qpos0"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    col = lambda m: [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]  # noqa: E731
    ca, cb = col(a), col(b)
    assert len(ca) == len(cb)
    for f in ("geom_bodyid", "geom_type", "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_solref",
              "geom_contype", "geom_conaffinity", "geom_condim", "geom_aabb"):
        assert np.array_equal(getattr(a, f)[ca], getattr(b, f)[cb]), f
    da, db = mujoco.MjData(a), mujoco.MjData(b)
    bq, bv = a.jnt_qposadr[a.joint("ball").id], a.jnt_dofadr[a.joint("ball").id]
    for d in (da, db):
        d.qpos[bq:bq + 3] = (0.05, 0.1, 3.6)
        d.qvel[bv:bv + 3] = (0.0, 0.0, -1.0)
    rng = np.random.default_rng(0)
    for k in range(400):
        u = rng.normal(0, 5, a.nu)
        da.ctrl[:], db.ctrl[:] = u, u
        mujoco.mj_step(a, da)
        mujoco.mj_step(b, db)
    assert da.ncon > 20 and float(np.abs(da.qpos - db.qpos).max()) == 0.0


def test_cpu_chain_is_the_arbiter():
    """The seat robot's chain: bodies.gpu.chain.CpuChain and the match's arbiter (world.RobotArbiter, every joint the
    player's) step the twin's robot identically, rows that saturate at the speed limits, the player's gains and
    feed-forward included (the joint sensors off on both: their noise streams differ)."""
    if not MATCH:
        print("  (not the match's MuJoCo: skipped)")
        return
    import basketball_twin_model as BTM
    import make_basketball_twin as MT
    from bodies.gpu import chain as CH
    m = mujoco.MjModel.from_xml_string(BTM.compose(("A1",)))
    d = mujoco.MjData(m)
    _, arb = MT.placed(m, d, "A1_", sensing=None)
    mujoco.mj_forward(m, d)
    c = CH.from_arbiter(arb, groups=("legs", "waist", "arms"), base_z=MT.STAND_Z)
    q0 = d.qpos[arb.qadr].copy()
    cc = CH.CpuChain(m, c)
    cc.reset(q=q0)
    cc.d.qpos[:], cc.d.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(m, cc.d)
    kp, kd = arb.open_kp.copy(), arb.open_kd.copy()
    kp[:12], kd[:12] = 500.0, 10.0
    tau = np.zeros(29)
    tau[15:] = 0.5
    rows = np.array([q0 + 0.03 * np.sin(2 * np.pi * 0.7 * (k + 1) * 0.01 + np.arange(29)) for k in range(80)])
    rows[40, 15:] += 1.5                                   # a jump the speed limits saturate
    for k in range(80):
        assert arb.command(d, q=rows[k:k + 1], kp=kp, kd=kd, tau=tau) is None
        arb.begin_step(d)
        for j in range(1, arb.substeps + 1):
            arb.apply(d, j)
            mujoco.mj_step(m, d)
        cc.step(rows[k], kp=kp, kd=kd, tau=tau)
    assert int(arb.sat_counts.sum()) > 0
    assert float(np.abs(d.qpos - cc.d.qpos).max()) == 0.0


def test_basketball_twin_defaults_are_the_match():
    """TWINDEFAULT (Chi 11-03, STANDARDS C4-twin): BasketballTwin, compose() and chain_of() default to the match, its
    3 v 3: all six G1s (A1-A3, B1-B3, the world's robots, three a team, D4) in one world; fewer robots stay a
    parameter (robots=...). Read from the source for BasketballTwin: it needs the kit's GPU stack to import."""
    import ast
    import basketball_twin_model as BTM
    import world as W
    assert list(BTM.ROBOTS) == list(W.ROBOTS) == ["A1", "A2", "A3", "B1", "B2", "B3"], (BTM.ROBOTS, W.ROBOTS)
    assert sum(r[0] == "A" for r in BTM.ROBOTS) == sum(r[0] == "B" for r in BTM.ROBOTS) == 3
    assert BTM.robot_names() == list(W.ROBOTS)
    lib = os.path.join(HERE, "seat", "lib")
    for f, cls, fn in (("basketball_twin_gpu.py", "BasketballTwin", "__init__"),
                       ("basketball_twin_model.py", None, "compose"), ("basketball_twin_model.py", None, "chain_of")):
        tree = ast.parse(open(os.path.join(lib, f)).read())
        scope = tree.body if cls is None else next(c for c in tree.body if isinstance(c, ast.ClassDef)
                                                   and c.name == cls).body
        node = next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == fn)
        names = [a.arg for a in node.args.args]
        defaults = dict(zip(names[len(names) - len(node.args.defaults):], node.args.defaults))
        assert "robots" in defaults and ast.unparse(defaults["robots"]) == "None", (f, fn, ast.unparse(defaults.get("robots")))
    if not MATCH:
        print("  (not the match's MuJoCo: the compiled model skipped)")
        return
    m = mujoco.MjModel.from_xml_string(BTM.compose())
    pelvis = sorted(m.body(i).name for i in range(m.nbody) if m.body(i).name.endswith("pelvis"))
    assert pelvis == [f"{r}_pelvis" for r in W.ROBOTS], pelvis
    assert m.nu == 6 * 29


def test_compose_fields_any_robots():
    """compose() drops the robots a twin does not field and keeps the others' contact bits (robot k: bit k). Its
    default, as BasketballTwin's (robots=None), is the match: all six robots, A1-A3 and B1-B3 (TWINDEFAULT, Chi 11-03,
    STANDARDS C4: twin defaults are the match)."""
    if not MATCH:
        print("  (not the match's MuJoCo: skipped)")
        return
    import basketball_twin_model as BTM
    assert BTM.robot_names() == ["A1", "A2", "A3", "B1", "B2", "B3"], BTM.robot_names()
    m6 = mujoco.MjModel.from_xml_string(BTM.compose())
    m2 = mujoco.MjModel.from_xml_string(BTM.compose(("A1", "B1")))
    assert m6.nu == 6 * 29 and m2.nu == 2 * 29 and m2.neq == 4
    bits = {int(m2.geom_contype[g]) for g in range(m2.ngeom) if m2.body(int(m2.geom_bodyid[g])).name == "B1_torso_link"
            and m2.geom_contype[g]}
    assert bits == {1 << 3}


def test_mirror_and_court_geometry():
    """The joint mirror (left <-> right, roll and yaw negated) maps every joint's range onto its mirror's, and the
    twin's court geometry is court.py's."""
    import basketball_twin_model as BTM
    import court as C
    P, S = BTM.MIRROR_PERM, BTM.MIRROR_SIGN
    assert np.array_equal(P[P], np.arange(29))
    if MATCH:
        m = mujoco.MjModel.from_xml_string(BTM.compose(("A1",)))
        rng = np.array([m.joint(f"A1_{j}_joint").range for j in BTM.JOINTS])
        for j in range(29):
            assert np.allclose(np.sort(S[j] * rng[j]), rng[P[j]], atol=1e-6), BTM.JOINTS[j]
    g = np.random.default_rng(1)
    xy = np.stack([g.uniform(-3, 11, 4000), g.uniform(-9, 9, 4000)], -1)
    assert all(BTM.is_two_point(x, y) == C.is_two_point(x, y) for x, y in xy)
    assert all(BTM.in_court(x, y) == C.in_court(x, y) for x, y in xy)


def test_toolkit_manifest():
    from skilleval import toolkit as tk
    assert not tk.problems(os.path.join(HERE, "seat", "toolkit.toml"), "basketball3x3", "low")


def test_twin_on_the_cpu_device():
    """The kit's Python, Warp's CPU device: the check ball (the ball in A1's right hand, live 0.5 s later); an opening
    hand lets go 50 ms after its event (not before the ball is live); a ball placed above the ring falls through it
    (through_ring; no basket: nobody threw it); a world's state copied into another goes on identically."""
    if not _kit():
        print("  (not the kit's Python: skipped)")
        return
    import torch
    import basketball_twin_gpu as BTG
    tw = BTG.BasketballTwin(("A1", "B1"), num_envs=3, device="cpu", sensing=False, open_jitter=False, graph=False)
    st = tw.place_check_ball(None, "A", jitter=False)
    assert st["holder"].tolist() == [0, 0, 0] and st["ball_hand"].tolist() == [1, 1, 1]
    assert torch.allclose(st["live_in_s"], torch.full((3,), 0.5))
    dist = torch.linalg.norm(st["palm_pos"][:, 0, 1] - st["ball_pos"], dim=-1)
    assert float(dist.max()) < BTG.BTM.BALL_R + 0.02
    kp = tw.kp0.view(2, 29).clone()
    kd = tw.kd0.view(2, 29).clone()
    kp[:, :12], kd[:, :12] = 500.0, 10.0
    rows = st["joint_pos"].clone()
    g = torch.full((3, 2, 2), -1)
    g[1, 0, 1] = 0                                          # world 1: A1's right hand opens at once (not live yet)
    st = tw.step(rows, grip=g, kp=kp.expand(3, -1, -1), kd=kd.expand(3, -1, -1))
    for _ in range(4):
        st = tw.step(rows, kp=kp.expand(3, -1, -1), kd=kd.expand(3, -1, -1))
    assert st["holder"].tolist() == [0, 0, 0]               # the check ball is not live: the hand stays closed
    tw.reset_referee([2])                                   # world 2: live now
    g = torch.full((3, 2, 2), -1)
    g[2, 0, 1] = 0
    rel = []
    for k in range(5):
        st = tw.step(rows, grip=g if k == 0 else None, kp=kp.expand(3, -1, -1), kd=kd.expand(3, -1, -1))
        rel.append(int(st["events"]["release"][2]))
    assert rel[:2] == [0, 0] and rel[2] > 0 and st["holder"].tolist() == [0, 0, -1]   # 50 ms: in the third step
    rz = BTG.HP["rim_z"]
    tw.place_ball([0], torch.tensor([[0.0, 0.0, rz + 0.3]]))
    snap = tw.get_state([0])
    tw.set_state([1], snap)
    thr = torch.zeros(3, dtype=torch.bool)
    for _ in range(15):
        st = tw.step(rows, kp=kp.expand(3, -1, -1), kd=kd.expand(3, -1, -1))
        thr |= st["events"]["through_ring"]
        assert int(st["events"]["basket"][0]) == 0
    assert thr[:2].tolist() == [True, True]
    assert float((st["ball_pos"][0] - st["ball_pos"][1]).abs().max()) < 1e-5


def test_gpu_parity():
    """The twin against the match world (seat/basketball_twin_parity.py) within the toolkit's stated tolerances."""
    if not _kit():
        print("  (not the kit's Python: skipped)")
        return
    import torch
    if not torch.cuda.is_available():
        print("  (no GPU: skipped)")
        return
    import subprocess
    import tempfile
    from bodies.gpu import parity as P
    import make_basketball_twin as MT
    rep1 = P.run(MT.ROBOT_ONLY, open(MT.CHAIN).read(), cpu="chain", seconds=4.0)    # layer 1: the robot alone
    print(json.dumps({t: {k: v for k, v in r.items() if "strict" in k or "first" in k}
                      for t, r in rep1["trials"].items()}))
    assert rep1["failures"] == [], rep1["failures"]
    out = os.path.join(tempfile.mkdtemp(), "R.json")
    subprocess.run([sys.executable, os.path.join(HERE, "seat", "basketball_twin_parity.py"), "--n", "32",
                    "--device", "cuda", "--out", out], check=True)
    rep = json.load(open(out))["trials"]
    tol = TOLERANCES
    for kind, checks in tol.items():
        for key, (stat, bound, sense) in checks.items():
            v = rep[kind][key][stat] if stat else rep[kind][key]
            assert (v <= bound) if sense == "max" else (v >= bound), (kind, key, v, bound)


TOLERANCES = {    # (statistic, bound, "max" / "min"); from the CPU-device runs of 2026-11-03 (README "The GPU twin")
    "ball": {"ball_pos_err_m_0.5s": ("p95", 1e-4, "max"), "through_ring_agree": (None, 0.95, "min"),
             "rim_agree": (None, 0.95, "min")},
    "throw": {"release_step_diff": ("p100", 1, "max"), "release_speed_err_ms": ("p95", 0.3, "max")},
    "robots": {"joint_err_rad_0.2s": ("p95", 1e-3, "max"), "fallen_end_agree": (None, 0.8, "min")},
    "contact": {"contact_agree": (None, 0.9, "min"), "approach_err_ms_first_impact": ("p95", 1e-3, "max")},
}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
