"""curling_g1's adoption of the GPU training kit (docs/gpu_training_kit.md section 6): the seat's twin model and chain
are the match's (seat/make_twin.py), the twin's robot is the delivery world's robot body for body, the kit's CPU chain
steps the match's controller (delivery.Drive) as the match does, the toolkit manifest's sha256 hold, and the GPU twin
agrees with the CPU chain on the match's MuJoCo within the kit's tolerances (bodies/gpu/parity.py); the twin with the
stone (seat/curling_twin.xml, seat/lib/curling_gpu.py) is the delivery world, its sheet is curling.py's to 1e-9 m, and
its deliveries agree with the match's (seat/curling_parity.py). Run: python3 tests/test_gpu_kit.py (the parity parts
need the kit's Python with a GPU, /opt/train/bin/python, and RO_MATCH_PYTHON = a Python with MuJoCo 3.3.7; the sheet
part the kit's Python, any device; they skip otherwise)."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, ROOT, os.path.join(HERE, "seat"), os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

MATCH_MUJOCO = mujoco.__version__ == "3.3.7"


def test_twin_files_are_the_match():
    """seat/g1_twin.xml and seat/g1_chain.json = what seat/make_twin.py writes from the library and the sport now
    (rerun it when the body, the arbiter, the slide pose or the delivery's model change)."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    from bodies.gpu.chain import Chain
    assert open(MT.MODEL).read() == MT.model_xml()
    shipped = Chain.from_json(MT.CHAIN)
    assert shipped.same_as(MT.chain_of()) == []
    assert shipped.prefix == "" and sum(shipped.agent) == 17 and not any(shipped.agent[:12])
    assert shipped.latency_physics_steps == 0 and shipped.sensing is not None
    assert shipped.control_dt == 0.01 and shipped.physics_dt == 0.001


def test_twin_robot_is_the_match_robot():
    """The twin's robot and the delivery world's robot (delivery.model_xml) have the same bodies, joints, motors,
    collision geoms and self-collision pairs, number for number, and the same ice: only the stone, its grip and the
    hold are left out."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    import delivery as DL
    t = mujoco.MjModel.from_xml_path(MT.MODEL)
    w = mujoco.MjModel.from_xml_string(DL.model_xml(MT.pose()))   # as compiled (a Drive's servo rewrites the damping)
    for f in ("timestep", "integrator", "cone", "impratio", "gravity", "o_margin"):
        assert np.array_equal(getattr(t.opt, f), getattr(w.opt, f)), f

    def ids(m, obj, n):
        return {mujoco.mj_id2name(m, obj, i): i for i in range(n) if mujoco.mj_id2name(m, obj, i)}

    tb, wb = ids(t, mujoco.mjtObj.mjOBJ_BODY, t.nbody), ids(w, mujoco.mjtObj.mjOBJ_BODY, w.nbody)
    robot = [n for n, i in wb.items() if w.body_rootid[i] == wb["pelvis"]]
    assert sorted(robot) == sorted(n for n in tb if n != "world"), "the twin's bodies are the match robot's"
    coll = lambda m, b: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or  # noqa: E731
                                                                               m.geom_conaffinity[g])]
    gf = ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_solref", "geom_solimp",
          "geom_contype", "geom_conaffinity", "geom_condim", "geom_margin", "geom_gap", "geom_priority")
    for n in robot:
        a, b = tb[n], wb[n]
        for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat", "body_contype",
                  "body_conaffinity"):
            if n == "pelvis" and f == "body_quat":       # the free root's facing in qpos0 (make_twin.match_xml)
                continue
            assert np.array_equal(getattr(t, f)[a], getattr(w, f)[b]), (n, f)
        ga, gb = coll(t, a), coll(w, b)
        assert len(ga) == len(gb), (n, "collision geoms")
        for x, y in zip(ga, gb):
            for f in gf:
                assert np.array_equal(getattr(t, f)[x], getattr(w, f)[y]), (n, f)
    ti, wi = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ice") for m in (t, w))
    for f in gf:
        assert np.array_equal(getattr(t, f)[ti], getattr(w, f)[wi]), ("ice", f)
    tj, wj = ids(t, mujoco.mjtObj.mjOBJ_JOINT, t.njnt), ids(w, mujoco.mjtObj.mjOBJ_JOINT, w.njnt)
    for n, a in tj.items():
        b = wj[n]
        assert np.array_equal(t.jnt_range[a], w.jnt_range[b]), n
        for f in ("dof_armature", "dof_damping", "dof_frictionloss"):
            assert getattr(t, f)[t.jnt_dofadr[a]] == getattr(w, f)[w.jnt_dofadr[b]], (n, f)
    ta, wa = ids(t, mujoco.mjtObj.mjOBJ_ACTUATOR, t.nu), ids(w, mujoco.mjtObj.mjOBJ_ACTUATOR, w.nu)
    assert ta.keys() == wa.keys()
    for n, a in ta.items():
        for f in ("actuator_ctrlrange", "actuator_gear", "actuator_gainprm", "actuator_biasprm"):
            assert np.array_equal(getattr(t, f)[a], getattr(w, f)[wa[n]]), (n, f)
    pairs = lambda m: {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, i) for i in range(m.npair)}  # noqa: E731
    assert pairs(t) == pairs(w), "the robot's self-collision pairs"
    assert t.neq == 0 and w.neq == 1, "the hold weld is the world's"


def _drive_vs_chain(chain, leg_ff, K=40):
    """The match's controller (delivery.Drive, locked as a delivery starts; its legs' feed-forward leg_ff) and CpuChain
    on two copies of the twin model, the pelvis held at the settled start, the joint sensors' stream the same: K plan
    rows of 20 ms passed as the delivery passes them (Drive.row: the half-way target and the row, 10 ms each, the
    rows' slope as the velocity target, the row's feed-forward torques, the platform's gains). The largest joint
    difference."""
    import make_twin as MT
    import delivery as DL
    from bodies.gpu import chain as CH
    m1, m2 = (mujoco.MjModel.from_xml_path(MT.MODEL) for _ in range(2))
    d, rob = MT.drive_of(m1)
    rob.set_leg_ff(leg_ff)
    rq, rv = rob.rig.fqadr, rob.rig.fvadr
    pose, q0 = d.qpos[rq:rq + 7].copy(), d.qpos[rob.qadr].copy()
    cc = CH.CpuChain(m2, chain)
    cc.reset(q=q0, root_pose=pose, hold_root_s=100.0)
    cc.d.qpos[:], cc.d.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(m2, cc.d)
    ag = np.asarray(chain.agent)
    p0 = DL.upper_targets(MT.pose()["pose"]["joints"])
    cc.row[ag] = p0                                  # the targets in force: the pose's (Drive.lock)
    cc.rng.bit_generator.state = rob.sense.rng.bit_generator.state
    i = np.arange(17)
    Q = np.vstack([p0, [p0 + 0.03 * np.sin(2 * np.pi * 0.7 * (k + 1) * DL.ROW_DT + i) for k in range(K)]])
    T = 0.5 * np.cos(np.arange(K)[:, None] * 0.1 + i)
    worst, k = 0.0, 0
    for r in range(K):
        rob.row(d, Q[r], Q[r + 1], T[r], None, None)
        for _ in range(DL.ROW_STEPS):
            rob.physics_step(d, k)
            mujoco.mj_step(m1, d)
            d.qpos[rq:rq + 7], d.qvel[rv:rv + 6] = pose, 0.0
            k += 1
        qd = (Q[r + 1] - Q[r]) / DL.ROW_DT
        cc.step((Q[r] + Q[r + 1]) / 2.0, qd=qd, tau=T[r])
        cc.step(Q[r + 1], qd=qd, tau=T[r])
        worst = max(worst, float(np.abs(d.qpos[rob.qadr] - cc.d.qpos[cc.qadr]).max()))
    return worst


def test_cpu_chain_is_the_drive():
    """CpuChain steps the twin model as the match's Drive does. Without the legs' feed-forward, bit for bit (the plan's
    rows, gains, feed-forward, the sensors, the motors, the legs held). With it (the shipped chain: the feed-forward
    folded into the legs' hold target), to the rounding of that sum."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    from bodies.gpu import chain as CH
    c = CH.Chain.from_json(MT.CHAIN)
    p = MT.pose()
    ff = np.asarray(p["settled"]["leg_tau_ff_nm"], float)
    bare = CH.Chain.from_json(MT.CHAIN)
    bare.hold_q[:12] = [p["pose"]["joints"][n] for n in MT.DL.LEGS]
    assert _drive_vs_chain(bare, np.zeros(12)) == 0.0
    worst = _drive_vs_chain(c, ff)
    assert worst < 1e-9, worst


def test_toolkit_manifest():
    from skilleval import toolkit as tk
    assert not tk.problems(os.path.join(HERE, "seat", "toolkit.toml"), "curling_g1", "low")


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


def test_curling_twin_is_the_delivery_world():
    """seat/curling_twin.xml = what seat/make_twin.py writes now, and its world is the delivery's (delivery.model_xml)
    body for body, joint for joint, geom for geom, with its keyframe start the match's start; only the handle probe is
    added and the ice's contype is 0 (make_twin.py's docstring)."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    import delivery as DL
    assert open(MT.TWIN_MODEL).read() == MT.twin_world_xml()
    t = mujoco.MjModel.from_xml_path(MT.TWIN_MODEL)
    w = mujoco.MjModel.from_xml_string(DL.model_xml(MT.pose()))
    for f in ("timestep", "integrator", "cone", "impratio", "gravity", "o_margin"):
        assert np.array_equal(getattr(t.opt, f), getattr(w.opt, f)), f
    name = lambda m, o, i: mujoco.mj_id2name(m, o, i)  # noqa: E731
    B, G, J = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_JOINT
    assert [name(t, B, i) for i in range(t.nbody)] == [name(w, B, i) for i in range(w.nbody)] + [MT.PROBE]
    assert [name(t, J, i) for i in range(t.njnt)] == [name(w, J, i) for i in range(w.njnt)]
    for f in ("jnt_type", "jnt_range", "dof_damping", "dof_armature", "body_mass", "body_inertia", "body_pos",
              "body_quat", "actuator_gear"):
        a, b = getattr(t, f), getattr(w, f)
        assert np.allclose(a[:len(b)], b, atol=1e-9), f
    probe = t.body(MT.PROBE).id
    hit = lambda m, i: bool(m.geom_contype[i] or m.geom_conaffinity[i])  # noqa: E731  (the visual geoms dropped)
    wc = [i for i in range(w.ngeom) if hit(w, i)]
    tc = [i for i in range(t.ngeom) if hit(t, i) and t.geom_bodyid[i] != probe]
    assert [name(t, G, i) for i in tc] == [name(w, G, i) for i in wc]
    ice = tc.index(t.geom("ice").id)
    for f in ("geom_type", "geom_size", "geom_friction", "geom_condim", "geom_priority", "geom_solref", "geom_solimp",
              "geom_margin", "geom_conaffinity", "geom_contype", "geom_bodyid", "geom_pos", "geom_quat"):
        a, b = getattr(t, f)[tc].copy(), getattr(w, f)[wc].copy()
        if f == "geom_contype":
            assert a[ice] == 0 and b[ice] == 1
            a[ice] = b[ice]
        assert np.allclose(a, b, atol=1e-9), f
    pg = t.geom_bodyid == probe
    assert pg.sum() == len(DL.HANDLE_GEOMS) and not t.geom_contype[pg].any()
    assert (t.geom_conaffinity[pg] == DL.HAND_BIT).all()
    D = DL.Delivery(pose=MT.pose())                      # the hold's relpose and the start as the match sets them
    assert np.allclose(t.eq_data, D.m.eq_data, atol=1e-9)
    assert np.allclose(t.key_qpos[0], np.asarray(D.q_start, float), atol=1e-9)


def _kit_python() -> bool:
    try:
        import torch  # noqa: F401
        import mujoco_warp  # noqa: F401
    except ImportError:
        print("  (not the kit's Python: skipped)")
        return False
    return True


def test_curling_sheet_is_curling_py():
    """curling_gpu.Sheet (float64, Warp; any device) is curling.py's sheet: random layouts (LayoutSampler) and throws,
    every stone's rest position within 1e-9 m and the same removals, collisions, struck, five-rock rule and score."""
    if not _kit_python():
        return
    import torch
    import curling as C
    import curling_parity as CP
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    S = CP.make_sheet_samples(96, 7, dev)
    lay = {k: S[k] for k in ("x", "y", "alive")}
    for i in range(96):                                  # the sampler's stones apart and in play
        a = lay["alive"][i]
        x, y = lay["x"][i][a].double(), lay["y"][i][a].double()
        d = torch.hypot(x[:, None] - x[None], y[:, None] - y[None]) + 9 * torch.eye(len(x), device=x.device)
        assert len(x) < 2 or float(d.min()) >= 2 * C.R
        assert bool((x.abs() + C.R < C.HALF_W).all())
    G = CP.run_sheet_gpu(S, dev)
    rep = CP.compare_sheet(S, G, CP.cpu_side("sheet", {k: v.tolist() for k, v in S.items()}, 1, False))
    print(json.dumps({k: rep[k] for k in ("event_agree", "collisions_total", "removed_total", "fgz_violations")}))
    assert rep["event_agree"] == 1.0 and rep["pos_m"]["max"] < 1e-9, rep


def test_curling_parity():
    """The twin with the stone against the match's delivery and sheet, the same commands (seat/curling_parity.py; its
    tolerances TOL): needs the kit's Python with a GPU and RO_MATCH_PYTHON (MuJoCo 3.3.7); skips otherwise."""
    if not _kit_python():
        return
    import torch
    if not torch.cuda.is_available() or not os.environ.get("RO_MATCH_PYTHON"):
        print("  (no GPU or no RO_MATCH_PYTHON: skipped)")
        return
    import curling_parity as CP
    rep = CP.run(n=int(os.environ.get("CURLING_PARITY_N", "64")), n_sheet=512, seed=0,
                 procs=int(os.environ.get("CURLING_PARITY_PROCS", "8")))
    d = rep["delivery"]
    print(json.dumps({"fault_agree": d["fault_agree"], "speed_p95": d["speed_m_s"].get("p95"),
                      "sheet_event_agree": rep["sheet"]["event_agree"]}))
    assert rep["failures"] == [], rep["failures"]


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
