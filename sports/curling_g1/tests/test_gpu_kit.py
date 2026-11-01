"""curling_g1's adoption of the GPU training kit (docs/gpu_training_kit.md section 6): the seat's twin model and chain
are the match's (seat/make_twin.py), the twin's robot is the delivery world's robot body for body, the kit's CPU chain
steps the match's controller (delivery.Drive) as the match does, the toolkit manifest's sha256 hold, and the GPU twin
agrees with the CPU chain on the match's MuJoCo within the kit's tolerances (bodies/gpu/parity.py). Run: python3
tests/test_gpu_kit.py (the parity part needs the kit's Python with a GPU, /opt/train/bin/python, and RO_MATCH_PYTHON =
a Python with MuJoCo 3.3.7; it skips otherwise)."""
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
