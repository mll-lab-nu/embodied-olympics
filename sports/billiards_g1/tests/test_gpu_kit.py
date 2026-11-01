"""billiards_g1's adoption of the GPU training kit (docs/gpu_training_kit.md section 6): the seat's twin model and chain
are the match's (seat/make_twin.py), the twin's robot is the stroke stage's robot body for body (every bridge), the
kit's CPU chain steps the match's arbiter plans bit for bit (rows alone, and rows with joint speeds, torques and gains
as stage.run passes them), the toolkit manifest's sha256 hold, and the GPU twin agrees with the CPU chain on the
match's MuJoCo within the kit's tolerances (bodies/gpu/parity.py). Run: python3 tests/test_gpu_kit.py (the parity part
needs the kit's Python with a GPU, /opt/train/bin/python, and RO_MATCH_PYTHON = a Python with MuJoCo 3.3.7; it skips
otherwise)."""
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

MATCH_MUJOCO = mujoco.__version__ == "3.3.7"


def test_twin_files_are_the_match():
    """seat/g1_twin.xml and seat/g1_chain.json = what seat/make_twin.py writes from the library and the sport now
    (rerun it when the body, the arbiter, CARRY, READY_GAINS or the stage's mount change)."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    from bodies.gpu.chain import Chain
    assert open(MT.MODEL).read() == MT.model_xml()
    shipped = Chain.from_json(MT.CHAIN)
    assert shipped.same_as(MT.chain_of()) == []
    assert shipped.prefix == "" and sum(shipped.agent) == 29 and shipped.latency_physics_steps == 0
    assert shipped.control_dt == 0.01 and shipped.physics_dt == 0.001 and shipped.sensing is None


def test_twin_robot_is_the_match_robot():
    """The twin's robot and the stroke stage's robot (stage.world_xml, each bridge) have the same bodies, joints, motors
    and collision geoms, number for number: only the cue, the bridge, the table, the balls and the right wrist's
    massless tools (no contact but with the cue) are left out."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import numpy as np
    import make_twin as MT
    import stage as ST
    t = mujoco.MjModel.from_xml_path(MT.MODEL)

    def ids(m, obj, n):
        return {mujoco.mj_id2name(m, obj, i): i for i in range(n) if mujoco.mj_id2name(m, obj, i)}

    for bridge in ST.BRIDGES:
        w = mujoco.MjModel.from_xml_string(ST.world_xml(bridge))   # as compiled (a World's servo rewrites the damping)
        assert t.opt.timestep == w.opt.timestep and t.opt.integrator == w.opt.integrator and t.opt.cone == w.opt.cone
        tb, wb = ids(t, mujoco.mjtObj.mjOBJ_BODY, t.nbody), ids(w, mujoco.mjtObj.mjOBJ_BODY, w.nbody)
        pelvis = wb["pelvis"]
        robot = [n for n, i in wb.items() if w.body_rootid[i] == pelvis]
        assert sorted(robot) == sorted(n for n in tb if n != "world"), "the twin's bodies are the match robot's"
        for n in robot:
            a, b = tb[n], wb[n]
            for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat"):
                assert np.array_equal(getattr(t, f)[a], getattr(w, f)[b]), (bridge, n, f)
        tj, wj = ids(t, mujoco.mjtObj.mjOBJ_JOINT, t.njnt), ids(w, mujoco.mjtObj.mjOBJ_JOINT, w.njnt)
        for n, a in tj.items():
            b = wj[n]
            assert np.array_equal(t.jnt_range[a], w.jnt_range[b]), (bridge, n)
            for f in ("dof_armature", "dof_damping", "dof_frictionloss"):
                assert getattr(t, f)[t.jnt_dofadr[a]] == getattr(w, f)[w.jnt_dofadr[b]], (bridge, n, f)
        ta, wa = ids(t, mujoco.mjtObj.mjOBJ_ACTUATOR, t.nu), ids(w, mujoco.mjtObj.mjOBJ_ACTUATOR, w.nu)
        assert ta.keys() == wa.keys()
        for n, a in ta.items():
            for f in ("actuator_ctrlrange", "actuator_gear", "actuator_gainprm", "actuator_biasprm"):
                assert np.array_equal(getattr(t, f)[a], getattr(w, f)[wa[n]]), (bridge, n, f)
        tg, wg = ids(t, mujoco.mjtObj.mjOBJ_GEOM, t.ngeom), ids(w, mujoco.mjtObj.mjOBJ_GEOM, w.ngeom)
        for n, a in tg.items():
            b = wg[n]
            for f in ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_solref", "geom_solimp",
                      "geom_contype", "geom_conaffinity", "geom_condim", "geom_margin", "geom_gap", "geom_priority"):
                if n == "floor" and f == "geom_size":
                    continue
                assert np.array_equal(getattr(t, f)[a], getattr(w, f)[b]), (bridge, n, f)
        wpairs = {mujoco.mj_id2name(w, mujoco.mjtObj.mjOBJ_PAIR, i): i for i in range(w.npair)}
        left = {n for n, i in wg.items() if w.body_rootid[w.geom_bodyid[i]] == pelvis and n not in tg}
        assert left == set(MT.WRIST_TOOLS), (bridge, left ^ set(MT.WRIST_TOOLS))
        cue = {i for i in range(w.ngeom) if w.geom_bodyid[i] == w.body("cue").id}
        for n in left:                                  # massless (the body masses above) and touching only the cue
            g = wg[n]
            assert w.geom_contype[g] == 0 and w.geom_conaffinity[g] == 0, (bridge, n)
            for p, i in wpairs.items():
                if g in (w.pair_geom1[i], w.pair_geom2[i]):
                    assert {int(w.pair_geom1[i]), int(w.pair_geom2[i])} - {g} <= cue, (bridge, n, p)
        tp = {mujoco.mj_id2name(t, mujoco.mjtObj.mjOBJ_PAIR, i) for i in range(t.npair)}
        assert tp == {p for p in wpairs if not p.startswith((ST.HELD, "groove_", "sleeve_"))}, "the self-collision pairs"
        for p in tp:
            a, b = t.pair(p).id, wpairs[p]
            for f in ("pair_geom1", "pair_geom2"):
                assert t.geom(int(getattr(t, f)[a])).name == w.geom(int(getattr(w, f)[b])).name, (bridge, p, f)
            for f in ("pair_friction", "pair_solref", "pair_solimp", "pair_dim", "pair_margin", "pair_gap"):
                assert np.array_equal(getattr(t, f)[a], getattr(w, f)[b]), (bridge, p, f)


def _arbiter_vs_chain(qd_of=None, tau_of=None, gains=None):
    """Every group planned at once as stage.run plans a stroke (arb.plan(d, GROUP_ORDER, rows, qd, tau, kp, kd)), the
    pelvis held: CpuChain and the library's Arbiter (stage.World's) step the twin model; the largest joint difference."""
    import numpy as np
    import make_twin as MT
    import stage as ST
    from bodies.gpu import chain as CH
    m = mujoco.MjModel.from_xml_path(MT.MODEL)
    d, rig, arb = MT.rig_of(m)
    c = CH.Chain.from_json(MT.CHAIN)
    rq, rv = rig.fqadr, rig.fvadr
    pose, q0 = d.qpos[rq:rq + 7].copy(), d.qpos[arb.qadr].copy()
    cc = CH.CpuChain(m, c)
    cc.reset(q=q0, root_pose=pose, hold_root_s=100.0)
    cc.d.qpos[:], cc.d.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(m, cc.d)
    cc.row = q0.copy()
    n, w = 80, 2 * np.pi * 0.7
    ph = np.arange(c.n)
    t = (np.arange(n) + 1) * 0.01
    rows = q0 + 0.03 * np.sin(w * t[:, None] + ph)
    qd = None if qd_of is None else qd_of(w, t, ph)
    tau = None if tau_of is None else tau_of(w, t, ph)
    kp, kd = ST.READY_GAINS if gains is None else gains
    assert arb.plan(d, list(ST.GROUP_ORDER), rows, qd, tau, kp=kp, kd=kd) is None
    for k in range(n):
        arb.begin_step(d)
        for j in range(1, arb.substeps + 1):
            arb.apply(d, j)
            mujoco.mj_step(m, d)
            d.qpos[rq:rq + 7], d.qvel[rv:rv + 6] = pose, 0.0
        cc.step(rows[k], qd=None if qd is None else qd[k], tau=None if tau is None else tau[k],
                kp=None if gains is None else kp, kd=None if gains is None else kd)
    return float(np.abs(d.qpos[arb.qadr] - cc.d.qpos[cc.qadr]).max())


def test_cpu_chain_is_the_arbiter():
    """A plan of rows alone at the match's plan gains (stage.READY_GAINS, as stage.run passes them for a plan without
    its own): CpuChain = the arbiter, bit for bit."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    assert _arbiter_vs_chain() == 0.0


def test_cpu_chain_is_the_arbiter_feedforward():
    """A stroke's plan as stage.run passes it with all its columns: rows, joint speeds (qd), feed-forward torques (tau)
    and the plan's own kp / kd (stiffer than READY_GAINS, within the simulator's stability bound): CpuChain = the
    arbiter, bit for bit."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import numpy as np
    import stage as ST
    kp, kd = 1.5 * ST.READY_GAINS[0], 1.5 * ST.READY_GAINS[1]
    got = _arbiter_vs_chain(qd_of=lambda w, t, ph: 0.03 * w * np.cos(w * t[:, None] + ph),
                            tau_of=lambda w, t, ph: 0.5 * np.sin(w * t[:, None] + 2 * ph), gains=(kp, kd))
    assert got == 0.0, got


def test_toolkit_manifest():
    from skilleval import toolkit as tk
    assert not tk.problems(os.path.join(HERE, "seat", "toolkit.toml"), "billiards_g1", "low")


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
