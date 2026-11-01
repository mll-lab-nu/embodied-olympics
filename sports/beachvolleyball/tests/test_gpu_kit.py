"""beachvolleyball's adoption of the GPU training kit (docs/gpu_training_kit.md section 6): the seat's twin model and
chain are the match's (seat/make_twin.py), the twin's robot is the match world's robot 0 body for body, the kit's CPU
chain steps the match's OpenArbiter command bit for bit (the joint sensors off, and on with the match's sensor
stream), the toolkit manifest's sha256 hold, and the GPU twin agrees with the CPU chain on the match's MuJoCo within
the kit's tolerances (bodies/gpu/parity.py). Run: python3 tests/test_gpu_kit.py (the parity part needs the kit's
Python with a GPU, /opt/train/bin/python, and RO_MATCH_PYTHON = a Python with MuJoCo 3.3.7; it skips otherwise)."""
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


def test_twin_files_are_the_match():
    """seat/g1_twin.xml and seat/g1_chain.json = what seat/make_twin.py writes from the library and the sport now
    (rerun it when the body, the arbiter, the robot's mount or the sand change)."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    from bodies.gpu.chain import Chain
    assert open(MT.MODEL).read() == MT.model_xml()
    shipped = Chain.from_json(MT.CHAIN)
    assert shipped.same_as(MT.chain_of()) == []
    assert shipped.prefix == "r0_" and sum(shipped.agent) == 29 and shipped.latency_physics_steps == 0
    assert shipped.control_dt == 0.01 and shipped.physics_dt == 0.001
    assert shipped.gains == "capped" and shipped.feedforward and shipped.sensing is not None
    assert shipped.damping == "implicit"


def test_twin_robot_is_the_match_robot():
    """The twin's robot and the match world's robot 0 (world.scene_xml, four robots, robot.contact_bits
    as World sets them) have the same bodies, joints, motors, sites, collision geoms, contact bits and self-collision
    pairs, number for number, on the same sand and <option>: only the net, the ball, the other robots and the venue
    are left out."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import numpy as np
    import make_twin as MT
    import plugin
    import robot as RB
    import world as W
    try:                                         # the match's scene with its looks (their textures need PIL); without
        import PIL  # noqa: F401                 # PIL the physics' copy (the looks change nothing: test_beachvolleyball.py)
        looks = True
    except ImportError:
        looks = False
    t = mujoco.MjModel.from_xml_path(MT.MODEL)
    w = mujoco.MjModel.from_xml_string(W.scene_xml(plugin.S, plugin.WIND_POLES, looks=looks, n=RB.N))
    RB.contact_bits(w, RB.N)                     # as World.__init__ (a World's servo rewrites the damping afterwards)
    for f in ("timestep", "integrator", "cone", "jacobian", "solver", "iterations", "tolerance", "ls_iterations",
              "noslip_iterations", "impratio", "gravity", "wind", "density", "viscosity", "o_margin", "disableflags",
              "enableflags"):
        assert np.array_equal(getattr(t.opt, f), getattr(w.opt, f)), f

    def ids(m, obj, n):
        return {mujoco.mj_id2name(m, obj, i): i for i in range(n) if mujoco.mj_id2name(m, obj, i)}

    tb, wb = ids(t, mujoco.mjtObj.mjOBJ_BODY, t.nbody), ids(w, mujoco.mjtObj.mjOBJ_BODY, w.nbody)
    pelvis = wb["r0_pelvis"]
    robot = [n for n, i in wb.items() if w.body_rootid[i] == pelvis]
    assert sorted(robot) == sorted(n for n in tb if n != "world"), "the twin's bodies are the match robot 0's"
    for n in robot:
        a, b = tb[n], wb[n]
        for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat", "body_contype",
                  "body_conaffinity"):
            assert np.array_equal(getattr(t, f)[a], getattr(w, f)[b]), (n, f)
    tj, wj = ids(t, mujoco.mjtObj.mjOBJ_JOINT, t.njnt), ids(w, mujoco.mjtObj.mjOBJ_JOINT, w.njnt)
    assert all(n in wj for n in tj) and len(tj) == sum(1 for n in wj if n.startswith("r0_"))
    for n, a in tj.items():
        b = wj[n]
        assert np.array_equal(t.jnt_range[a], w.jnt_range[b]) and t.jnt_type[a] == w.jnt_type[b], n
        for f in ("dof_armature", "dof_damping", "dof_frictionloss"):
            assert getattr(t, f)[t.jnt_dofadr[a]] == getattr(w, f)[w.jnt_dofadr[b]], (n, f)
    ta, wa = ids(t, mujoco.mjtObj.mjOBJ_ACTUATOR, t.nu), ids(w, mujoco.mjtObj.mjOBJ_ACTUATOR, w.nu)
    assert ta.keys() == {n for n in wa if n.startswith("r0_")}
    for n, a in ta.items():
        for f in ("actuator_ctrlrange", "actuator_gear", "actuator_gainprm", "actuator_biasprm"):
            assert np.array_equal(getattr(t, f)[a], getattr(w, f)[wa[n]]), (n, f)
    ts, ws = ids(t, mujoco.mjtObj.mjOBJ_SITE, t.nsite), ids(w, mujoco.mjtObj.mjOBJ_SITE, w.nsite)
    for n, a in ts.items():
        assert np.array_equal(t.site_pos[a], w.site_pos[ws[n]]) and np.array_equal(t.site_quat[a], w.site_quat[ws[n]]), n
    geom_fields = ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_solref", "geom_solimp",
                   "geom_solmix", "geom_priority", "geom_contype", "geom_conaffinity", "geom_condim", "geom_margin",
                   "geom_gap")
    tg, wg = ids(t, mujoco.mjtObj.mjOBJ_GEOM, t.ngeom), ids(w, mujoco.mjtObj.mjOBJ_GEOM, w.ngeom)
    assert set(tg) <= set(wg)
    for n, a in tg.items():
        for f in geom_fields:
            assert np.array_equal(getattr(t, f)[a], getattr(w, f)[wg[n]]), (n, f)
    coll = lambda m, g: m.geom_contype[g] or m.geom_conaffinity[g]   # noqa: E731
    mine = [g for g in range(w.ngeom) if w.body_rootid[w.geom_bodyid[g]] == pelvis and coll(w, g)]
    twin = [g for g in range(t.ngeom) if t.geom_bodyid[g] != 0 and coll(t, g)]
    assert len(mine) == len(twin)                 # every collision geom of robot 0, in order (unnamed ones too;
                                                  # the visual ones are dropped: bodies/gpu/model.py)
    for a, b in zip(twin, mine):
        assert mujoco.mj_id2name(t, mujoco.mjtObj.mjOBJ_BODY, t.geom_bodyid[a]) == \
            mujoco.mj_id2name(w, mujoco.mjtObj.mjOBJ_BODY, w.geom_bodyid[b])
        for f in geom_fields:
            assert np.array_equal(getattr(t, f)[a], getattr(w, f)[b]), (a, f)
    tp = {mujoco.mj_id2name(t, mujoco.mjtObj.mjOBJ_PAIR, i): i for i in range(t.npair)}
    wp = {mujoco.mj_id2name(w, mujoco.mjtObj.mjOBJ_PAIR, i): i for i in range(w.npair)}
    assert set(tp) == {p for p in wp if p.startswith("r0_")}, "the robot's self-collision pairs"
    gname = lambda m, g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)   # noqa: E731
    for n, a in tp.items():
        b = wp[n]
        assert (gname(t, t.pair_geom1[a]), gname(t, t.pair_geom2[a])) == (gname(w, w.pair_geom1[b]),
                                                                          gname(w, w.pair_geom2[b])), n
        for f in ("pair_dim", "pair_solref", "pair_solreffriction", "pair_solimp", "pair_margin", "pair_gap",
                  "pair_friction"):
            assert np.array_equal(getattr(t, f)[a], getattr(w, f)[b]), (n, f)
    assert t.nexclude == w.nexclude == 0 and t.neq == w.neq == 0


def _match_against_chain(sensing):
    """CpuChain and the match's OpenArbiter (sensing: off, or the match's sensors on seed 0's stream 0) from a
    placement, the pelvis held: 80 control steps of one joints command as an Engineer seat sends it (80 rows of all
    29 targets, one step of 0.5 rad on some joints and one row past a range: saturated at the speed limits and the
    ranges; qd; feed-forward tau; kp / kd per joint, two kp above the stability bound: clipped). The largest joint
    difference."""
    import numpy as np
    import make_twin as MT
    from bodies.gpu import chain as CH
    m = mujoco.MjModel.from_xml_path(MT.MODEL)
    d, rig, arb = MT.rig_of(m, sensing="match" if sensing else None)
    c = CH.Chain.from_json(MT.CHAIN)
    if not sensing:
        c.sensing = None
    rq, rv = rig.fqadr, rig.fvadr
    pose, q0 = d.qpos[rq:rq + 7].copy(), d.qpos[arb.qadr].copy()
    cc = CH.CpuChain(m, c)
    cc.reset(q=q0, root_pose=pose, hold_root_s=100.0)
    cc.d.qpos[:], cc.d.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(m, cc.d)
    cc.row = q0.copy()
    if sensing:
        assert arb.sense is not None and arb.sense.samples == 0
        cc.rng = copy.deepcopy(arb.sense.rng)          # the same draws, in the same order (one per physics step)
    n, steps = c.n, 80
    rows = np.array([q0 + 0.03 * np.sin(2 * np.pi * 0.7 * (k + 1) * 0.01 + np.arange(n)) for k in range(steps)])
    rows[40:, [3, 9, 18, 25]] += 0.5                   # knees, elbows: past the speed limit in one step
    rows[60, 13] = c.hi[13] + 0.2                      # the waist roll past its range
    qd = 0.2 * np.cos(np.arange(n))
    tau = 0.5 * np.sin(np.arange(n))
    kp = c.kp * 1.5
    kp[[0, 15]] = c.kp_max[[0, 15]] * 2.0             # clipped at the stability bound
    kd = c.kd * 1.2
    assert arb.command(d, q=rows, qd=qd, tau=tau, kp=kp, kd=kd) is None
    for k in range(steps):
        arb.begin_step(d)
        for j in range(1, arb.substeps + 1):
            arb.apply(d, j)
            mujoco.mj_step(m, d)
            d.qpos[rq:rq + 7], d.qvel[rv:rv + 6] = pose, 0.0
        cc.step(rows[k], qd=qd, tau=tau, kp=kp, kd=kd)
        assert np.array_equal(cc.row, arb.q_b), k     # the same saturated targets
    assert cc.saturations > 0 and arb.saturation()
    return float(np.abs(d.qpos[arb.qadr] - cc.d.qpos[cc.qadr]).max())


def test_cpu_chain_is_the_arbiter():
    """CpuChain and the match's OpenArbiter (world.py OPEN_ARB, the Engineer seat's walkerless robot) step the twin
    model identically: the joint sensors off, and on (the chain's sensor model with the match's sensor stream)."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    assert _match_against_chain(sensing=False) == 0.0
    assert _match_against_chain(sensing=True) == 0.0


def test_toolkit_manifest():
    from skilleval import toolkit as tk
    assert not tk.problems(os.path.join(HERE, "seat", "toolkit.toml"), "beachvolleyball", "low")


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
    if rep.get("sensing") is not None:
        print(json.dumps({"sensing": rep["sensing"]}))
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
