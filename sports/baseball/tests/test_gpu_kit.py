"""baseball's adoption of the GPU training kit (docs/gpu_training_kit.md section 6): the seat's twin models and chains
are the match's (seat/make_twin.py), each twin's robot is the match world's robot of its slot body for body, the kit's
CPU chain steps the match's open-control arbiter bit for bit (the joint sensing on), the toolkit manifest's sha256
hold, and the GPU twins agree with the CPU chain on the match's MuJoCo within the kit's tolerances
(bodies/gpu/parity.py). Run: python3 tests/test_gpu_kit.py (the parity part needs the kit's Python with a GPU,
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
