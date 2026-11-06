"""javelin's adoption of the GPU training kit (docs/gpu_training_kit.md section 6): the seat's twin model and chain are
the match's (seat/make_twin.py), the twin's robot is the match world's robot body for body, the kit's CPU chain steps
the match's arbiter plan bit for bit, the toolkit manifest's sha256 hold, and the GPU twin agrees with the CPU chain
on the match's MuJoCo within the kit's tolerances (bodies/gpu/parity.py). The twin with the javelin (seat/throw_gpu.py
ThrowTwin): its model and numbers are the match's, its trial's events in a few set cases, and its parity with the
match world (seat/throw_parity.py: flights, and whole trials of the event's techniques). Run: python3
tests/test_gpu_kit.py (the GPU parts need the kit's Python with a GPU, /opt/train/bin/python, and RO_MATCH_PYTHON = a
Python with MuJoCo 3.3.7; they skip otherwise)."""
from __future__ import annotations

import json
import math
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
    (rerun it when the body, the arbiter, the ready stand or the match's mount change)."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    from bodies.gpu.chain import Chain
    assert open(MT.MODEL).read() == MT.model_xml()
    shipped = Chain.from_json(MT.CHAIN)
    assert shipped.same_as(MT.chain_of()) == []
    assert shipped.prefix == "" and sum(shipped.agent) == 29 and shipped.latency_physics_steps == 0
    assert shipped.control_dt == 0.01 and shipped.physics_dt == 0.001


def test_twin_robot_is_the_match_robot():
    """The twin's robot and the match world's robot (kit.throwing.world.world_xml) have the same bodies, joints, motors
    and collision geoms, number for number: only the javelin, its grip and the venue are left out."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import numpy as np
    import make_twin as MT
    from kit.throwing import world as W
    t = mujoco.MjModel.from_xml_path(MT.MODEL)
    w = mujoco.MjModel.from_xml_string(W.world_xml(MT.event()))   # as compiled (a World's servo rewrites the damping)
    assert t.opt.timestep == w.opt.timestep and t.opt.integrator == w.opt.integrator and t.opt.cone == w.opt.cone

    def ids(m, obj, n):
        return {mujoco.mj_id2name(m, obj, i): i for i in range(n) if mujoco.mj_id2name(m, obj, i)}

    tb, wb = ids(t, mujoco.mjtObj.mjOBJ_BODY, t.nbody), ids(w, mujoco.mjtObj.mjOBJ_BODY, w.nbody)
    pelvis = wb["pelvis"]
    robot = [n for n, i in wb.items() if w.body_rootid[i] == pelvis]
    assert sorted(robot) == sorted(n for n in tb if n != "world"), "the twin's bodies are the match robot's"
    for n in robot:
        a, b = tb[n], wb[n]
        for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat"):
            assert np.array_equal(getattr(t, f)[a], getattr(w, f)[b]), (n, f)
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
    tg = ids(t, mujoco.mjtObj.mjOBJ_GEOM, t.ngeom)
    wg = ids(w, mujoco.mjtObj.mjOBJ_GEOM, w.ngeom)
    for n, a in tg.items():
        b = wg[n]
        if n == "ground":
            assert np.array_equal(t.geom_friction[a], w.geom_friction[b]) and t.geom_conaffinity[a] == w.geom_conaffinity[b]
            continue
        for f in ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_solref", "geom_solimp",
                  "geom_contype", "geom_conaffinity", "geom_condim", "geom_margin", "geom_gap"):
            assert np.array_equal(getattr(t, f)[a], getattr(w, f)[b]), (n, f)
    tp = {mujoco.mj_id2name(t, mujoco.mjtObj.mjOBJ_PAIR, i) for i in range(t.npair)}
    wp = {mujoco.mj_id2name(w, mujoco.mjtObj.mjOBJ_PAIR, i) for i in range(w.npair)}
    assert tp == {p for p in wp if not p.startswith(W.HELD)}, "the robot's self-collision pairs"


def test_cpu_chain_is_the_arbiter():
    """Every group planned at the match's plan gains (the ready stand's, as World.set_plan passes them), the pelvis
    held: CpuChain and the library's Arbiter (the match's controller, kit.throwing.world.World) step the twin model
    identically."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import numpy as np
    import make_twin as MT
    from bodies.gpu import chain as CH
    from kit.throwing import world as W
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
    rows = np.array([q0 + 0.03 * np.sin(2 * np.pi * 0.7 * (k + 1) * 0.01 + np.arange(c.n)) for k in range(80)])
    assert arb.plan(d, list(W.GROUPS), rows, kp=W.READY_GAINS[0], kd=W.READY_GAINS[1]) is None
    for k in range(80):
        arb.begin_step(d)
        for j in range(1, arb.substeps + 1):
            arb.apply(d, j)
            mujoco.mj_step(m, d)
            d.qpos[rq:rq + 7], d.qvel[rv:rv + 6] = pose, 0.0
        cc.step(rows[k])
    assert float(np.abs(d.qpos[arb.qadr] - cc.d.qpos[cc.qadr]).max()) == 0.0


def test_javelin_twin_files_are_the_match():
    """seat/g1_javelin_twin.xml and seat/javelin_world.json = what seat/make_twin.py writes from the match now (the
    model: kit.throwing.world.world_xml without what only shows, the same physics; the numbers: the plugin's event and
    kit.throwing.world's constants)."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    assert open(MT.TWIN).read() == MT.javelin_xml()
    assert open(MT.WORLD).read() == MT.world_json()
    m = mujoco.MjModel.from_xml_path(MT.TWIN)
    assert (m.njnt, m.nu, m.neq) == (31, 29, 1) and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_EQUALITY, 0) == "grip"


def _kit_gpu() -> bool:
    try:
        import torch
        import mujoco_warp  # noqa: F401
    except ImportError:
        print("  (not the kit's Python: skipped)")
        return False
    if not torch.cuda.is_available():
        print("  (no GPU: skipped)")
        return False
    return True


def test_throw_twin_events():
    """ThrowTwin in set cases: the javelin held at the hand after stance(); a robot standing on the arc steps out at
    once; a robot that lets go while standing drops the javelin at its feet (short of the arc, a landing and the end
    settle_s later); a robot that never lets go stands until the trial's cap (here only checked to stand and hold)."""
    if not _kit_gpu():
        return
    import torch
    import throw_gpu as TG
    tw = TG.ThrowTwin(os.path.join(HERE, "seat", "g1_javelin_twin.xml"), os.path.join(HERE, "seat", "g1_chain.json"),
                      num_envs=3)
    tw.stance(None, x=torch.tensor([-12.0, 0.2, -12.0]), y=0.0, facing=0.0)
    st = tw.state()
    hand = tw.xpos[:, tw.hand].float() + tw.xmat[:, tw.hand].float() @ tw.grip_pos
    assert float((st["implement_pos"] - hand).norm(dim=-1).max()) < 1e-5 and bool(st["holding"].all())
    tw.let_go([0], release_s=0.3)
    rows = tw.ready_row.expand(3, -1)
    released = landed = False
    for _ in range(250):
        st = tw.step(rows)
        released |= bool(tw.released_now[0])
        landed |= bool(tw.landed_now[0])
    r = [TG.RESULTS[int(x)] for x in tw.result]
    # sport.judge checks the style before the landing: a release from the ready pose is the first style foul.
    assert released and landed and bool(tw.ended[0]) and r[0] in TG.FOULS[TG.FOULS.index("not_over_shoulder"):], r
    c = tw.world["venue"]["centre"]
    assert bool(tw.flight["landed"][0]) and math.dist(tw.flight["pos"][0, :2].tolist(), c) < tw.world["venue"]["radius"]
    assert abs(float(tw.release["t"][0]) - 0.3) < 1e-6 and float(tw.release["speed"][0]) < 0.5
    assert r[1] == "stepped_out" and float(tw.overstep[1]) >= 0 and int(tw.ctl[1]) == 1
    assert r[2] == "live" and not bool(tw.fall[2]) and bool(st["holding"][2])
    assert float(st["root_pos"][2, 2]) > 0.7


def test_throw_twin_defaults_are_the_match():
    """C4 (11-03): the twin's defaults build the official trial. ThrowTwin with no world loads the numbers beside the
    model (seat/javelin_world.json = the match's: test_javelin_twin_files_are_the_match), one robot holding the match's
    javelin per world (the match's athletes never touch: each throws alone on the runway); Conditions with no
    arguments draws the match's winds (speed up to wind_max_m_s, any direction) and gripper timing errors (normal with
    jitter_s, clipped at jitter_clip_sigma)."""
    if not _kit_gpu():
        return
    import throw_gpu as TG
    seat = os.path.join(HERE, "seat")
    w = json.load(open(os.path.join(seat, "javelin_world.json")))
    tw = TG.ThrowTwin(os.path.join(seat, "g1_javelin_twin.xml"), os.path.join(seat, "g1_chain.json"), num_envs=2)
    assert tw.world == w and tw.m.neq == 1
    s = TG.Conditions(device="cpu", seed=0).sample(20000)
    v, j = s["wind"].norm(dim=-1), s["jitter_s"]
    assert w["wind_max_m_s"] * 0.99 < float(v.max()) <= w["wind_max_m_s"] + 1e-9
    assert abs(float(v.mean()) - w["wind_max_m_s"] / 2) < 0.05 * w["wind_max_m_s"]
    assert float(j.abs().max()) <= w["jitter_clip_sigma"] * w["jitter_s"] + 1e-12
    assert abs(float(j.std()) - w["jitter_s"]) < 0.05 * w["jitter_s"]


def test_throw_parity():
    """The twin's javelin against the match world's, the same initial conditions (seat/throw_parity.py): needs the kit's
    Python with a GPU and RO_MATCH_PYTHON (MuJoCo 3.3.7); skips otherwise."""
    if not _kit_gpu():
        return
    import throw_parity as TP
    rep = TP.run(n=int(os.environ.get("THROW_PARITY_N", "128")), flights=512, seed=0,
                 procs=int(os.environ.get("THROW_PARITY_PROCS", "8")))
    print(json.dumps({"flight_pos_mm_max": rep["flight"]["pos_mm_max"], "result_agree": rep["trial"]["result_agree"],
                      "mark_m_median": rep["trial"]["mark_m_median"]}))
    assert rep["failures"] == [], rep["failures"]


def test_toolkit_manifest():
    from skilleval import toolkit as tk
    assert not tk.problems(os.path.join(HERE, "seat", "toolkit.toml"), "javelin", "low")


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
