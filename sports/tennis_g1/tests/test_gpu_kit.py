"""tennis_g1-7 (B5: the release seat, nothing given + one GPU; from the GPU nothing-given tests of 10-30 / 11-01 on
tennis_g1-6 / core 0.5.7: no action latency, the joint sensors on).
tennis_g1's adoption of the GPU training kit (docs/gpu_training_kit.md), as badminton_g1's (#426): the seat's twin
model and chain are the match's (seat/make_twin.py), the kit's CPU chain steps the seat's joint interface (the match's
OpenArbiter, all 29 joints, nothing given, saturation included) bit for bit, the toolkit manifest's sha256 hold, and
the GPU twin agrees with the CPU chain on the match's MuJoCo within the kit's tolerances (bodies/gpu/parity.py).
Run: python3 tests/test_gpu_kit.py (the parity part needs the kit's Python with a GPU, /opt/train/bin/python, and
RO_MATCH_PYTHON = a Python with MuJoCo 3.3.7; it skips otherwise)."""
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
