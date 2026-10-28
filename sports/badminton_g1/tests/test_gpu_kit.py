"""badminton_g1's adoption of the GPU training kit (docs/gpu_training_kit.md): the seat's twin model and chain are
the match's (seat/make_twin.py), the kit's CPU chain steps the arbiter's waist and arm rows bit for bit, the toolkit
manifest's sha256 hold, and the GPU twin agrees with the CPU chain on the match's MuJoCo within the kit's tolerances
(bodies/gpu/parity.py). Run: python3 tests/test_gpu_kit.py (the parity part needs the kit's Python with a GPU,
/opt/train/bin/python, and RO_MATCH_PYTHON = a Python with MuJoCo 3.3.7; it skips otherwise)."""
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


def test_twin_files_are_the_match():
    if mujoco.__version__ != "3.3.7":
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    from bodies.gpu.chain import Chain
    assert open(MT.MODEL).read() == MT.model_xml()
    shipped = Chain.from_json(MT.CHAIN)
    assert shipped.same_as(MT.chain_of()) == []
    assert shipped.prefix == "r0_" and sum(shipped.agent) == 17 and shipped.latency_physics_steps == 20


def test_cpu_chain_is_the_arbiter():
    """Every group planned (the legs too, so that both sides drive the same joints), the pelvis held: CpuChain and
    the library's Arbiter step the twin model identically."""
    import numpy as np
    import make_twin as MT
    import robot as RB
    import world as W
    from bodies.control.arbiter import Arbiter
    from bodies.gpu import chain as CH
    m = mujoco.MjModel.from_xml_path(MT.MODEL)
    d = mujoco.MjData(m)
    rig = RB.B.rig(m, W.PRE, hand=RB.HAND, walker=W.WALKER, rest=[0.0, 0.0] + list(RB.READY))
    arb = Arbiter(rig)
    rig.place(d, rig.rest, pos=(0.0, 0.0, RB.STAND_Z), yaw=0.0)
    arb.reset(d)
    c = CH.from_arbiter(arb, groups=("legs", "waist", "arms"))
    rq, rv = rig.fqadr, rig.fvadr
    pose, q0 = d.qpos[rq:rq + 7].copy(), d.qpos[arb.qadr].copy()
    cc = CH.CpuChain(m, c)
    cc.reset(q=q0, root_pose=pose, hold_root_s=100.0)
    cc.d.qpos[:], cc.d.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(m, cc.d)
    cc.row = q0.copy()
    rows = np.array([q0 + 0.03 * np.sin(2 * np.pi * 0.7 * (k + 1) * 0.01 + np.arange(c.n)) for k in range(80)])
    assert arb.plan(d, ["legs", "waist", "arms"], rows) is None
    for k in range(80):
        arb.begin_step(d)
        for j in range(1, arb.substeps + 1):
            arb.apply(d, j)
            mujoco.mj_step(m, d)
            d.qpos[rq:rq + 7], d.qvel[rv:rv + 6] = pose, 0.0
        cc.step(rows[k])
    assert float(np.abs(d.qpos[arb.qadr] - cc.d.qpos[cc.qadr]).max()) == 0.0


def test_toolkit_manifest():
    from skilleval import toolkit as tk
    assert not tk.problems(os.path.join(HERE, "seat", "toolkit.toml"), "badminton_g1", "low")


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
