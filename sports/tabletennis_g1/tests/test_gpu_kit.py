"""tabletennis_g1's adoption of the GPU training kit (docs/gpu_training_kit.md): the seat's twin model and chain are the
match's (seat/make_twin.py), the kit's CPU chain steps the open-control arbiter's joint rows bit for bit (the joint
sensors' noise off on both sides: the chain carries its statistics, its random stream is its own), the toolkit
manifests' sha256 hold (the sport's and the nowalker arm's), and the GPU twin agrees with the CPU chain on the match's
MuJoCo within the kit's tolerances (bodies/gpu/parity.py). Run: python3 tests/test_gpu_kit.py (the parity part needs
the kit's Python with a GPU, /opt/train/bin/python, and RO_MATCH_PYTHON = a Python with MuJoCo 3.3.7; it skips
otherwise)."""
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
    """seat/g1_tt_twin.xml and seat/g1_tt_chain.json = what seat/make_twin.py writes now (rerun it when the body,
    the arbiter or the mount change)."""
    if mujoco.__version__ != "3.3.7":
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    from bodies.gpu.chain import Chain
    assert open(MT.MODEL).read() == MT.model_xml()
    shipped = Chain.from_json(MT.CHAIN)
    assert shipped.same_as(MT.chain_of()) == []
    assert shipped.prefix == "" and sum(shipped.agent) == 29 and shipped.latency_physics_steps == 0
    assert shipped.sensing is not None                       # the match's joint sensors (#417)


def test_cpu_chain_is_the_arbiter():
    """Every group the player's, the pelvis held, the sensors' noise off on both sides: CpuChain and the match's
    OpenArbiter (sim/g1world.py Robot) step the twin model identically."""
    if mujoco.__version__ != "3.3.7":
        print("  (not the match's MuJoCo: skipped)")
        return
    import numpy as np
    import make_twin as MT
    from bodies.gpu import chain as CH
    m = mujoco.MjModel.from_xml_path(MT.MODEL)
    d, rig, arb = MT.rig_of(m, sensing=False)
    c = CH.from_arbiter(arb, groups=MT.GROUPS, delay_control_steps=0, base_z=MT.stand_z(m))
    assert c.sensing is None
    shipped = CH.Chain.from_json(MT.CHAIN)
    for f in ("kp", "kd", "lo", "hi", "tau_max", "rate_limit_rad_s"):
        assert np.array_equal(np.asarray(getattr(c, f)), np.asarray(getattr(shipped, f))), f
    rq, rv = rig.fqadr, rig.fvadr
    pose, q0 = d.qpos[rq:rq + 7].copy(), d.qpos[arb.qadr].copy()
    cc = CH.CpuChain(m, c)
    cc.reset(q=q0, root_pose=pose, hold_root_s=100.0)
    cc.d.qpos[:], cc.d.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(m, cc.d)
    cc.row = q0.copy()
    rows = np.array([q0 + 0.03 * np.sin(2 * np.pi * 0.7 * (k + 1) * 0.01 + np.arange(c.n)) for k in range(80)])
    for k in range(80):
        assert arb.command(d, q=rows[k:k + 1]) is None
        arb.begin_step(d)
        for j in range(1, arb.substeps + 1):
            arb.apply(d, j)
            mujoco.mj_step(m, d)
            d.qpos[rq:rq + 7], d.qvel[rv:rv + 6] = pose, 0.0
        cc.step(rows[k])
    assert float(np.abs(d.qpos[arb.qadr] - cc.d.qpos[cc.qadr]).max()) == 0.0


def test_toolkit_manifests():
    from skilleval import toolkit as tk
    assert not tk.problems(os.path.join(HERE, "seat", "toolkit.toml"), "tabletennis_g1", "low")
    arm = os.path.join(HERE, "variants", "nowalker", "toolkit.toml")
    if os.path.exists(arm):
        assert not tk.problems(arm, "tabletennis_g1", "low")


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
    import tempfile
    from bodies.gpu import parity as P
    from bodies.gpu.chain import Chain
    import make_twin as MT
    show = lambda rep: json.dumps({t: {k: v for k, v in r.items() if "strict" in k or "first" in k}  # noqa: E731
                                   for t, r in rep["trials"].items()})
    # the dynamics: the shipped chain without the joint sensors' noise (both sides would draw their own numbers from
    # the same distribution, torch's and numpy's generators: the noise is the same in law, not in value) -> strict
    c = Chain.from_json(MT.CHAIN)
    c.sensing = None
    with tempfile.TemporaryDirectory() as tmp:
        c.to_json(os.path.join(tmp, "chain.json"))
        rep = P.run(MT.MODEL, open(os.path.join(tmp, "chain.json")).read(), cpu="chain", seconds=4.0)
    print("no sensing", show(rep))
    assert rep["failures"] == [], rep["failures"]
    # the shipped chain (the sensors' noise on both sides, independent draws): reported, the held trial strict
    rep = P.run(MT.MODEL, open(MT.CHAIN).read(), cpu="chain", seconds=4.0)
    print("sensing", show(rep), rep["failures"])
    assert not [f for f in rep["failures"] if f.startswith("held")], rep["failures"]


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
