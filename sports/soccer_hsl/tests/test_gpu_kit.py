"""soccer_hsl's adoption of the GPU training kit (docs/gpu_training_kit.md): the seat's chains are the match's, and the
GPU twin (seat/lib/robot_sim_gpu.py on bodies/gpu/twin.py) agrees with robot_sim (the match's MuJoCo 3.3.7) within
the kit's tolerances (bodies/gpu/parity.py). Run: python3 tests/test_gpu_kit.py (the parity part needs the kit's
Python with a GPU: /opt/train/bin/python, RO_MATCH_PYTHON = a Python with MuJoCo 3.3.7; it skips otherwise)."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, ROOT, os.path.join(HERE, "seat"), os.path.join(HERE, "seat", "lib")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402

BODIES = ("booster_t1_23dof", "booster_t2")


def test_seat_chains_are_the_match_chains():
    """seat/<body>_chain.json = the chain bodies/vendor_body.py JointPD gives on the seat's robot-only model (rerun
    seat/make_robot_only.py when a body, the PD or the motors change)."""
    import make_robot_only as MRO
    from bodies.gpu.chain import Chain
    for b in BODIES:
        if mujoco.__version__ != "3.3.7":
            print("  (not the match's MuJoCo: skipped)")
            return
        shipped = Chain.from_json(MRO.chain_path(b))
        assert shipped.same_as(MRO.chain_of(b)) == [], (b, shipped.same_as(MRO.chain_of(b)))
        assert shipped.latency_physics_steps * shipped.physics_dt == 0.02 and shipped.rate_limit_rad_s is None


def test_cpu_chain_is_robot_sim():
    """The kit's CPU copy of the chain (bodies/gpu/chain.py CpuChain) steps bit for bit like robot_sim."""
    import numpy as np
    import robot_sim
    from bodies.gpu.chain import Chain, CpuChain
    import make_robot_only as MRO
    for b in BODIES:
        s = robot_sim.RobotSim(b)
        c = Chain.from_json(MRO.chain_path(b))
        cc = CpuChain(s.m, c)
        st = s.reset(hold_s=1.0)
        cc.reset(hold_root_s=1.0)
        rest = np.array(st["joint_pos"])
        for k in range(75):
            r = rest + 0.3 * np.sin(0.1 * k + np.arange(len(rest)))
            s.step(r)
            cc.step(r)
        assert float(np.abs(s.d.qpos - cc.d.qpos).max()) == 0.0, b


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
    import robot_sim_gpu as RG
    for b in BODIES:
        rep = RG.fidelity(b, seconds=4.0)
        print(json.dumps({"body": b, **{t: {k: v for k, v in r.items() if "strict" in k or "first" in k}
                                          for t, r in rep["trials"].items()}}))
        assert rep["failures"] == [], (b, rep["failures"])
        bt = RG.RobotBatch(b, num_envs=64)
        st = bt.step(bt.twin.row)
        assert st["joint_pos"].shape == (64, len(bt.joints)) and not bool(st["fallen"].any())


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
