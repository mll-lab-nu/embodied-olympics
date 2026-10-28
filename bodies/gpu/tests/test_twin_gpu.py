"""The GPU twin (bodies/gpu/twin.py) against the CPU chain on the match's MuJoCo: the kit's own parity test on a
library robot (the G1 with the paddle hand, waist and arms commanded, a 20 ms latency). Needs the kit's Python with a
GPU (skips otherwise) and a CPU Python with the match's MuJoCo (RO_MATCH_PYTHON, default python3) for the reference.

    RO_MATCH_PYTHON=python3 /opt/train/bin/python bodies/gpu/tests/test_twin_gpu.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def _gpu():
    try:
        import torch
        import mujoco_warp  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


def _g1_chain(td: Path):
    import mujoco
    from bodies import load_body
    from bodies.control.arbiter import Arbiter
    from bodies.gpu import chain as CH
    B = load_body("unitree_g1")
    xml = B.robot_only_xml(hand="paddle", fixed_base=False, self_collision=True)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    rig = B.rig(m, "", hand="paddle")
    arb = Arbiter(rig)
    rig.place(d, rig.rest)
    arb.reset(d)
    c = CH.from_arbiter(arb, groups=("waist", "arms"), delay_control_steps=2,
                        base_z=float(d.qpos[rig.fqadr + 2]))
    (td / "g1.xml").write_text(xml)
    c.to_json(td / "g1_chain.json")
    return td / "g1.xml", c


def test_parity_g1():
    if not _gpu():
        print("  (no CUDA GPU / no MuJoCo Warp: skipped)")
        return
    from bodies.gpu import _imports  # noqa: F401
    from bodies.gpu import parity as P
    with tempfile.TemporaryDirectory() as td:
        xml, c = _g1_chain(Path(td))
        rep = P.run(str(xml), c, cpu="chain", seconds=3.0)
    print(json.dumps({t: {k: v for k, v in r.items() if "strict" in k or "first" in k}
                      for t, r in rep["trials"].items()}))
    assert rep["failures"] == [], rep["failures"]


def test_throughput():
    if not _gpu():
        print("  (no CUDA GPU: skipped)")
        return
    from bodies.gpu import twin as T
    with tempfile.TemporaryDirectory() as td:
        xml, c = _g1_chain(Path(td))
        tw = T.GpuTwin(str(xml), c, num_envs=int(os.environ.get("KIT_ENVS", "1024")))
        r = T.throughput(tw, seconds=3.0)
    print(json.dumps(r))
    assert r["robot_steps_per_s"] > 1000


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
