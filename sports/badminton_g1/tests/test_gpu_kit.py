"""badminton_g1's adoption of the GPU training kit (docs/gpu_training_kit.md): the seat's twin model and chain are
the match's (seat/make_twin.py), the kit's CPU chain steps the joint layer's rows (world.JointArbiter: all 29 joints,
nothing given, saturation included) bit for bit, the toolkit
manifest's sha256 hold, and the GPU twin agrees with the CPU chain on the match's MuJoCo within the kit's tolerances
(bodies/gpu/parity.py), and the twin's shuttle (seat/shuttle_gpu.py) agrees with the match world's shuttle
(seat/shuttle_parity.py: flights, and contacts of random swings with aimed shuttles). Run: python3 tests/test_gpu_kit.py (the parity part needs the kit's Python with a GPU,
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
    assert shipped.prefix == "r0_" and sum(shipped.agent) == 29 and shipped.latency_physics_steps == 0
    assert not any(shipped.gravity_comp) and shipped.physics_dt == 0.002


def test_cpu_chain_is_the_arbiter():
    """The joint layer's chain: CpuChain and the match's world.JointArbiter step the twin model identically, all 29
    joints, the pelvis free (the robot stands on a stiff hold and moves), rows that saturate at the speed limits
    included."""
    import numpy as np
    import make_twin as MT
    import robot as RB
    import world as W
    from bodies.gpu import chain as CH
    m = mujoco.MjModel.from_xml_path(MT.MODEL)
    d = mujoco.MjData(m)
    rig = RB.rig(m, W.PRE, [0.0, 0.0] + list(RB.READY), "none")
    arb = W.JointArbiter(rig)
    rig.place(d, rig.rest, pos=(0.0, 0.0, RB.STAND_Z), yaw=0.0)
    arb.reset(d)
    mujoco.mj_forward(m, d)
    c = CH.from_arbiter(arb, groups=("legs", "waist", "arms"))
    q0 = d.qpos[arb.qadr].copy()
    cc = CH.CpuChain(m, c)
    cc.reset(q=q0)
    cc.d.qpos[:], cc.d.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(m, cc.d)
    cc.row = q0.copy()
    kp, kd = arb.open_kp.copy(), arb.open_kd.copy()
    kp[:12], kd[:12] = 300.0, 6.0
    rows = np.array([q0 + 0.03 * np.sin(2 * np.pi * 0.7 * (k + 1) * 0.01 + np.arange(c.n)) for k in range(80)])
    rows[40, 15:] += 1.5                                   # a jump the speed limits saturate
    for k in range(80):
        assert arb.plan(d, ["legs", "waist", "arms"], rows[k:k + 1], kp=kp, kd=kd) is None
        arb.begin_step(d)
        for j in range(1, arb.substeps + 1):
            arb.apply(d, j)
            mujoco.mj_step(m, d)
        cc.step(rows[k], kp=kp, kd=kd)
    assert int(arb.sat_counts.sum()) > 0
    assert float(np.abs(d.qpos - cc.d.qpos).max()) == 0.0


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


def test_receive_example_numpy():
    """The receive example's observation and rows run with numpy alone (a match program's), in its stated sizes."""
    import numpy as np
    import receive_example as RE
    from bodies.gpu.chain import Chain
    import make_twin as MT
    ch = Chain.from_json(MT.CHAIN)
    rest = np.asarray(ch.rest_q, float)
    st = {"root_quat": np.array([[0.7071, 0.0, 0.0, 0.7071]]), "root_ang_vel": np.zeros((1, 3)),
          "root_pos": np.array([[0.3, -1.6, 0.79]]), "joint_pos": rest[None], "joint_vel": np.zeros((1, 29)),
          "rest": rest, "racket_pos": np.array([[0.4, -1.0, 1.4]]), "racket_vel": np.zeros((1, 3)),
          "shuttle_pos": np.array([[0.5, 1.0, 1.8]]), "shuttle_vel": np.array([[0.0, -5.0, 2.0]]),
          "mine": np.array([True]), "through": np.array([[0.4, -1.2, RE.CONTACT_Z]]), "t_through": np.array([0.8])}
    o = RE.obs_actor(st, np.zeros((1, len(RE.ACT_IDX))))
    assert o.shape == (1, RE.OBS_DIM), o.shape
    assert np.allclose(o[0, :3], [0.0, 0.0, -1.0], atol=1e-3)            # upright: gravity straight down
    assert np.allclose(o[0, 32:35], [0.2, 2.6, 1.01], atol=1e-3)           # the shuttle 2.6 m ahead, 0.2 m right
    r = RE.rows_of(np.ones((1, len(RE.ACT_IDX))), rest)
    assert r.shape == (1, 29) and np.allclose(r[0, :12], rest[:12])


def test_shuttle_flight():
    """shuttle_gpu.fly (float64, Warp; any device) is court.py's flight: the landing of legal serves and rally shots."""
    try:
        import torch
        import mujoco_warp  # noqa: F401
    except ImportError:
        print("  (not the kit's Python: skipped)")
        return
    import numpy as np
    import court as C
    import shuttle_gpu as SG
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    s = SG.ShotSampler(device=dev, seed=3).sample(64)
    f = SG.fly(s["p"], s["v"])
    assert bool((f["kind"] == SG.LAND).all())
    assert bool(SG.judge(f["kind"], f["end"], far=False).all())          # every sampled shot lands in your half
    for i in range(64):
        P, V, how = C.predict(s["p"][i].double().cpu().numpy(), s["v"][i].double().cpu().numpy())
        a, b = P[-2], P[-1]
        L = a + a[2] / (a[2] - b[2]) * (b - a)
        assert how == "floor" and np.abs(L[:2] - f["end"][i, :2].cpu().numpy()).max() < 1e-9


def test_shuttle_parity():
    """The twin's shuttle against the match world's, the same initial conditions (seat/shuttle_parity.py): needs the
    kit's Python with a GPU and RO_MATCH_PYTHON (MuJoCo 3.3.7); skips otherwise."""
    try:
        import torch
        import mujoco_warp  # noqa: F401
    except ImportError:
        print("  (not the kit's Python: skipped)")
        return
    if not torch.cuda.is_available():
        print("  (no GPU: skipped)")
        return
    import shuttle_parity as SP
    rep = SP.run(n=int(os.environ.get("SHUTTLE_PARITY_N", "512")), n_flight=512, seed=0,
                 procs=int(os.environ.get("SHUTTLE_PARITY_PROCS", "8")))
    print(json.dumps({"flight": rep["flight"]["land_mm"], "hit_agree": rep["contact"]["hit_agree"],
                      "v_out_ms": rep["contact"].get("v_out_ms")}))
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
