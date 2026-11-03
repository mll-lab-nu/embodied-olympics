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


def test_shuttle_shot_between_worlds():
    """A world's return becomes another world's incoming shuttle (shuttle_gpu: hit p_out / v_out / time, advance,
    mirror, launch(at_step)): world 0's G1 hits a shuttle; its shot, flown on to the next control step and mirrored,
    starts in world 1 (its robot far away) at that step; from then on the two shuttles are each other's mirror image
    step for step, to the floor."""
    try:
        import torch
        import mujoco_warp  # noqa: F401
    except ImportError:
        print("  (not the kit's Python: skipped)")
        return
    import shuttle_gpu as SG
    import make_twin as MT
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    tw = SG.ShuttleTwin(MT.MODEL, MT.CHAIN, num_envs=2, device=dev, graph=False)
    tw.reset(pos=torch.tensor([[0.3, -1.6, tw.base_z], [30.0, 30.0, tw.base_z]], device=tw.dev), yaw=SG.FACE)
    kp, kd = tw.kp0.clone(), tw.kd0.clone()
    kp[:12], kd[:12] = 300.0, 6.0
    rows = tw.rest.expand(2, -1)
    c, n = tw.racket()
    tw.launch([0], c[0] + 0.6 * n[0], -6.0 * n[0])                      # straight at world 0's racket face
    for _ in range(40):
        tw.step(rows, kp=kp, kd=kd)
        if bool(tw.hit_now[0]):
            break
    assert bool(tw.hit_now[0]), "world 0 did not hit"
    k = int(tw.k[1])                                                      # world 1 starts the shot at its step k
    steps = round((k * tw.c.control_dt - float(tw.hit["time"][0])) / SG.C.SHUTTLE_DT)
    p, v = SG.advance(tw.hit["p_out"][:1], tw.hit["v_out"][:1], steps)
    assert torch.allclose(p, tw.shuttle_pos[:1], atol=1e-6) and torch.allclose(v, tw.shuttle_vel[:1], atol=1e-6)
    tw.launch([1], SG.mirror(p), SG.mirror(v), at_step=k)
    worst = 0.0
    for _ in range(300):
        tw.step(rows, kp=kp, kd=kd)
        if not bool(tw.live.any()):
            break
        if bool(tw.live.all()):
            worst = max(worst, float((SG.mirror(tw.shuttle_pos[:1]) - tw.shuttle_pos[1:]).abs().max()))
    assert worst < 1e-6, worst
    assert int(tw.event[1]) == SG.LAND and int(tw.event[0]) == SG.LAND
    assert float((SG.mirror(tw.end_pos[:1]) - tw.end_pos[1:]).abs().max()) < 1e-5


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
    s = SG.ShotSampler(device=dev, seed=3).sample(64, serve_share=0.5)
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
