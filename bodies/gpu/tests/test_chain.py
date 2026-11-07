"""bodies/gpu/chain.py (CPU, MuJoCo C, numpy; no GPU): the chain read out of the robot library's controllers is the
match's, exactly. Run: python3 bodies/gpu/tests/test_chain.py (or pytest).

  * CpuChain executes a legged rig's arbiter rows bit for bit like bodies/control/arbiter.py (G1 with the racket of
    the library's hands, every group planned, the pelvis held; and the H1-2);
  * CpuChain executes a vendor entry bit for bit like bodies/vendor_body.py JointPD (where the library has it);
  * the chain's JSON round trip; the seat's copy is checked against the library with Chain.same_as;
  * the torch port of servo.Actuators (twin.motor_output) agrees with the library (when torch is installed);
  * tools/generate.py's train_kit declaration.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402

from bodies.gpu import chain as CH  # noqa: E402


def _arbiter(body="unitree_g1", walker="unitree"):
    from bodies import load_body
    from bodies.control.arbiter import Arbiter
    B = load_body(body)
    m = mujoco.MjModel.from_xml_string(B.robot_only_xml(hand=None, fixed_base=False, self_collision=True)
                                       if body == "unitree_g1" else B.robot_only_xml(fixed_base=False))
    d = mujoco.MjData(m)
    kw = {"walker": walker} if body == "unitree_g1" else {}
    rig = B.rig(m, "", hand=None, **kw)
    arb = Arbiter(rig)
    rig.place(d, rig.rest)
    arb.reset(d)
    return m, d, rig, arb


def _arbiter_vs_chain(body):
    m, d, rig, arb = _arbiter(body)
    c = CH.from_arbiter(arb, groups=("legs", "waist", "arms"))
    rq, rv = rig.fqadr, rig.fvadr
    pose = d.qpos[rq:rq + 7].copy()
    q0 = d.qpos[arb.qadr].copy()
    cc = CH.CpuChain(m, c)
    cc.reset(q=q0, root_pose=pose, hold_root_s=100.0)
    cc.d.qpos[:] = d.qpos
    cc.d.qvel[:] = d.qvel
    mujoco.mj_forward(m, cc.d)
    cc.row = q0.copy()
    K = 100
    i = np.arange(c.n)
    rows = np.array([q0 + 0.05 * np.sin(2 * np.pi * 0.7 * (k + 1) * c.control_dt + i) for k in range(K)])
    assert arb.plan(d, ["legs", "waist", "arms"], rows) is None
    worst = 0.0
    for k in range(K):
        arb.begin_step(d)
        for j in range(1, arb.substeps + 1):
            arb.apply(d, j)
            mujoco.mj_step(m, d)
            d.qpos[rq:rq + 7] = pose
            d.qvel[rv:rv + 6] = 0.0
        cc.step(rows[k])
        worst = max(worst, float(np.abs(d.qpos[arb.qadr] - cc.d.qpos[cc.qadr]).max()))
    return c, worst


def test_arbiter_chain_is_the_arbiters_g1():
    c, worst = _arbiter_vs_chain("unitree_g1")
    assert worst == 0.0, worst
    assert c.rate_limit_rad_s is not None and c.envelope is not None and c.substeps == 10


def test_arbiter_chain_is_the_arbiters_h1():
    c, worst = _arbiter_vs_chain("unitree_h1")
    assert worst == 0.0, worst


def test_vendor_chain_is_joint_pd():
    try:
        from bodies import vendor_body as VB
    except ImportError:
        print("  (no bodies/vendor_body.py on this branch: skipped)")
        return
    for name in ("booster_t1_23dof", "booster_t2"):
        here = ROOT / "bodies" / name
        if not here.is_dir():
            continue
        B = VB.load(here)
        m = mujoco.MjModel.from_xml_string(B.robot_only_xml())
        pd = B.pd(m, "", B.physics_dt)
        c = CH.from_joint_pd(pd, m, B.joint_names, body=B)
        d = mujoco.MjData(m)
        root = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
        rq = int(m.jnt_qposadr[root])
        jq = np.array([m.jnt_qposadr[m.joint(j).id] for j in B.joint_names])
        d.qpos[rq + 2] = c.base_z
        d.qpos[jq] = c.rest_q
        pd.reset(c.rest_q)
        cc = CH.CpuChain(m, c)
        cc.reset()
        worst = 0.0
        for k in range(100):
            row = np.clip(c.rest_q + 0.1 * np.sin(0.1 * k + np.arange(c.n)), c.lo, c.hi)
            for _ in range(c.substeps):
                pd.write(d, row)
                mujoco.mj_step(m, d)
            cc.step(row)
            worst = max(worst, float(np.abs(d.qpos - cc.d.qpos).max()))
        assert worst == 0.0, (name, worst)


def test_json_round_trip():
    m, d, rig, arb = _arbiter("unitree_g1")
    c = CH.from_arbiter(arb, groups=("waist", "arms"), delay_control_steps=2)
    c2 = CH.Chain.from_json(c.to_json())
    assert c2.same_as(c) == []
    assert c2.latency_physics_steps == 20 and sum(c2.agent) == 17 and sum(c2.gravity_comp) == 0
    c3 = CH.Chain.from_json(c.to_json())
    c3.kp = c3.kp * 1.01
    assert "kp" in c3.same_as(c)


def test_rate_limit_saturates():
    m, d, rig, arb = _arbiter("unitree_g1")
    c = CH.from_arbiter(arb, groups=("waist", "arms"))
    cc = CH.CpuChain(m, c)
    cc.reset(hold_root_s=10.0)
    far = c.rest_q + np.where(c.agent, 3.0, 0.0)
    st = cc.step(far)
    step = c.rate_limit_rad_s * c.control_dt
    ag = np.asarray(c.agent)
    assert np.all(np.abs(st["row"] - c.rest_q)[ag] <= step[ag] + 1e-12) and cc.saturations == 1


def test_motor_output_matches_servo():
    try:
        import torch
    except ImportError:
        print("  (no torch: skipped)")
        return
    from bodies import servo as SV
    from bodies.gpu.twin import motor_output
    m, d, rig, arb = _arbiter("unitree_g1")
    act = arb.act
    rng = np.random.default_rng(0)
    for _ in range(20):
        qd = rng.normal(0, 25, act.aid.shape[0])
        tau = rng.normal(0, 80, act.aid.shape[0])
        d.qvel[act.vadr] = qd
        act.write(d, tau)
        want = d.ctrl[act.aid].copy()
        env = tuple(torch.tensor(e, dtype=torch.float64) for e in act.env)
        got = motor_output(torch.tensor(tau), torch.tensor(qd), torch.tensor(act.tau_max), env).numpy()
        assert np.allclose(want, got, atol=1e-9), np.abs(want - got).max()
    del SV


def test_self_contained_model_same_physics():
    """bodies/gpu/model.py: mesh files inlined and visual meshes dropped, the same physics (G1 with the paddle)."""
    from bodies import load_body
    from bodies.gpu import model as TM
    xml = load_body("unitree_g1").robot_only_xml(hand="paddle", fixed_base=False, self_collision=True)
    out = TM.self_contained(xml)
    assert "file=" not in out.split("<worldbody")[0] and TM.same_physics(xml, out, steps=300) == []


def test_generate_train_kit_declaration():
    sys.path.insert(0, str(ROOT / "tools"))
    import generate as G
    from framework.task import instruction as I
    d = {"seat": {"low": {"train_kit": {"twins": [{"name": "the robot", "model": "/opt/robot/x.xml",
                                                     "chain": "/opt/robot/x_chain.json"}], "notes": ["extra"]}}}}
    k = G.train_kit(d, {"action_level": "low"})
    assert k["twins"][0]["chain"].endswith("_chain.json") and k["notes"] == ["extra"]
    assert G.train_kit(d, {"action_level": "high"}) is None
    bare = G.train_kit({"seat": {"low": {"train_kit": True}}}, {"action_level": "low"})
    assert bare == {"twins": [], "world": [], "notes": []}                    # world: the match-world twin (11-03)
    old = {"seat": {"low": {"train_kit": {"read_first": ["old"]}}}}          # the old name of `notes`
    assert G.train_kit(old, {"action_level": "low"})["notes"] == ["old"]
    kf = G.kit_facts(d, {"action_level": "low"})
    assert kf["python"] == "/opt/train/bin/python" and kf["tolerances"]["held"]["joint_rad"] > 0
    # chapter 5's kit bullets (framework/task/instruction.py kit_lines): every number from the kit's facts
    cpu, gpu = I.kit_lines(kf, 0, True), I.kit_lines(kf, 1, False)
    assert any("torch._dynamo" in x for x in cpu) and any("Without a GPU" in x for x in cpu)
    assert not any("Without a GPU" in x for x in gpu) and cpu[-1] == "- extra"
    assert any(f"PyTorch {kf['versions']['torch']}" in x for x in cpu)
    assert any("`GpuTwin(\"/opt/robot/x.xml\", \"/opt/robot/x_chain.json\", num_envs=4096)`" in x for x in cpu)
    assert any(f"within {kf['tolerances']['held']['joint_rad']:g} rad" in x for x in cpu)
    assert any(kf["readme"] in x for x in cpu) and all(x.startswith("- ") for x in cpu)
    assert G.kit_image().startswith("ghcr.io/mll-lab-nu/eai-train-kit:")



def test_parity_strict_windows():
    """bodies/gpu/parity.py (numpy only): the strict trials run without joint sensing (the two sides' noise samples
    differ); a landing is a robot-floor pair back after a gap; the strict window ends at the first landing (open,
    closed) or self-contact (held, closed)."""
    from bodies.gpu import parity as P
    chain = CH.Chain(body="x", revision="0", joints=["j"], actuators=["a"], control_dt=0.01, physics_dt=0.001,
                     latency_physics_steps=0, lo=[-1.0], hi=[1.0], kp=[1.0], kd=[0.1], tau_max=[1.0], rest_q=[0.0],
                     sensing={"quantum": [0.0], "q_std": [1e-4], "q_std_v": [0.0], "qd_std": [0.05]})
    assert P.strict_chain(chain).sensing is None and chain.sensing is not None
    a, b = (1, 0), (2, 0)
    pairs = [{a, b}] * 5 + [{a}] * 3 + [{a, b}] + [{a, b}] * 2
    assert P.landings(pairs, 2) == [False] * 8 + [True, False, False]
    assert P.landings([{a}, {a}, set(), {a}], 2) == [False] * 4          # back after one step: no landing
    assert P.landings([None] * 4, 1) == [False] * 4                       # a CPU simulator without a model
    J = [[0.0]] * 10
    cpu = {t: {"joint_pos": J, "root_pos": [[0.0, 0.0, 0.0]] * 10, "self_contact": [False] * 10,
               "landing": [False] * 10} for t in P.TRIALS}
    cpu["open"]["landing"] = [False] * 6 + [True] + [False] * 3
    cpu["open"]["self_contact"] = [True] * 10                             # the open trial ignores self-contact
    cpu["closed"]["self_contact"] = [False] * 3 + [True] * 7
    cpu["closed"]["landing"] = [False] * 5 + [True] * 5
    gpu = {t: {"joint_pos": J, "root_pos": [[0.0, 0.0, 0.0]] * 10} for t in P.TRIALS}
    rep = P.compare(cpu, gpu, chain, 0.1)
    assert rep["trials"]["open"]["strict_until_s"] == 0.06 and rep["trials"]["open"]["first_landing_s"] == 0.07
    assert rep["trials"]["closed"]["strict_until_s"] == 0.03 and rep["trials"]["held"]["strict_until_s"] == 0.1
    rep["sensing"] = {"q_std_ratio": [0.95, 1.2], "qd_std_ratio": [1.0, 1.0]}
    assert [f for f in P.check(rep) if f.startswith("sensing")]


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "disable")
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
