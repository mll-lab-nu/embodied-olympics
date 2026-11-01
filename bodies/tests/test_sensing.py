"""Joint sensing (bodies/sensing.py, body.toml [sensing]) and the real low-level interfaces' gains (issue #416, #417).

  python bodies/tests/test_sensing.py

  model         the quantum is 2 pi / 2^bits / ratio; the velocity noise has the declared std; a joint override applies
  determinism   the same seed and stream give the same samples; another stream differs; the draws do not depend on the
                state (parity: two robots in different states with the same seed / stream see the same noise)
  arbiter       OpenArbiter with capped gains measures by default; the PD and observe() see the same sample; observe()
                draws nothing; sensing off is bit-identical to the exact state; two runs with one seed are identical
  jointpd       the vendor entries' JointPD: sensing on / off, the agent's gains (negative refused, above the
                simulator's stability bound clipped), feed-forward only with the "gains+torque" interface
  lowlevel      no body declares gain caps (#417 option 4'); a "gains+torque" body declares the stability bound
                ([lowlevel.stability], bodies/tests/test_gain_bounds.py)
"""
from __future__ import annotations

import math
import sys
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bodies import realism as RL  # noqa: E402
from bodies import sensing as SN  # noqa: E402

LEGGED = ["unitree_g1", "unitree_h1", "booster_t1_23dof", "booster_t2"]


def decl(name):
    return tomllib.loads((ROOT / "bodies" / name / "body.toml").read_text())


def test_model_numbers():
    D = {"body": {"name": "x"}, "sensing": {"encoder_bits": 14, "encoder_ratio": 2.0, "qd_noise_std_rad_s": 0.1,
                                            "joint": {"b": {"encoder_bits": 10, "encoder_ratio": 1.0}}}}
    P = SN.params(D, ["a", "b"])
    assert math.isclose(P["quantum"][0], 2 * math.pi / 2 ** 14 / 2.0)
    assert math.isclose(P["quantum"][1], 2 * math.pi / 2 ** 10)
    s = SN.JointSensing(D, ["a", "b"], seed=3)
    q = np.array([0.123456789, -1.0])
    qm, _ = s.measure(q, np.zeros(2))
    assert np.all(np.abs(qm - q) <= P["quantum"] / 2 + 1e-15)
    assert np.allclose(qm / P["quantum"], np.round(qm / P["quantum"]))
    z = np.array([s.measure(q, np.zeros(2))[1] for _ in range(20000)])
    assert abs(z.std() - 0.1) < 0.005 and abs(z.mean()) < 0.005


def test_determinism_and_parity():
    D = decl("unitree_g1")
    keys = ["hip_pitch", "knee", "elbow", "wrist_yaw"]
    a, b, c = (SN.JointSensing(D, keys, 7, st) for st in (0, 0, 1))
    qa, qb = np.array([0.1, 0.5, -0.3, 0.2]), np.array([-0.4, 1.2, 0.9, -0.7])   # different states
    for _ in range(50):
        ma, mb, mc = a.measure(qa, qa), b.measure(qb, qb), c.measure(qa, qa)
        assert np.allclose(ma[1] - qa, mb[1] - qb, rtol=0, atol=1e-12)            # the same noise (parity)
    assert not np.array_equal(ma[1], mc[1])
    a.reset()
    a2 = SN.JointSensing(D, keys, 7, 0)
    assert np.array_equal(a.measure(qa, qa)[1], a2.measure(qa, qa)[1])


def test_every_legged_body_declares_sensing_and_lowlevel():
    for name in LEGGED:
        D = decl(name)
        assert not RL.problems(D), (name, RL.problems(D))
        LL = D.get("lowlevel") or {}
        assert LL.get("interface") in RL.INTERFACES, name
        assert "kp_max" not in LL and "kd_max" not in LL, name
        if LL["interface"] == "gains+torque":
            assert "inertia_kg_m2" in LL["stability"], name
            assert {"stability", "interface"} <= set(LL.get("source") or {}), name


def _g1(gains="capped", feedforward=True, sensing="auto"):
    import mujoco
    import xml.etree.ElementTree as ET
    from bodies import load_body
    from bodies.conformance import WORLD
    from bodies.control.opencontrol import OpenArbiter
    B = load_body("unitree_g1")
    root = ET.fromstring(WORLD)
    B.mount(root, "", (0.0, 0.0, 0.0), 0.0)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    rig = B.rig(m, "")
    rig.place(d, rig.rest)
    mujoco.mj_forward(m, d)
    arb = OpenArbiter(rig, gains=gains, feedforward=feedforward, sensing=sensing)
    arb.reset(d)
    return mujoco, m, d, arb


def _run(mujoco, m, d, arb, steps=60):
    obs = []
    for k in range(steps):
        if k == 5:
            q = arb.rest.copy()
            assert arb.command(d, q=q[12:], kp=30.0, kd=1.0) is None
        arb.begin_step(d)
        for j in range(1, arb.substeps + 1):
            arb.apply(d, j)
            mujoco.mj_step(m, d)
        o = arb.observe(d)
        obs.append(np.r_[o["q"], o["qd"]])
    return np.array(obs)


def test_arbiter_sensing():
    mujoco, m, d, arb = _g1()
    assert arb.sense is not None                       # capped gains: sensing on by default
    o = _run(mujoco, m, d, arb, 3)
    n0 = arb.sense.samples
    o1, o2 = arb.observe(d), arb.observe(d)
    assert arb.sense.samples == n0                     # observe() draws nothing
    assert np.array_equal(o1["q"], arb.sense.last[0]) and np.array_equal(o1["qd"], o2["qd"])
    exact = d.qvel[arb.vadr]
    assert not np.array_equal(o1["qd"], exact)         # the reading differs from the exact state
    assert np.max(np.abs(o1["q"] - d.qpos[arb.qadr])) < 2e-2       # 1 ms old + noise
    a = _run(*_g1(sensing=11)[:4])
    b = _run(*_g1(sensing=11)[:4])
    assert np.array_equal(a, b)                        # deterministic per seed
    c = _run(*_g1(sensing=12)[:4])
    assert not np.array_equal(a, c)
    mujoco, m, d, arb = _g1(sensing=None)
    assert arb.sense is None
    o = _run(mujoco, m, d, arb, 3)[-1]
    assert np.array_equal(o, np.r_[d.qpos[arb.qadr], d.qvel[arb.vadr]])
    mujoco, m, d, arb = _g1(gains="fixed", feedforward=False)
    assert arb.sense is None                           # fixed gains: off unless the sport passes a seed
    assert "stability" in arb.spec()["pd"]["bound"] and arb.spec()["pd"]["default_source"].startswith("S")


def test_jointpd():
    import mujoco
    from bodies import vendor_body as VB
    for name in ("booster_t1_23dof", "booster_t2"):
        B = VB.load(ROOT / "bodies" / name)
        m = mujoco.MjModel.from_xml_string(B.robot_only_xml(fixed_base=True))
        d = mujoco.MjData(m)
        d.qpos[:] = B.rest_qpos(m)
        caps = B.gain_bounds()
        iface = B.decl["lowlevel"]["interface"]
        runs = []
        for sens in (None, (5, 0), (5, 0)):
            mujoco.mj_resetData(m, d)
            d.qpos[:] = B.rest_qpos(m)
            mujoco.mj_forward(m, d)
            pd = B.pd(m, sensing=sens, gains="capped" if caps is not None else "fixed",
                      feedforward=iface == "gains+torque")
            pd.reset(d.qpos[pd.qadr])
            q0 = d.qpos[pd.qadr].copy()
            for _ in range(40):
                kp = None if caps is None else 0.25 * caps[0]
                kd = None if caps is None else 0.25 * caps[0] * float(pd.act.dt)   # kd: no bound (implicit damping)
                pd.write(d, q0, kp=kp, kd=kd)
                mujoco.mj_step(m, d)
            runs.append(np.r_[d.qpos, d.qvel, pd.measured(d)[1]])
        assert np.array_equal(runs[1], runs[2]) and not np.array_equal(runs[0], runs[1]), name
        if caps is not None:
            assert pd.check(kp=-caps[0]) is not None
            assert pd.check(kp=caps[0] * 2, kd=1e6) is None     # taken (write() clips the kp; any kd)
            assert np.isinf(caps[1]).all()
        pdf = B.pd(m)
        assert pdf.check(kp=1.0) is not None and pdf.check(tau=np.zeros(len(pdf.qadr))) is not None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
