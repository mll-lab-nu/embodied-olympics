"""The body-realism rule (bodies/realism.py) on every library robot, and the full vendor model entries
(bodies/__init__.py MODELS: booster_t1_23dof, booster_t2; bodies/vendor_body.py).

  realism     every robot's body.toml passes realism.problems() (the legacy soccer T1 entry is listed in realism.LEGACY)
  limits      each joint group's speed / torque limit is its motor curve's end / peak ([motors] X2 / Y1)
  armature    the compiled model's joint armature is the [motors] armature (the vendor's rotor inertia x ratio^2)
  scene       two robots compile in one scene; each joint has one torque motor at the vendor's torque limit
  selfcol     no self-collision pair penetrates at the rest pose or structurally (bodies/selfcollision.py check_model)
  motors      servo.Actuators keeps every torque inside the vendor's curve (along the motion) and the peak
  pd          the platform's PD reaches its targets (no gravity, base fixed); a target acts after the latency
Run: python bodies/tests/test_booster_models.py (needs mujoco, numpy)"""
import sys
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import bodies  # noqa: E402
from bodies import realism as RL  # noqa: E402
from bodies import selfcollision as SC  # noqa: E402


def _mj():
    import mujoco
    return mujoco


def test_realism_rule_every_robot():
    bad = {}
    from bodies.withdrawn import shipped
    for r in shipped(bodies.ROBOTS):
        decl = tomllib.loads((ROOT / "bodies" / r / "body.toml").read_text())
        p = RL.problems(decl)
        if p:
            bad[r] = p
    assert not bad, bad
    for name, (why, repl) in RL.LEGACY.items():
        assert name in bodies.ROBOTS and repl in bodies.ROBOTS and why



def test_action_latency_per_vendor():
    """Action latency per the vendor's code (10-30): Unitree 0, Booster 20 ms, each with an S<k> source; 0 passes,
    a missing or non-vendor source fails."""
    want = {"unitree_g1": 0.0, "unitree_h1": 0.0, "booster_t1_23dof": 20.0, "booster_t2": 20.0}
    for r, ms in want.items():
        decl = tomllib.loads((ROOT / "bodies" / r / "body.toml").read_text())
        assert decl["realism"]["action_latency_ms"] == ms and decl["realism"]["action_latency"].startswith("S"), r
    decl = tomllib.loads((ROOT / "bodies" / "unitree_g1" / "body.toml").read_text())
    del decl["realism"]["action_latency"]
    assert any("action_latency missing" in x for x in RL.problems(decl))
    decl["realism"]["action_latency"] = "MODEL: a guess"
    assert any("action_latency" in x for x in RL.problems(decl))

def test_limits_are_the_motor_curves():
    for r in bodies.MODELS:
        decl = tomllib.loads((ROOT / "bodies" / r / "body.toml").read_text())
        M = decl["motors"]
        for g, L in decl["limits"].items():
            for k, v, t in zip(L["keys"], L["speed_rad_s"], L["torque_nm"]):
                m = M[M["assign"][k]]
                assert abs(m["X2"] - v) < 1e-6 and abs(m["Y1"] - t) < 1e-6, (r, g, k)
                assert m["X1"] <= m["X2"] and m["Y2"] >= m["Y1"], (r, k)


def test_armature_scene_and_motors():
    mj = _mj()
    import xml.etree.ElementTree as ET
    for r in bodies.MODELS:
        B = bodies.load_body(r)
        m = mj.MjModel.from_xml_string(B.robot_only_xml())
        for j, k in zip(B.joint_names, B.keys):
            a = m.dof_armature[m.jnt_dofadr[m.joint(j).id]]
            assert abs(a - B.motor[k]["armature"]) < 1e-9, (r, j, a)
            lo, hi = m.actuator_ctrlrange[m.actuator("m_" + j).id]
            assert hi == B.motor[k]["Y1"] and lo == -hi, (r, j)
        scene = ET.fromstring('<mujoco><compiler angle="radian" autolimits="true"/><worldbody>'
                              '<geom name="floor" type="plane" size="0 0 1" conaffinity="5"/></worldbody></mujoco>')
        for i, p in enumerate(("A_", "B_")):
            B.mount(scene, p, (0.0, 2.0 * i, 0.0), 0.0)
        m2 = mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
        assert m2.nu == 2 * len(B.joint_names) and m2.npair == 2 * m.npair, (r, m2.nu, m2.npair)


def test_self_collision():
    mj = _mj()
    for r in bodies.MODELS:
        B = bodies.load_body(r)
        m = mj.MjModel.from_xml_string(B.robot_only_xml())
        q = B.rest_qpos(m)

        def sample(rng, m=m, q=q):
            qq = q.copy()
            for j in range(m.njnt):
                if m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE:
                    qq[m.jnt_qposadr[j]] = rng.uniform(*m.jnt_range[j])
            return qq
        probs, rep = SC.check_model(m, "selfcol", q, sample)
        assert m.npair > 100 and not probs, (r, probs)


def test_actuators_inside_the_curves():
    mj = _mj()
    for r in bodies.MODELS:
        B = bodies.load_body(r)
        m = mj.MjModel.from_xml_string(B.robot_only_xml())
        d = mj.MjData(m)
        pd = B.pd(m)
        X1, X2, Y1, Y2 = (np.array([B.motor[k][f] for k in B.keys]) for f in ("X1", "X2", "Y1", "Y2"))
        rng = np.random.default_rng(5)
        worst = 0.0
        for _ in range(2000):
            d.qvel[pd.vadr] = rng.uniform(-1.2, 1.2, len(X2)) * X2
            t = pd.act.write(d, rng.uniform(-2, 2, len(X2)) * Y1)
            a = np.abs(d.qvel[pd.vadr])
            along = np.minimum(Y1 * np.clip((X2 - a) / np.maximum(X2 - X1, 1e-9), 0, 1), Y1)
            along = np.where(a < X1, Y1, along)
            lim = np.where(t * d.qvel[pd.vadr] > 0, along, Y2)
            worst = max(worst, float(np.max(np.abs(t) - lim)))
        assert worst <= 1e-9, (r, worst)


def test_pd_and_latency():
    mj = _mj()
    for r in bodies.MODELS:
        B = bodies.load_body(r)
        m = mj.MjModel.from_xml_string(B.robot_only_xml(floor=False, fixed_base=True))
        m.opt.gravity[:] = 0.0
        d = mj.MjData(m)
        pd = B.pd(m)
        q0 = d.qpos[pd.qadr].copy()
        pd.reset(q0)
        lo, hi = m.jnt_range[[m.joint(j).id for j in B.joint_names]].T
        tgt = np.clip(q0 + 0.2, lo + 0.05, hi - 0.05)
        assert pd.delay == round(B.latency_s / B.physics_dt) == 4, pd.delay
        for i in range(int(6.0 / B.physics_dt)):
            t = pd.write(d, tgt)
            if i < pd.delay:                         # the old target still acts: the robot at rest, no torque
                assert np.allclose(t, 0.0), (r, i)
            mj.mj_step(m, d)
        err = np.abs(d.qpos[pd.qadr] - tgt)
        assert err.max() < 0.03, (r, B.joint_names[int(err.argmax())], err.max())


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for k, f in tests:
        f()
        print("ok", k)
    print(f"{len(tests)} passed")
