"""The simulator's numerical-stability bound on the joint PD gains (bodies/gainbound.py, body.toml [lowlevel.stability];
#417 option 4': no gain caps from real-robot sources, the agent may send any non-negative kp / kd, the only bound is
the simulator's).

  python bodies/tests/test_gain_bounds.py          the tests (about 30 s; or pytest)
  python bodies/tests/test_gain_bounds.py --table  every documented real-robot gain against the bound

  derivation   each body's stored effective inertia equals a fresh derivation (python -m bodies.gainbound --check)
  implicit     the PD's damping is integrated implicitly ([controller] pd_damping, bodies/servo.py Actuators): the
               force at the start of a step is exactly the explicit law's torque (the same clipping), only the
               integration of -kd qd changes; a clipped motor gets the clipped torque with no implicit term
  no chatter   the G1 standing on the arbiter, its shoulder yaw and three wrist joints (both arms) at kd 8, 10 and 20,
               each kicked to 1 rad/s: the joint settles without step-to-step sign flips; with the explicit PD of
               g1-6 (the same test, pd_damping "explicit") the joints above the explicit edge 2 I / h (7.88-9.96)
               chatter (velocity flips sign every step); python bodies/tests/test_gain_bounds.py --chatter prints both
  kp edge      the bound on kp is where the simulator's PD really turns unstable: with implicit damping the update is
               stable while h^2 kp < 4 I + 2 h kd; the T1's head yaw (JointPD, 5 ms) at kd = I / h settles at
               0.95 x that edge and chatters at 1.05 x (it starts to grow at 1.02 x); kp_max = 4 I / h^2 is the edge at kd = 0 (below it for any kd)
  real gains   the gains documented on the real robots (each vendor's walking deployment and stand / prepare state, the
               damping mode, the teleoperation lock, ASAP, HOMIE; the sources in body.toml [lowlevel.source]
               real_gains) and the platform's own gains (walking policies, the body's default and hold, the stand and
               kick, the throwing kit's ready stand, beach volleyball's and basketball's arm plans) against the bound:
               all within it
  clipping     the arbiter clips a plan's kp above the bound (event gain_clipped, gain_clipping()), refuses negative
               gains, takes any kd; JointPD the same (gain_clips)
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bodies" / "tests"))

from bodies import gainbound as GB  # noqa: E402
from bodies import load_body  # noqa: E402


def _G1(legs, ankle_pitch, ankle_roll, waist, arm):
    """G1 gains per joint key (legs: hip pitch, roll, yaw, knee; arm: shoulder pitch, roll, yaw, elbow, wrist roll,
    pitch, yaw), each (kp, kd)."""
    k = ("hip_pitch", "hip_roll", "hip_yaw", "knee")
    out = dict(zip(k, legs))
    out.update(ankle_pitch=ankle_pitch, ankle_roll=ankle_roll, waist_yaw=waist[0], waist_roll=waist[1],
               waist_pitch=waist[2])
    out.update(zip(("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch",
                    "wrist_yaw"), arm))
    return out


def _all(keys, kp, kd):
    return {k: (kp, kd) for k in keys}


# the gains documented on the real robots (body.toml [lowlevel.source] real_gains), per joint key: (kp, kd)
G1K = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll", "waist_yaw", "waist_roll",
       "waist_pitch", "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch",
       "wrist_yaw")
H1K = ("hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll", "torso", "shoulder_pitch",
       "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_roll", "wrist_pitch", "wrist_yaw")
G1_DEPLOY = _G1([(100, 2)] * 3 + [(150, 4)], (40, 2), (40, 2), [(300, 3)] * 3,
                [(100, 2), (100, 2), (50, 2), (50, 2), (20, 1), (20, 1), (20, 1)])
REAL = {
    "unitree_g1": {
        "unitree_rl_gym deploy_real g1.yaml (S5)": G1_DEPLOY,
        "unitree_rl_lab velocity deploy.yaml (S15)": {**G1_DEPLOY, **_all(G1K[6:9], 200, 5), **_all(G1K[9:], 40, 10)},
        "damping mode, command_helper.py (S5)": _all(G1K, 0, 8),
        "xr_teleoperate lock (S12)": {**_all(G1K[:9], 300, 3), "ankle_pitch": (80, 3), **_all(G1K[9:13], 80, 3),
                                      **_all(G1K[13:], 40, 1.5)},
        "ASAP (S13)": {**_all(G1K[6:9], 400, 5), "knee": (200, 5)},
        "HOMIE (S14)": {**_all(G1K[:3], 150, 2), "knee": (300, 4), **_all(G1K[9:12], 150, 4), "elbow": (100, 1)},
    },
    "unitree_h1": {
        "unitree_rl_gym deploy_real h1_2.yaml (S7)": {
            **dict(zip(H1K[:6], [(200, 2.5), (200, 2.5), (200, 2.5), (300, 4), (40, 2), (40, 2)])), "torso": (300, 3),
            **dict(zip(H1K[7:], [(120, 2)] * 3 + [(80, 1)] * 4))},
        "damping mode (S11)": _all(H1K, 0, 8),
        "xr_teleoperate lock (S10)": {**_all(H1K[:7], 300, 5), **_all(("ankle_pitch",) + H1K[7:11], 140, 3),
                                      **_all(H1K[11:], 50, 2)},
    },
    "booster_t1_23dof": {
        "booster_deploy walking (S6)": {"aahead_yaw": (4, 1), "aahead_pitch": (4, 1),
                                        **_all(("shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw"), 50, 1),
                                        **_all(("waist_yaw", "hip_pitch", "hip_roll", "hip_yaw", "knee_pitch"), 200, 5),
                                        **_all(("ankle_pitch", "ankle_roll"), 50, 2)},
        "booster_deploy prepare (S6)": {"aahead_yaw": (40, 0.65), "aahead_pitch": (40, 0.65),
                                        "shoulder_pitch": (40, 0.5), "shoulder_roll": (50, 1.5),
                                        "elbow_pitch": (20, 0.2), "elbow_yaw": (20, 0.2), "waist_yaw": (350, 5),
                                        "hip_pitch": (350, 7.5), "hip_roll": (350, 7.5), "hip_yaw": (180, 3),
                                        "knee_pitch": (350, 5.5), "ankle_pitch": (350, 5), "ankle_roll": (350, 5)},
        "booster_gym prepare, ankles kp (S7)": _all(("ankle_pitch", "ankle_roll"), 450, 0),
    },
    "booster_t2": {
        "booster_deploy walking (S5)": {
            "aa_head_yaw": (20, 0.5), "head_pitch": (30, 1.0), "shoulder_pitch": (67.1133, 2.1362),
            **_all(("shoulder_roll", "elbow_pitch", "elbow_yaw"), 54.0854, 1.7215),
            **_all(("wrist_pitch", "wrist_yaw", "wrist_roll"), 2.0, 0.1),
            "waist_pitch": (155.9961, 1.7215), "waist_roll": (206.9129, 1.7215), "waist_yaw": (110.9343, 3.5311),
            **_all(("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch"), 110.9343, 3.5311),
            "ankle_pitch": (141.7042, 1.7215), "ankle_roll": (52.6468, 1.7215)},
        "booster_deploy prepare (S5)": {
            **_all(("aa_head_yaw", "head_pitch"), 40, 0.65),
            **_all(("shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw", "wrist_yaw"), 70, 1.5),
            **_all(("wrist_pitch", "wrist_roll"), 55, 1.5), "waist_pitch": (500, 3), "waist_roll": (500, 3),
            "waist_yaw": (400, 3), "hip_pitch": (500, 3), "hip_roll": (350, 3), "hip_yaw": (180, 3),
            "knee_pitch": (500, 3), "ankle_pitch": (500, 3), "ankle_roll": (500, 3)},
    },
}
def platform(name):
    """The platform's own gains on the body (per joint key, (kp, kd)): what the default / skills / sports use."""
    B = load_body(name)
    D = B.decl
    out = {}
    if name in ("unitree_g1", "unitree_h1"):
        from bodies.control.arbiter import layout
        joints, G, bm = layout(B)
        keys = [bm.short(j) for j in joints]
        nl = len(G["legs"])
        LL, C = D["lowlevel"], D["controller"]
        legs = keys[:nl]
        up = keys[nl:]
        out["walking policy [walk]"] = dict(zip(legs, zip(D["walk"]["kp"], D["walk"]["kd"])))
        if "legs" in D:                                                  # the body's deployment PD for an agent's legs
            out["agent legs [legs]"] = dict(zip(legs, zip(D["legs"]["kp"], D["legs"]["kd"])))
        if "falcon" in D["walk"]:
            out["FALCON [walk.falcon]"] = dict(zip(legs, zip(D["walk"]["falcon"]["kp"], D["walk"]["falcon"]["kd"])))
        Df = LL["default"]
        w = len(Df["waist_kp"])
        out["[lowlevel.default]"] = dict(zip(up, zip(Df["waist_kp"] + Df["arm_kp"] * 2, Df["waist_kd"] + Df["arm_kd"] * 2)))
        out["hold servo [controller]"] = dict(zip(up, zip(C["kp"]["waist"] + C["kp"]["arm"] * 2,
                                                          C["kd"]["waist"] + C["kd"]["arm"] * 2)))
        H = LL["handover"]
        out["handover stand"] = dict(zip(legs, zip(H["stand_kp"] * 2, H["stand_kd"] * 2)))
        if "kick" in D:
            out["kick"] = dict(zip(legs, zip(D["kick"]["gains_kp"] * 2, D["kick"]["gains_kd"] * 2)))
        if name == "unitree_g1":
            # the throwing kit's ready stand (sports/_kit/throwing/world.py default_gains): peak torque at 0.1 rad,
            # 3 % damping, within 1000 / 500 / 400 and 20 / 15 / 10 per group
            L = D["limits"]
            tau = dict(zip(legs[:6], L["leg"]["torque_nm"]))
            tau.update(zip(("waist_yaw", "waist_roll", "waist_pitch"), L["waist"]["torque_nm"]))
            tau.update(zip(up[w:w + 7], L["arm"]["torque_nm"]))
            grp = lambda k: "legs" if k in legs else "waist" if k.startswith("waist") else "arms"  # noqa: E731
            KP, KD = {"legs": 1000.0, "waist": 500.0, "arms": 400.0}, {"legs": 20.0, "waist": 15.0, "arms": 10.0}
            ready = {}
            for k, t in tau.items():
                kp = min(t / 0.1, KP[grp(k)])
                ready[k] = (kp, min(0.03 * kp, KD[grp(k)]))
            out["throwing kit ready stand"] = ready
            out["beachvolleyball arm plans (world.py ARM_KP / ARM_KD)"] = _all(up[w:], 400.0, 10.0)
            out["basketball3x3 arm plans (builtin_players.py arm_plan)"] = _all(up[w:], 300.0, 6.0)
            out["basketball3x3 swing plan (builtin_players.py swing_plan)"] = {
                **dict(zip(legs, zip(H["stand_kp"] * 2, H["stand_kd"] * 2))), **_all(up[:w], 300.0, 5.0),
                **_all(up[w:], 400.0, 10.0)}
    else:
        out["armature PD [controller] (booster_train)"] = dict(zip(B.keys, zip(B.kp, B.kd)))
    return out


def _h(D):
    C = D["controller"]
    return float(C["step"]["physics_dt_s"]) if "step" in C else float(C["physics_dt_s"])


def over(name):
    """[(set, joint key, gain, value, bound)] of every documented and platform gain above the stability bound."""
    from bodies.servo import implicit_damping
    D = load_body(name).decl
    S = D["lowlevel"]["stability"]["inertia_kg_m2"]
    h = _h(D)
    out = []
    for sets in (REAL[name], platform(name)):
        for sname, G in sets.items():
            for k, (kp, kd) in G.items():
                kpm, kdm = GB.bounds([S[k]], h, implicit_damping(D))
                if kp > kpm[0] * (1 + 1e-9):
                    out.append((sname, k, "kp", kp, float(kpm[0])))
                if kd > kdm[0] * (1 + 1e-9):
                    out.append((sname, k, "kd", kd, float(kdm[0])))
    return out


def test_derivation():
    assert GB.check() == []


def test_real_and_platform_gains():
    from bodies.servo import implicit_damping
    for name in GB.ROBOTS:
        D = load_body(name).decl
        assert implicit_damping(D), name                                   # every body: implicit damping
        assert not {"kp_floor", "kd_floor"} & set(D["lowlevel"]["stability"]), name
        assert over(name) == [], (name, over(name))


CHATTER_KEYS = ("shoulder_yaw", "wrist_roll", "wrist_pitch", "wrist_yaw")
CHATTER_KD = (8.0, 10.0, 20.0)


def _explicit(name):
    """A context: the body's PD with explicit damping (pd_damping "explicit", the g1-6 simulator) while it is built."""
    import contextlib

    @contextlib.contextmanager
    def ctx():
        C = load_body(name).decl["controller"]
        old = C.get("pd_damping")
        C["pd_damping"] = "explicit"
        try:
            yield
        finally:
            C["pd_damping"] = old
    return ctx()


def chatter_g1(kd, explicit=False, kp=None):
    """The G1 standing on the arbiter; one plan on the arms at the default gains except the shoulder yaw and the three
    wrist joints of both arms at (kp: the default unless given, kd); each of them kicked to 1 rad/s. Per joint key
    (the worse arm): (rms speed over the last 0.3 s, share of steps over the first 0.1 s after the kick whose speed
    flips sign between two values above 0.02 rad/s, the largest step-to-step speed change in the last 0.3 s)."""
    import contextlib
    from test_opencontrol import make, run
    from bodies.control.arbiter import Arbiter
    with (_explicit("unitree_g1") if explicit else contextlib.nullcontext()):
        m, d, r, arb = make("unitree_g1", cls=Arbiter)
    run(m, d, arb, 30)
    A = arb.GROUPS["arms"]
    KP, KD = arb.default_kp[A].copy(), arb.default_kd[A].copy()
    js = {}
    for key in CHATTER_KEYS:
        for side in ("left", "right"):
            j = arb.JOINTS.index(f"{side}_{key}_joint")
            c = list(A).index(j)
            KD[c] = kd
            if kp is not None:
                KP[c] = kp
            js.setdefault(key, []).append(arb.vadr[j])
    arb.kp_max[:] = arb.kd_max[:] = np.inf               # the raw simulator: no clipping at any bound
    assert arb.plan(d, ["arms"], arb.target()[A][None], kp=KP, kd=KD) is None
    vs = []
    allv = np.array([v for k in CHATTER_KEYS for v in js[k]])
    d.qvel[allv] += 1.0
    run(m, d, arb, 60, probe=lambda dd: vs.append(dd.qvel[allv].copy()))
    V = np.array(vs)
    out = {}
    for i, key in enumerate(CHATTER_KEYS):
        cols = [2 * i, 2 * i + 1]
        late, early = V[-300:, cols], V[:100, cols]
        rms = float(np.sqrt(np.mean(late ** 2, axis=0)).max())
        big = (np.abs(early[1:]) > 0.02) & (np.abs(early[:-1]) > 0.02)       # sign flips of a speed above 0.02 rad/s
        flips = float(np.mean((np.sign(early[1:]) != np.sign(early[:-1])) & big, axis=0).max())
        jump = float(np.abs(np.diff(late, axis=0)).max())
        out[key] = (rms, flips, jump)
    return out


def test_no_chatter():
    """kd 8, 10, 20 on the G1's shoulder yaw and wrists: no step-to-step chatter (implicit damping)."""
    for kd in CHATTER_KD:
        for key, (rms, flips, jump) in chatter_g1(kd).items():
            assert rms < 0.05 and flips < 0.05 and jump < 0.05, (kd, key, rms, flips, jump)
    # the same with explicit damping (g1-6): the joints whose explicit edge 2 I / h lies below kd chatter
    ex = chatter_g1(20.0, explicit=True)
    assert all(f > 0.9 for _, f, _ in ex.values()), ex


def _chatter_t1(s, key="aahead_yaw_joint"):
    """The T1 on a fixed base on its JointPD (5 ms) at the platform gains except `key` at kd = I / h and kp = s x the
    implicit edge (4 I + 2 h kd) / h^2 (I: the stored effective inertia); a 1 rad/s kick; the last 0.3 s: (rms speed,
    share of sign flips)."""
    import mujoco as mj
    B = load_body("booster_t1_23dof")
    m = mj.MjModel.from_xml_string(B.robot_only_xml(fixed_base=True))
    d = mj.MjData(m)
    d.qpos[:] = B.rest_qpos(m)
    mj.mj_forward(m, d)
    pd = B.pd(m, gains="capped")
    pd.reset(d.qpos[pd.qadr])
    q0 = d.qpos[pd.qadr].copy()
    j = B.joint_names.index(key)
    h = float(pd.act.dt)
    I = float(B.decl["lowlevel"]["stability"]["inertia_kg_m2"][B.keys[j]])
    kp, kd = B.kp.copy(), B.kd.copy()
    kd[j] = I / h
    kp[j] = s * (4.0 * I + 2.0 * h * kd[j]) / (h * h)
    pd.kp_max[:] = np.inf
    d.qvel[pd.vadr[j]] += 1.0
    vs = []
    for _ in range(200):
        pd.write(d, q0, kp=kp, kd=kd)
        mj.mj_step(m, d)
        vs.append(d.qvel[pd.vadr[j]])
    late = np.array(vs[-60:])
    return float(np.sqrt(np.mean(late ** 2))), float(np.mean(np.sign(late[1:]) != np.sign(late[:-1])))


def test_kp_edge():
    rms, flips = _chatter_t1(0.95)
    assert rms < 0.05, (rms, flips)
    rms, flips = _chatter_t1(1.05)
    assert rms > 0.5 and flips > 0.9, (rms, flips)


def test_implicit_force():
    """The force at the start of a step is the explicit law's torque through the same clipping (d.actuator_force);
    the motors left unclipped carry -kd on the actuator (implicit), the clipped ones nothing (explicit), except a
    clipped torque that brakes its joint to a stop within the step (implicit)."""
    import mujoco as mj
    from test_opencontrol import make, run
    from bodies.control.arbiter import Arbiter
    m, d, r, arb = make("unitree_g1", cls=Arbiter)
    run(m, d, arb, 20)
    rng = np.random.default_rng(0)
    d.qvel[arb.vadr] += rng.uniform(-3, 3, arb.n)
    qd = d.qvel[arb.vadr].copy()
    kd = rng.uniform(0, 30, arb.n)
    tau = rng.uniform(-2, 2, arb.n) * arb.act.tau_max - kd * qd
    want = np.clip(arb.envelope(tau, qd), -arb.act.tau_max, arb.act.tau_max)
    got = arb.act.write(d, tau, kd)
    mj.mj_forward(m, d)
    assert np.allclose(got, want) and np.allclose(d.actuator_force[arb.aid], want, atol=1e-9)
    b = -m.actuator_biasprm[arb.aid, 2]
    free = want == tau
    stop = ~free & (want * qd < 0) & (np.abs(qd) * arb.act.inertia < arb.act.dt * np.abs(want))
    assert free.any() and (~free).any() and np.allclose(b[free | stop], kd[free | stop]) and (b[~free & ~stop] == 0).all()
    assert (m.actuator_ctrllimited[arb.aid] == 0).all()
    assert m.actuator_biastype[arb.aid].tolist() == [int(mj.mjtBias.mjBIAS_AFFINE)] * arb.n


def test_implicit_damping_after_copy():
    """An implicit stage copied with its model shared (copy.deepcopy, as a world's copy) or pickled writes its damping
    to its own model: a clipped motor then runs unbraked (bias 0), as on a fresh stage."""
    import copy
    import pickle
    import mujoco as mj
    from test_opencontrol import make
    from bodies.control.arbiter import Arbiter
    m, d, r, arb = make("unitree_g1", cls=Arbiter)
    act = arb.act
    act.write(d, np.zeros(arb.n), np.full(arb.n, 6.0))          # unclipped: the model's bias -6 on every motor
    big = np.full(arb.n, 1e4)                                   # clipped at every motor: no damping
    for twin, model in ((copy.deepcopy(act, {id(m): m}), m), (lambda a: (a, a.m))(pickle.loads(pickle.dumps(act)))):
        assert np.shares_memory(twin._bias[0], model.actuator_biasprm)
        twin.write(mj.MjData(model), big, np.full(arb.n, 6.0))
        assert (model.actuator_biasprm[arb.aid, 2] == 0).all()
        act.write(d, np.zeros(arb.n), np.full(arb.n, 6.0))      # (back to -6 for the next twin)


def test_clipping():
    from test_opencontrol import make
    from bodies.control.arbiter import Arbiter
    m, d, r, arb = make("unitree_g1", cls=Arbiter)
    A = arb.GROUPS["arms"]
    q = arb.target()[A][None]
    arb.step_i = 100
    assert "kp" in arb.plan(d, ["arms"], q, kp=-1.0)                 # negative: refused
    assert arb.plan(d, ["arms"], q, kp=1e6, kd=1e4) is None         # kp above the bound: taken, clipped, reported;
    assert np.allclose(arb.plans["arms"]["kp"], arb.kp_max[A]) and np.allclose(arb.plans["arms"]["kd"], 1e4)  # kd any
    assert arb.gain_clipping()["kp"] == {arb.JOINTS[j]: 1 for j in A}
    assert any(e[2] == "gain_clipped" for e in arb.events)
    arb.step_i += 10
    assert arb.plan(d, ["arms"], q) is None                          # no gains: the body's default
    assert np.allclose(arb.plans["arms"]["kp"], arb.default_kp[A]) and arb.default_kp[A][0] == 100.0
    B = load_body("booster_t2")
    import mujoco as mj
    m = mj.MjModel.from_xml_string(B.robot_only_xml(fixed_base=True))
    d = mj.MjData(m)
    pd = B.pd(m, gains="capped")
    pd.reset(d.qpos[pd.qadr])
    assert pd.check(kp=-1.0) is not None and pd.check(kp=1e9, kd=1e9) is None
    pd.write(d, d.qpos[pd.qadr], kp=1e9, kd=1e6)                    # kp clipped, any kd taken (implicit damping)
    assert (pd.gain_clips[0] == 1).all() and (pd.gain_clips[1] == 0).all()


def table():
    from bodies.servo import implicit_damping
    for name in GB.ROBOTS:
        D = load_body(name).decl
        S = D["lowlevel"]["stability"]["inertia_kg_m2"]
        h = _h(D)
        print(f"{name} (PD step {h * 1000:g} ms; kd: no bound, the damping is implicit)")
        for sets in (REAL[name], platform(name)):
            for sname, G in sets.items():
                worst = max((kp / GB.bounds([S[k]], h, implicit_damping(D))[0][0], k) for k, (kp, kd) in G.items())
                print(f"  {sname:55s} highest share of the kp bound {worst[0]:6.3f} ({worst[1]})")


def chatter_table():
    print("G1 arbiter, both arms' joints kicked to 1 rad/s; per joint (worse arm): rms speed last 0.3 s (rad/s), "
          "share of sign flips (|v| > 0.02) first 0.1 s, largest step-to-step speed change last 0.3 s (rad/s)")
    for explicit in (True, False):
        for kd in CHATTER_KD:
            r = chatter_g1(kd, explicit=explicit)
            print(f"  {'explicit (g1-6)' if explicit else 'implicit (g1-7)'} kd {kd:4g}: " + "; ".join(
                f"{k} {a:.3g} / {b:.2f} / {c:.3g}" for k, (a, b, c) in r.items()))


if __name__ == "__main__":
    if "--table" in sys.argv:
        table()
        sys.exit(0)
    if "--chatter" in sys.argv:
        chatter_table()
        sys.exit(0)
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
