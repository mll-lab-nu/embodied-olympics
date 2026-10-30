"""The simulator's numerical-stability bound on the joint PD gains (bodies/gainbound.py, body.toml [lowlevel.stability];
#417 option 4': no gain caps from real-robot sources, the agent may send any non-negative kp / kd, the only bound is
the simulator's).

  python bodies/tests/test_gain_bounds.py          the tests (about 30 s; or pytest)
  python bodies/tests/test_gain_bounds.py --table  every documented real-robot gain against the bound

  derivation   each body's stored effective inertia equals a fresh derivation (python -m bodies.gainbound --check)
  edge         the bound is where the simulator's PD really turns unstable: the T1's head yaw (JointPD, 5 ms, no joint
               friction) given (kp, kd) = s (kp_max / 2, kd_max / 2) settles after a kick at s = 0.9 and chatters (its
               velocity flips sign every step, up to the torque limit) from s = 1.05; the G1's wrist roll (the
               arbiter, 1 ms) given kd = s kd_max settles at 0.9 and chatters at 1.3 (its joint friction, 0.3 N m,
               holds off a kp-led chatter up to about 1.5 x: the bound is exact without friction, a little
               conservative with it)
  real gains   the gains documented on the real robots (each vendor's walking deployment and stand / prepare state, the
               damping mode, the teleoperation lock, ASAP, HOMIE; the sources in body.toml [lowlevel.source]
               real_gains) and the platform's own gains (walking policies, the body's default and hold, the stand and
               kick, the throwing kit's ready stand, beach volleyball's and basketball's arm plans) against the bound:
               within the stability edge, except the listed ones (EXCEEDS: all kd on the G1's distal arm joints at the 1 ms
               step), and the bound as applied (the edge raised to kd_floor, which is exactly the highest documented
               gain above the edge) binds none of them
  clipping     the arbiter clips a plan's gains above the bound (event gain_clipped, gain_clipping()), refuses negative
               ones; JointPD the same (gain_clips)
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
# the documented and platform gains above the stability EDGE (body, set, joint key, gain): the simulator's explicit 1 ms
# PD cannot damp the G1's lightest arm joints this hard (the real driver's PD loop runs far faster). The bound itself
# is raised to them (body.toml [lowlevel.stability] kd_floor), so it binds none; the simulated joints chatter there
EXCEEDS = {
    ("unitree_g1", "unitree_rl_lab velocity deploy.yaml (S15)", k, "kd") for k in
    ("shoulder_yaw", "wrist_roll", "wrist_pitch", "wrist_yaw")} | {
    ("unitree_g1", "damping mode, command_helper.py (S5)", "wrist_roll", "kd")} | {
    ("unitree_g1", "beachvolleyball arm plans (world.py ARM_KP / ARM_KD)", k, "kd") for k in
    ("shoulder_yaw", "wrist_roll", "wrist_pitch", "wrist_yaw")} | {
    ("unitree_g1", "basketball3x3 swing plan (builtin_players.py swing_plan)", k, "kd") for k in
    ("shoulder_yaw", "wrist_roll", "wrist_pitch", "wrist_yaw")}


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


def over(name, floored=False):
    """[(set, joint key, gain, value, bound)] of every documented and platform gain above the stability edge (or,
    floored, above the bound as the arbiter applies it: the edge raised to [lowlevel.stability] kp_floor / kd_floor)."""
    D = load_body(name).decl
    S = D["lowlevel"]["stability"]["inertia_kg_m2"]
    h = _h(D)
    out = []
    for sets in (REAL[name], platform(name)):
        for sname, G in sets.items():
            for k, (kp, kd) in G.items():
                kpm, kdm = GB.bounds([S[k]], h, GB.floors(D, [k]) if floored else None)
                if kp > kpm[0] * (1 + 1e-9):
                    out.append((sname, k, "kp", kp, float(kpm[0])))
                if kd > kdm[0] * (1 + 1e-9):
                    out.append((sname, k, "kd", kd, float(kdm[0])))
    return out


def test_derivation():
    assert GB.check() == []


def test_real_and_platform_gains():
    seen = set()
    for name in GB.ROBOTS:
        for sname, k, g, v, b in over(name):
            assert (name, sname, k, g) in EXCEEDS, (name, sname, k, g, v, b)
            seen.add((name, sname, k, g))
        assert over(name, floored=True) == [], over(name, floored=True)    # the bound binds none of them
        D = load_body(name).decl                                           # each floor = the highest documented
        for f, gi in (("kp_floor", 0), ("kd_floor", 1)):                   # gain above the edge, nothing else
            fl = D["lowlevel"]["stability"].get(f) or {}
            above = {}
            for sname, G in REAL[name].items():
                for k, gains in G.items():
                    if any(x[0] == name and x[1] == sname and x[2] == k and x[3] == f[:2] for x in EXCEEDS):
                        above[k] = max(above.get(k, 0.0), gains[gi])
            assert fl == above, (name, f, fl, above)
    assert seen == EXCEEDS, EXCEEDS - seen


def _chatter_g1(s, key="wrist_roll"):
    """The G1 standing on the arbiter; one plan on the arms at the default gains except the left `key` joint at
    (kp 0, kd s kd_max); a 1 rad/s kick on that joint; the last 0.3 s: (rms speed, share of sign flips)."""
    import mujoco as mj
    from test_opencontrol import make, run
    from bodies.control.arbiter import Arbiter
    m, d, r, arb = make("unitree_g1", cls=Arbiter)
    run(m, d, arb, 30)
    A = arb.GROUPS["arms"]
    j = arb.JOINTS.index(f"left_{key}_joint")
    kp, kd = arb.default_kp[A].copy(), arb.default_kd[A].copy()
    c = list(A).index(j)
    edge = 2.0 * float(arb.D["lowlevel"]["stability"]["inertia_kg_m2"][key]) / (arb.dt / arb.substeps)
    kp[c], kd[c] = 0.0, s * edge
    arb.kp_max[:] = arb.kd_max[:] = np.inf               # the raw simulator: no clipping at the bound
    assert arb.plan(d, ["arms"], arb.target()[A][None], kp=kp, kd=kd) is None
    v = arb.vadr[j]
    d.qvel[v] += 1.0
    vs = []
    run(m, d, arb, 60, probe=lambda dd: vs.append(dd.qvel[v]))
    late = np.array(vs[-300:])
    del mj
    return float(np.sqrt(np.mean(late ** 2))), float(np.mean(np.sign(late[1:]) != np.sign(late[:-1])))


def _chatter_t1(s, key="aahead_yaw_joint"):
    """The T1 on a fixed base on its JointPD (5 ms) at the platform gains except `key` at s (kp_max / 2, kd_max / 2)."""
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
    kp, kd = B.kp.copy(), B.kd.copy()
    kp[j], kd[j] = s * pd.kp_max[j] / 2, s * pd.kd_max[j] / 2
    d.qvel[pd.vadr[j]] += 1.0
    vs = []
    for _ in range(200):
        pd.write(d, q0, kp=kp, kd=kd)
        mj.mj_step(m, d)
        vs.append(d.qvel[pd.vadr[j]])
    late = np.array(vs[-60:])
    return float(np.sqrt(np.mean(late ** 2))), float(np.mean(np.sign(late[1:]) != np.sign(late[:-1])))


def test_edge():
    for f in (_chatter_g1, _chatter_t1):
        rms, flips = f(0.9)
        assert rms < 0.05, (f.__name__, rms, flips)
        rms, flips = f(1.3)
        assert rms > 0.5 and flips > 0.9, (f.__name__, rms, flips)


def test_clipping():
    from test_opencontrol import make
    from bodies.control.arbiter import Arbiter
    m, d, r, arb = make("unitree_g1", cls=Arbiter)
    A = arb.GROUPS["arms"]
    q = arb.target()[A][None]
    arb.step_i = 100
    assert "kp" in arb.plan(d, ["arms"], q, kp=-1.0)                 # negative: refused
    assert arb.plan(d, ["arms"], q, kp=1e6, kd=1.0) is None         # above the bound: taken, clipped, reported
    assert np.allclose(arb.plans["arms"]["kp"], arb.kp_max[A]) and np.allclose(arb.plans["arms"]["kd"], 1.0)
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
    pd.write(d, d.qpos[pd.qadr], kp=1e9, kd=0.0)
    assert (pd.gain_clips[0] == 1).all() and (pd.gain_clips[1] == 0).all()


def table():
    for name in GB.ROBOTS:
        D = load_body(name).decl
        S = D["lowlevel"]["stability"]["inertia_kg_m2"]
        h = _h(D)
        print(f"{name} (PD step {h * 1000:g} ms)")
        for sets in (REAL[name], platform(name)):
            for sname, G in sets.items():
                worst = max(((max(kp / GB.bounds([S[k]], h)[0][0], kd / GB.bounds([S[k]], h)[1][0]), k)
                             for k, (kp, kd) in G.items()))
                print(f"  {sname:55s} highest share of the bound {worst[0]:6.3f} ({worst[1]})")


if __name__ == "__main__":
    if "--table" in sys.argv:
        table()
        sys.exit(0)
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
