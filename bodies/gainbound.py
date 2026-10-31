"""The simulator's numerical-stability bound on the joint PD gains (body.toml [lowlevel.stability]; #417 option 4').

Not a realism value: the real low-level command (Unitree's LowCmd, Booster's LowCmd) takes any kp / kd, and the real
motor driver closes its PD loop far faster than the simulator. The simulator evaluates the platform's PD law
tau = kp (q* - q) + kd (qd* - qd) + tau_ff once per physics step h (1 ms on the G1 / H1-2, 5 ms on the Booster T1 /
T2). The damping term is integrated implicitly (body.toml [controller] pd_damping = "implicit", bodies/servo.py
Actuators: the actuator carries -kd qd as its velocity bias and MuJoCo's implicitfast integrator solves
(I + h kd) qd' = I qd + h (tau - kd qd ...), as Isaac Lab's ImplicitActuator and mjlab's position actuators do); the
stiffness term stays explicit (MuJoCo integrates positions explicitly). For one joint of effective inertia I the update
of I qdd = -kp q - kd qd is then stable for every kd >= 0 while

    h^2 kp < 4 I + 2 h kd        (implicit damping; z^2 - (1 + c - e) z + c, c = I / (I + h kd), e = h^2 kp / (I + h kd))

so the bound is kp_max = 4 I / h^2 (the edge at kd = 0, which holds for any kd) and no bound on kd (kd_max = inf).
With explicit damping (pd_damping = "explicit", the torque held over the step) the edge would be h^2 kp + 2 h kd < 4 I,
kd_max = 2 I / h: below the gains documented on the real G1 at 1 ms (its shoulder yaw and wrists: 7.88-9.96 against
unitree_rl_lab's kd 10), the reason the bodies integrate the damping implicitly. bodies/tests/test_gain_bounds.py
measures both sides of the kp edge and the absence of chatter at high kd.

The inertia I of each joint: the effective inertia 1 / (M^-1)_jj of the joint-space inertia matrix M (the armature
included) of the robot alone (floating base, no tool mounted: a mounted hand or racket only raises it), the lowest
over the robot's rest pose and SAMPLES seeded random poses within the joint ranges, the lower of the left / right
joint, rounded down to 3 significant digits. body.toml stores I (kg m^2) per joint key; the arbiter and the vendor
bodies' JointPD turn it into kp_max = 4 I / h^2 at their own physics step, so a sport that runs the robot at a
different step gets the bound of that step. The knee of the G1 at 1 ms: kp_max 216800, far above any gain in use.

    python -m bodies.gainbound unitree_g1           the derived I, kp_max, kd_max per joint key (at the body's PD step)
    python -m bodies.gainbound unitree_g1 --toml    the [lowlevel.stability] line for body.toml
    python -m bodies.gainbound --check              every body's stored I against a fresh derivation (exit 1 if not)
"""
from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET

import numpy as np

SAMPLES = 200
SEED = 0
ROBOTS = ("unitree_g1", "unitree_h1", "booster_t1_23dof", "booster_t2")


def floor3(x: float) -> float:
    """x rounded down to 3 significant digits (the stored inertia never exceeds the derived one)."""
    if x <= 0:
        return 0.0
    e = math.floor(math.log10(x)) - 2
    return math.floor(x / 10.0 ** e * (1 + 1e-12)) * 10.0 ** e


def bounds(inertia, h: float, implicit: bool = True):
    """(kp_max, kd_max) per joint from the effective inertia I (kg m^2) and the PD step h (s): 4 I / h^2 and, with the
    damping integrated implicitly (the default: every body of ROBOTS, [controller] pd_damping), no bound on kd (inf);
    with explicit damping 2 I / h."""
    I = np.asarray(inertia, float)
    kp = 4.0 * I / (h * h)
    kd = np.full(I.shape, np.inf) if implicit else 2.0 * I / h
    return kp, kd


def from_decl(decl: dict, keys) -> np.ndarray:
    """The stored effective inertia per joint (keys: the joints' [motors.assign] keys, in the caller's order), from
    body.toml [lowlevel.stability] inertia_kg_m2; KeyError when a joint has none."""
    S = ((decl.get("lowlevel") or {}).get("stability") or {}).get("inertia_kg_m2") or {}
    return np.array([float(S[k]) for k in keys])


def _model(robot: str):
    """(model, data at the rest pose, qpos addresses, dof addresses, joint keys, PD step) of the robot alone."""
    import mujoco as mj

    from . import MODELS, load_body
    B = load_body(robot)
    if robot in MODELS:                                  # a vendor model entry (bodies/vendor_body.py)
        m = mj.MjModel.from_xml_string(B.robot_only_xml())
        d = mj.MjData(m)
        d.qpos[:] = B.rest_qpos(m)
        jid = [m.joint(j).id for j in B.joint_names]
        keys, h = list(B.keys), float(B.physics_dt)
    else:                                                # the G1 / H1-2 (bodies/control/arbiter.py layout)
        from .conformance import WORLD
        from .control.arbiter import layout
        root = ET.fromstring(WORLD)
        B.mount(root, "", (0.0, 0.0, 0.0), 0.0, hand=None)
        m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        d = mj.MjData(m)
        r = B.rig(m, "", hand=None)
        r.place(d, r.rest)
        joints, _, bm = layout(B)
        jid = [m.joint(j).id for j in joints]
        keys = [bm.short(j) for j in joints]
        h = float(B.decl["controller"]["step"]["physics_dt_s"])
    qadr = np.array([m.jnt_qposadr[i] for i in jid])
    vadr = np.array([m.jnt_dofadr[i] for i in jid])
    rng = np.array([m.jnt_range[i] for i in jid])
    return m, d, qadr, vadr, rng, keys, h


def effective_inertia(m, d, vadr) -> np.ndarray:
    """1 / (M^-1)_jj at the data's pose for the given dofs (mj_forward is called)."""
    import mujoco as mj
    mj.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    mj.mj_fullM(m, M, d.qM)
    return 1.0 / np.diag(np.linalg.inv(M))[vadr]


def derive(robot: str, samples: int = SAMPLES, seed: int = SEED) -> tuple[dict, float]:
    """({joint key: I (kg m^2)}, the body's PD step h): the lowest effective inertia over the rest pose and `samples`
    seeded random poses within the joint ranges, the lower of left / right, rounded down to 3 significant digits."""
    m, d, qadr, vadr, rng, keys, h = _model(robot)
    q0 = d.qpos.copy()
    low = effective_inertia(m, d, vadr)
    g = np.random.default_rng(seed)
    for _ in range(samples):
        d.qpos[:] = q0
        d.qpos[qadr] = g.uniform(rng[:, 0], rng[:, 1])
        low = np.minimum(low, effective_inertia(m, d, vadr))
    out: dict = {}
    for k, v in zip(keys, low):
        out[k] = min(out.get(k, math.inf), float(v))
    return {k: floor3(v) for k, v in out.items()}, h


def toml_line(I: dict) -> str:
    return "inertia_kg_m2 = { " + ", ".join(f"{k} = {v:.3g}" for k, v in I.items()) + " }"


def _decl(robot: str) -> dict:
    from . import load_body
    return load_body(robot).decl


def check() -> list[str]:
    """Every body's stored [lowlevel.stability] inertia_kg_m2 against a fresh derivation."""
    out = []
    for r in ROBOTS:
        I, _ = derive(r)
        S = ((_decl(r).get("lowlevel") or {}).get("stability") or {}).get("inertia_kg_m2") or {}
        for k, v in I.items():
            if k not in S:
                out.append(f"{r}: [lowlevel.stability] inertia_kg_m2 has no {k}")
            elif abs(float(S[k]) - v) > 1e-12 * max(1.0, v):
                out.append(f"{r}: {k} stored {S[k]} derived {v:.3g}")
    return out


def main(argv) -> int:
    if "--check" in argv:
        bad = check()
        print("\n".join(bad) if bad else f"stability bounds: {len(ROBOTS)} bodies match their derivation")
        return 1 if bad else 0
    robot = argv[0] if argv else "unitree_g1"
    I, h = derive(robot)
    if "--toml" in argv:
        print(toml_line(I))
        return 0
    from .servo import implicit_damping
    imp = implicit_damping(_decl(robot))
    kp, kd = bounds(list(I.values()), h, imp)
    print(f"{robot}: PD step {h * 1000:g} ms, damping {'implicit' if imp else 'explicit'} (kp_max = 4 I / h^2, "
          f"kd_max = {'none' if imp else '2 I / h'})")
    for (k, v), a, b in zip(I.items(), kp, kd):
        print(f"  {k:18s} I {v:.3g} kg m^2   kp_max {a:10.1f}   kd_max {b:7.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
