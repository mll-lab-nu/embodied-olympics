"""Write the GPU training kit's twin files of curling_g1 (docs/gpu_training_kit.md section 6; sport.toml
[seat.low.train_kit]):

  seat/g1_twin.xml     the match's robot alone: delivery.model_xml's G1 (the library's G1 mounted as the delivery does:
                       no hand, the right arm's mount, the holding hand's link on its own contact bit, the slider soles,
                       the left palm pad; its free root facing yaw 0 in qpos0) on the match's ice plane, with the
                       match's <option>; as one self-contained file (bodies/gpu/model.py: collision meshes inline,
                       visual meshes dropped; the same physics, checked). Nothing else of the world: no stone, no
                       floating grip, no hold weld; and nothing the sport applies as forces: no push, no ice
                       friction (IceFriction).
  seat/g1_chain.json   the match's execution chain of a plan (bodies/gpu/chain.py from_arbiter on delivery.Drive, the
                       robot library's OpenArbiter, gains "capped", feed-forward on, the joint sensing on): rows of the
                       17 upper-body joints (waist 3, left arm 7, right arm 7), one per 10 ms control step held over
                       the 1 ms physics steps, the joint ranges and speed limits, the plan's gains up to the
                       simulator's stability bound (a plan without gains: the platform's, as the match), feed-forward
                       torques, Unitree's torque-speed curves and URDF torques, the PD's damping implicit; no action
                       latency (a row acts at its control step). The legs are the platform's lock (Drive.lock: the
                       pose's leg targets at KP_LEG / KD_LEG plus the settle's frozen feed-forward): the chain holds
                       them at those gains, its hold target the pose's plus feed-forward / KP_LEG (the chain has no
                       feed-forward on held joints; KP_LEG (q_t + ff / KP_LEG - q) = KP_LEG (q_t - q) + ff). The rest
                       pose is the settled start's joints, base_z its pelvis height.
  seat/curling_twin.xml the match's delivery world for the twin with the stone (layer 2: lib/curling_gpu.py
                       CurlingTwin): delivery.model_xml as the match builds it (the ice, the G1 with its palm pad, the
                       stone with its running band and floating grip, the hold weld at the settled relpose; keyframe
                       start: robot and stone settled in the hack, as seat/delivery.xml), as one self-contained file,
                       plus one body the match does not have: the handle probe, a mocap body with copies of the
                       handle's two geoms that only the holding hand's link hits (contype 0, conaffinity 16). MuJoCo
                       Warp fixes the contact filter when the model is built, so the twin cannot give the handle the
                       hand's bit at the release as the match does (delivery.FREE_AFF); CurlingTwin parks the probe
                       away from the sheet and, from a world's release on, puts it on that world's stone every physics
                       step, so the hand's link touching the moving handle is a contact there as in the match.
                       And one change: the ice's contype is 0 (the match's 1). Every contact of the match stays (the
                       sliders, the stone's band, the robot's meshes and the hand's link reach the ice through its
                       conaffinity); only the ice-granite and ice-handle pairs go. The match has them only when a
                       fall tips the stone (the granite sits 6 mm above the ice on the band; seat/curling_parity.py
                       counts them: in 2048 of its deliveries 19 contacts in 3, each a delivery fault already), and
                       MuJoCo Warp's float32 plane-cylinder test reports them for a nearly upright stone at a delivery
                       angle (two contacts 6 mm too deep: the stone kicked up, its speed 0.02-0.15 m/s lower at the
                       release; MuJoCo Warp 3.11).

Run from the repository root with the match's MuJoCo (the sport's image): python3 sports/curling_g1/seat/make_twin.py
"""
from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for p in (SPORT, ROOT, os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import delivery as DL  # noqa: E402  (it aliases kit/ and skilleval/ in a checkout)

MODEL = os.path.join(HERE, "g1_twin.xml")
CHAIN = os.path.join(HERE, "g1_chain.json")
TWIN_MODEL = os.path.join(HERE, "curling_twin.xml")
PROBE = "handle_probe"                        # curling_twin.xml: the handle's geoms for the hand's link after the release
PROBE_PARK = (0.0, -20.0, -5.0)               # the probe's place while the stone is held (below the ice, behind the hack)
WORLD_ONLY = ("stone",)                       # the delivery world's bodies that are not the robot
GROUPS = ("waist", "arms")                    # a plan's rows (delivery.ROW_JOINTS); the legs are the platform's lock


def pose() -> dict:
    return DL.load_pose()


def match_xml(p=None) -> str:
    """The robot as the delivery's model has it (delivery.model_xml), alone on the match's ice: the stone (with its
    floating grip) and the hold weld removed."""
    root = ET.fromstring(DL.model_xml(p or pose()))
    wb = root.find("worldbody")
    for b in list(wb.findall("body")):
        if b.get("name") in WORLD_ONLY:
            wb.remove(b)
    for eq in list(root.findall("equality")):
        root.remove(eq)
    # the free root's facing in qpos0 (not physics: a free joint's qpos gives the pelvis's pose): yaw 0, not the
    # delivery's mount yaw pi/2, as the kit's GpuTwin.reset faces by default (CpuChain.reset keeps qpos0's), so the
    # GPU and the CPU twin start alike
    wb.find("body[@name='pelvis']").set("quat", "1.0 0.0 0.0 0.0")
    root.set("model", "g1_curling_twin")
    return ET.tostring(root, encoding="unicode")


def model_xml(p=None) -> str:
    from bodies.gpu import model as TM
    xml = match_xml(p)
    out = TM.self_contained(xml)
    bad = TM.same_physics(xml, out)
    if bad:
        raise RuntimeError(f"the self-contained model differs from the match's: {bad}")
    return ("<!-- Unitree G1, the curling delivery's robot alone (sports/curling_g1/delivery.py model_xml without the "
            "stone, its grip and the hold; generated by sports/curling_g1/seat/make_twin.py, collision meshes inline; "
            "Unitree G1 model: BSD-3-Clause, MuJoCo Menagerie) -->\n" + out + "\n")


def _fmt(v) -> str:
    return " ".join(repr(float(x)) for x in v)


def delivery_world_xml(p=None) -> str:
    """The delivery's world as the match builds it (delivery.Delivery: delivery.model_xml, the hold's relpose the
    settled one; keyframe start the settled start, as lowlevel/seat.py writes seat/delivery.xml) with the handle probe
    (module docstring)."""
    p = p or pose()
    root = ET.fromstring(DL.model_xml(p))
    S = p["settled"]
    root.find("equality").find("weld").set("relpose", _fmt(S["relpose"]))
    root.find("worldbody/geom[@name='ice']").set("contype", "0")     # ICE_CONTYPE (module docstring)
    st = root.find("worldbody/body[@name='stone']")
    pb = ET.SubElement(root.find("worldbody"), "body", name=PROBE, mocap="true", pos=_fmt(PROBE_PARK))
    for n in DL.HANDLE_GEOMS:
        g = st.find(f"geom[@name='{n}']")
        ET.SubElement(pb, "geom", name=f"probe_{n}", type=g.get("type"), fromto=g.get("fromto"), size=g.get("size"),
                      contype="0", conaffinity=str(DL.HAND_BIT), group="3", rgba="0 0 0 0", mass="0")
    q0 = DL.Delivery(pose=p).q_start
    kf = ET.SubElement(root, "keyframe")
    ET.SubElement(kf, "key", name="start", qpos=_fmt(q0), mpos=_fmt(PROBE_PARK), mquat="1.0 0.0 0.0 0.0")
    root.set("model", "curling_g1_delivery_twin")
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def twin_world_xml(p=None) -> str:
    from bodies.gpu import model as TM
    xml = delivery_world_xml(p)
    out = TM.self_contained(xml)
    bad = TM.same_physics(xml, out)
    if bad:
        raise RuntimeError(f"the self-contained delivery world differs from the match's: {bad}")
    return ("<!-- curling_g1: the delivery's world for the GPU twin (sports/curling_g1/delivery.py model_xml: the ice, "
            "the Unitree G1 with its palm pad, the stone with its floating grip, the hold weld; keyframe start: settled "
            "in the hack) plus the handle probe (seat/make_twin.py); generated by sports/curling_g1/seat/make_twin.py, "
            "collision meshes inline; Unitree G1 model: BSD-3-Clause, MuJoCo Menagerie) -->\n" + out + "\n")


def settled(m, p=None):
    """The settled start (the delivery's start state at angle 0, start_x 0) on model m: its robot qpos (free joint
    and the 29 joints by name)."""
    start = (p or pose())["settled"]["start"]
    d = mujoco.MjData(m)
    for j in range(m.njnt):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        a, k = int(m.jnt_qposadr[j]), (7 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1)
        d.qpos[a:a + k] = start[n]
    mujoco.mj_forward(m, d)
    return d


def drive_of(m, p=None):
    """The match's controller (delivery.Drive) on model m, locked as a delivery starts: the legs at the pose with the
    settle's feed-forward, the waist and arms held at the pose's targets, the joint sensors' seed-0 stream."""
    p = p or pose()
    d = settled(m, p)
    joints = p["pose"]["joints"]
    is_robot = np.array([m.body_rootid[m.geom_bodyid[g]] != 0 and bool(m.geom_contype[g] or m.geom_conaffinity[g])
                         for g in range(m.ngeom)])
    rob = DL.Drive(m, SimpleNamespace(is_robot=is_robot), [joints[n] for n in DL.LEGS], p["settled"]["leg_tau_ff_nm"])
    rob.lock(d, DL.upper_targets(joints))
    return d, rob


def chain_of(xml: str | None = None, p=None):
    """from_arbiter on the match's Drive (the plan's groups: waist and arms), with the match's defaults: the legs'
    lock, the settled start as the rest pose, its pelvis height, no latency."""
    from bodies.gpu import chain as CH
    p = p or pose()
    m = mujoco.MjModel.from_xml_string(xml or model_xml(p))
    d, rob = drive_of(m, p)
    L = rob.GROUPS["legs"]
    c = CH.from_arbiter(rob, groups=GROUPS, delay_control_steps=0, base_z=float(d.qpos[rob.rig.fqadr + 2]))
    lock = rob.plans["legs"]
    c.hold_q[L] = lock["Q"][0] + lock["TAU"][0] / lock["kp"]
    c.hold_kp[L], c.hold_kd[L] = lock["kp"], lock["kd"]
    c.rest_q = d.qpos[rob.qadr].copy()
    c.source += ("; curling_g1 delivery.Drive: the legs held at the platform's lock (the pose's targets, KP_LEG / "
                 "KD_LEG, the settle's feed-forward folded into the hold target: + ff / KP_LEG)")
    return c


def main():
    p = pose()
    xml = model_xml(p)
    with open(MODEL, "w") as fh:
        fh.write(xml)
    c = chain_of(xml, p)
    c.to_json(CHAIN)
    m = mujoco.MjModel.from_xml_path(MODEL)
    print(f"wrote {MODEL} (nbody {m.nbody}, nu {m.nu}, timestep {m.opt.timestep}) and {CHAIN} ({c.summary()})")
    with open(TWIN_MODEL, "w") as fh:
        fh.write(twin_world_xml(p))
    w = mujoco.MjModel.from_xml_path(TWIN_MODEL)
    print(f"wrote {TWIN_MODEL} (nbody {w.nbody}, nq {w.nq}, nu {w.nu}, neq {w.neq}, nmocap {w.nmocap})")


if __name__ == "__main__":
    main()
