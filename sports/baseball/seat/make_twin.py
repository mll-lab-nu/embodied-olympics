"""Write the GPU training kit's twin files of baseball (docs/gpu_training_kit.md section 6; sport.toml
[seat.low.train_kit]), one pair per robot role (robot_model.role):

  seat/g1_batter_twin.xml    an offence robot (the batter, the runners) as the match mounts it (robot_model.mount:
                             the library's G1 without a hand, the head camera's tilt, the palm sites, the library's
                             self-collision pairs), its collision geoms' contact bits as the match sets them for slot
                             0 (scene.contact_bits), alone on the match's ground with the match's <option>. No bat:
                             the match's bat is a free body held by two equality constraints (robot_model.bat_body,
                             bat_equalities), not part of the robot.
  seat/g1_fielder_twin.xml   a defence robot (the pitcher, the fielders, the catcher) as the match mounts it: the same,
                             with the glove welded to the left wrist (its leather parts) and the throwing hand's box on
                             the right, their self-collision pairs; contact bits of slot 2 (the first baseman).
                             Neither file has the ball, the bat, the fence, the net or the ball's holds.
  seat/g1_<role>_chain.json  the match's execution chain of a player's commands (bodies/gpu/chain.py from_arbiter) on
                             that role's open-control arbiter (g1team.OwnLegs: OpenArbiter, gains "capped",
                             feed-forward on, the joint sensing on): rows of all 29 joints held over the 10 ms control
                             step (five 2 ms physics steps), the joint ranges and speed limits, kp up to the simulator's
                             stability bound and any kd, feed-forward torques, Unitree's torque-speed curves and URDF
                             torques, the PD's damping implicit; a command without gains runs at the platform's
                             (OpenArbiter open_kp / open_kd); no action latency (a command acts at the next control
                             step); the rest pose and base_z are the role's placing (g1team.Players.place without a
                             stance: the walker's legs, the role's ready pose robots.placed_pose, the soles on the
                             ground).

  seat/g1_field_twin.xml     the match's whole world (scene.scene_xml without the looks): the nine robots, the ball,
                             the bat, the ground, the fence and the backstop net, the bat's equalities and the ball's
                             holds (inactive), every geom's contact bits as scene.contact_bits sets them written into
                             the file. One change for MuJoCo Warp: the ball's condim-6 pairs with the fence and the
                             net get a rolling friction of ROLL_MIN (0 in the match; docs/gpu_training_kit.md section
                             7: NaN risk). The robots run the role chains above (seat/field_gpu.py merges them).

All models are self-contained files (bodies/gpu/model.py: collision meshes inline, visual meshes dropped; the same
physics, checked). Run from the repository root with the match's MuJoCo (the sport's image):
python3 sports/baseball/seat/make_twin.py
"""
from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for p in (SPORT, ROOT, os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import robot_model as RM  # noqa: E402
import robots as R  # noqa: E402
import scene as S  # noqa: E402
from bodies import selfcollision as SC  # noqa: E402

SLOTS = {"batter": R.BATTER, "fielder": R.FIELDERS[0]}   # the match's slot whose robot each twin is
MODEL = {r: os.path.join(HERE, f"g1_{r}_twin.xml") for r in SLOTS}
CHAIN = {r: os.path.join(HERE, f"g1_{r}_chain.json") for r in SLOTS}
FIELD_MODEL = os.path.join(HERE, "g1_field_twin.xml")
ROLL_MIN = 1e-5                                          # the field twin's least rolling friction on condim-6 pairs
GROUPS = ("legs", "waist", "arms")
SENSE_SEED = 0                                           # the match's joint sensing seed (match.py: cfg.seed)


def mount(root: ET.Element, i: int) -> None:
    """robot_model.mount of slot i without the robot's prefix and without the bat (its pairs name the bat's geoms
    only, its equalities hold the free bat)."""
    R.B.mount(root, "", (0.0, 0.0, 0.0), 0.0, hand=None, head_pitch=R.HEAD_PITCH)
    R.dress(root, "", i)
    if R.role(i) != R.BATTER:
        SC.add_pairs(root, RM._implement_pairs(root, "", {*R.GLOVE_GEOMS, "hand"}, "selfcol_hands", [R.TAKES]))


def contact_bits(i: int, name: str, ct: int, ca: int) -> tuple[int, int] | None:
    """scene.contact_bits for slot i's robot geom (or the ground) `name` (no prefix) with compiled bits (ct, ca):
    the bits the match gives it, or None (left as compiled)."""
    if name == "ground":
        return S.FLOOR, S.ROBOTS | S.HANDS | S.BAT
    if name.endswith("_strike"):
        return 0, 0
    if name in R.GLOVE_GEOMS:
        return S.HANDS, (S.ROBOTS & ~(1 << i)) | S.BALL
    if name == "hand":
        return S.HANDS, S.ROBOTS & ~(1 << i)
    if ct or ca:
        return 1 << i, (S.ROBOTS & ~(1 << i)) | S.BALL
    return None


def match_xml(role: str) -> str:
    """The robot of `role` as the match's model has it, alone on the match's ground (scene.scene_xml without the
    looks, the field, the ball and the bat), its contact bits written into the file."""
    i = SLOTS[role]
    root = ET.fromstring(f'<mujoco model="g1_baseball_{role}_twin"><compiler angle="radian" autolimits="true"/>'
                         f'<option timestep="{S.H}" integrator="implicitfast"{S.CONE}/><default/><asset/><worldbody>'
                         f'<geom name="ground" type="plane" size="40 40 0.1" rgba="{S.GRASS}"/></worldbody>'
                         '<contact/><equality/></mujoco>')
    mount(root, i)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    bits = {}
    for g in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        b = contact_bits(i, name, int(m.geom_contype[g]), int(m.geom_conaffinity[g]))
        if b is not None:
            if not name:
                raise RuntimeError(f"geom {g} collides but has no name: its bits cannot be written")
            bits[name] = b
    for el in root.iter("geom"):
        if el.get("name") in bits:
            ct, ca = bits.pop(el.get("name"))
            el.set("contype", str(ct))
            el.set("conaffinity", str(ca))
    if bits:
        raise RuntimeError(f"geoms not found in the tree: {sorted(bits)}")
    return ET.tostring(root, encoding="unicode")


def model_xml(role: str) -> str:
    from bodies.gpu import model as TM
    xml = match_xml(role)
    out = TM.self_contained(xml)
    bad = TM.same_physics(xml, out)
    if bad:
        raise RuntimeError(f"the self-contained model differs from the match's: {bad}")
    what = "an offence robot (the batter, the runners), without the bat" if role == "batter" else \
        "a defence robot (the pitcher, the fielders, the catcher) with its glove and throwing hand"
    return (f"<!-- Unitree G1, the baseball match's {what}, alone on the match's ground (sports/baseball/scene.py "
            "scene_xml without the field, the ball and the bat; generated by sports/baseball/seat/make_twin.py, "
            "collision meshes inline; Unitree G1 model: BSD-3-Clause, MuJoCo Menagerie) -->\n" + out + "\n")


def field_match_xml() -> str:
    """The match's world as World builds it (scene.scene_xml(9, looks=False), scene.contact_bits on the compiled model),
    the bits written into the file's geoms."""
    xml = S.scene_xml(R.N, looks=False)
    m0 = mujoco.MjModel.from_xml_string(xml)
    m1 = mujoco.MjModel.from_xml_string(xml)
    S.contact_bits(m1, R.N)
    root = ET.fromstring(xml)
    els = {el.get("name"): el for el in root.iter("geom") if el.get("name")}
    for g in range(m1.ngeom):
        b0 = (int(m0.geom_contype[g]), int(m0.geom_conaffinity[g]))
        b1 = (int(m1.geom_contype[g]), int(m1.geom_conaffinity[g]))
        if b0 == b1:
            continue
        name = mujoco.mj_id2name(m1, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name not in els:
            raise RuntimeError(f"geom {g} ({name!r}) gets contact bits but has no named element")
        els[name].set("contype", str(b1[0]))
        els[name].set("conaffinity", str(b1[1]))
    root.set("model", "baseball_field_twin")
    return ET.tostring(root, encoding="unicode")


def roll_min(xml: str) -> str:
    """ROLL_MIN on every condim-6 pair whose rolling friction is below it (the field twin's one change)."""
    root = ET.fromstring(xml)
    for el in root.iter("pair"):
        if el.get("condim") == "6" and el.get("friction"):
            f = [float(x) for x in el.get("friction").split()]
            if len(f) == 5 and min(f[3], f[4]) < ROLL_MIN:
                f[3], f[4] = max(f[3], ROLL_MIN), max(f[4], ROLL_MIN)
                el.set("friction", " ".join(f"{x:g}" for x in f))
    return ET.tostring(root, encoding="unicode")


def spread(m) -> np.ndarray:
    """A qpos of the field model with the robots apart (robot i's pelvis at (3 i, 0, 0.8), joints at 0) and the ball
    falling at (-2, 5, 0.5): qpos0 stacks the nine robots on each other (1567 contacts at once, chaotic)."""
    q = m.qpos0.copy()
    for j in range(m.njnt):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.jnt_bodyid[j]))
        a = int(m.jnt_qposadr[j])
        if name == "ball":
            q[a:a + 3] = (-2.0, 5.0, 0.5)
        elif name.endswith("pelvis"):
            q[a:a + 3] = (3.0 * int(name[1:name.index("_")]), 0.0, 0.8)
    return q


def same_field(xml_a: str, xml_b: str, steps: int = 200) -> list[str]:
    """bodies/gpu/model.same_physics's model check, and both stepped identically from spread() for `steps`."""
    from bodies.gpu import model as TM
    out = TM.same_physics(xml_a, xml_b, steps=0)
    if out:
        return out
    a, b = mujoco.MjModel.from_xml_string(xml_a), mujoco.MjModel.from_xml_string(xml_b)
    da, db = mujoco.MjData(a), mujoco.MjData(b)
    da.qpos[:], db.qpos[:] = spread(a), spread(b)
    for _ in range(steps):
        mujoco.mj_step(a, da)
        mujoco.mj_step(b, db)
    d = float(np.abs(da.qpos - db.qpos).max())
    return [f"qpos after {steps} steps differs by {d:.3g}"] if d > 1e-9 else []


def field_xml() -> str:
    from bodies.gpu import model as TM
    xml = field_match_xml()
    out = TM.self_contained(xml)
    bad = same_field(xml, out)
    if bad:
        raise RuntimeError(f"the self-contained model differs from the match's: {bad}")
    return ("<!-- The baseball match's world for the GPU training kit: the nine Unitree G1s, the ball, the bat, the "
            "ground, the fence and the backstop net (sports/baseball/scene.py scene_xml without the looks, contact bits "
            "of scene.contact_bits; the ball's pairs with the fence and the net at a rolling friction of 1e-5, 0 in the "
            "match; generated by sports/baseball/seat/make_twin.py, collision meshes inline; Unitree G1 model: "
            "BSD-3-Clause, MuJoCo Menagerie) -->\n" + roll_min(out) + "\n")


def rig_of(m, role: str):
    """The match's rig and open-control arbiter of `role` on model m (g1team.Players: the rig with the players'
    walker, set_control: OwnLegs with the joint sensing of slot i's stream), placed as Players.place places a robot
    without a stance (the rig's rest legs, the role's ready pose, the soles' spheres just on the ground)."""
    import g1team as GT
    from bodies.unitree_g1.body import STAND_Z
    i = SLOTS[role]
    d = mujoco.MjData(m)
    rig = R.B.rig(m, "", hand=None, walker=R.WALKER)
    arb = GT.OwnLegs(rig, gains="capped", feedforward=True, sensing=(SENSE_SEED, i))
    rig.place(d, rig.rest, pos=(0.0, 0.0, STAND_Z), yaw=0.0)
    d.qpos[arb.qadr[GT.UPPER]] = R.placed_pose(i)
    mujoco.mj_kinematics(m, d)
    soles = [g for s in ("left", "right") for b in [m.body(f"{s}_ankle_roll_link").id]
             for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
             if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    d.qpos[rig.fqadr + 2] -= min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in soles)
    arb.reset(d)
    mujoco.mj_forward(m, d)
    return d, rig, arb


def chain_of(role: str, xml: str | None = None):
    """from_arbiter on the role's open-control arbiter: every group the player's, the platform's gains for a command
    without them (as the match), no latency, the rest pose and base_z of the role's placing."""
    from bodies.gpu import chain as CH
    m = mujoco.MjModel.from_xml_string(xml or model_xml(role))
    d, rig, arb = rig_of(m, role)
    c = CH.from_arbiter(arb, groups=GROUPS, delay_control_steps=0, base_z=float(d.qpos[rig.fqadr + 2]))
    c.rest_q = d.qpos[arb.qadr].copy()
    return c


def main():
    for role in SLOTS:
        xml = model_xml(role)
        with open(MODEL[role], "w") as fh:
            fh.write(xml)
        c = chain_of(role, xml)
        c.to_json(CHAIN[role])
        m = mujoco.MjModel.from_xml_path(MODEL[role])
        print(f"wrote {MODEL[role]} (nbody {m.nbody}, nu {m.nu}, timestep {m.opt.timestep}) and {CHAIN[role]} "
              f"({c.summary()})")
    with open(FIELD_MODEL, "w") as fh:
        fh.write(field_xml())
    m = mujoco.MjModel.from_xml_path(FIELD_MODEL)
    print(f"wrote {FIELD_MODEL} (nbody {m.nbody}, nv {m.nv}, nu {m.nu}, ngeom {m.ngeom}, neq {m.neq})")


if __name__ == "__main__":
    main()
