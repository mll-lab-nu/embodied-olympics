"""Write the basketball twin's files (seat/lib/basketball_twin_gpu.py and seat/lib/basketball_twin_model.py read them):

  seat/basketball_twin.xml          the match's own model (world.scene_xml(world.ROBOTS) with world.contact_bits: the
                                    court's floor, the ring (24 capsules), the bracket, the backboard and the stanchion,
                                    the ball with its explicit contact pairs (the floor's, the board's and the ring's
                                    restitution, the Coulomb-like friction rows), the six G1s A1..A3, B1..B3 with the
                                    Dex3-1's mass in each hand, the Dex3-1 stand-in's collision box and palm site per
                                    hand, the self-collision pairs, the grip's point constraints (connect, off), the
                                    contact bits the match sets on the compiled model written into the geoms) without
                                    what only draws (the court's lines and paint, the drawn net, the board's inner
                                    rectangle, the light, the robots' visual meshes); the collision meshes inline, one
                                    copy of each G1 mesh shared by the six robots: one self-contained MJCF file.
  seat/g1_basketball_chain.json     the match's execution chain of one seat robot (bodies/gpu/chain.py from_arbiter on
                                    world.RobotArbiter: the joints command's rows for all 29 joints, one per 10 ms
                                    control step, zero-order hold, saturated at the joint ranges and speed limits, the
                                    interface's default gains (#417), kp up to the simulator's stability bound,
                                    feed-forward, the joint sensors, the PD's damping implicit, Unitree's torque-speed
                                    curves and URDF torques; no action latency: [timing] layer_delay_steps joint);
                                    no walking policy, nothing held
  seat/g1_basketball_robot_only.xml one seat robot of the match alone on the match's floor (the kit's official robot
                                    twin, bodies/gpu/twin.py GpuTwin with the chain below): the same model with only
                                    A1 (at the origin), the floor and nothing of the court, the hoop or the ball
  seat/basketball_twin_rules.json   the numbers of the match world the twin's ball forces, hands, placements and rule
                                    events use (court.py, world.py)

Every number comes from the match's own modules at generation time; tests/test_gpu_kit.py checks the shipped files are
what this script writes (rerun it when the world changes). Run from the sport directory with the match's MuJoCo:

    python3 seat/make_basketball_twin.py          (then python3 -m skilleval.toolkit check seat/toolkit.toml --fix)
"""
from __future__ import annotations

import json
import math
import os
import struct
import sys
import tomllib
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for _p in (SPORT, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

MODEL = os.path.join(HERE, "basketball_twin.xml")
ROBOT_ONLY = os.path.join(HERE, "g1_basketball_robot_only.xml")
CHAIN = os.path.join(HERE, "g1_basketball_chain.json")
RULES = os.path.join(HERE, "basketball_twin_rules.json")
SCHEMA = "eo-basketball-twin/1"
DRAWN = ("paint", "baseline", "topline", "side_l", "side_r", "arc", "ft", "lane_l", "lane_r", "nocharge", "board_box",
         "net")
STAND_Z = 0.793                      # world.World.place: the pelvis's height at a placement (bodies/unitree_g1 STAND_Z)


def _W():
    import world as W
    return W


def _stl_in_order(path):
    """(vertices, faces) of a binary STL with duplicate vertices merged in the order of their first occurrence (as
    MuJoCo's own STL reader keeps them: the convex hull's vertex order, and so its contact points, are the match's)."""
    data = open(path, "rb").read()
    n = struct.unpack_from("<I", data, 80)[0]
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n,
                        offset=84)
    flat = rec["v"].reshape(-1, 3).astype(np.float64)
    _, first, inv = np.unique(flat, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return flat[first[order]], rank[inv.reshape(-1)].reshape(-1, 3)


def with_contact_bits(xml: str, robots=None) -> str:
    """The scene with the match's contact bits (world.contact_bits sets them on the compiled model) written into its
    geoms as explicit contype / conaffinity; every other number untouched. Checked: the compiled bits (geoms and bodies)
    are the match's."""
    W = _W()
    root = ET.fromstring(xml)
    tmp = []
    for k, g in enumerate(root.find("worldbody").iter("geom")):
        if not g.get("name"):
            g.set("name", f"_tmp_geom{k}")
            tmp.append(g)
    named = ET.tostring(root, encoding="unicode")
    m0 = mujoco.MjModel.from_xml_string(named)
    m = mujoco.MjModel.from_xml_string(named)
    W.contact_bits(m, robots or W.ROBOTS)
    for g in root.find("worldbody").iter("geom"):
        i = m.geom(g.get("name")).id
        if (m.geom_contype[i], m.geom_conaffinity[i]) != (m0.geom_contype[i], m0.geom_conaffinity[i]):
            g.set("contype", str(int(m.geom_contype[i])))
            g.set("conaffinity", str(int(m.geom_conaffinity[i])))
    for g in tmp:
        del g.attrib["name"]
    out = ET.tostring(root, encoding="unicode")
    m2 = mujoco.MjModel.from_xml_string(out)
    for f in ("geom_contype", "geom_conaffinity", "body_contype", "body_conaffinity", "body_mass", "body_inertia"):
        if not np.array_equal(getattr(m, f), getattr(m2, f)):
            raise RuntimeError(f"the written contact bits differ from the match's: {f}")
    return out


def without_drawn(xml: str) -> str:
    """The model without what only draws: the court's lines and paint, the drawn net, the board's inner rectangle (all
    massless world geoms that touch nothing) and the light; one copy of each robot mesh, shared by the six robots (the
    same STL file: the same convex hull); then the collision meshes inline (bodies/gpu/model.py self_contained drops the
    robots' visual meshes) in the STL files' vertex order."""
    from bodies.gpu import model as TM
    root = ET.fromstring(xml)
    wb = root.find("worldbody")
    for g in list(wb.findall("geom")):
        n = g.get("name") or ""
        if any(n == p or (n.startswith(p) and n[len(p):].isdigit()) for p in DRAWN):
            if g.get("contype", "1") != "0" or g.get("conaffinity", "1") != "0":
                raise RuntimeError(f"drawn geom {n} collides")
            wb.remove(g)
    for lt in list(wb.findall("light")):
        wb.remove(lt)
    asset = root.find("asset")
    by_file, rename = {}, {}
    for m in list(asset.findall("mesh")):
        f = m.get("file")
        if f is None:
            continue
        key = (f, m.get("scale"), m.get("refpos"), m.get("refquat"))
        if key not in by_file:
            new = "g1_" + os.path.splitext(os.path.basename(f))[0]
            by_file[key] = new
            rename[m.get("name")] = new
            m.set("name", new)
        else:
            rename[m.get("name")] = by_file[key]
            asset.remove(m)
    for g in root.iter("geom"):
        if g.get("mesh") in rename:
            g.set("mesh", rename[g.get("mesh")])
    raw = ET.tostring(root, encoding="unicode")
    out = ET.fromstring(TM.self_contained(raw, base_dir=ROOT))
    files = {m.get("name"): m.get("file") for m in root.iter("mesh") if m.get("file")}
    for m in out.iter("mesh"):
        f = files.get(m.get("name"))
        if f is None or m.get("vertex") is None:
            continue
        v, fc = _stl_in_order(f)
        m.set("vertex", " ".join(f"{x:.9g}" for x in v.reshape(-1)))
        m.set("face", " ".join(str(int(x)) for x in fc.reshape(-1)))
    out.set("model", "basketball3x3_twin")
    return ET.tostring(out, encoding="unicode")


def match_model():
    """The match world's compiled model (world.World's: scene_xml + contact_bits)."""
    W = _W()
    m = mujoco.MjModel.from_xml_string(W.scene_xml(W.ROBOTS))
    W.contact_bits(m, W.ROBOTS)
    return m


def model_xml() -> str:
    W = _W()
    xml = with_contact_bits(W.scene_xml(W.ROBOTS))
    out = without_drawn(xml)
    head = ("<!-- basketball3x3 GPU twin model: the match world's model (world.scene_xml(world.ROBOTS) + "
            "world.contact_bits, world %s) without its drawn-only parts (lines, paint, drawn net, light, visual meshes); "
            "collision meshes inline (Unitree G1: MuJoCo Menagerie, BSD-3-Clause); generated by "
            "seat/make_basketball_twin.py. Robots A1..A3 (team A) and B1..B3 (team B), names prefixed <robot>_; "
            "basketball_twin_model.compose drops the robots a twin does not field. -->\n" % _revision())
    return head + out + "\n"


def robot_only_xml() -> str:
    """A1 alone on the match's floor (the twin model's elements of A1 and the floor only; A1's root at the origin, its
    height kept)."""
    import re
    W = _W()
    root = ET.fromstring(with_contact_bits(W.scene_xml(("A1",)), ("A1",)))
    wb = root.find("worldbody")
    for el in list(wb):
        if el.tag == "geom" and el.get("name") != "floor" or el.tag == "body" and el.get("name") == "ball":
            wb.remove(el)
    for sec in ("contact", "equality"):
        s = root.find(sec)
        for el in list(s if s is not None else []):
            if "ball" in (el.get("geom1"), el.get("geom2"), el.get("body2")):
                s.remove(el)
    xml = ET.tostring(root, encoding="unicode")
    xml, n = re.subn(r'(<body name="A1_pelvis" pos=")([-0-9.e]+) ([-0-9.e]+) ([-0-9.e]+)"',
                     lambda mo: f'{mo.group(1)}0.0 0.0 {mo.group(4)}"', xml, count=1)
    if n != 1:
        raise RuntimeError("A1's root body was not found")
    out = without_drawn(xml).replace('model="basketball3x3_twin"', 'model="basketball3x3_g1_robot_only"', 1)
    return ("<!-- basketball3x3: one seat robot of the match (A1: the library's G1 with the Dex3-1's mass and the "
            "stand-in's collision box in each hand, the match's self-collision pairs and contact bits) alone on the "
            "match's floor at the origin; the kit's robot twin with g1_basketball_chain.json; generated by "
            "seat/make_basketball_twin.py, collision meshes inline (Unitree G1: MuJoCo Menagerie, BSD-3-Clause) -->\n"
            + out + "\n")


def _revision() -> str:
    with open(os.path.join(SPORT, "sport.toml"), "rb") as fh:
        return tomllib.load(fh)["sport"]["revision"]


def placed(m, d, prefix="A1_", sensing=(0, 0)):
    """A seat robot of the match placed standing at the origin (world.World.place): its rig and arbiter. sensing: the
    joint sensors' seed ((the match's seed, the robot's index); None: off)."""
    W = _W()
    rig = W.B.rig(m, prefix, hand=None, walker=W.WALKER)
    rig.place(d, rig.rest, pos=(0.0, 0.0, STAND_Z), yaw=0.0)
    mujoco.mj_kinematics(m, d)
    arb = W.RobotArbiter(rig, gains=W.GAINS, feedforward=W.FEEDFORWARD, sensing=sensing)
    arb.reset(d, legs="agent")
    return rig, arb


def chain_of(xml: str | None = None, sensing=(0, 0)):
    """The chain of one seat robot (A1) read from the match's arbiter in the twin model."""
    from bodies.gpu import chain as CH
    m = mujoco.MjModel.from_xml_string(xml or model_xml())
    d = mujoco.MjData(m)
    _, arb = placed(m, d, "A1_", sensing)
    with open(os.path.join(SPORT, "sport.toml"), "rb") as fh:
        tim = tomllib.load(fh)["timing"]
    delay = int((tim.get("layer_delay_steps") or {}).get("joint", 0))
    return CH.from_arbiter(arb, groups=("legs", "waist", "arms"), delay_control_steps=delay, base_z=STAND_Z)


def rules() -> dict:
    """The match world's numbers (court.py, world.py) the twin uses."""
    W = _W()
    import court as C
    return {
        "schema": SCHEMA,
        "world_revision": _revision(),
        "physics_dt": W.PHYS_DT, "control_dt": W.CONTROL_DT / W.ARB_STEPS, "world_dt": W.CONTROL_DT,
        "robots": dict(names=list(W.ROBOTS), teams={t: list(r) for t, r in W.TEAM_ROBOTS.items()}, stand_z=STAND_Z,
                       fall_z=W.FALL_Z, up_z=0.60, up_tilt_deg=34.0, fall_bodies=list(W.FALL_BODIES),
                       carry_right_arm=list(W.CARRY_R),
                       note="fallen: the pelvis below fall_z or a fall body on the floor (world.World._after_step); "
                            "up again (falls rule D: nobody lifts a seat robot during live play, it stays its "
                            "program's): the pelvis at least up_z, the torso within up_tilt_deg of vertical, no fall "
                            "body on the floor"),
        "court": dict(half_w=C.HALF_W, base_x=C.BASE_X, top_x=C.TOP_X, arc_r=C.ARC_R, arc_side_y=C.ARC_SIDE_Y,
                      arc_side_x=C.ARC_SIDE_X, ft_x=C.FT_X, lane_half=C.LANE_HALF, nocharge_r=C.NOCHARGE_R,
                      line_w=C.LINE_W),
        "hoop": dict(rim_z=C.RIM_Z, rim_r=C.RIM_R, rim_tube=C.RIM_TUBE, rim_segments=C.RIM_SEGMENTS, board_x=C.BOARD_X,
                     board_half=list(C.BOARD_HALF), board_z0=C.BOARD_Z0, pole_x=C.POLE_X, net_depth=C.NET_DEPTH,
                     net_bottom=C.NET_BOTTOM, net_tau_h=C.NET_TAU_H, net_tau_z=C.NET_TAU_Z,
                     note="the net is not cloth: a ball that went down through the ring is slowed (horizontal "
                          "velocity time constant net_tau_h, vertical net_tau_z) until it is below rim_z - net_depth "
                          "or rises (world.World._ball_forces)"),
        "ball": dict(radius=C.BALL_R, mass=C.BALL_KG, air_rho=C.AIR_RHO, cd=C.BALL_CD, magnus_k=C.MAGNUS_K,
                     roll_decel=C.ROLL_DECEL, roll_z=C.BALL_R + 0.005, roll_ramp_speed=0.05,
                     note="every physics step while nobody holds it (world.World._ball_forces): drag -0.5 rho cd pi "
                          "r^2 |v| v, Magnus magnus_k 0.5 rho pi r^2 r (w x v), below roll_z the rolling resistance "
                          "mass roll_decel 5/3 min(1, v_h / roll_ramp_speed) against v_h"),
        "hand": dict(palm={s: list(v) for s, v in W.PALM.items()}, palm_normal={s: list(v) for s, v in W.PALM_N.items()},
                     hold_gap=W.HOLD_GAP, reach_m=W.REACH_M, catch_vrel=W.CATCH_VREL, grip_slip_n=W.GRIP_SLIP_N,
                     grip_settle_s=W.GRIP_SETTLE_S, open_s=W.HAND_OPEN_S, open_jitter_s=W.RELEASE_JITTER_S,
                     exclude_s=W.EXCLUDE_S, box=list(W.HAND_BOX)),
        "check_ball": {k: (list(map(list, v)) if k in ("mates", "guards") else list(v) if isinstance(v, tuple) else v)
                       for k, v in W.CHECK.items()},
        "rules": dict(shot_clock_s=W.SHOT_CLOCK_S, travel_m=W.TRAVEL_M, dribble_start_m=W.DRIBBLE_START_M,
                      dribble_stop_s=W.DRIBBLE_STOP_S, dribble_stop_m=W.DRIBBLE_STOP_M, steal_free_s=W.STEAL_FREE_S,
                      loose_s=W.LOOSE_S, lodged_s=W.LODGED_S, lodged_z=W.LODGED_Z, push_window_s=W.PUSH_WINDOW_S,
                      push_min_v=W.PUSH_MIN_V, push_moving_v=W.PUSH_MOVING_V, push_pre_s=W.PUSH_PRE_S,
                      push_settle_s=W.PUSH_SETTLE_S, team_foul_penalty=W.TEAM_FOUL_PENALTY,
                      penalty_points=W.PENALTY_POINTS, shot_cone_deg=W.SHOT_CONE_DEG, shot_max_d=W.SHOT_MAX_D,
                      out_margin_loose=0.3, out_loose_z=0.5),
    }


def main():
    xml = model_xml()
    with open(MODEL, "w") as fh:
        fh.write(xml)
    c = chain_of(xml)
    c.to_json(CHAIN)
    with open(ROBOT_ONLY, "w") as fh:
        fh.write(robot_only_xml())
    with open(RULES, "w") as fh:
        json.dump(rules(), fh, indent=1)
        fh.write("\n")
    m = mujoco.MjModel.from_xml_path(MODEL)
    print(f"wrote {MODEL} ({os.path.getsize(MODEL) // 1024} KiB; nbody {m.nbody}, nu {m.nu}, ngeom {m.ngeom}), {CHAIN} "
          f"({c.summary()}), {RULES}")


if __name__ == "__main__":
    main()
