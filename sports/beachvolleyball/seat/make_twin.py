"""Write the GPU training kit's twin files of beach volleyball (docs/gpu_training_kit.md section 6; sport.toml
[seat.low.train_kit]):

  seat/g1_twin.xml     the match's robot alone: robot 0 of world.scene_xml (the library's G1 as robot.mount mounts it:
                       no hand attachment, its palms, the head camera made the D435i, the library's self-collision
                       pairs and the palms', every name prefixed r0_) with its contact bits (robot.contact_bits: the
                       sand touches it, its own geoms touch only through the pairs), on the match's sand (the collision
                       plane "floor") with the match's <option>; as one self-contained file (bodies/gpu/model.py:
                       collision meshes inline, visual meshes dropped; the same physics, checked). Nothing else of the
                       world: no net, no ball (it is no MuJoCo body: it meets the palms and bodies by the impulse law,
                       impact.py), no other robot, no venue.
  seat/g1_chain.json   the match's execution chain of the Engineer seat's joints command (bodies/gpu/chain.py
                       from_arbiter on world.py's OpenArbiter, OPEN_ARB): rows of all 29 joints (legs, waist, arms) held
                       over the 2 ms physics steps of a 10 ms control step, saturated at the joint ranges and speed
                       limits, the agent's kp / kd clipped at the simulator's stability bound (a command without them:
                       the platform's, OpenArbiter.open_kp / open_kd), feed-forward torques, the joint sensors
                       (bodies/sensing.py), Unitree's torque-speed curves and URDF torques, the PD's damping implicit;
                       no action latency ([timing] layer_delay_steps joint = 0: a command acts at the next control
                       step); the rest pose and the stand height are a placement's (World.place: the legs at body.toml
                       [legs] stance, the arms at rest, the pelvis at STAND_Z).
  seat/g1_court_twin.xml  the match's world without its looks: world.scene_xml(n=4, looks=False) as World compiles it
                       (the sand, the net's collision box, the ball's mocap body (it only shows the ball, touches
                       nothing: the ball meets things by the impulse law), the four robots r0_..r3_ with the contact
                       bits robot.contact_bits gives them: each touches the other three, the sand and the net), self
                       contained and checked as g1_twin.xml. For seat/court_gpu.py (CourtTwin: the four robots of a
                       match in one world, each under g1_chain.json).
  seat/g1_court.json   the match's facts the court twin needs that live in files not shipped to the seat (plugin.py,
                       world.py, robot.py, sport.toml [spec]): the placements of a service (the server, its partner,
                       the receivers), the server's arms, the set's rules, the fall rule's numbers, the steps.

Run with the match's MuJoCo (3.3.7) from anywhere: python3 sports/beachvolleyball/seat/make_twin.py
"""
from __future__ import annotations

import json
import math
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

MODEL = os.path.join(HERE, "g1_twin.xml")
CHAIN = os.path.join(HERE, "g1_chain.json")
COURT_MODEL = os.path.join(HERE, "g1_court_twin.xml")
COURT = os.path.join(HERE, "g1_court.json")
ROBOT = 0                                          # the twin is the match's robot 0 (prefix r0_, contact bit 0)


def spec() -> dict:
    import plugin
    return plugin.S


def in_tree(m) -> np.ndarray:
    """(ngeom,) bool: the geoms in their body's bounding-volume tree. MuJoCo builds the tree when it compiles, from the
    geoms' contact bits then, and collides a geom with others only through it (a <pair> needs no tree)."""
    out = np.zeros(m.ngeom, bool)
    for b in range(m.nbody):
        a, k = int(m.body_bvhadr[b]), int(m.body_bvhnum[b])
        if a >= 0:
            ids = np.asarray(m.bvh_nodeid[a:a + k])
            out[ids[ids >= 0]] = True
    return out


def dynamic_bits(m) -> None:
    """The contact bits the match's MuJoCo acts on: robot.contact_bits sets them on the compiled model, so a geom whose
    bits were zero when it compiled is in no tree and touches nothing but through its <pair>s: its bits zeroed here,
    as they work (since revision 29 the match writes the palm boxes' bits into the XML: every geom is in its tree and
    this changes nothing)."""
    t = in_tree(m)
    m.geom_contype[~t] = 0
    m.geom_conaffinity[~t] = 0


def contact_bits(root: ET.Element, n: int = ROBOT + 1) -> None:
    """robot.contact_bits written into the XML (the match sets them on the compiled model): every geom's contype /
    conaffinity as the match's robots 0..n-1 have them in effect (dynamic_bits), checked by compiling again."""
    import robot as RB
    xml = ET.tostring(root, encoding="unicode")
    m = mujoco.MjModel.from_xml_string(xml)
    RB.contact_bits(m, n)
    dynamic_bits(m)
    wb = root.find("worldbody")
    geoms = [g for b in [wb, *wb.iter("body")] for g in b.findall("geom")]   # MuJoCo's order: bodies depth first
    if len(geoms) != m.ngeom:
        raise RuntimeError(f"{len(geoms)} geom elements for {m.ngeom} geoms")
    for g, el in enumerate(geoms):
        el.set("contype", str(int(m.geom_contype[g])))
        el.set("conaffinity", str(int(m.geom_conaffinity[g])))
    m2 = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    for f in ("geom_contype", "geom_conaffinity", "body_contype", "body_conaffinity"):
        if not np.array_equal(getattr(m2, f), getattr(m, f)):
            raise RuntimeError(f"the twin's {f} is not the match's")


def match_xml(S=None) -> str:
    """The match's MJCF (world.scene_xml without the looks, one robot) without the net and the ball: robot 0 alone on
    the match's sand, with the match's <option>, its contact bits in the XML."""
    import world as W
    root = ET.fromstring(W.scene_xml(S or spec(), [], looks=False, n=ROBOT + 1))
    root.set("model", "g1_beachvolleyball_twin")
    wb = root.find("worldbody")
    for el in list(wb):
        if el.get("name") in ("net", "ball"):
            wb.remove(el)
    contact_bits(root)
    return ET.tostring(root, encoding="unicode")


def court_match_xml(S=None) -> str:
    """The match's MJCF of the whole court (world.scene_xml without the looks, the four robots, the net and the
    ball's mocap body) with World's contact bits in the XML."""
    import robot as RB
    import world as W
    root = ET.fromstring(W.scene_xml(S or spec(), [], looks=False, n=RB.N))
    root.set("model", "g1_beachvolleyball_court_twin")
    contact_bits(root, RB.N)
    return ET.tostring(root, encoding="unicode")


def _self_contained(xml: str) -> str:
    from bodies.gpu import model as TM
    out = TM.self_contained(xml)
    bad = TM.same_physics(xml, out)
    if bad:
        raise RuntimeError(f"the self-contained model differs from the match's: {bad}")
    return out


def model_xml(S=None) -> str:
    out = _self_contained(match_xml(S))
    return ("<!-- Unitree G1, the beach volleyball match's robot alone (sports/beachvolleyball/world.py scene_xml: "
            "robot 0, without the net, the ball and the venue; generated by sports/beachvolleyball/seat/make_twin.py, "
            "collision meshes inline; Unitree G1 model: BSD-3-Clause, MuJoCo Menagerie) -->\n" + out + "\n")


def shared_meshes(xml: str) -> str:
    """The four robots' identical collision meshes as one asset each (robots 1-3 use robot 0's): the same vertices and
    faces, a quarter of the file."""
    root = ET.fromstring(xml)
    asset, first, alias = root.find("asset"), {}, {}
    for m in list(asset.findall("mesh")):
        key = (m.get("vertex"), m.get("face"), m.get("scale"), m.get("refpos"), m.get("refquat"))
        if key in first:
            alias[m.get("name")] = first[key]
            asset.remove(m)
        else:
            first[key] = m.get("name")
    for g in root.iter("geom"):
        if g.get("mesh") in alias:
            g.set("mesh", alias[g.get("mesh")])
    return ET.tostring(root, encoding="unicode")


def placed_apart(m, d, S=None) -> None:
    """The four robots at their places of a service (g1_court.json), standing at rest: a state where they do not
    overlap (at qpos0 the four stand on one spot), for the physics check."""
    f = court_facts(S)
    for i, (x, y, yaw) in enumerate(service_places(f)):
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"r{i}_floating_base_joint")
        a = m.jnt_qposadr[j]
        d.qpos[a:a + 7] = [x, y, f["placement"]["stand_z"], math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def service_places(f: dict, server: int = 0, half0: int = -1) -> list:
    """(x, y, yaw) of the four robots at a service (plugin.Volley.setup): team 0 (robots 0, 1) on half half0, the
    server beyond its end line, its partner at its spot, the receivers at theirs."""
    P = f["placement"]
    import court as CO
    out = []
    srv_team = 0 if server in f["teams"][0] else 1
    for i in range(f["robots"]):
        team = 0 if i in f["teams"][0] else 1
        h = half0 if team == 0 else -half0
        yaw = P["yaw_half_minus"] if h < 0 else P["yaw_half_plus"]
        if i == server:
            out.append((h * (CO.HALF_L + P["server_x_beyond_end_line"]), P["server_y"], yaw))
        elif team == srv_team:
            out.append((h * P["mate"][0], P["mate"][1], yaw))
        else:
            k = f["teams"][team].index(i)
            out.append((h * P["receivers_x"], P["receivers_y"][k], yaw))
    return out


def same_court_physics(xml_a: str, xml_b: str, steps: int = 200) -> list[str]:
    """bodies/gpu/model.same_physics's checks of the models, the stepping from the robots placed apart."""
    from bodies.gpu import model as TM
    bad = TM.same_physics(xml_a, xml_b, steps=0)
    if bad:
        return bad
    a, b = mujoco.MjModel.from_xml_string(xml_a), mujoco.MjModel.from_xml_string(xml_b)
    da, db = mujoco.MjData(a), mujoco.MjData(b)
    placed_apart(a, da)
    placed_apart(b, db)
    for _ in range(steps):
        mujoco.mj_step(a, da)
        mujoco.mj_step(b, db)
    dq = float(np.abs(da.qpos - db.qpos).max())
    return [f"qpos after {steps} steps differs by {dq:.3g}"] if dq > 1e-9 else []


def court_model_xml(S=None) -> str:
    from bodies.gpu import model as TM
    xml = court_match_xml(S)
    out = shared_meshes(TM.self_contained(xml))
    bad = same_court_physics(xml, out)
    if bad:
        raise RuntimeError(f"the self-contained court model differs from the match's: {bad}")
    return ("<!-- Four Unitree G1s on the beach volleyball match's court (sports/beachvolleyball/world.py scene_xml: "
            "the sand, the net, the ball's mocap body, robots r0_..r3_, without the venue; generated by "
            "sports/beachvolleyball/seat/make_twin.py, collision meshes inline; Unitree G1 model: BSD-3-Clause, "
            "MuJoCo Menagerie) -->\n" + out + "\n")


def court_facts(S=None) -> dict:
    """g1_court.json: the numbers of court.py, referee.py, plugin.py, world.py, robot.py and sport.toml [spec] that
    seat/court_gpu.py needs (the seat has no match code)."""
    import court as CO
    import plugin as P
    import referee as RF
    import robot as RB
    import world as W
    S = S or spec()
    return {
        "schema": "beachvolleyball-court/1",
        "source": "sports/beachvolleyball: court.py, referee.py, plugin.py (Volley.setup, end_rally, resume, falls), "
                  "world.py, robot.py, sport.toml [spec]; written by seat/make_twin.py",
        "robots": RB.N, "teams": [[0, 1], [2, 3]],
        "first_half": -1,
        "steps": {"control_dt": W.DT, "physics_dt": W.H, "ball_dt": W.BALL_DT, "physics_per_control": W.SUB,
                  "ball_per_physics": W.BALL_SUB},
        "placement": {"stand_z": RB.STAND_Z, "server_x_beyond_end_line": round(abs(P.HALF_L + 0.6) - P.HALF_L, 6),
                      "server_y": 0.0, "mate": list(P.MATE), "receivers_x": P.RECEIVERS_X,
                      "receivers_y": [-P.RECEIVERS_Y, P.RECEIVERS_Y], "yaw_half_minus": 0.0, "yaw_half_plus": math.pi,
                      "server_arms": [float(x) for x in P.SERVER_ARMS], "arm_rest": [float(x) for x in RB.ARM_REST],
                      "arm_joints": "the 14 arm joints in the chain's order (joints 15..28: left arm, then right)"},
        "court": {"half_l": CO.HALF_L, "half_w": CO.HALF_W, "net_top": CO.NET_TOP},
        "referee": {"near_net": RF.NEAR_NET, "interfere_m": RF.INTERFERE_M, "one_action_s": RF.ONE_ACTION_S,
                    "hold_s": RF.HOLD_S, "serve_s": RF.SERVE_S},
        "rules": {k: S[k] for k in ("rally_cap_s", "set_points", "cap_points", "switch_every", "serves_per_turn")},
        "falls": {"fall_z": RB.FALL_Z, "fall_tilt_rad": W.FALL_TILT, "fall_load_n": W.FALL_LOAD_N,
                  "fall_load_s": W.FALL_LOAD_S, "upright_z": RB.UPRIGHT[0], "upright_tilt_rad": RB.UPRIGHT[1],
                  "up_within_s": P.FALL_UP_S, "stand_up_net_m": P.STAND_UP_NET, "stand_up_apart_m": P.STAND_UP_APART},
    }


def rig_of(m, sensing="match"):
    """The match's rig and arbiter for an Engineer seat's robot on model m (world.World: walkerless, the Stand walker,
    OpenArbiter(**OPEN_ARB)), placed as World.place places it (the legs the agent's from the placement). sensing:
    "match" (OPEN_ARB's), or an OpenArbiter sensing value (None: off)."""
    import robot as RB
    import world as W
    from bodies.control.opencontrol import OpenArbiter
    from seat.lib.robot_sim import _register_stand
    _register_stand()
    rig = RB.B.rig(m, RB.prefix(ROBOT), hand=None, walker=W.STAND)
    opts = dict(W.OPEN_ARB) if sensing == "match" else {**W.OPEN_ARB, "sensing": sensing}
    arb = OpenArbiter(rig, **opts)
    d = mujoco.MjData(m)
    rig.place(d, rig.rest, pos=(0.0, 0.0, RB.STAND_Z), yaw=0.0)
    d.qpos[arb.qadr[W.ARM]] = arb.rest[W.ARM]                 # World.arm_rest
    arb.reset(d, legs="agent")
    mujoco.mj_kinematics(m, d)
    return d, rig, arb


def chain_of(xml: str | None = None):
    """from_arbiter on the match's OpenArbiter, every group the agent's, no latency, the placement's pose and height."""
    import robot as RB
    from bodies.gpu import chain as CH
    m = mujoco.MjModel.from_xml_string(xml or model_xml())
    d, _, arb = rig_of(m)
    c = CH.from_arbiter(arb, groups=("legs", "waist", "arms"), delay_control_steps=0, base_z=float(RB.STAND_Z))
    c.rest_q = d.qpos[arb.qadr].copy()
    return c


def main():
    xml = model_xml()
    with open(MODEL, "w") as fh:
        fh.write(xml)
    c = chain_of(xml)
    c.to_json(CHAIN)
    m = mujoco.MjModel.from_xml_path(MODEL)
    print(f"wrote {MODEL} (nbody {m.nbody}, ngeom {m.ngeom}, nu {m.nu}, timestep {m.opt.timestep}) and {CHAIN} "
          f"({c.summary()})")
    with open(COURT_MODEL, "w") as fh:
        fh.write(court_model_xml())
    with open(COURT, "w") as fh:
        json.dump(court_facts(), fh, indent=1)
        fh.write("\n")
    m = mujoco.MjModel.from_xml_path(COURT_MODEL)
    print(f"wrote {COURT_MODEL} (nbody {m.nbody}, ngeom {m.ngeom}, nu {m.nu}) and {COURT}")


if __name__ == "__main__":
    main()
