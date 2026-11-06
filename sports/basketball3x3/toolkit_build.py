"""Builds the low level's robot files in seat/ from the robot library (a developer step; tests/test_basketball3x3.py
checks that the committed files are what this writes):

  seat/g1_robot_only.xml   the match's robot alone: the library's Unitree G1 (bodies/unitree_g1 model.xml through
                           body.robot_only_xml, floating base, no world) with the hands of this sport (the Dex3-1's
                           mass in the wrist-yaw links, world.DEX3_LINK; the Dex3-1 stand-in's collision box and palm
                           site, world.HAND_* / PALM*) and the match's self-collision
                           pairs (world.self_collision_plan: the hands' boxes included), without the visual meshes;
                           every joint, inertia, armature, friction and collision geom of the match's robot
  seat/meshes/             the collision meshes it uses (the library's standard level of detail, unchanged)
  seat/LICENSES/           the licence of the robot model and its meshes (MuJoCo Menagerie unitree_g1, BSD-3-Clause,
                           bodies/unitree_g1/LICENSE; FALCON's MIT licence comes with the robot library's copy of it,
                           /opt/ro/bodies/unitree_g1/policy/LICENSE.falcon)
  seat/lib/g1_spec.json    the numbers of the robot's joint interface in the match: joint order and groups, joint
                           ranges, the speed limits, the URDF torque limits, Unitree's motor torque-speed curves, the hold
                           servo's gains, a plan's default gains and the simulator's gain stability bound, the plan
                           rules, the open control (the library's OpenArbiter.spec(): the PD law, the platform's gains,
                           the joint sensing, the walker; its gains mode, feed-forward, walker), the hand (D18), the
                           carry pose

    python3 sports/basketball3x3/toolkit_build.py          (repository root, Python with mujoco)
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if (HERE.parents[1] / "bodies").is_dir() else HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import world as W  # noqa: E402

MODEL = HERE / "seat" / "g1_robot_only.xml"
MESHES = HERE / "seat" / "meshes"
LICENSES = HERE / "seat" / "LICENSES"
SPEC = HERE / "seat" / "lib" / "g1_spec.json"
NO_CONTROLLER = (
    "nothing is given for your robot (STANDARDS C4): no walking or balance controller, no hold service and no get-up, "
    "not even at a placement: every check ball places your robot standing and holds every joint there by plain joint "
    "PD at the default gains (placement_hold: with them alone the robot sinks and falls in about 1.1-1.3 s) until your "
    "commands replace it; nobody lifts a fallen robot during live play (falls_rule_d); walk, a joints command's walk "
    "and release are refused"
)


def robot_only_xml() -> tuple[str, list[Path]]:
    """The model's text and the mesh files it needs (in seat/meshes/)."""
    B = W.B
    root = ET.fromstring(
        B.robot_only_xml(
            hand=None,
            fixed_base=False,
            self_collision=False,  # the pairs below, once the hands' boxes are on (as in the match)
            meshdir="meshes",
            header=(
                " The Unitree G1 of Embodied Olympics basketball3x3 (low level) alone: the robot library's model "
                "(bodies/unitree_g1/model.xml, from MuJoCo Menagerie unitree_g1, BSD-3-Clause) with this sport's hands "
                "(the Dex3-1's 0.71 kg in each wrist-yaw link, from Unitree's g1_29dof_with_hand_rev_1_0.urdf; a "
                "massless collision box and a palm site per hand: the Dex3-1 stand-in, sport.toml D18) and the "
                "match's self-collision pairs, without the visual meshes (the collision meshes: meshes/). Floating "
                "base; no world. Built by sports/basketball3x3/toolkit_build.py. "
            ),
        )
    )
    root.set("model", "g1_basketball3x3_robot_only")
    root.find("option").set("cone", W.FRICTION_CONE)  # the match's friction cone (world.FRICTION_CONE)
    src = ROOT / "bodies" / "unitree_g1" / B.decl["body"]["meshes"]["standard"]
    files = {m.get("name"): src / m.get("file") for m in root.find("asset").findall("mesh")}
    used = set()
    for parent in root.iter():
        for g in list(parent.findall("geom")):
            if not g.get("mesh"):
                continue
            if g.get("class") == "g1_visual":
                parent.remove(g)
            else:
                used.add(g.get("mesh"))
    asset = root.find("asset")
    for mesh in list(asset.findall("mesh")):
        if mesh.get("name") not in used:
            asset.remove(mesh)
    W.dex3_inertials(root, "")
    bodies = {b.get("name"): b for b in root.iter("body")}
    for side in ("left", "right"):
        wy = bodies[f"{side}_wrist_yaw_link"]
        ET.SubElement(
            wy,
            "geom",
            name=f"{side}_hand",
            type="box",
            size=" ".join(map(str, W.HAND_BOX)),
            pos=" ".join(map(str, W.HAND_POS[side])),
            contype="2",
            conaffinity="0",
            mass="0",
            rgba="0.3 0.3 0.3 0.4",
            group="3",
        )
        ET.SubElement(wy, "site", name=f"{side}_palm", pos=" ".join(map(str, W.PALM[side])), size="0.01", group="5")
    W.SC.add_pairs(root, W.self_collision_plan(root, ""))
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n", sorted(files[n] for n in used)


def _spec_falcon() -> dict:
    """The robot's low-level numbers, from the match's own objects (a solo world)."""
    w = W.World(mode="solo")
    arb = w.arbs[0]
    D = W.B.decl
    G = {g: [int(x) for x in ix] for g, ix in arb.GROUPS.items()}
    env = arb.act.env
    LL = D["lowlevel"]
    F = D["walk"]["falcon"]
    oc = arb.spec()
    oc.update(walker=W.WALKER, gains=W.GAINS, feedforward=W.FEEDFORWARD, walker_warm_start=W.WARM_START)

    return {
        "robot": "Unitree G1 29 DOF (bodies/unitree_g1 revision " + W.B.revision + ")",
        "joints": list(arb.JOINTS),
        "groups": G,
        "range_rad": [[float(a), float(b)] for a, b in zip(arb.lo, arb.hi)],
        "speed_limit_rad_s": [float(x) for x in arb.speed],
        "torque_limit_nm": [float(x) for x in arb.tau_max],
        "motor_curve": {
            "X1_rad_s": [float(x) for x in env[0]],
            "X2_rad_s": [float(x) for x in env[1]],
            "Y1_nm": [float(x) for x in env[2]],
            "Y2_nm": [float(x) for x in env[3]],
            "law": "a torque along the joint's motion is at most Y1 below X1 rad/s, falling linearly to 0 "
            "at X2; a torque against the motion at most Y2; both at most torque_limit_nm "
            "(bodies/servo.py Actuators, Unitree's actuator model)",
        },
        "hold_gains": {
            "kp": [float(x) for x in arb.servo_kp],
            "kd": [float(x) for x in arb.servo_kd],
            "law": "a held group (owner hold: the waist and the arms until you command them, the check ball's "
            "carry pose): tau = kp (q_target - q) - kd qd + the gravity and Coriolis torques of the robot's model "
            "(qfrc_bias); the legs are FALCON's or yours (a fallen robot's joints are limp: no stiffness)",
        },
        "plan": {
            "row_dt_s": float(W.B.dt),
            "max_rows": int(LL["max_rows"]),
            "one_plan_per_s": float(LL["min_plan_interval_steps"]) * float(W.B.dt),
            "kp_max": [float(x) for x in arb.kp_max],
            "kd_max": None if all(float(x) == float("inf") for x in arb.kd_max) else [float(x) for x in arb.kd_max],
            "pd_damping": "implicit" if arb.act.implicit else "explicit",
            "inertia_kg_m2": [float(x) for x in arb.act.inertia],
            "default_kp": [float(x) for x in arb.open_kp],   # OpenArbiter: legs [walk], waist / arms [lowlevel.default]
            "default_kd": [float(x) for x in arb.open_kd],
            "law": "row i is the target of the i-th 10 ms control step from the plan's start (zero-order hold): "
            "tau = kp (q_row - q) + kd (qd_row - qd) + tau_row at every 1 ms physics step (qd_row 0 "
            "and tau_row 0 unless given; no gravity compensation), then the motor curve; refused unless "
            "every row is inside the joint ranges, consecutive rows differ by at most the speed limit x "
            "10 ms, the first row is within that of the group's current target (or, for a group taken "
            "from FALCON or a hold, of where its joints are), tau_row within the torque limits and the "
            "gains >= 0; a kp above kp_max (the simulator's numerical-stability bound, not a property of "
            "the real robot: bodies/gainbound.py) is clipped to it, kd has no bound (kd_max null): the "
            "damping is integrated implicitly (pd_damping \"implicit\": the actuator carries -kd qd and "
            "MuJoCo's implicitfast integrator treats it implicitly, on every motor the motor curve leaves "
            "unclipped and on a clipped one braking its joint to a stop within the 1 ms step, |qd| "
            "inertia_kg_m2 < 1 ms x |tau|; bodies/servo.py Actuators); without gains a group runs at "
            "default_kp / default_kd (open_control pd kp / kd: the legs at Unitree's walking gains, the "
            "waist and arms at Unitree's walking deployment); when the rows run out the group holds the "
            "last row (same gains); q and qd in the law are the joint sensors' reading (open_control "
            "sensing)",
        },
        "open_control": oc,
        "walker": {
            "name": W.WALKER,
            "policy": "FALCON's released G1 policy, the robot library's port (bodies/unitree_g1/falcon.py, "
            "body.toml [walk.falcon]); on the legs only, optional",
            "kp": [float(x) for x in F["kp"]],
            "kd": [float(x) for x in F["kd"]],
            "default": [float(x) for x in F["default_angles"]],
            "rate_hz": int(F["rate_hz"]),
            "action_scale": float(F["action_scale"]),
            "command_max": [float(x) for x in W.B.decl["limits"]["walk"]["command_max"]],
            "command_accel": [float(x) for x in W.B.decl["limits"]["walk"]["command_accel"]]
            if "command_accel" in W.B.decl["limits"]["walk"] else None,  # None: no rate limit (g1-5)
            "trained_max": [float(x) for x in F["command_max"]],
            "speed_min_m_s": float(F["speed_min_m_s"]),
            "turn_min_rad_s": float(F["turn_min_rad_s"]),
            "heading_gain": float(F["heading_gain"]),
            "base_height_m": float(F["base_height_m"]),
        },
        "physics": {
            "timestep_s": W.PHYS_DT,
            "integrator": "implicitfast",
            "control_dt_s": float(W.B.dt),
            "world_step_s": W.CONTROL_DT,
        },
        "hand": {
            "mass": {
                "hand_kg": 0.71,
                "wrist_yaw_link_kg": W.DEX3_LINK["right"][0] if W.HAND_MASS else None,
                "law": "the Dex3-1's 0.71 kg (unitree.com/Dex3-1) in each wrist-yaw link, distributed as Unitree's "
                "g1_29dof_with_hand_rev_1_0.urdf (the robot model's inertials: g1_robot_only.xml); the library's "
                "rubber hand (0.17 kg) replaced",
            },
            "reach_m": W.REACH_M,
            "catch_relative_speed_max": W.CATCH_VREL,
            "slip_force_n": W.GRIP_SLIP_N,
            "settle_s": W.GRIP_SETTLE_S,
            "open_latency_s": W.HAND_OPEN_S,
            "open_jitter_s_in_a_game": W.RELEASE_JITTER_S,
            "law": "a closed hand takes a loose ball whose centre is within reach_m of its palm point and moves at "
            "most catch_relative_speed_max relative to the palm; an opening hand (a grip command or a plan's grip "
            "event) lets the ball go open_latency_s later, in a game plus N(0, open_jitter_s_in_a_game) per opening "
            "(each team its own seeded stream); closing takes effect at once",
            "hold_gap_m": W.HOLD_GAP,
            "palm_normal": W.PALM_N,
            "palm": W.PALM,
        },
        "handover": {k: v for k, v in LL["handover"].items()},
        "ball": {
            "radius_m": W.C.BALL_R,
            "mass_kg": W.C.BALL_KG,
            "air_density": W.C.AIR_RHO,
            "drag_coefficient": W.C.BALL_CD,
            "magnus_k": W.C.MAGNUS_K,
            "rolling_deceleration_mps2": W.C.ROLL_DECEL,
            "floor_solref": W.C.SOLREF_FLOOR,
            "floor_solreffriction": W.C.SOLREF_FRICTION,
            "floor_friction": list(W.C.PAIR_FRICTION),
            "geom_friction": [0.8, 0.01, 0.002],
            "geom_solref": W.C.SOLREF_BALL,
            "condim": 6,
        },
        "fall_pelvis_z_m": W.FALL_Z,
        "carry_right_arm": list(W.CARRY_R),
        "standing_pelvis_z": 0.793,
    }


def spec() -> dict:
    """The robot's numbers as the Engineer seat has them (low-15, STANDARDS C4: no walker for a seat's robots; the
    game spec's robot): _spec_falcon() without a walker the player could command (open_control walker none), the
    placement hold's law and gains (world.RobotArbiter.plain_gains: the interface's default gains) instead of FALCON's
    numbers, and the falls rule (world.FALL_RULE)."""
    s = _spec_falcon()
    arb = W.World(mode="solo").arbs[0]
    F = W.B.decl["walk"]["falcon"]
    oc = dict(s["open_control"])
    for k in ("walker", "walker_warm_start"):
        oc.pop(k, None)
    oc.update(walker="none", walker_offered=False, walker_rule=NO_CONTROLLER)
    s["open_control"] = oc
    s["hold_gains"] = {**s["hold_gains"], "law": "a held group (owner hold: the scripted team's waist and arms, the "
                       "carry pose of its check ball): tau = kp (q_target - q) - kd qd + the gravity and Coriolis "
                       "torques of the robot's model (qfrc_bias); never used for your robot (release is refused; its "
                       "placements hold every joint by plain PD: placement_hold)"}
    hold_kp, hold_kd = W.RobotArbiter.plain_gains(arb)
    out = {}
    for k, v in s.items():
        if k == "walker":   # FALCON's numbers: the scripted team's, not the seat's
            out["placement_hold"] = {
                "law": "at every placement (a check ball: the start and every check ball after a made basket or a "
                "stoppage place all six robots standing, fallen or not) each joint is held where the referee put it "
                "by plain joint PD: tau = kp (q_target - q) - kd qd on the joint sensors' reading, no gravity "
                "compensation, no feed-forward, no balance term, no walker, until your commands replace it group by "
                "group; if your side leaves, each joint holds its last target by plain PD at the gains in force",
                "kp": [float(x) for x in hold_kp],
                "kd": [float(x) for x in hold_kd],
                "gains": "the interface's default gains (open_control pd: the legs at Unitree's deployment PD, the "
                "waist and the arms at Unitree's walking-deployment gains); with them alone a placed robot sinks and "
                "falls in about 1.3 s (the check ball's holder, its arm in the carry pose with the ball, in about "
                "1.1 s)",
                "placed_stance": [float(x) for x in F["default_angles"]],
            }
            continue
        out[k] = v
        if k == "fall_pelvis_z_m" and W.FALL_RULE == "D":
            out["falls_rule_d"] = {  # world.py rule D
                "up_pelvis_z_m": W.UP_Z,
                "up_trunk_tilt_deg": round(math.degrees(W.UP_TILT), 3),
                "law": "a robot has fallen when its pelvis is below fall_pelvis_z_m or a body link touches the floor; "
                "during live play nobody lifts it (either team): yours stays your program's (your commands keep "
                "running) and is up again when its pelvis is at least up_pelvis_z_m high, its trunk within "
                "up_trunk_tilt_deg of vertical and no body link on the floor; the scripted team's lies limp; every "
                "check ball (the start, and after every made basket or stoppage) places all six robots standing",
            }
    return _no_falcon_words(out)


def _no_falcon_words(o):
    """The seat's spec says nothing of FALCON (the scripted team's walker): a group taken over from a hold."""
    if isinstance(o, dict):
        return {k: _no_falcon_words(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_no_falcon_words(v) for v in o]
    if isinstance(o, str):
        return o.replace("from FALCON or a hold", "from a hold").replace("the legs are FALCON's or yours", "every joint is yours")
    return o


def main():
    text, meshes = robot_only_xml()
    MODEL.write_text(text)
    shutil.rmtree(MESHES, ignore_errors=True)
    MESHES.mkdir()
    for f in meshes:
        shutil.copyfile(f, MESHES / f.name)
    shutil.rmtree(LICENSES, ignore_errors=True)
    LICENSES.mkdir()
    shutil.copyfile(ROOT / "bodies" / "unitree_g1" / "LICENSE", LICENSES / "LICENSE.unitree_g1")
    SPEC.write_text(json.dumps(spec(), indent=1) + "\n")
    print("wrote", MODEL, f"{MESHES} ({len(meshes)} meshes)", LICENSES, SPEC)


if __name__ == "__main__":
    main()
