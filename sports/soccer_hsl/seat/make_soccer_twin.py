"""Write the soccer twin's files (seat/lib/soccer_twin_gpu.py reads them), for every body the world can field
(soccer_scene.BODIES):

  seat/<body>_soccer_twin.xml   the match's own model (soccer_scene.build_spec: the M-Field's turf, the two goals with
                                posts, crossbars and soft nets, the ball with its contact, the 2 x 3 robots A1..A3,
                                B1..B3 with their contact bits, foot contact and foot-ball pairs) without what only
                                draws (field lines, drawn nets, jersey numbers, lights, cameras, textures, the visual
                                meshes); its collision meshes inline: one self-contained MJCF file. A twin with fewer
                                robots drops the others' elements (soccer_twin_gpu.compose).
  seat/soccer_twin_rules.json   the numbers of the match world the twin's rule events and placements use (soccer.py,
                                soccer_scene.py): field, goal and ball sizes, the ball's rolling resistance, the fall
                                rule, the referee's hold after a placement, the kick-off formations.

Every number comes from the match's own modules at generation time; tests/test_gpu_kit.py checks the shipped files
are what this script writes (rerun it when the world changes). Run in the simulator image from the sport directory:

    python3 seat/make_soccer_twin.py           (then python3 -m skilleval.toolkit check seat/toolkit.toml --fix)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
BODIES = ("booster_t1_23dof", "booster_t2")
SCHEMA = "eo-soccer-twin/1"
DRAWN = ("line_", "circle_", "arc_", "mark_", "net_back_", "net_side_", "net_top_", "hall_floor")


def xml_path(body):
    return os.path.join(HERE, f"{body}_soccer_twin.xml")


def rules_path():
    return os.path.join(HERE, "soccer_twin_rules.json")


def _imports(body):
    os.environ["SOCCER_BODY"] = body
    os.environ["SOCCER_TEAM_SIZE"] = "3"
    os.environ.pop("SOCCER_ROLL_DECEL", None)
    for p in (SPORT, ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)
    import soccer as S
    import soccer_scene as SC
    if SC.BODY_NAME != body:
        raise RuntimeError("soccer_scene was imported for another body: run one body per process")
    return S, SC


def twin_spec(SC):
    """soccer_scene.build_spec() without what only draws (nothing that collides, has mass or is in a pair goes)."""
    import mujoco
    spec = SC.build_spec()
    paired = {p.geomname1 for p in spec.pairs} | {p.geomname2 for p in spec.pairs}
    for g in list(spec.geoms):
        if g.contype or g.conaffinity or g.name in paired:
            continue
        name = g.name or ""
        own_mass = g.mass if g.mass is not None else 0.0
        if name.startswith(DRAWN) or ":jersey_" in name or name.startswith("jersey_") or own_mass == 0.0 and \
                g.type != mujoco.mjtGeom.mjGEOM_MESH:
            spec.delete(g)
    for c in list(spec.cameras):
        if c.name.startswith("tactical_"):
            spec.delete(c)
    for lt in list(spec.lights):
        spec.delete(lt)
    for g in spec.geoms:
        g.material = ""
    for mat in list(spec.materials):
        spec.delete(mat)
    for tx in list(spec.textures):
        spec.delete(tx)
    spec.texturedir = ""
    spec.modelname = f"soccer_hsl_twin_{SC.BODY_NAME}"
    return spec


def _stl_in_order(path):
    """(vertices, faces) of a binary STL with duplicate vertices merged in the order of their first occurrence (as
    MuJoCo's own STL reader keeps them: the convex hull's vertex order, and so its contact points, are the match's)."""
    import struct
    import numpy as np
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


def in_file_order(xml: str, raw: str) -> str:
    """The inline meshes' vertices in the STL files' order (bodies/gpu/model.self_contained sorts them)."""
    import xml.etree.ElementTree as ET
    files = {m.get("name"): m.get("file") for m in ET.fromstring(raw).iter("mesh") if m.get("file")}
    root = ET.fromstring(xml)
    for m in root.iter("mesh"):
        f = files.get(m.get("name"))
        if f is None or m.get("vertex") is None:
            continue
        v, fc = _stl_in_order(f)
        m.set("vertex", " ".join(f"{x:.9g}" for x in v.reshape(-1)))
        m.set("face", " ".join(str(int(x)) for x in fc.reshape(-1)))
    return ET.tostring(root, encoding="unicode")


def exact(xml: str, m) -> str:
    """MjSpec.to_xml writes six significant digits: put back the compiled match model's own numbers (float repr) where
    the physics reads them: every body's frame (but the free ones') and inertial (mass, centre, principal axes,
    principal moments), every joint's
    armature, damping, friction loss and range, every colliding geom's friction, solref and solimp."""
    import xml.etree.ElementTree as ET
    import mujoco
    root = ET.fromstring(xml)
    f = lambda v: " ".join(repr(float(x)) for x in v)  # noqa: E731
    for b in root.iter("body"):
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b.get("name", ""))
        if i < 0:
            continue
        if b.find("freejoint") is None and not any(j.get("type") == "free" for j in b.findall("joint")):
            for k in ("quat", "euler", "axisangle", "xyaxes", "zaxis"):
                b.attrib.pop(k, None)
            b.set("pos", f(m.body_pos[i]))
            b.set("quat", f(m.body_quat[i]))
        inn = b.find("inertial")
        if inn is None:
            continue
        for k in ("fullinertia", "diaginertia", "quat", "euler", "axisangle", "xyaxes", "zaxis"):
            inn.attrib.pop(k, None)
        inn.set("pos", f(m.body_ipos[i]))
        inn.set("quat", f(m.body_iquat[i]))
        inn.set("mass", repr(float(m.body_mass[i])))
        inn.set("diaginertia", f(m.body_inertia[i]))
    for j in root.iter("joint"):
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j.get("name", ""))
        if i < 0 or j.get("type") == "free":
            continue
        dof = int(m.jnt_dofadr[i])
        j.set("armature", repr(float(m.dof_armature[dof])))
        if float(m.dof_damping[dof]):
            j.set("damping", repr(float(m.dof_damping[dof])))
        if float(m.dof_frictionloss[dof]):
            j.set("frictionloss", repr(float(m.dof_frictionloss[dof])))
        if m.jnt_limited[i]:
            j.set("range", f(m.jnt_range[i]))
    for g in root.iter("geom"):
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g.get("name", ""))
        if i < 0 or not (m.geom_contype[i] or m.geom_conaffinity[i]):
            continue
        g.set("friction", f(m.geom_friction[i]))
        g.set("solref", f(m.geom_solref[i]))
        g.set("solimp", f(m.geom_solimp[i]))
    return ET.tostring(root, encoding="unicode")


def twin_xml(body) -> str:
    """The twin model of one body as one self-contained MJCF text (run in a process of its own per body)."""
    _S, SC = _imports(body)
    from bodies.gpu import model as TM
    spec = twin_spec(SC)
    raw = spec.to_xml()
    xml = exact(in_file_order(TM.self_contained(raw), raw), SC.build_model())
    head = ("<!-- soccer_hsl GPU twin model (%s): the match world's model soccer_scene.build_spec() (world %s, team "
            "size 3) without its drawn-only parts, collision meshes inline; generated by seat/make_soccer_twin.py. "
            "Robots A1..A3 (team A, attacks +x) and B1..B3; soccer_twin_gpu.compose drops the robots a twin does "
            "not field. -->\n" % (body, _S.REVISION))
    return head + xml


def rules() -> dict:
    """The world's numbers the twin uses (the same for both bodies but the fall rule's heights: per body)."""
    out = None
    per_body = {}
    for body in BODIES:
        code = ("import json, sys; sys.path.insert(0, %r); import make_soccer_twin as M; "
                "print(json.dumps(M._rules_of(%r)))" % (HERE, body))
        r = json.loads(subprocess.run([sys.executable, "-c", code], check=True, capture_output=True,
                                      text=True).stdout.strip().splitlines()[-1])
        per_body[body] = r.pop("body_rules")
        out = out or r
        if r != out:
            raise RuntimeError("the world's shared numbers differ between bodies")
    out["bodies"] = per_body
    return out


def _rules_of(body) -> dict:
    S, SC = _imports(body)
    import math
    ks = S.World.KICKOFF_SPOTS[3]
    return {
        "schema": SCHEMA,
        "world_revision": S.REVISION,
        "control_dt": S.CONTROL_DT, "physics_dt": S.PHYS_DT,
        "field": dict(half_l=SC.HALF_L, half_w=SC.HALF_W, line_w=SC.LINE_W, goal_w=SC.GOAL_W, goal_h=SC.GOAL_H,
                      goal_d=SC.GOAL_D, post_r=SC.POST_R, center_r=SC.CENTER_R, pen_mark=SC.PEN_MARK,
                      pen_area=list(SC.PEN_AREA), goal_area=list(SC.GOAL_AREA), border=SC.BORDER,
                      play_x=SC.PLAY_X, play_y=SC.PLAY_Y, corner_arc=SC.CORNER_ARC),
        "ball": dict(radius=SC.BALL_R, roll_decel=S.ROLL_DECEL, roll_air_z=SC.BALL_R + 0.02, roll_ramp_speed=0.05,
                     note="soccer.World._rolling_resistance: below roll_air_z a horizontal force against the ball's "
                          "velocity, mass x roll_decel x (1 + I / (m r^2)) x min(1, speed / roll_ramp_speed), every "
                          "physics step"),
        "robots": dict(team_size=3, names=list(SC.ROBOTS), place_hold_s=S.PLACE_HOLD_S,
                       fall_tilt_deg=round(math.degrees(S.FALL_TILT), 9), up_tilt_deg=round(math.degrees(S.UP_TILT), 9),
                       off_carpet_margin=0.1, off_carpet_goal_extra=0.3, touch_gap_steps=10),
        "kickoff": dict(kicking=[list(p) for p in ks[0]], other=[list(p) for p in ks[1]], kicker=S.World.KICKER,
                        goalkeeper=S.GOALKEEPER, jitter=dict(kicker=0.05, keeper_y=0.1, other=0.3),
                        note="team frame (the team attacks +x), every robot facing +x; robot j of a team at spot j"),
        "events": dict(goal="the ball's centre beyond a goal line by its radius, between the posts (|y| < goal_w / "
                            "2) and under the crossbar (z < goal_h): soccer.World._referee",
                       ball_out="else the ball's centre beyond a touch line or a goal line by its radius",
                       fallen="the imu site below fall_z or the trunk tilted more than fall_tilt_deg",
                       touch="a robot's collision geom in contact with the ball after touch_gap_steps control steps "
                             "without one; the last touch: of the robots touching it in one step the nearest"),
        "body_rules": dict(base_z=float(S.BODY.decl["rest"]["base_z_m"]), fall_z=S.FALL_Z, up_z=S.UP_Z),
    }


def main():
    for body in BODIES:
        code = "import sys; sys.path.insert(0, %r); import make_soccer_twin as M; sys.stdout.write(M.twin_xml(%r))" \
            % (HERE, body)
        xml = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True).stdout
        with open(xml_path(body), "w") as fh:
            fh.write(xml)
        print(f"wrote {xml_path(body)} ({len(xml) // 1024} KiB)")
    with open(rules_path(), "w") as fh:
        json.dump(rules(), fh, indent=1)
        fh.write("\n")
    print(f"wrote {rules_path()}")


if __name__ == "__main__":
    main()
