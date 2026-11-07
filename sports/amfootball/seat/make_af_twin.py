"""Write the American football twin's files (seat/lib/af_twin_gpu.py and seat/lib/af_twin_model.py read them):

  seat/booster_t1_23dof_af_twin.xml   the match's own model (af_scene.build_spec: the turf, the ball with its
                                      contact, the 2 x 8 robots A1..A8, B1..B8 with their contact bits, self-collision
                                      pairs, foot contact, the hand sites and the hold welds)
                                      without what only draws (field lines, yard marks, end zones, pylons, jersey
                                      numbers, the ball's stripes, lights, textures, the visual meshes); its collision
                                      meshes inline: one self-contained MJCF file. A twin with fewer robots drops the
                                      others' elements (af_twin_model.compose).
  seat/af_twin_rules.json             the numbers of the match world the twin's rule readings and placements use
                                      (af_world.py, af_scene.py, afconst.py): the field and its lines, the ball,
                                      the fall rule, the referee's hold after a placement, the head and covering links,
                                      the catch and the hold, the contact and forward-progress readings, the formations.

Every number comes from the match's own modules at generation time; tests/test_af_twin.py checks the shipped files
are what this script writes (rerun it when the world changes). Run in the simulator image from the sport directory:

    python3 seat/make_af_twin.py           (then python3 -m skilleval.toolkit check seat/toolkit.toml --fix)
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
BODIES = ("booster_t1_23dof",)
SCHEMA = "eo-af-twin/1"
DRAWN = ("line_", "yard_", "norun_", "try_", "endzone_", "pylon_", "hall_floor", "ball_stripe_")


def xml_path(body):
    return os.path.join(HERE, f"{body}_af_twin.xml")


def rules_path():
    return os.path.join(HERE, "af_twin_rules.json")


def _imports():
    for p in (SPORT, ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import kit  # noqa: F401  (the assembled simulator's shared kit)
    except ImportError:                          # a repository checkout: sports/_kit is the kit
        import importlib
        sys.path.insert(0, os.path.join(ROOT, "sports"))
        sys.modules["kit"] = importlib.import_module("_kit")
    import af_world as F
    import af_scene as SC
    import afconst as FC
    return F, SC, FC


def twin_spec(SC):
    """af_scene.build_spec() without what only draws (nothing that collides, has mass, is in a pair or is read
    by a rule goes)."""
    import mujoco
    spec = SC.build_spec()
    paired = {p.geomname1 for p in spec.pairs} | {p.geomname2 for p in spec.pairs}
    for g in list(spec.geoms):
        if g.contype or g.conaffinity or g.name in paired:
            continue
        name = g.name or ""
        if ":flag_" in name:
            continue
        own_mass = g.mass if g.mass is not None and not math.isnan(g.mass) else 0.0
        if name.startswith(DRAWN) or ":jersey_" in name or (own_mass == 0.0 and g.type != mujoco.mjtGeom.mjGEOM_MESH) \
                or (g.type == mujoco.mjtGeom.mjGEOM_MESH and not name):
            spec.delete(g)
    used = {g.meshname for g in spec.geoms if g.meshname}
    for me in list(spec.meshes):
        if me.name not in used:
            spec.delete(me)
    for lt in list(spec.lights):
        spec.delete(lt)
    for g in spec.geoms:
        g.material = ""
    for mat in list(spec.materials):
        spec.delete(mat)
    for tx in list(spec.textures):
        spec.delete(tx)
    spec.texturedir = ""
    spec.modelname = f"amfootball_twin_{SC.BODY_NAME}"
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
    the physics reads them: every body's frame (but the free ones') and inertial, every joint's armature, damping,
    friction loss and range, every colliding geom's friction, solref and solimp."""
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
        if i < 0:
            continue
        if ":flag_" in g.get("name", ""):
            g.set("pos", f(m.geom_pos[i]))
            g.set("size", f(m.geom_size[i]))
            continue
        if not (m.geom_contype[i] or m.geom_conaffinity[i]):
            continue
        g.set("friction", f(m.geom_friction[i]))
        g.set("solref", f(m.geom_solref[i]))
        g.set("solimp", f(m.geom_solimp[i]))
    return ET.tostring(root, encoding="unicode")


def shells_as_hulls(xml: str, shell_bit: int) -> str:
    """rc-13: the robots' visible shells (their visual meshes; they touch only the ball, af_scene.SHELL_BIT)
    collide as their convex hulls: each shell mesh is written once, shared by every robot (shell_<name>), as the
    vertices of its convex hull only (MuJoCo's hull of the full mesh, the vertices in the mesh's own order and frame:
    the same surface where the geom puts it; the geom's compiled frame may differ, the hull does not)."""
    import xml.etree.ElementTree as ET
    import mujoco
    import numpy as np
    root = ET.fromstring(xml)
    m = mujoco.MjModel.from_xml_string(xml)
    asset = root.find("asset")
    out, rename = {}, {}
    for me in list(asset.iter("mesh")):
        name = me.get("name") or ""
        if ":" not in name:
            continue
        mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, name)
        users = [g for g in range(m.ngeom) if m.geom_dataid[g] == mid and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        if not users or any(m.geom_contype[g] != shell_bit or m.geom_conaffinity[g] for g in users):
            continue                                  # not a shell (a collision mesh stays as it is)
        v = np.array([float(x) for x in me.get("vertex").split()]).reshape(-1, 3)
        if len(v) != int(m.mesh_vertnum[mid]):
            raise RuntimeError(f"mesh {name}: {len(v)} vertices in the text, {int(m.mesh_vertnum[mid])} compiled")
        adr = int(m.mesh_graphadr[mid])
        if adr < 0:
            raise RuntimeError(f"mesh {name}: no convex hull")
        nv = int(m.mesh_graph[adr])
        ids = np.sort(m.mesh_graph[adr + 2 + nv: adr + 2 + 2 * nv])
        base = "shell_" + name.split(":", 1)[1]
        hv = " ".join(f"{x:.9g}" for x in v[ids].reshape(-1))
        if base in out and out[base] != hv:
            raise RuntimeError(f"shell {base} differs between robots")
        out[base] = hv
        rename[name] = base
        asset.remove(me)
    for base, hv in out.items():
        ET.SubElement(asset, "mesh", name=base, vertex=hv)
    for g in root.iter("geom"):
        if g.get("mesh") in rename:
            g.set("mesh", rename[g.get("mesh")])
    return ET.tostring(root, encoding="unicode")


def twin_xml(body="booster_t1_23dof") -> str:
    """The twin model as one self-contained MJCF text."""
    F, SC, _FC = _imports()
    if SC.BODY_NAME != body:
        raise RuntimeError(f"the American football world fields {SC.BODY_NAME}, not {body}")
    from bodies.gpu import model as TM
    spec = twin_spec(SC)
    raw = spec.to_xml()
    xml = shells_as_hulls(exact(in_file_order(TM.self_contained(raw), raw), SC.build_model()), SC.SHELL_BIT)
    head = ("<!-- amfootball GPU twin model (%s): the match world's model af_scene.build_spec() (world %s, "
            "team size %d) without its drawn-only parts, collision meshes inline; generated by seat/make_af_twin.py. "
            "Robots A1..A%d (team A, attacks +x) and B1..B%d; af_twin_model.compose drops the robots a twin does not "
            "field. -->\n" % (body, F.REVISION, SC.TEAM_SIZE, SC.TEAM_SIZE, SC.TEAM_SIZE))
    return head + xml


def _formation(F, offense):
    """The match's formation at a period's start (af_world.World: the offence `offense` in possession after the
    kickoff, at its own 25-yard line): (x, y, yaw) per robot in the world frame."""
    w = F.World(seed=1, first=offense, joint=("A", "B"))
    out = {}
    for r in F.ROBOTS:
        rb = w.rob[r]
        x, y = (float(v) for v in rb.xy(w.d))
        out[r] = [x, y, float(rb.yaw(w.d))]
    return out


def _head_links(SC):
    """The robot's links whose geoms are its head (af_contact.Digest: a robot's bodies named ...head...)."""
    m = SC.build_model()
    r = SC.ROBOTS[0] + ":"
    return sorted({m.body(i).name[len(r):] for i in range(m.nbody) if m.body(i).name.startswith(r)
                   and "head" in m.body(i).name[len(r):]})


def _c(mod, name, default=None):
    """A constant of the match's modules (af_world / afconst); `default` while the world does not define it yet
    (no default: required)."""
    if hasattr(mod, name):
        v = getattr(mod, name)
        return list(v) if isinstance(v, tuple) else v
    if default is None:
        raise RuntimeError(f"the match world defines no {name}")
    return default


def _cover_links(SC):
    """The links whose geoms cover a loose ball for a downed robot (af_contact.Digest: the trunk, the waist, the
    forearms = the hand links)."""
    return sorted({"trunk", "waist_yaw_link", *SC.HAND_LINK.values()})


def _r(name):
    """A number of the match world: af_world, its referee (af_referee) or the rule constants (afconst), first found."""
    import importlib
    for mod in ("af_world", "af_referee", "afconst"):
        try:
            m = importlib.import_module(mod)
        except ImportError:
            continue
        if hasattr(m, name):
            v = getattr(m, name)
            return list(v) if isinstance(v, tuple) else v
    raise RuntimeError(f"the match world defines no {name}")


def rules() -> dict:
    F, SC, FC = _imports()
    return {
        "schema": SCHEMA,
        "world_revision": F.REVISION,
        "control_dt": F.CONTROL_DT, "physics_dt": F.PHYS_DT,
        "field": dict(yd=FC.YD, half_l=FC.HALF_L, end_x=FC.END_X, end_d=FC.END_D, half_w=FC.HALF_W,
                      to_gain=_c(FC, "TO_GAIN", 10 * FC.YD), kickoff_start=_c(FC, "KICKOFF_START"),
                      fg_range=_c(FC, "FG_RANGE"), punt_net=_c(FC, "PUNT_NET"), try2=FC.TRY2,
                      border=SC.BORDER, play_x=SC.PLAY_X, play_y=SC.PLAY_Y, line_w=SC.LINE_W,
                      lines=dict(goal=[-FC.HALF_L, FC.HALF_L], end=[-FC.END_X, FC.END_X], side=[-FC.HALF_W, FC.HALF_W],
                                 middle=[0.0], try2=[-(FC.HALF_L - FC.TRY2), FC.HALF_L - FC.TRY2]),
                      note="world frame: team A attacks +x (scores beyond x = +half_l), team B attacks -x; the field "
                           "of play |x| <= half_l, the end zones half_l < |x| <= end_x, |y| <= half_w; the turf "
                           "extends to play_x, play_y; distances in a team's own frame: the kickoff's spot "
                           "kickoff_start (its own 25), a field goal from a scrimmage line at or beyond fg_range, a "
                           "punt nets punt_net, the 2-point try from try2 before the goal line"),
        "ball": dict(semi_axes=[SC.BALL_A, SC.BALL_A, SC.BALL_C], radius=SC.BALL_R, mass=SC.BALL_MASS,
                     drag_cd=_r("BALL_CD"), drag_diameter=2 * SC.BALL_A, air_density=1.2,
                     w_max=_c(FC, "BALL_W_MAX"),
                     note="an ellipsoid lying on its side at rest (centre radius above the turf); in flight the match "
                          "applies quadratic drag 0.5 rho cd (pi d^2 / 4) |v| v (kit.aero.Ball) every physics step; "
                          "before every physics step, in every state, the ball's angular speed is held to w_max "
                          "(AF-D15: a faster tumble diverges under implicitfast at 5 ms)"),
        "robots": dict(team_size=SC.TEAM_SIZE, names=list(SC.ROBOTS), place_hold_s=_r("PLACE_HOLD_S"),
                       fall_tilt_deg=round(math.degrees(_r("FALL_TILT")), 9), up_tilt_deg=round(math.degrees(_r("UP_TILT")), 9),
                       up_hold_s=_r("UP_HOLD_S"), robot_r=_r("ROBOT_R"), hand_link=dict(SC.HAND_LINK),
                       head_links=_head_links(SC), cover_links=_cover_links(SC),
                       note="fall rule: the imu site below fall_z or the trunk tilted beyond fall_tilt_deg; up again "
                            "after up_hold_s with the imu site at or above up_z and the tilt at most up_tilt_deg"),
        "catch": dict(radius=_r("CATCH_R"), cradle=list(_r("CRADLE")), cradle_hands_m=_r("CRADLE_HANDS_M"), facing_deg=round(math.degrees(_r("CATCH_FACING")), 9),
                      vrel_max=_r("CATCH_VREL"), settle_s=_r("SETTLE_S"), soft_solref=_r("SOFT_SOLREF"),
                      hold_solref=_r("HOLD_SOLREF"), hold_pos={k: list(v) for k, v in _r("HOLD_POS").items()},
                      hold_quat=list(_r("HOLD_QUAT")), hold_off=_r("HOLD_OFF"),
                      settle_swing_m=SC.BALL_C + 0.029 + 0.01,
                      throw_exclude_s=_r("THROW_EXCLUDE_S"), air_max_s=_r("AIR_MAX_S"),
                      every_physics_step=bool(_r("CATCH_EVERY_PHYSICS_STEP")),
                      note="as flagfootball FF-D5 rc-13: only a closed arm catches: a ball in flight or loose is caught by an upright, "
                           "in-bounds robot (not its thrower) when it comes within radius of one of the catch points "
                           "of its closed arms (the hand site, two points along the forearm from the elbow link to the "
                           "hand site; the cradle in the trunk frame while both hands are closed and both hand sites "
                           "are within cradle_hands_m of it), the robot faces it within facing_deg and the ball moves "
                           "at most vrel_max relative to the catching point (a hand site's or a forearm point's "
                           "velocity; the cradle: the two hand sites' mean; a point counts as at distance 0 while the "
                           "ball touches a solid geom (shells included) of that point's hand link) "
                           "(af_world.World._catch, _grip_points), tested after every physics step while the ball is "
                           "in the air (every_physics_step) and at the referee's step; "
                           "the nearest qualifying point's hand (the cradle: the hand nearer the ball) holds it: "
                           "welded where it is, softly (soft_solref), its long axis turned onto the forearm's by "
                           "half the settling while it swings out around the forearm to hold_off + (settle_swing_m - "
                           "hold_off) x sin(turn), then in to hold_pos, hold_quat over settle_s, the weld stiffening "
                           "to hold_solref (af_world.World._settle_step); the ball collides with every robot, its "
                           "holder and its thrower too (throw_exclude_s 0)"),
        "grip": dict(limit_n=dict(_r("GRIP_LIMIT_N")), tuck_gap=_r("TUCK_GAP"), twohand_gap=_r("TWOHAND_GAP"),
                     slip_grace_s=_r("SLIP_GRACE_S"), hand_open_s=_r("HAND_OPEN_S"), release_jitter_s=_r("RELEASE_JITTER_S"),
                     note="each hand open or closed (placed robots open); a snap or a hand-off closes "
                          "the receiving right hand. At the start of each control step the hold is classified "
                          "(af_world.World._hold_kind): tuck (the ball within tuck_gap of one of the holder's trunk "
                          "or waist geoms: collision geoms and shells), else two_hands (the other hand closed and the "
                          "ball within twohand_gap of that arm's forearm-link geoms), else one_arm. A settled hold (not "
                          "while a catch settles, not slip_grace_s after a snap or hand-off) whose grip (the weld's "
                          "translational force on the ball less what presses the ball onto the forearm: the hand "
                          "link's +x axis; af_world.World.grip_force) averages more than limit_n[its kind] over the 4 "
                          "physics steps of a control step lets the ball slip out: loose and live (a fumble), "
                          "Opening "
                          "the hand that holds the ball lets it go hand_open_s later (at a physics step; in a match "
                          "plus N(0, release_jitter_s), each team its own seeded stream), the ball keeping the "
                          "velocity the hand gave it; an empty hand opens at once (af_world.World._set_hand, "
                          "_hand_events, _slip_test)"),
        "ball_rules": dict(snap_r=_r("SNAP_R"), snap_to_m=_r("SNAP_TO_M"), handoff_m=_r("HANDOFF_M"),
                           line_margin=_r("LINE_MARGIN"),
                           fumble_exclude_s=_c(FC, "FUMBLER_EXCLUDE_S"), loose_max_s=_c(FC, "LOOSE_MAX_S"),
                           note="the act fields: a snap needs the snapper's trunk within snap_r of the ball and the "
                                "receiver behind the ball within snap_to_m (af_world.World._snap); a hand-off the two "
                                "trunks within handoff_m (_handoff); a release opens the holding hand (grip: the ball "
                                "goes hand_open_s later with the velocity the hand gave it); the scrimmage line, the "
                                "downs and the fouls are the referee's; a loose ball (a fumble) is picked up by an "
                                "upright robot's closed arm (the catch test; the robot it slipped from after "
                                "fumble_exclude_s) or covered by a downed robot's trunk, waist or forearm (cover_links); nobody's "
                                "after loose_max_s: "
                                "dead (af_referee._loose_step)"),
        "contact": dict(window_s=_c(FC, "CONTACT_WINDOW_S"), pi_ns=_c(FC, "PI_NS"), pi_play_v=_c(FC, "PI_PLAY_V"),
                        pi_play_r=_c(FC, "PI_PLAY_R"), pi_side_m=_c(FC, "PI_SIDE_M"),
                        late_ns=_c(FC, "LATE_NS"), late_s=_c(FC, "LATE_S"), late_fall_s=_c(FC, "LATE_FALL_S"),
                        note="af_contact.digest every control step: opp_imp the normal impulse between two robots of "
                             "different teams over the control step's physics steps, head_imp the impulse on a robot's "
                             "head geoms (head_links) by an opponent (a reading only: no foul), touch; the referee "
                             "calls pass interference when the impulse over window_s between the pass's target and an "
                             "opponent reaches pi_ns from the release until the ball is touched, by the robot that "
                             "moved into the other while not playing the ball (pi_side_m, pi_play_v, pi_play_r: "
                             "af_referee._playing_ball), and late hits: a contact begun from late_s after the ball "
                             "is dead between opponents not touching before, by an upright robot moving into the "
                             "other, late_ns or more over its first window_s, the other knocked down within "
                             "late_fall_s (af_referee._late_hits)"),
        "progress": dict(window_s=_c(FC, "PROGRESS_S"), min_m=_c(FC, "PROGRESS_M"),
                         contact_gap_s=_c(FC, "CONTACT_GAP_S"),
                         note="af_referee's carrier step: while the runner touches an opponent (a gap of at most "
                              "contact_gap_s keeps it), the ball's x in its attacking direction over the last window_s; "
                              "the most of it less its oldest below min_m ends the play at the best x (forward "
                              "progress stopped)"),
        "formation": {t: _formation(F, t) for t in ("A", "B")},
        "formation_note": "af_world.World: the offence (key) in possession at its own 25-yard line after the "
                          "kickoff, world frame (x, y, yaw)",
        "ball_spot": {t: [float(F.from_team(t, (_c(FC, "KICKOFF_START"), 0.0))[0]), 0.0] for t in ("A", "B")},
        "body_rules": {SC.BODY_NAME: dict(base_z=float(F.BODY.decl["rest"]["base_z_m"]), fall_z=_r("FALL_Z"),
                                          up_z=_r("UP_Z"))},
    }


def main():
    xml = twin_xml(BODIES[0])
    with open(xml_path(BODIES[0]), "w") as fh:
        fh.write(xml)
    print(f"wrote {xml_path(BODIES[0])} ({len(xml) // 1024} KiB)")
    with open(rules_path(), "w") as fh:
        json.dump(rules(), fh, indent=1)
        fh.write("\n")
    print(f"wrote {rules_path()}")


if __name__ == "__main__":
    main()
