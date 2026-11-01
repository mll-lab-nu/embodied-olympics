"""The platform's stroke skill (the high-level mode and the scripted opponent): from a shot (phi, V, a, b) and a
bridge to the joint rows that stage.run executes, by inverse kinematics and inverse dynamics on the robot alone.

    import skill as SK
    p = SK.plan(pos, phi, V, a, b, "hand")      # {"stance", "rows", "qd", "tau", "kp", "kd", "theta", "grip_m",
                                                #  "ext_m", "controller", ...}
    out = stage.run(pos, "hand", p["stance"], p["rows"], qd=p["qd"], kp=p["kp"], kd=p["kd"], tau=p["tau"],
                    grip_m=p["grip_m"], ext_m=p["ext_m"], controller=p["controller"])
    SK.feasible(pos, phi, "hand")               # a fast geometric check (no physics) for a shot planner
    SK.reachable(cue_xy, phi, balls)            # feasible with either bridge (eightball.REACH)
    SK.speed_cap("hand"), SK.max_speed(pos, phi, "hand")   # the bridge's speed cap; this shot's (its backswing)
    SK.reach_table()                            # JSON-able: where each bridge reaches on the empty table, a ball rule
    SK.Infeasible                               # raised by plan(): unreachable, the body or the bridge on a ball or
                                                # the table, speed above the cap, no template for the bridge

The stroke (stroke()): a template posture per bridge, fixed in the shot's frame (TEMPLATES: where the robot stands
behind the cue line, the cue's elevation, the bridge and stroke distances) fitted by whole-body IK (Kin.fit: the feet
where CARRY left them, the centre of mass over the feet, the cue's dome centre and the groove on the cue line, every
self-collision and held-tool pair 6 mm apart); the phases from CARRY: pre-address (cue raised 0.1 m and pulled back,
the bridge raised 3 cm), address (the cue in the groove, the dome xi_a behind the contact point), backswing, pause,
forward stroke and follow-through. Only the right arm moves in the stroke: its joints along the cue line by IK
(arm_path), timed by stroke_profile (a flat-topped acceleration bump, then V held through the contact). Every row
carries the inverse-dynamics torques (feedforward: MuJoCo's mj_inverse with the base still and the feet carrying the
base's wrench) as the arbiter's torque feed-forward, and the joint speeds as its velocity feed-forward; the gains are
low on the stroking arm (GAINS: a 10 ms zero-order-hold target at kp x qd x 5 ms would saturate the 5 N m wrists).

Why the grip is where it is (stage.GRIP, stage.CUE_IN_HAND): the G1's shoulder is only ~0.25 m above the cue (cloth
0.74 m, shoulder 1.08 m standing), its arm is 0.19 + 0.10 + 0.16 m and its wrists are 5 N m motors. The cue lies
across the palm (the fist's other axis loads the weak wrist pitch with the stroke's push at a 0.12 m lever and
makes the wrist counter-rotate the arm at ~9 rad per metre of stroke, i.e. its 15 rad/s full-torque limit at
1.7 m/s); the hand-bridge grip is 0.75 m behind the dome (0.27 m in front of the cue's balance point): further back
the two hands (bridge 0.30 m behind the contact, grip at the right hip) no longer fit the G1's span, further forward
the butt-heavy cue's weight torque grows past what the wrist can hold while it also pushes the stroke. The rest
grip is near the butt (1.15 m: behind the balance point, as with a real rest the cue's front lies on the head).

Round 2 (the rest as the main bridge): a reach model per bridge (REACH, build_reach -> reach_<bridge>.npz): templates
over the grip (where the right hand holds the cue), the groove's distance and the head's support (cloth or rail top,
which sets the elevation: elevation()), each fitted once with the stance free (fit_address: the feet flat in CARRY's
placement, the centre of mass over them, every pair clear; the table and the balls in the IK when refitted for a real
shot) and scored by the stroke's speed bound (path_quality); feasible() tests the templates' point clouds against the
table and the balls (template_ok, ~2 ms); plan() refits the first template that passes and builds the motion
(plan_reach, motion; the plan carries "grip_m" for stage.run). Step 0 round 2 stopped on coverage (54 % of shots on the
empty table, docs/screening/billiards_g1/step0/round2); the rest's stroke does not yet land (the body's pose after the
open-loop transition is off by 0.5-2 deg and creeps ~0.5 deg/s on the feet's soft friction).

Round 3 (either bridge): the hand's V on the rail top for the cue ball near a cushion and the cue extender (stage.
EXTENDERS) for the far end, as templates fitted at a design shot on the real table (REACH's design: the table placed
around the template, Kin.place_table, so the legs stay out of it); the tools' pairs with the body in the IK; the way
to the address checked against the body, the table and the balls (a joint blend, else _approach's raised waypoints);
and the look-and-correct (look_and_correct, in StrokeController): once the address has settled the robot reads its
pose from its encoders and IMU (measured()), puts the dome and the groove back on the cue line with the arms, and
strokes from there. Phase 1: the IK's orientation error was counted twice (Gauss-Newton overshot: the feet's tasks
converged slowly, the legs left the stance under internal stress and the feet slipped); the legs along a path place
the base by the right leg and solve the left (_legs_along: the feet stay within 1 mm); the elevation follows the spin
(elevation(a, b)); per-posture speed calibration (V_MAX, speed_cap).

Round Y (strict landing: |dphi| <= 0.5 deg, |dV|/V <= 5 %, |da|, |db| <= 0.15): StrokeController, stage.run's
controller hook, corrects the arms every 30 ms from the robot's encoders and IMU through the hold, the backswing and
the forward stroke (the dome on the aim line there: the bridge follows the cue); the hand's closed bridge (stage: a
finger loop over the cue) keeps the cue from lifting off the V; the descent ends exactly on the address posture
(_raised: a jump there kicked the feet sideways); the cue's wrist holds its direction in the stroke by damping
(STROKE_GAINS); plans keep BALL_GAP from the balls; each posture's speed table and aim offsets (aim_bias: phi, a
and b as c0 + c1 V, b also per template) come from a calibration on other shots (screen/measure_stroke.py --roundY); run_cap limits a stroke's
mean acceleration (a short backswing near a cushion strokes slower: max_speed); a steep cue's front keeps
CUE_FRONT_GAP from the rail. The cue extender is out (the wrist cannot hold the long cue level). Kin.fit is a bounded
Levenberg-Marquardt (~10 ms); plan_reach tries one template per bridge length, support and grip. reach_table():
feasible() on the empty table on a 5 cm x 5 deg grid (build_reach_table -> reach_table.npz) with a box rule for the
balls.

Round A (stance a, 10-26: a player's stance): the closed bridges, on the cloth ("cloth": the hand's V block on a
taller base) and on the rail top ("hand": the cue ball nearer the cushion, a shorter backswing allowed, SWING_MIN),
are played as a player stands (PLAYER): the left foot ahead of the right (stage.CARRY_LEGS; the rest keeps the
walking stance and round Y's stroke: on these feet it lands too few, stage.py), the trunk leaning at most TILT_MAX,
the knees bent, the head over the cue line, the grip point hanging plumb below the elbow with the elbow's axis across
the cue's vertical plane (fit_address's player tasks), and a
pendulum stroke: the right elbow alone swings, the loose grip lets the cue slide through the closed bridge (_pendulum:
the grip point's path through the groove sets the dome's), the feed-forward's change along the swing from a point-mass
cue at the grip (kin_point), the look-and-correct once and no corrections in the stroke. The robot's head stays
~0.2-0.3 m over the cue (the G1's head, the grip under the elbow and the bridge on the line do not all fit lower). The
way from CARRY is the hand's (a joint blend to the pre-address, the descent).

Deterministic: no randomness; the same shot gives the same rows.
"""
from __future__ import annotations

import copy
import functools
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation, Slerp

import stage as ST
from kit import grip

HERE = Path(__file__).resolve().parent
BODY = ST.BODY
JOINTS = ST.JOINTS
LEGS, WAIST, ARMS = ST.GROUPS["legs"], ST.GROUPS["waist"], ST.GROUPS["arms"]
L_ARM, R_ARM = ARMS[:7], ARMS[7:]
CALIBRATION = HERE / "stroke_calibration.json"   # commanded -> measured speed per bridge (screen/measure_stroke.py)


class Infeasible(Exception):
    """plan() cannot make this stroke (the reason in its message)."""


# ---------------------------------------------------------------- the templates
# Per bridge: the robot's floor point `back` m behind the contact point and `left` m to the left of the cue line,
# facing `yaw` rad from the shot direction (+ = left; the closed stance turns the body towards the cue line); the cue
# elevation theta (deg); the dome at address (xi_a), the groove (xi_g), the backswing (xi_b) and the follow-through's
# end (xi_f), m behind the contact point; the IK's seed (waist and arms). Found by a screen of grips x stances
# (docs/screening/billiards_g1/step0/summary.md): the right arm's joint rates along the stroke, collision-free.
TEMPLATES = {
    "hand": {"back": 0.62, "left": 0.28, "yaw": -0.8, "theta": 6.0, "xi_a": 0.04, "xi_g": 0.30, "xi_b": 0.17,
             "xi_f": -0.15, "seed": {"waist_pitch_joint": 0.25, "waist_yaw_joint": 0.4,
                                     "right_shoulder_pitch_joint": 0.4, "right_elbow_joint": 0.0,
                                     "left_shoulder_pitch_joint": -0.6, "left_shoulder_roll_joint": -0.3,
                                     "left_elbow_joint": 0.8}},
    "rest": {"back": 1.05, "left": 0.32, "yaw": -0.8, "theta": 6.0, "xi_a": 0.04, "xi_g": 0.25, "xi_b": 0.17,
             "xi_f": -0.15, "seed": {"waist_pitch_joint": 0.25, "waist_yaw_joint": 0.4,
                                     "right_shoulder_pitch_joint": 0.4, "right_elbow_joint": 0.0,
                                     "left_shoulder_pitch_joint": 0.0, "left_shoulder_roll_joint": 0.3,
                                     "left_elbow_joint": 0.3}},
}
BRIDGES = ST.BRIDGES                              # (round 1's fixed TEMPLATES: the hand and the rest only)
PLAYER = ("cloth", "hand")                        # the bridges played from a player's stance with a pendulum stroke
WAIST_RANGE = {12: (-1.2, 1.2), 13: (-0.05, 0.05), 14: (-0.05, 0.52)}   # yaw, roll (kept level), pitch
# the plan's gains: legs, waist and the left arm stiff (they hold still); the right arm stiff until the forward
# stroke (the cue's 0.9-1.2 m lever turns a wrist's 0.01 rad into 1 cm), soft for it (a 10 ms zero-order-hold target at
# kp x qd x 5 ms would saturate the 5 N m wrists)
GAINS = (np.r_[[800.0] * 12, [400.0] * 3, [300.0] * 7, [300.0] * 7],
         np.r_[[20.0] * 12, [12.0] * 3, [8.0] * 7, [8.0] * 7])
STROKE_GAINS = (np.r_[GAINS[0][:22], [100.0, 100.0, 100.0, 100.0, 60.0, 80.0, 80.0]],  # the cue's arm soft (the
                np.r_[GAINS[1][:22], [6.0, 6.0, 6.0, 6.0, 3.0, 8.0, 8.0]])           # bridge's keeps its gains: a
                # switch just before the stroke lets its held load go and the rest's head jump sideways); its wrist
                # holds the cue's direction (the rest's head on the cloth does not: a soft wrist lets the cue and the
                # rest swing sideways together), more by its damping than its stiffness (a 10 ms held target ripples
                # the torque by kp x qd x 5 ms, which at the stroke's ~8 rad/s clips on the 4.8 N m wrist)
PHASES = {"pre": 2.5, "pre_raised": 4.0, "pre_hold": 0.5, "address": 0.8, "address_hold": 1.5, "correct": 0.3,
          "settle": 0.3, "backswing": 0.5, "pause": 0.3, "after": 0.3}   # s
DT = 0.005                                       # the trajectory's sampling (two per 10 ms row: the row is its middle)
IK_MARGIN = 0.04                                 # m: pairs closer than this are seen by the IK's collision terms
CLEAR = 0.006                                    # m: the IK keeps every pair of the robot and its tools this far apart
CLEAR_WORLD = 0.015                              # m: ... and the robot this far from the table and the balls
CLEAR_TOOL = 0.004                               # m: ... and the cue and the bridge this far from them
                                                 # and the balls (the motion's tracking errors are a few millimetres)


# ---------------------------------------------------------------- the kinematic model
@functools.lru_cache(maxsize=32)
def kin_model(bridge: str, grip_m: float | None = None, ext_m: float = 0.0):
    """The robot alone (floating base, the library's robot_only_xml with its self-collision pairs) holding the cue and
    the bridge rigidly at the welds' poses (their mass, inertia and geoms; stage.cue_xml, stage.bridge_xml), the held
    tools' pairs with the body (stage.held_pairs), every pair seen IK_MARGIN ahead; the sites the IK aims: cue_dome
    (the cue's frame: the dome centre, x along the cue) and groove (the bridge's frame)."""
    root = ET.fromstring(BODY.robot_only_xml(hand=None, fixed_base=False))
    bodies = {b.get("name"): b for b in root.iter("body")}
    asset, inner = ST.cue_xml(ext_m)
    for el in ET.fromstring(f'<a>{asset}<material name="bridge" rgba="0.75 0.75 0.78 1"/></a>'):
        root.find("asset").append(el)
    for name, hand, (p, q), xml, site in (("cue", "right_wrist_yaw_link", ST.cue_hold(bridge, grip_m), inner,
                                           "cue_dome"),
                                          ("bridge", "left_wrist_yaw_link", ST.bridge_hold(bridge),
                                           ST.bridge_xml(bridge), "groove")):
        bodies[hand].append(ET.fromstring(f'<body name="{name}" pos="{ST._fmt(p)}" quat="{ST._fmt(q)}">{xml}'
                                          f'<site name="{site}" size="0.01"/></body>'))
    if root.find("contact") is None:
        ET.SubElement(root, "contact")
    ST.held_pairs(root, "cue", "right_wrist_yaw_link")             # (it takes the tools' colliding geoms)
    ST.held_pairs(root, "bridge", "left_wrist_yaw_link")
    for b in root.iter("body"):
        if b.get("name") in ("cue", "bridge"):
            for g in b.iter("geom"):
                g.set("contype", "0")
                g.set("conaffinity", "0")
    # the table (where it stands) and the balls (mocap, PARK until placed): the IK keeps clear of them
    wb = root.find("worldbody")
    for el in ET.fromstring(f"<a>{ST.table_xml()}{ST.balls_xml()}</a>"):
        wb.append(el)
    mats = '<a><material name="cloth" rgba="0 0.4 0.2 1"/><material name="rail" rgba="0.4 0.2 0.1 1"/></a>'
    for el in ET.fromstring(mats):
        root.find("asset").append(el)
    for g in wb.iter("geom"):
        if g.get("name", "").startswith(("table_", "rail_", "ball_")):
            g.set("contype", "0")
            g.set("conaffinity", "0")
    robot = [g.get("name") for g in root.iter("geom") if g.get("name", "") and "_sc" in g.get("name")]
    tool_bodies = [b for b in root.iter("body") if b.get("name") in ("cue", "bridge")]
    tools = [g.get("name") for b in tool_bodies for g in b.iter("geom") if g.get("name") != "cue_dome"]
    head = {"bridge_foot_l", "bridge_foot_r", "bridge_head", "bridge_vl", "bridge_vr"} if bridge == "rest" else \
        {"bridge_base", "bridge_vl", "bridge_vr"}            # the parts that stand on the table by design
    table = ["table_bed", "rail_l", "rail_r", "rail_b", "rail_t"]
    con = root.find("contact")
    pairs = [(a, b) for a in table for b in robot + tools if b not in head]       # the rest's head stands there
    pairs += [(f"ball_{k}", b) for k in ST.BALLS for b in robot + tools]
    for i, (a, b) in enumerate(pairs):
        con.append(ET.Element("pair", name=f"world_{'tool_' if b in tools else ''}{i}", geom1=a, geom2=b))
    for pr in con.iter("pair"):
        pr.set("margin", str(IK_MARGIN))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def _rot_error(Rc, Rt, axes) -> np.ndarray:
    """The small rotation that turns frame Rc's axes `axes` onto Rt's (for the IK: J's rotational rows map to it).
    The sum of axis cross products counts a turn twice when three axes are aligned and the turn about the third
    axis twice when two are; scaled back, the Gauss-Newton steps converge instead of overshooting."""
    e = sum(_cross(Rc[:, k], Rt[:, k]) for k in axes)
    if len(axes) == 3:
        return 0.5 * e
    if len(axes) == 2:
        a = Rc[:, 3 - sum(axes)]
        return e - 0.5 * a * (a @ e)
    return e


def _cross(a, b) -> np.ndarray:
    """a x b for 3-vectors (np.cross's overhead dominates the IK's small products)."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


class Kin:
    """Forward and inverse kinematics and dynamics on kin_model(bridge): the base free, 29 joints in the arbiter's
    order. A task is (site | "com" | "joints" | "clear" | a player's (_player_rows), pos, R, rot_axes, weight): a
    site's position and the axes rot_axes of its frame aligned with R's; the centre of mass's floor point; {joint
    index: target}; every pair at least pos apart. model: a copy of kin_model's to use (kin_point)."""

    def __init__(self, bridge: str, grip_m: float | None = None, ext_m: float = 0.0, model=None):
        self.bridge, self.grip, self.ext = bridge, grip_m, float(ext_m)
        self.m = m = kin_model(bridge, grip_m, float(ext_m)) if model is None else model
        self.d = mujoco.MjData(m)
        self.mocap = {k: int(m.body_mocapid[m.body(f"ball_{k}").id]) for k in ST.BALLS}
        self.place_balls({})
        jid = [m.joint(j).id for j in JOINTS]
        self.qadr = np.array([m.jnt_qposadr[i] for i in jid])
        self.vadr = np.array([m.jnt_dofadr[i] for i in jid])
        self.lo, self.hi = m.jnt_range[jid, 0].copy(), m.jnt_range[jid, 1].copy()
        self.base = m.body("pelvis").id
        self.site = {n: m.site(n).id for n in ("left_foot", "right_foot", "cue_dome", "groove", "imu_in_pelvis",
                                                "head_center")}
        pair_of = {}
        for i in range(m.npair):
            g1, g2 = int(m.pair_geom1[i]), int(m.pair_geom2[i])
            pair_of[(g1, g2)] = pair_of[(g2, g1)] = i
        self.pair_of = pair_of
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, i) or "" for i in range(m.npair)]
        self.world_pair = np.array([n.startswith("world_") for n in names])
        self.tool_pair = np.array([n.startswith("world_tool_") for n in names])      # the cue and the bridge: CLEAR
        self.ball_pair = np.array([any(m.geom(int(g[i])).name.startswith("ball_") for g in (m.pair_geom1, m.pair_geom2))
                                   for i in range(m.npair)])
        self.table = {g: (m.geom_pos[g].copy(), m.geom_quat[g].copy()) for g in range(m.ngeom)
                      if m.geom(g).name.startswith(("table_", "rail_"))}
        m.geom_sameframe[list(self.table)] = 0            # their frames computed in full (place_table turns them)

    def place_table(self, at=None, phi: float = 90.0) -> None:
        """The table moved so that its point at (x, y) is at REF_BALL and its direction phi (deg) along +x (a template
        fitted at a real place on the table); at None: the table where it stands."""
        a = 0.0 if at is None else -math.radians(phi)
        Rz = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        qz = np.array([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)])
        for g, (p0, q0) in self.table.items():
            self.m.geom_pos[g] = p0 if at is None else np.r_[np.array(REF_BALL) + Rz @ (p0[:2] - at), p0[2]]
            mujoco.mju_mulQuat(self.m.geom_quat[g], qz, q0)

    def place_balls(self, pos: dict) -> None:
        """The balls at pos (x, y); the others parked."""
        for k, mc in self.mocap.items():
            xy = pos.get(k)
            self.d.mocap_pos[mc] = ST.PARK if xy is None else (xy[0], xy[1], ST.BALL_Z)

    def set(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def pose(self, site):
        i = self.site[site]
        return self.d.site_xpos[i].copy(), self.d.site_xmat[i].reshape(3, 3).copy()

    def com(self):
        return self.d.subtree_com[self.base].copy()

    def clearance(self, d_min):
        """(J, e) rows pushing apart every pair closer than d_min at the current pose (MuJoCo's collision detection
        with the pairs' IK_MARGIN): d(dist)/dv = n . (J(body2, p) - J(body1, p)), e = d_min - dist."""
        m, d = self.m, self.d
        mujoco.mj_collision(m, d)
        J, e = [], []
        j1, j2 = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist >= d_min:
                continue
            mujoco.mj_jac(m, d, j1, None, c.pos, int(m.geom_bodyid[c.geom[0]]))
            mujoco.mj_jac(m, d, j2, None, c.pos, int(m.geom_bodyid[c.geom[1]]))
            J.append(c.frame[:3] @ (j2 - j1))
            e.append(d_min - c.dist)
        return (np.array(J), np.array(e)) if J else (np.zeros((0, m.nv)), np.zeros(0))

    def min_clearance(self, world: bool = False):
        """(distance, geom names) of the closest pair within IK_MARGIN at the current pose (inf if none): of the
        robot and its tools (world=False) or of them and the table and the balls (world=True)."""
        return self.min_clearances()[int(world)]

    def min_clearances(self):
        """(min_clearance(False), min_clearance(True), the closest pair with a ball) from one collision pass."""
        m, d = self.m, self.d
        mujoco.mj_collision(m, d)
        best = [(math.inf, None), (math.inf, None), (math.inf, None)]
        name = lambda g: m.geom(g).name or m.body(m.geom_bodyid[g]).name
        for i in range(d.ncon):
            c = d.contact[i]
            k = self.pair_of.get((int(c.geom[0]), int(c.geom[1])))
            if k is None:
                continue
            for w in (1, 2) if self.ball_pair[k] else (int(bool(self.world_pair[k])),):
                if c.dist < best[w][0]:
                    best[w] = (float(c.dist), (name(c.geom[0]), name(c.geom[1])))
        return best

    def _rows(self, tasks):
        """(J, e) of a list of tasks at the current state (e = target - value, both weighted)."""
        m, d = self.m, self.d
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        J, e = [], []
        for site, pos, Rt, axes, w in tasks:
            if site in ("foot_flat", "feet_rel", "com_feet"):
                Jx, ex = self._feet_rows(site, pos, Rt)
                J.append(w * Jx)
                e.append(w * ex)
                continue
            if site == "joints":
                for j, v in pos.items():
                    row = np.zeros(m.nv)
                    row[self.vadr[j]] = w
                    J.append(row[None])
                    e.append(np.array([w * (v - d.qpos[self.qadr[j]])]))
                continue
            if site == "clear":
                Jc, ec = self.clearance(pos)
                J.append(w * Jc)
                e.append(w * ec)
                continue
            if site in PLAYER_TASKS:
                Jx, ex = self._player_rows(site, pos, w)
                J += Jx
                e += ex
                continue
            if site == "pelvis_z":                    # the pelvis's height
                i = self.site["imu_in_pelvis"]
                mujoco.mj_jacSite(m, d, jp, jr, i)
                J.append(w * jp[2:3])
                e.append(np.array([w * (pos - d.site_xpos[i][2])]))
                continue
            if site == "com":
                jc = np.zeros((3, m.nv))
                mujoco.mj_jacSubtreeCom(m, d, jc, self.base)
                J.append(w * jc[:2])
                e.append(w * (np.asarray(pos) - d.subtree_com[self.base][:2]))
                continue
            i = self.site[site]
            mujoco.mj_jacSite(m, d, jp, jr, i)
            if pos is not None:
                J.append(w * jp)
                e.append(w * (np.asarray(pos) - d.site_xpos[i]))
            if Rt is not None:
                Rc = d.site_xmat[i].reshape(3, 3)
                J.append(w * jr)
                e.append(w * _rot_error(Rc, np.asarray(Rt), axes))
        return np.vstack(J) if J else np.zeros((0, m.nv)), np.concatenate(e) if e else np.zeros(0)

    def _feet_rows(self, kind, pos, Rt):
        """Tasks that leave the stance free: foot_flat (the right foot at height pos, level), feet_rel (the left
        foot at offset pos and rotation Rt in the right foot's frame), com_feet (the centre of mass over the feet's
        midpoint, pos m ahead along the right foot's x)."""
        m, d = self.m, self.d
        jl, jrl = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        jr, jrr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        il, ir = self.site["left_foot"], self.site["right_foot"]
        mujoco.mj_jacSite(m, d, jl, jrl, il)
        mujoco.mj_jacSite(m, d, jr, jrr, ir)
        pl, pr = d.site_xpos[il], d.site_xpos[ir]
        Rl, Rr = d.site_xmat[il].reshape(3, 3), d.site_xmat[ir].reshape(3, 3)
        if kind == "foot_flat":
            return np.vstack([jr[2:3], jrr]), np.r_[pos - pr[2], _cross(Rr[:, 2], (0.0, 0.0, 1.0))]
        if kind == "feet_rel":
            o = Rr @ np.asarray(pos)
            sk = np.array([[0.0, -o[2], o[1]], [o[2], 0.0, -o[0]], [-o[1], o[0], 0.0]])
            Rt_w = Rr @ np.asarray(Rt)
            return (np.vstack([jl - jr + sk @ jrr, jrl - jrr]),
                    np.r_[-(pl - pr - o), _rot_error(Rl, Rt_w, (0, 1, 2))])
        jc = np.zeros((3, m.nv))
        mujoco.mj_jacSubtreeCom(m, d, jc, self.base)
        target = 0.5 * (pl + pr)[:2] + pos * Rr[:2, 0]
        return jc[:2] - 0.5 * (jl + jr)[:2], target - d.subtree_com[self.base][:2]

    def _player_rows(self, kind, pos, w):
        """Rows of a player's stance (weighted lists): head_line (the head over the cue's vertical plane through c
        along u, at height z: pos (c, u, z); the height at half weight), grip_plumb (the grip point hanging plumb below
        the elbow: the G1's palm holds the cue 7 cm ahead of the forearm's line, so a plumb forearm starts the swing
        23 deg forward and leaves it 4 cm of follow-through), elbow_axis (the elbow's axis along pos, across the cue's
        vertical plane: the forearm swings in it), torso_tilt (one-sided: the trunk's z axis at least pos, a cosine,
        up), feet_out (one-sided: every sole corner pos m outside the table bed's footprint; the bed is a block down to
        the floor, and the IK's pairs push a sole under it down, into the floor)."""
        m, d = self.m, self.d
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        J, e = [], []
        if kind == "head_line":
            c, u, z = pos
            n = np.array([-u[1], u[0], 0.0]) / math.hypot(u[0], u[1])
            i = self.site["head_center"]
            mujoco.mj_jacSite(m, d, jp, None, i)
            p = d.site_xpos[i]
            J += [w * (n @ jp)[None], 0.5 * w * jp[2:3]]
            e += [np.array([-w * (n @ (p - c))]), np.array([0.5 * w * (z - p[2])])]
        elif kind == "grip_plumb":
            jid = m.joint("right_elbow_joint").id
            a, (pd, Rd) = d.xanchor[jid].copy(), self.pose("cue_dome")
            P = pd - (self.grip if self.grip is not None else ST.GRIP[self.bridge]) * Rd[:, 0]
            j2 = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp, None, a, m.jnt_bodyid[jid])
            mujoco.mj_jac(m, d, j2, None, P, m.body("cue").id)
            v = a - P
            J.append(w * (jp - j2))
            e.append(w * (np.array([0.0, 0.0, np.linalg.norm(v)]) - v))
        elif kind == "elbow_axis":                    # the axis a along n: a x n -> 0
            jid = m.joint("right_elbow_joint").id
            a = d.xaxis[jid]
            mujoco.mj_jacBody(m, d, None, jr, m.jnt_bodyid[jid])
            J.append(w * (_skew(pos) @ _skew(a) @ jr))
            e.append(-w * _cross(a, pos))
        elif kind == "torso_tilt":
            b = m.body("torso_link").id
            z = d.xmat[b].reshape(3, 3)[:, 2]
            if z[2] < pos:
                mujoco.mj_jacBody(m, d, None, jr, b)
                J.append(w * (_cross(z, (0.0, 0.0, 1.0)) @ jr)[None])
                e.append(np.array([w * (pos - z[2])]))
        elif kind == "feet_out":
            g = m.geom("table_bed").id                # (in its frame: place_table turns it)
            Rg, c0, h = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g][:2]
            for f in ("left_ankle_roll_link", "right_ankle_roll_link"):
                b = m.body(f).id
                for pt in FOOT_CORNERS @ d.xmat[b].reshape(3, 3).T + d.xpos[b]:
                    loc = Rg.T @ (pt - c0)
                    o = np.abs(loc[:2]) - h           # > 0 outside along that axis
                    k = int(np.argmax(o))
                    if o[k] < pos:
                        mujoco.mj_jac(m, d, jp, None, pt, b)
                        J.append(w * np.sign(loc[k]) * (Rg[:, k] @ jp)[None])
                        e.append(np.array([w * (pos - o[k])]))
        return J, e

    def feet_out(self) -> float:
        """How far the soles' corners are outside the table bed's footprint, the closest (m; < 0: under the table)."""
        m, d = self.m, self.d
        g = m.geom("table_bed").id
        Rg, c0, h = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g][:2]
        out = []
        for f in ("left_ankle_roll_link", "right_ankle_roll_link"):
            b = m.body(f).id
            out += [float(np.max(np.abs((Rg.T @ (pt - c0))[:2]) - h))
                    for pt in FOOT_CORNERS @ d.xmat[b].reshape(3, 3).T + d.xpos[b]]
        return min(out)

    def solve(self, qpos0, levels, q_nom, iters=60, margin=0.03, lam=1e-4, step=0.15, k_nom=0.3, frozen=()):
        """Damped-least-squares IK of a task hierarchy: each level of `levels` (lists of tasks) in the null space of
        the ones before, then the joints pulled towards q_nom. frozen: joint indices and "base" (its six dofs), kept.
        Joints stay in their ranges less `margin`: one at a bound that the step would push past is held (an active
        set). Returns (qpos, the residual of each level)."""
        m = self.m
        nv = m.nv
        qpos = np.array(qpos0, float)
        lo, hi = self.lo + margin, self.hi - margin
        free0 = np.ones(nv, bool)
        for j in frozen:
            free0[list(range(6)) if j == "base" else [self.vadr[j]]] = False
        movable = free0[self.vadr]
        for _ in range(iters):
            self.set(qpos)
            q = qpos[self.qadr]
            free = free0.copy()
            for _ in range(3):
                dv = self._step(levels, q, q_nom, free, lam, k_nom)
                stuck = ((q <= lo + 1e-9) & (dv[self.vadr] < 0)) | ((q >= hi - 1e-9) & (dv[self.vadr] > 0))
                if not stuck.any():
                    break
                free[self.vadr[stuck]] = False
            n = np.abs(dv).max()
            if n > step:
                dv *= step / n
            mujoco.mj_integratePos(m, qpos, dv, 1.0)
            qpos[self.qadr[movable]] = np.clip(qpos[self.qadr], lo, hi)[movable]   # (a frozen joint stays as given)
        self.set(qpos)
        return qpos, [float(np.linalg.norm(self._rows(t)[1])) for t in levels]

    def _step(self, levels, q, q_nom, free, lam, k_nom):
        nv = self.m.nv
        dv = np.zeros(nv)
        N = np.diag(free.astype(float))
        for tasks in levels:
            J, e = self._rows(tasks)
            if not len(e):
                continue
            Jn = J @ N
            Jp = Jn.T @ np.linalg.inv(Jn @ Jn.T + lam * np.eye(len(e)))
            dv = dv + N @ (Jp @ (e - J @ dv))
            N = N @ (np.eye(nv) - Jp @ Jn)
        post = np.zeros(nv)
        post[self.vadr] = k_nom * (np.asarray(q_nom) - q)
        return dv + N @ post

    def fit(self, q0, tasks, q_nom=None, w_nom=0.003, clear=CLEAR, w_clear=20.0, margin=0.02, lo=None, hi=None,
            iters=150):
        """Bounded nonlinear least squares over the base (6) and the 29 joints (Levenberg-Marquardt, the steps clipped
        to the joints' ranges): the weighted tasks, every pair kept `clear` apart (a penalty w_clear (clear - dist) on
        each closer pair), the joints pulled towards q_nom. Returns (qpos, {"task": the tasks' residual norm, "clear":
        the closest pair's distance})."""
        m, d = self.m, self.d
        nv = m.nv
        q0 = np.array(q0, float)
        lo = (self.lo if lo is None else np.asarray(lo, float)) + margin
        hi = (self.hi if hi is None else np.asarray(hi, float)) - margin
        lb, ub = np.full(nv, -np.inf), np.full(nv, np.inf)
        base0 = q0[self.qadr]
        lb[self.vadr], ub[self.vadr] = np.minimum(lo - base0, 0.0), np.maximum(hi - base0, 0.0)
        nom = None if q_nom is None else np.asarray(q_nom, float)
        jn = np.zeros((len(JOINTS), nv))
        jn[np.arange(len(JOINTS)), self.vadr] = w_nom
        j1, j2 = np.zeros((3, nv)), np.zeros((3, nv))

        def qpos_of(x):
            q = q0.copy()
            mujoco.mj_integratePos(m, q, x, 1.0)
            return q

        def both(x):                                  # residual r = value - target: dr/dv = J (MuJoCo's)
            self.set(qpos_of(x))
            J, e = self._rows(tasks)
            pen = {}                                  # pair -> (penalty, its row): the deepest contact of each
            mujoco.mj_collision(m, d)
            for i in range(d.ncon):
                c = d.contact[i]
                k = self.pair_of.get((int(c.geom[0]), int(c.geom[1])))
                cl = None if k is None else clear if not self.world_pair[k] else \
                    CLEAR_TOOL if self.tool_pair[k] else CLEAR_WORLD
                if k is None or c.dist >= cl or (k in pen and w_clear * (cl - c.dist) <= pen[k][0]):
                    continue
                mujoco.mj_jac(m, d, j1, None, c.pos, int(m.geom_bodyid[c.geom[0]]))
                mujoco.mj_jac(m, d, j2, None, c.pos, int(m.geom_bodyid[c.geom[1]]))
                pen[k] = (w_clear * (cl - c.dist), -w_clear * (c.frame[:3] @ (j2 - j1)))
            r, Jr = [-e, np.array([v for v, _ in pen.values()])], [J, np.array([row for _, row in pen.values()])]
            if nom is not None:
                r.append(w_nom * (d.qpos[self.qadr] - nom))
                Jr.append(jn)
            return np.concatenate(r), np.vstack([j.reshape(-1, nv) for j in Jr])

        x = np.zeros(nv)
        r, Jm = both(x)
        cost, lam = r @ r, 1e-3
        for _ in range(iters):
            H, g = Jm.T @ Jm, Jm.T @ r
            free = ~(((x <= lb) & (g > 0.0)) | ((x >= ub) & (g < 0.0)))    # a joint at a bound pushed past it: held
            Hf = H[np.ix_(free, free)]
            dx = np.zeros(nv)
            dx[free] = np.linalg.solve(Hf + lam * (np.diag(np.diag(Hf)) + 1e-9 * np.eye(len(Hf))), -g[free])
            x_new = np.clip(x + dx, lb, ub)
            r_new, J_new = both(x_new)
            c_new = r_new @ r_new
            if c_new < cost:
                done = cost - c_new <= 1e-12 + 1e-9 * cost
                x, r, Jm, cost, lam = x_new, r_new, J_new, c_new, max(lam / 3.0, 1e-9)
                if done:
                    break
            else:
                lam *= 5.0
                if lam > 1e8:
                    break
        q = qpos_of(x)
        self.set(q)
        return q, {"task": float(np.linalg.norm(self._rows(tasks)[1])), "clear": self.min_clearance()[0],
                   "clear_world": self.min_clearance(world=True)[0]}


@functools.lru_cache(maxsize=32)
def kin(bridge: str, grip_m: float | None = None, ext_m: float = 0.0) -> Kin:
    return Kin(bridge, None if grip_m is None else round(float(grip_m), 6), round(float(ext_m), 6))


@functools.lru_cache(maxsize=8)
def kin_point(bridge: str, grip_m: float, s_g: float) -> Kin:
    """kin(bridge, grip_m) with the cue a point mass at the grip carrying its share there (the groove s_g m behind the
    dome carries the rest; the loop holds the cue down when its centre of mass is behind the grip): the pendulum's
    feed-forward (the loose grip does not turn the real cue with the forearm, as the welded kin cue turns)."""
    m = copy.deepcopy(kin_model(bridge, grip_m, 0.0))
    b = m.body("cue").id
    s_cm = -float(m.body_ipos[b][0])
    m.body_mass[b] *= (s_cm - s_g) / (grip_m - s_g)
    m.body_ipos[b] = (-grip_m, 0.0, 0.0)
    m.body_inertia[b] = (1e-6, 1e-6, 1e-6)
    return Kin(bridge, grip_m, model=m)


def _skew(v) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


# ---------------------------------------------------------------- the shot's geometry
def shot_frame(ball, phi_deg, theta_deg, a=0.0, b=0.0):
    """(c, u, right, up): the dome centre at the contact and the cue's axes, for a stroke at the ball (x, y): the dome
    sphere touches the ball sphere (|c - ball| = R + TIP_R) with c's offset across the axis R (a right + b up)."""
    ph, th = math.radians(phi_deg), math.radians(theta_deg)
    u = np.array([math.cos(th) * math.cos(ph), math.cos(th) * math.sin(ph), -math.sin(th)])
    right = np.cross(u, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, u)
    B = np.array([ball[0], ball[1], ST.BALL_Z])
    rr = ST.R + ST.TIP_R
    off = ST.R * (a * right + b * up)
    c = B + off - math.sqrt(rr * rr - off @ off) * u
    return c, u, right, up


def stance_of(bridge: str, c, phi_deg) -> tuple:
    """The template's stance (x, y, yaw) for a cue line through c at azimuth phi."""
    T = TEMPLATES[bridge]
    ph = math.radians(phi_deg)
    xh, yh = np.array([math.cos(ph), math.sin(ph)]), np.array([-math.sin(ph), math.cos(ph)])
    p = np.asarray(c)[:2] - T["back"] * xh + T["left"] * yh
    return float(p[0]), float(p[1]), float(ph + T["yaw"])


def ready_kin(K: Kin, bridge: str, stance, grip_m: float | None = None) -> np.ndarray:
    """The kin model's qpos of the robot standing ready at stance (the stage's settled CARRY, moved there)."""
    W = ST.world(bridge, K.ext)
    W.place(stance, {}, K.grip if grip_m is None else grip_m)
    q = np.zeros(K.m.nq)
    q[0:7] = W.d.qpos[W.root:W.root + 7]
    q[K.qadr] = W.d.qpos[W.arb.qadr]
    return q


@functools.lru_cache(maxsize=32)
def carry_feet(bridge: str, grip_m: float | None = None, ext_m: float = 0.0):
    """CARRY's feet: (the right foot's (x, y, yaw) at stance (0, 0, 0), the left foot's offset and rotation in the
    right foot's frame, the feet's height)."""
    K = kin(bridge, grip_m, ext_m)
    sx, sy = ST.SETTLE_AT                             # away from the table (placed inside it, the robot is pushed)
    K.set(ready_kin(K, bridge, (sx, sy, 0.0), grip_m))
    (pl, Rl), (pr, Rr) = K.pose("left_foot"), K.pose("right_foot")
    return (float(pr[0] - sx), float(pr[1] - sy), math.atan2(Rr[1, 0], Rr[0, 0])), Rr.T @ (pl - pr), Rr.T @ Rl, \
        float(pr[2])


def stance_from(bridge: str, grip_m, q, ext_m: float = 0.0) -> tuple:
    """The stance (x, y, yaw) whose CARRY has its feet where the posture q has them."""
    K = kin(bridge, grip_m, ext_m)
    (x0, y0, yaw0), _, _, _ = carry_feet(bridge, grip_m, ext_m)
    K.set(q)
    pr, Rr = K.pose("right_foot")
    yaw = math.atan2(Rr[1, 0], Rr[0, 0]) - yaw0
    c, s = math.cos(yaw), math.sin(yaw)
    return float(pr[0] - (c * x0 - s * y0)), float(pr[1] - (s * x0 + c * y0)), float(yaw)


# A player's stance (PLAYER bridges): the teleport puts the robot down in CARRY on the walking policy's stance (the
# feet side by side); the reference player steps into a player's stance with its joints (10-27, the user's: what is
# not the teleport is the player's own): the right foot stays put, the left goes 22 cm straight ahead (the stance as
# wide as the walking one, 24 cm: with the weight over the right sole the left sole comes down flat at most 26 cm out,
# the ankle's roll range of +-15 deg ending; billiards_g1-6's 34 cm stance needed it on its edge after a deep knee
# bend, and the robot fell or its right foot slid 2 cm), the legs at PLAYER_LEGS (the pelvis upright over the feet's
# middle at billiards_g1-6's height, the knees bent 0.51 and 0.50 rad: a straight knee is at its range's end, where
# the legs' IK along the way to the address jumps). The rest is played from the walking stance (on a player's feet its
# strokes landed 35-65 %).
PLAYER_LEGS = (-0.4176, -0.0126, 0.0098, 0.5105, -0.0914, 0.0163, -0.0548, -0.0159, 0.0049, 0.5049, -0.4488, 0.0168)
STEP_T = (2.0, 0.4, 0.8, 0.4, 1.5)                # s: the weight onto the right foot (quasi-static: faster, the centre
                                                   # of mass came over the right sole too fast to stop there, the
                                                   # sole's +-3 cm of centre of pressure too little to brake it), the
                                                   # left foot up, ahead, down to STEP_HOVER, the weight back between
                                                   # the feet (the way to the address from the right foot passed the
                                                   # support's edge; in 1 s the push off the right sole needed its
                                                   # centre of pressure 6 cm out: it fell)
STEP_LAND = 0.5                                    # s: the left foot down the last STEP_HOVER as the weight comes back
STEP_UP, STEP_HOVER = 0.04, 0.01                   # m: the left sole up this far; its swing ending this far above the
                                                   # floor (the right leg sags ~7 mm under the whole weight: a swing
                                                   # planned to the floor hit it early and pushed the right foot off)
STEP_CLEAR = 0.01                                  # m: the body and its tools this far from the table while it steps
STEP_SINK = 0.03                                   # m: a step whose pelvis goes further down on the right foot is
                                                   # refused (Infeasible): kept clear of the table, it sank 9 cm and fell
STEP_KNEE = 0.25                                   # rad: the left knee bent this much where the left foot comes down,
                                                   # which sets the pelvis's height there (with the weight over the
                                                   # right foot, at its height before the step, the left leg's reach
                                                   # ends short of the floor; straight, the IK jumps)
SOLE_MID = np.array([0.035, 0.0, 0.0])            # the sole's middle in the foot site's frame (FOOT_CORNERS)
STEP_IN = 0.005                                    # m: on the right foot alone the centre of mass this far inside its
                                                   # sole's middle (towards the left foot)
STEP_ARM = {JOINTS.index("right_shoulder_roll_joint"): -0.1}    # rad: the right arm in while it steps (out at -0.45
                                                   # the cue's butt swept into the table's bed in 4 of 16 stances;
                                                   # CARRY's -0.2 in 1; -0.1 none, the body >= 10 mm clear)


def player_set(K: Kin, q_ready) -> np.ndarray:
    """The posture the step from q_ready ends in: the legs at PLAYER_LEGS, q_ready's other joints, the base where the
    right foot stays put."""
    K.set(q_ready)
    pr, Rr = K.pose("right_foot")
    q = np.array(q_ready, float)
    q[K.qadr[:12]] = PLAYER_LEGS
    K.set(q)
    p2, R2 = K.pose("right_foot")
    Rt = Rr @ R2.T
    q[0:3] = pr + Rt @ (q[0:3] - p2)
    q[3:7] = ST._quat(Rt @ mujoco_quat_mat(q[3:7]))
    return q


@functools.lru_cache(maxsize=32)
def stance_feet(bridge: str, grip_m: float | None = None, ext_m: float = 0.0):
    """carry_feet for the stance a stroke is played from: a player's (player_set) with the PLAYER bridges."""
    if bridge not in PLAYER:
        return carry_feet(bridge, grip_m, ext_m)
    K = kin(bridge, grip_m, ext_m)
    sx, sy = ST.SETTLE_AT
    K.set(player_set(K, ready_kin(K, bridge, (sx, sy, 0.0), grip_m)))
    (pl, Rl), (pr, Rr) = K.pose("left_foot"), K.pose("right_foot")
    return (float(pr[0] - sx), float(pr[1] - sy), math.atan2(Rr[1, 0], Rr[0, 0])), Rr.T @ (pl - pr), Rr.T @ Rl, \
        float(pr[2])


def _step(K: Kin, bridge: str, q_ready) -> list:
    """The step into a player's stance from q_ready (PLAYER bridges), kin postures every DT: the weight over the right
    sole (both feet down, the legs re-solved for them), the left sole up STEP_UP, ahead, down to STEP_HOVER and onto
    the floor where player_set has it (each posture solved: the right foot put, the left on its path, the weight over
    the right sole, the pelvis upright, going down from its height to where the left knee bends STEP_KNEE with the
    foot down; it pitched 47 deg left free), the weight back between the feet (player_set) as the foot comes down the
    rest (STEP_LAND); the upper body as in q_ready but STEP_ARM. [] for the rest."""
    q_ready = np.asarray(q_ready, float)
    if bridge not in PLAYER:
        return []
    K.set(q_ready)
    (pl0, Rl0), (pr, Rr), (pp0, Rp0) = K.pose("left_foot"), K.pose("right_foot"), K.pose("imu_in_pelvis")
    q_set = player_set(K, q_ready)
    for j, v in STEP_ARM.items():
        q_set[K.qadr[j]] = v
    K.set(q_set)
    (pl1, Rl1), (_, Rp1) = K.pose("left_foot"), K.pose("imu_in_pelvis")
    over = (pr + Rr @ (SOLE_MID + np.array([0.0, STEP_IN, 0.0])))[:2]
    q = q_ready.copy()
    for j, v in STEP_ARM.items():
        q[K.qadr[j]] = v

    def on_right(q, pl, Rl, z, iters, r=0.0):
        return K.solve(q, [[("clear", STEP_CLEAR, None, (), 1.0)],
                           [("right_foot", pr, Rr, (0, 1, 2), 10.0), ("left_foot", pl, Rl, (0, 1, 2), 10.0),
                            ("com", over, None, (), 10.0)],
                           [("imu_in_pelvis", None, Rp(r), (0, 1, 2), 1.0)] +
                           ([] if z is None else [("pelvis_z", z, None, (), 1.0)])],
                       q[K.qadr], iters=iters, k_nom=0.0, frozen=list(range(12, 29)))[0]
    pelvis = Slerp([0.0, 1.0], Rotation.from_matrix([Rp0, Rp1]))
    Rp = lambda r: pelvis(r).as_matrix()
    q = on_right(q, pl0, Rl0, None, 200)
    K.set(q)
    if pp0[2] - K.pose("imu_in_pelvis")[0][2] > STEP_SINK:
        raise Infeasible(f"the step: the pelvis {(pp0[2] - K.pose('imu_in_pelvis')[0][2]) * 100:.0f} cm down")
    out = _segment(K, q_ready, q, STEP_T[0], [(pl0, Rl0), (pr, Rr)])
    q_d = K.solve(q, [[("right_foot", pr, Rr, (0, 1, 2), 10.0), ("left_foot", pl1, Rl1, (0, 1, 2), 10.0),
                       ("com", over, None, (), 10.0)],
                      [("imu_in_pelvis", None, Rp1, (0, 1, 2), 1.0), ("joints", {3: STEP_KNEE}, None, (), 1.0)]],
                  q[K.qadr], iters=300, k_nom=0.0, frozen=list(range(12, 29)))[0]
    z = []
    for qq in (q, q_d):
        K.set(qq)
        z.append(K.pose("imu_in_pelvis")[0][2])
    turn = Slerp([0.0, 1.0], Rotation.from_matrix([Rl0, Rl1]))
    up, hover = np.array([0.0, 0.0, STEP_UP]), np.array([0.0, 0.0, STEP_HOVER])
    for (a, b, ra, rb), T in zip(((pl0, pl0 + up, 0, 0), (pl0 + up, pl1 + up, 0, 1), (pl1 + up, pl1 + hover, 1, 1)),
                                 STEP_T[1:4]):
        n = int(round(T / DT))
        for i in range(1, n + 1):
            m = float(minjerk(i / n))
            r = ra + m * (rb - ra)
            q = on_right(q, a + m * (b - a), turn(r).as_matrix(), z[0] + r * (z[1] - z[0]), 30, r)
            out.append(q)
    q_down, n = q, int(round(STEP_T[4] / DT))
    for i in range(1, n + 1):
        h = np.array([0.0, 0.0, STEP_HOVER * (1.0 - float(minjerk(min(1.0, i * DT / STEP_LAND))))])
        q = _legs_solve(K, [_blend(K, q_down, q_set, float(minjerk(i / n)))], q, [(pl1 + h, Rl1), (pr, Rr)])[0]
        out.append(q)
    out[-1] = q_set.copy()
    return out


def _shares(K: Kin, path, feet) -> list:
    """The right foot's share of the weight in each posture of a path on the feet (left, right): the centre of mass
    between the soles' middles, projected on the line through them."""
    ml, mr = (p + R @ SOLE_MID for p, R in feet)
    e = (mr - ml)[:2]
    out = []
    for q in path:
        K.set(q)
        out.append(float(np.clip((K.com()[:2] - ml[:2]) @ e / (e @ e), 0.0, 1.0)))
    return out


def elevation(xi_g: float, support_z: float, preload: float = 0.001, bridge: str = "rest", a: float = 0.0,
              b: float = 0.0) -> float:
    """The cue's elevation (deg) that puts the groove xi_g behind the contact point with the bridge standing on a
    support at height support_z (the cloth or the rail top; pressed preload into it), for a stroke at offsets a, b
    (shot_frame: below centre the line drops, so the cue rises more steeply to the same groove): the rest on its feet
    (HEAD_H below the notch, 4 mm behind it), the hand's V block on its base (its front edge; on the cloth the taller
    base, stage.BASE_DROP)."""
    rr = ST.R + ST.TIP_R
    s = math.sqrt(rr * rr - ST.R * ST.R * (a * a + b * b))
    drop = (lambda t: ST.HEAD_H * math.cos(t) - 0.004 * math.sin(t)) if bridge == "rest" else \
        (lambda t: (ST.V_APEX + 0.018 + ST.BASE_DROP[bridge]) * math.cos(t) + 0.012 * math.sin(t))

    def gap(th):
        t = math.radians(th)
        return (ST.BALL_Z + ST.R * b * math.cos(t) + (s + xi_g) * math.sin(t)) - (support_z - preload + drop(t))
    lo, hi = -10.0, 60.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


PLAYER_TASKS = ("head_line", "grip_plumb", "elbow_axis", "torso_tilt", "feet_out")
HEAD_H = 0.2                                       # m: the head aimed this far above the cue line (it gets ~0.16)
TILT_MAX = 55.0                                    # deg: the trunk's lean at most (D16: over 60 deg is a fall)
ARM_ROOM = 0.1                                     # rad: a player's arm joints this far inside their ranges at the
                                                   # address (one at a stop left the look unable to put the bridge's
                                                   # groove back on the line: 4 mm off, the cue 0.4 deg off)
FEET_OUT = 0.05                                    # m: the soles this far outside the table bed's footprint (CARRY at
                                                   # the stance 1 cm clear of it: legal_stance)
ELBOW = JOINTS.index("right_elbow_joint")
ELBOW_ADDR = 0.0                                   # rad: the elbow at the address (room for the swing both ways: it
                                                   # opens to -1.05 rad)
KNEES = 0.25                                       # rad: a player's knees, bent (straight, at its range's end)
PLAYER_W = {"line": 10.0, "head": 2.0, "grip": 3.0, "axis": 2.0, "elbow": 1.0}   # the player tasks' weights (the
                                                   # dome and the groove on the line first; the head, the grip under
                                                   # the elbow and the elbow's axis trade against each other)
PLAYER_SCALE = {"hand": 0.5}                       # a bridge's player tasks' weights scaled: the hand's V on the rail
                                                   # (at 1 the dome and the groove stay 5 mm off the line; at 0.5 they
                                                   # and the feet 1-2 mm; the line's weight doubled instead left the
                                                   # feet 5 mm off CARRY's, which the refit refuses)


def droop(grip_m: float, ext_m: float = 0.0) -> float:
    """How far (rad, + = the tip down) the cue's weight turns it in the sleeve while no bridge holds it (stage.SLEEVE_GAP:
    against the ring, the tip down when its centre of mass is ahead of the grip); 0 without the sleeve."""
    if ST.SLEEVE_GAP is None:
        return 0.0
    return math.copysign(math.atan(ST.SLEEVE_GAP / ST.SLEEVE_HALF), grip_m + ST.cue_inertia(ext_m)[0])


def fit_address(bridge: str, grip_m, c, u, xi_a: float, xi_g: float, q_seed, w_nom: float = 0.003, iters: int = 150,
                ext_m: float = 0.0, lean=None):
    """The address posture for the cue line (c, u) with the stance free: the right foot flat on the floor, the left
    foot where CARRY has it relative to the right, the centre of mass 4.5 cm ahead of their midpoint, the dome xi_a
    and the groove xi_g behind c on the line (the groove's V opening upwards), every pair CLEAR apart; lean: (waist
    pitch, weight) to lean the torso forward, or None; a PLAYER bridge: a player's stance (Kin._player_rows: the head
    over the line, the grip plumb below the elbow, the elbow's axis across the line's plane at ELBOW_ADDR, the knees
    bent, the trunk at most
    TILT_MAX, the soles FEET_OUT outside the table) in place of the pelvis kept level; from q_seed. Returns (q, info:
    task residual, closest pair, the worst target error (m), the stance; a player's: the trunk's tilt (deg), the
    soles' distance outside the table)."""
    K = kin(bridge, grip_m, ext_m)
    _, o_lr, R_lr, z0 = stance_feet(bridge, grip_m, ext_m)
    Ru = ST._rot_from_x(u)
    lo, hi = K.lo.copy(), K.hi.copy()
    for j, (a, b) in WAIST_RANGE.items():
        lo[j], hi[j] = a, b
    if bridge in PLAYER:                              # the arms kept off their stops: the look moves them a little
        lo[15:], hi[15:] = lo[15:] + ARM_ROOM, hi[15:] - ARM_ROOM    # (the seed moved inside: the fit's bounds only
        q_seed = np.array(q_seed, float)                              # keep a joint from moving further out)
        q_seed[K.qadr] = np.clip(q_seed[K.qadr], lo + 0.02, hi - 0.02)
    wl = PLAYER_W["line"] if bridge in PLAYER else 3.0
    tasks = [("foot_flat", z0, None, (), 10.0), ("feet_rel", o_lr, R_lr, (), 10.0), ("com_feet", 0.045, None, (), 3.0),
             ("cue_dome", c - xi_a * u, Ru, (0,), wl), ("groove", c - xi_g * u, Ru, (0, 2), wl)]
    if bridge in PLAYER:
        n = np.array([-u[1], u[0], 0.0]) / math.hypot(u[0], u[1])
        w = {k: v * PLAYER_SCALE.get(bridge, 1.0) for k, v in PLAYER_W.items()}
        knees = {JOINTS.index("left_knee_joint"): KNEES, JOINTS.index("right_knee_joint"): KNEES}
        tasks += [("head_line", (c, u, c[2] + HEAD_H), None, (), w["head"]), ("grip_plumb", None, None, (), w["grip"]),
                  ("elbow_axis", n, None, (), w["axis"]),
                  ("joints", {ELBOW: ELBOW_ADDR, **knees}, None, (), w["elbow"]),
                  ("torso_tilt", math.cos(math.radians(TILT_MAX)), None, (), 10.0),
                  ("feet_out", FEET_OUT, None, (), 10.0)]
    else:
        tasks.append(("imu_in_pelvis", None, np.eye(3), (2,), 0.5))         # the pelvis about level
    if lean:                                          # a player's stance: the torso leaning forward
        tasks.append(("joints", {14: lean[0]}, None, (), lean[1]))
    q, info = K.fit(q_seed, tasks, q_nom=np.asarray(q_seed)[K.qadr], w_nom=w_nom, lo=lo, hi=hi, iters=iters)
    K.set(q)
    info["error"] = max(float(np.linalg.norm(K.pose("cue_dome")[0] - (c - xi_a * u))),
                        float(np.linalg.norm(K.pose("groove")[0] - (c - xi_g * u))))
    info["feet"] = feet_error(K, o_lr, R_lr, z0)
    info["stance"] = stance_from(bridge, grip_m, q, ext_m)
    if bridge in PLAYER:
        m, d = K.m, K.d
        K.set(q)
        info["tilt"] = math.degrees(math.acos(float(d.xmat[m.body("torso_link").id][8])))
        info["feet_out"] = K.feet_out()
        P = K.pose("cue_dome")[0] - (grip_m if grip_m is not None else ST.GRIP[bridge]) * K.pose("cue_dome")[1][:, 0]
        fa = d.xanchor[m.joint("right_elbow_joint").id] - P
        info["grip_plumb"] = math.degrees(math.atan2(math.hypot(fa[0], fa[1]), fa[2]))   # deg off plumb
        info["axis"] = math.degrees(math.asin(min(1.0, float(np.linalg.norm(_cross(d.xaxis[m.joint(
            "right_elbow_joint").id], n))))))                                           # deg off across the plane
        info["head"] = float((K.pose("head_center")[0] - c)[2] - ((K.pose("head_center")[0] - c) @ u) * u[2])
        info["elbow"] = float(q[K.qadr[ELBOW]])
    return q, info


def stance_ok(bridge: str, info: dict) -> str | None:
    """Why a player's address fit (fit_address's info) is not a player's stance, or None: the trunk past TILT_MAX, a
    sole under the table (both one-sided tasks may give a little)."""
    if bridge not in PLAYER:
        return None
    if info["tilt"] > TILT_MAX + 1.0:
        return f"the trunk leans {info['tilt']:.0f} deg"
    if info["feet_out"] < FEET_OUT - 0.01:
        return f"a sole {info['feet_out'] * 1000:.0f} mm from under the table"
    return None


def feet_error(K: Kin, o_lr, R_lr, z0) -> float:
    """How far the posture's feet are from CARRY's placement (m; a radian of turn or tilt counts as 0.1 m): the right
    foot flat at height z0, the left at o_lr, R_lr in its frame."""
    (pl, Rl), (pr, Rr) = K.pose("left_foot"), K.pose("right_foot")
    turn = np.linalg.norm(np.cross(Rl[:, 0], Rr @ R_lr[:, 0])) + np.linalg.norm(np.cross(Rl[:, 2], Rr @ R_lr[:, 2]))
    return float(max(np.linalg.norm(pl - pr - Rr @ np.asarray(o_lr)), abs(pr[2] - z0),
                     0.1 * np.linalg.norm(np.cross(Rr[:, 2], (0.0, 0.0, 1.0))), 0.1 * turn))


def address(bridge: str, c, u, stance):
    """(q_ready, q_address, fit info): the address posture for the cue line (c, u) from the robot ready at stance:
    the feet where CARRY left them, the centre of mass 4.5 cm in front of their midpoint, the dome xi_a and the
    groove xi_g behind c on the line (the groove's V opening upwards), every pair CLEAR apart."""
    T, K = TEMPLATES[bridge], kin(bridge)
    q0 = ready_kin(K, bridge, stance)
    K.set(q0)
    lf, rf = K.pose("left_foot"), K.pose("right_foot")
    yaw = stance[2]
    mid = 0.5 * (lf[0] + rf[0])[:2] + 0.045 * np.array([math.cos(yaw), math.sin(yaw)])
    qg = q0.copy()
    for j, v in T["seed"].items():
        qg[K.qadr[JOINTS.index(j)]] = v
    Ru = ST._rot_from_x(u)
    lo, hi = K.lo.copy(), K.hi.copy()
    for j, (a, b) in WAIST_RANGE.items():
        lo[j], hi[j] = a, b
    tasks = [("left_foot", lf[0], lf[1], (0, 1, 2), 10.0), ("right_foot", rf[0], rf[1], (0, 1, 2), 10.0),
             ("com", mid, None, (), 3.0), ("cue_dome", c - T["xi_a"] * u, Ru, (0,), 3.0),
             ("groove", c - T["xi_g"] * u, Ru, (0, 2), 3.0)]
    q, info = K.fit(qg, tasks, q_nom=qg[K.qadr], lo=lo, hi=hi)
    K.set(q)
    info["error"] = max(float(np.linalg.norm(K.pose("cue_dome")[0] - (c - T["xi_a"] * u))),
                        float(np.linalg.norm(K.pose("groove")[0] - (c - T["xi_g"] * u))),
                        float(np.linalg.norm(K.pose("left_foot")[0] - lf[0])),
                        float(np.linalg.norm(K.pose("right_foot")[0] - rf[0])))
    info["com"] = float(np.linalg.norm(K.com()[:2] - mid))
    return q0, q, info


# ---------------------------------------------------------------- the motion
def arm_path(K: Kin, q0, c, u, xis, iters=40, k_nom=0.05):
    """The right arm's joints with the dome at c - xi u (axis u), for each xi (solved in order, each from the last,
    the arm's redundancy pulled towards q0's). Returns (joints per xi, residuals)."""
    Ru = ST._rot_from_x(u)
    fro = ["base"] + [i for i in range(29) if i not in R_ARM]
    q = np.array(q0, float)
    nom = np.asarray(q0, float)[K.qadr]
    out, res = [], []
    for xi in xis:
        q, r = K.solve(q, [[("cue_dome", c - xi * u, Ru, (0,), 1.0)]], nom, iters=iters, k_nom=k_nom,
                       frozen=fro, step=0.3)
        out.append(q[K.qadr].copy())
        res.append(r[0])
    return np.array(out), np.array(res)


def legs_for(K: Kin, qpos, feet, iters=8):
    """qpos with the leg joints that keep the feet at `feet` [(pos, R), (pos, R)] (the base and upper body as given)."""
    lv = [[("left_foot", feet[0][0], feet[0][1], (0, 1, 2), 1.0), ("right_foot", feet[1][0], feet[1][1], (0, 1, 2),
                                                                     1.0)]]
    q, _ = K.solve(qpos, lv, qpos[K.qadr], iters=iters, k_nom=0.0, frozen=["base"] + list(range(12, 29)), step=0.3,
                   margin=0.0)
    return q


def minjerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def _bump(n, edge):
    """A flat-topped bump on [0, 1] (raised-cosine edges of width `edge`), n samples."""
    t = np.linspace(0.0, 1.0, n)
    w = np.ones(n)
    up, dn = t < edge, t > 1 - edge
    w[up] = 0.5 - 0.5 * np.cos(np.pi * t[up] / edge)
    w[dn] = 0.5 - 0.5 * np.cos(np.pi * (1 - t[dn]) / edge)
    return w


CRUISE = 0.02                                      # m: the forward stroke reaches its speed this far before the ball
A_RUN = 11.0                                       # m/s^2: the forward stroke's mean acceleration (V^2 / 2 / its run,
                                                   # xi_b - CRUISE) above which strokes do not land under round Y's
                                                   # strict bar (short backswings: the cue ball near a cushion)


def run_cap(xi_b: float) -> float:
    """The fastest stroke (m/s) a backswing to xi_b allows (A_RUN over its run)."""
    return math.sqrt(2.0 * A_RUN * max(xi_b - CRUISE, 0.0))


def stroke_profile(xi_b, V, cruise=CRUISE, past=0.05, xi_f=-0.15, dt=0.001, edge=0.3):
    """The dome's distance behind the contact point over the forward stroke: from rest at xi_b the acceleration
    rises, holds and falls (a flat-topped bump: its peak only 1 / (1 - edge) of its mean, the least force for the run)
    until the speed is V `cruise` before the contact; V held to `past` after it; then a stop at xi_f. Returns
    (t, xi, xi_dot, xi_ddot, the contact time)."""
    n = 2001
    w = _bump(n, edge)
    W = np.concatenate([[0.0], np.cumsum((w[1:] + w[:-1]) / 2)]) / (n - 1)
    shape = W / W[-1]                                 # v / V over the normalised time
    mean = (np.sum(shape) - (shape[0] + shape[-1]) / 2) / (n - 1)
    Ta = (xi_b - cruise) / (V * mean)
    Tc = (cruise + past) / V
    Td = (-past - xi_f) / (V * (1 - mean))
    t = np.arange(0.0, Ta + Tc + Td + dt / 2, dt)
    s = np.linspace(0.0, 1.0, n)
    v = np.where(t < Ta, V * np.interp(t / Ta, s, shape),
                 np.where(t < Ta + Tc, V, V * (1 - np.interp(np.clip((t - Ta - Tc) / Td, 0, 1), s, shape))))
    acc = np.gradient(v, dt)
    xi = xi_b - np.concatenate([[0.0], np.cumsum((v[1:] + v[:-1]) / 2 * dt)])
    return t, xi, -v, -acc, Ta + cruise / V


FOOT_WRENCH_W = np.array([10.0, 10.0, 1.0, 3.0, 3.0, 30.0])   # the feet's share of the base's wrench: horizontal
                                                                # forces and yaw moments cost most, so the legs do not
                                                                # push the feet against each other (soft contacts creep
                                                                # under such an internal couple: the robot turns)


def feedforward(K: Kin, qpos_base, Q, QD, QDD, rests=None, right=None):
    """Joint torques (rows x 29) that make the joints follow Q, QD, QDD with the base still and the feet carrying
    the base's wrench (split between the two feet by weighted least norm, FOOT_WRENCH_W): MuJoCo's inverse dynamics
    on the kin model. rests (per row): the cue lies in the bridge's groove, which carries its share of the cue's
    weight (v_support). right (per row): the right foot's share of the base's weight in a step (1: alone, the swing;
    nan: the least-norm split)."""
    m, d = K.m, K.d
    nv = m.nv
    fs = [K.site["left_foot"], K.site["right_foot"]]
    jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
    out = np.zeros((len(Q), 29))
    flags = m.opt.disableflags
    m.opt.disableflags = flags | mujoco.mjtDisableBit.mjDSBL_CONTACT       # the IK's margins are not contacts
    for i in range(len(Q)):
        d.qpos[:7] = qpos_base[i][:7]
        d.qpos[K.qadr] = Q[i]
        d.qvel[:] = 0.0
        d.qvel[K.vadr] = QD[i]
        d.qacc[:] = 0.0
        d.qacc[K.vadr] = QDD[i]
        mujoco.mj_inverse(m, d)
        tau = d.qfrc_inverse.copy()
        if rests is not None and rests[i]:
            tau -= v_support(K)
        Js = []
        for s in fs:
            mujoco.mj_jacSite(m, d, jp, jr, s)
            Js.append(np.vstack([jp, jr]))
        r = np.nan if right is None else right[i]
        if r >= 1.0:
            F = np.linalg.solve(Js[1][:, :6].T, tau[:6])
            out[i] = tau[K.vadr] - Js[1][:, K.vadr].T @ F
            continue
        A = np.hstack([J[:, :6].T for J in Js])                    # base rows: 6 x 12
        Wi2 = np.tile(1.0 / FOOT_WRENCH_W ** 2, 2)
        if r == r:                                                 # the weights follow the feet's shares
            Wi2 *= np.repeat([1.0 - r + 1e-3, r + 1e-3], 6)
        F = Wi2 * (A.T @ np.linalg.solve((A * Wi2) @ A.T, tau[:6]))
        out[i] = tau[K.vadr] - sum(Js[k][:, K.vadr].T @ F[6 * k:6 * k + 6] for k in range(2))
    m.opt.disableflags = flags
    return out


def v_support(K: Kin) -> np.ndarray:
    """The generalised force of the groove holding the cue up at the current state: the share of the cue's weight a
    beam on two supports puts there (the hand at the grip, the groove; the cue's centre of mass between them or
    ahead of the hand), as an upward force on the cue at the groove."""
    m, d = K.m, K.d
    b = m.body("cue").id
    (pd, Rd), (pg, _) = K.pose("cue_dome"), K.pose("groove")
    s_g = float((pd - pg) @ Rd[:, 0])                 # m behind the dome: the groove, the centre of mass, the hand
    s_c = -float(m.body_ipos[b][0])
    s_h = float(K.grip if K.grip is not None else ST.GRIP[K.bridge])
    share = float(np.clip((s_h - s_c) / max(s_h - s_g, 1e-3), 0.0, 1.0))
    jp = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jp, None, pg, b)
    return jp.T @ np.array([0.0, 0.0, share * float(m.body_mass[b]) * 9.81])


def _segment(K, qa, qb, T, feet):
    """Joint-space minimum-jerk from qa to qb (base interpolated) every DT; the legs re-solved for the feet."""
    n = int(round(T / DT))
    return _legs_along(K, [_blend(K, qa, qb, float(minjerk(i / n))) for i in range(1, n + 1)], qa, feet)


def _blend(K, qa, qb, s):
    """qa + s (qb - qa): the base's position and the joints linearly, its quaternion normalised (on qa's side: q and
    -q are one orientation, and a blend across them would turn the base through 180 deg)."""
    qb = np.array(qb, float)
    if qa[3:7] @ qb[3:7] < 0.0:
        qb[3:7] *= -1.0
    q = qa + s * (qb - qa)
    q[3:7] /= np.linalg.norm(q[3:7])
    return q


def _legs_along(K, path, q0, feet):
    """A path's postures with the feet where they stand: the right leg's joints as the path has them place the base
    (the right foot exactly at its spot), the left leg solved for the left foot from its last solution (continuation:
    a blend's legs can be far from a solution, and a solve from there can cross the knees); every other posture
    solved, the ones between halfway."""
    odd = _legs_solve(K, path[1::2], q0, feet)
    out, last = [], np.asarray(q0, float)
    for i in range(len(path)):
        if i % 2:
            last = odd[i // 2]
            out.append(last)
        else:
            nxt = odd[i // 2] if i // 2 < len(odd) else _legs_solve(K, [path[i]], last, feet)[0]
            out.append(nxt if i // 2 >= len(odd) else _blend(K, last, nxt, 0.5))
    return out


def _legs_solve(K, path, q0, feet):
    (pr, Rr) = feet[1]
    Tq = np.zeros(4)
    left, out = np.asarray(q0, float)[K.qadr[:6]], []
    for q in path:
        q = q.copy()
        q[K.qadr[:6]] = left
        K.set(q)
        p_f, R_f = K.pose("right_foot")
        R_b = mujoco_quat_mat(q[3:7])
        R_new = Rr @ R_f.T @ R_b                      # the base turned and moved so the right foot is at its spot
        q[0:3] = pr + Rr @ R_f.T @ (q[0:3] - p_f)
        mujoco.mju_mat2Quat(Tq, R_new.ravel())
        q[3:7] = Tq
        q = K.solve(q, [[("left_foot", feet[0][0], feet[0][1], (0, 1, 2), 1.0)]], q[K.qadr], iters=3, k_nom=0.0,
                    frozen=["base"] + list(range(6, 29)), step=0.3, margin=0.0)[0]
        left = q[K.qadr[:6]]
        out.append(q)
    return out


def mujoco_quat_mat(quat) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    return R.reshape(3, 3)


def motion(bridge: str, grip_m, c, u, q_addr, stance, xi, V_cmd: float, theta: float, ext_m: float = 0.0) -> dict:
    """The whole plan from CARRY at stance to a stroke from the address posture q_addr along the cue line (c, u) at
    commanded speed V_cmd: xi = (address, groove, backswing, follow-through end) distances behind the contact point.
    Phases: pre-address (the cue and the bridge RAISE above their places; reached by a joint blend or _approach,
    whichever is clear), address (_descent: a straight drop), hold, the
    look-and-correct window (correct + settle: a hold here; the controller redoes the rest from the robot's sensors),
    backswing, pause, the forward stroke (stroke_profile), hold. Raises Infeasible if the right arm cannot follow the
    line. "controller": a StrokeController for stage.run(controller=...)."""
    K = kin(bridge, grip_m, ext_m)
    q_ready = ready_kin(K, bridge, stance, grip_m)
    step = _step(K, bridge, q_ready)                 # a player's stance: the step into it from the teleport's
    q_from = step[-1] if step else q_ready
    K.set(q_from)
    feet = [K.pose("left_foot"), K.pose("right_foot")]
    q_addr = legs_for(K, np.asarray(q_addr, float), feet)    # the legs for the feet the stance really has
    P = PHASES
    why = None
    for clear in (False, True):                       # the pre-address: plain, then kept clear
        ways = _raised(K, q_addr, c, u, xi, clear)
        q_pre = ways[-1]
        for way in (_segment, _approach_lifted, _approach):   # CARRY to it: a joint blend, the bridge lifted first,
                                                                  # raised waypoints
            path = way(K, q_from, q_pre, P["pre"] if way is _segment else P["pre_raised"], feet)
            if path is None:
                why = "no way to the pre-address"
                continue
            why = _collides(K, path, world=WAY_CLEAR)
            if why is not None:
                continue
            traj = [q_ready.copy()] + step + path
            traj += [traj[-1]] * int(round(P["pre_hold"] / DT))
            traj += _descent(ways, P["address"])
            k_hold = len(traj)                       # from here the cue lies in the groove
            traj += [q_addr.copy()] * int(round(P["address_hold"] / DT))
            why = _collides(K, traj)
            if why is None:
                break
        if why is None:
            break
    if why is not None:
        raise Infeasible(f"the way to the address: {why}")
    press = _press(K, q_addr, c, u, xi)              # (the kin cue, which does not turn in the hand, goes into the
    traj = traj[:k_hold] + press + traj[k_hold:]      # groove there: not checked)
    k_hold += len(press)
    k_re = len(traj)
    traj += [q_addr.copy()] * int(round((P["correct"] + P["settle"]) / DT))
    tail, k_stroke, t_hit, xi = _stroke_or_shorter(K, q_addr, c, u, xi, V_cmd)
    k_stroke += len(traj)
    traj += tail
    share = []                                       # the step's and the way's weight between the feet
    if step:
        n0 = int(round(STEP_T[0] / DT))
        K.set(q_ready)
        n1 = len(step) - int(round(STEP_T[4] / DT))
        share = _shares(K, step[:n0], [K.pose("left_foot"), feet[1]]) + [1.0] * (n1 - n0) + \
            _shares(K, step[n1:] + path, feet)
    rows, qd, tau, kp, kd = _rows(K, bridge, ext_m, traj, ST.carry(bridge), k_stroke, ramp=10, rest_from=k_hold,
                                  right=np.r_[np.nan, share, np.full(len(traj) - 1 - len(share), np.nan)],
                                  press=bridge_press(K, q_addr) if bridge in PLAYER else None)
    p = {"stance": stance, "grip_m": grip_m, "ext_m": ext_m, "rows": rows, "qd": qd, "tau": tau, "kp": kp, "kd": kd,
         "t_contact_s": k_stroke * DT + t_hit, "theta": theta, "q_address": q_addr,
         "approach": way.__name__}
    ctx = {"bridge": bridge, "grip_m": grip_m, "ext_m": ext_m, "c": c, "u": u, "xi": xi, "V_cmd": V_cmd,
           "feet": feet, "rows": rows, "tau": tau, "qd": qd, "kp": kp, "kd": kd, "k": (k_re - 1) // 2, "log": {},
           "k_feet": (len(step) + 1) // 2 if step else None}
    ctx["k_look"] = ctx["k"]
    p["controller"] = StrokeController(ctx)
    p["controller_log"] = ctx["log"]
    return p


RAISE = {"cloth": 0.06, "hand": 0.06}              # m: the pre-address holds the cue and the bridge this far above
                                                   # (0.03 m; a closed bridge on the cloth: its base sits low, and the
                                                   # blends sweep it into the balls near its place; on the rail top,
                                                   # from the player's stance its loop passed the rails within mm)
HOVER = {"cloth": 0.03, "hand": 0.03}              # m: and the cue this far above the groove (0: in it), so that it
                                                   # drops in from above (a blend's last sideways sweep pushed it
                                                   # over the closed bridge's wall, onto its base)


def _raised(K, q_addr, c, u, xi, clear: bool, n=8) -> list:
    """The arms' postures with the cue (the dome and the groove's points) and the bridge raised RAISE i / n straight
    above their places (the cue HOVER i / n more), i = 0 .. n, solved up from q_addr and towards its joints (the arms' free turn about the cue
    stays where q_addr has it): [q_addr, ..., the pre-address]. clear: the pre-address keeps every pair 2 cm apart
    first."""
    Ru = ST._rot_from_x(u)
    g = ST.GRIP[K.bridge] if K.grip is None else K.grip
    dl = droop(g, K.ext)                              # a tip the sleeve lets sag: the cue held higher by the sag
    hover = HOVER.get(K.bridge, 0.0) + (SAG_K * math.tan(dl) * (g + xi[0] - xi[1]) + SAG_CLEAR if dl > 0 else 0.0)
    ways, q = [np.asarray(q_addr, float)], np.asarray(q_addr, float)
    for i in range(1, n + 1):
        up = np.array([0.0, 0.0, RAISE.get(K.bridge, 0.03) * i / n])
        over = np.array([0.0, 0.0, hover * i / n])
        levels = [[("cue_dome", c - xi[0] * u + up + over, Ru, (0,), 1.0),
                   ("groove", c - xi[1] * u + up, Ru, (0, 2), 1.0)]]
        if clear and i == n:
            levels.insert(0, [("clear", 0.02, None, (), 1.0)])
        q = K.solve(q, levels, q_addr[K.qadr], iters=80 if i == n else 20, k_nom=0.02,
                    frozen=["base"] + list(range(15)))[0]
        ways.append(q)
    return ways


SAG_CLEAR, SAG_K = 0.02, 1.5                      # m: a sagging cue (droop > 0) held this far over the groove,
                                                   # its sag counted SAG_K times (the pivot and the ring give: 1.6 deg
                                                   # at a 1.43 deg sleeve), so that it swings in the sleeve over the
                                                   # V's walls and settles before it drops (one swung onto a wall)
PRESS = 0.003                                      # m: and a rising one pressed this far past it (droop < 0)
BRIDGE_PRESS_N = 20.0                              # N: a PLAYER bridge pressed down on its support by the left arm
                                                   # (a feed-forward J^T f from the address on, the look's re-plan
                                                   # too), so that it bears on the table through the forward stroke
                                                   # (D21). 10-31, 18 strokes: without it the bridge was off the table
                                                   # in the last 0.1 s in 7 (0 N), with 8 N in 1, with 20 N in none
                                                   # (at least 1.15 N), the aim no worse


def _press(K, q_addr, c, u, xi, T=0.3, hold=0.2) -> list:
    """For a cue whose tip the sleeve lets rise (droop < 0: its centre of mass behind the grip), so that at the address
    it rides above the groove: the right hand down until the cue lies in the groove (the grip then loosens: stage),
    held, and back to the address, in min-jerk time; [] for any other cue."""
    g = ST.GRIP[K.bridge] if K.grip is None else K.grip
    dl = droop(g, K.ext)
    if dl >= 0:
        return []
    dz = math.tan(-dl) * (g + xi[0] - xi[1]) + PRESS
    q_addr = np.asarray(q_addr, float)
    q = K.solve(q_addr, [[("cue_dome", c - xi[0] * u - np.array([0.0, 0.0, dz]), ST._rot_from_x(u), (0,), 1.0)]],
                q_addr[K.qadr], iters=60, k_nom=0.02, frozen=["base"] + list(range(22)))[0]
    m = int(round(T / DT))
    down = [q_addr + float(minjerk(i / m)) * (q - q_addr) for i in range(1, m + 1)]
    return down + [q.copy()] * int(round(hold / DT)) + down[-2::-1] + [q_addr.copy()]


def _descent(ways, T):
    """The pre-address to the address in T s through _raised's postures (ways), so the cue drops into the groove
    from above (a joint blend sweeps it in from the side, onto the bridge's head): min-jerk timing, a joint spline
    through them."""
    spl = CubicSpline(np.linspace(0.0, 1.0, len(ways)), np.array(ways[::-1]), axis=0, bc_type="clamped")
    m = int(round(T / DT))
    out = []
    for i in range(1, m + 1):
        qq = spl(float(minjerk(i / m)))
        qq[3:7] /= np.linalg.norm(qq[3:7])
        out.append(qq)
    return out


FOOT_CORNERS = np.array([[x, y, 0.0] for x in (-0.05, 0.12) for y in (-0.03, 0.03)])   # the soles' contact spheres
BALANCE_MARGIN = 0.02                                 # m: the centre of mass this far inside the feet's support


def _off_support(K) -> float:
    """How far the centre of mass is outside the support polygon of the feet on the floor (a sole lifted more than
    5 mm above the other's is not) less BALANCE_MARGIN (m; <= 0 inside), at the current state."""
    soles = [FOOT_CORNERS @ K.d.xmat[b].reshape(3, 3).T + K.d.xpos[b]
             for b in (K.m.body(f).id for f in ("left_ankle_roll_link", "right_ankle_roll_link"))]
    low = min(float(c[:, 2].min()) for c in soles)
    hull = ConvexHull(np.vstack([c[:, :2] for c in soles if c[:, 2].min() < low + 0.005]))
    c = K.com()[:2]
    return float(max(eq[:2] @ c + eq[2] for eq in hull.equations)) + BALANCE_MARGIN


BALL_GAP = 0.005                                   # m: the plan keeps the robot and its tools this far from the balls
WAY_CLEAR = 0.005                                  # m: ... and from the table on the way to the pre-address (a blend
                                                   # touching rail_b passed: the bridge, a little off it, struck the
                                                   # rail at 10-25 N and the robot fell)


def _collides(K, traj, every=5, tol=0.002, world=None):
    """Why a trajectory (kin qpos every DT) is not clear (a pair of the body, the tools, the table more than tol into
    each other (the body or a tool and the table closer than `world`, if given), or one with a ball closer than
    BALL_GAP, at a sample every `every`) or not balanced (the centre of mass off the feet's support), or None."""
    for i in range(0, len(traj), every):
        K.set(traj[i])
        for (d, pair), lim in zip(K.min_clearances(), (-tol, -tol if world is None else world, BALL_GAP)):
            if d < lim:
                return f"{pair[0]} meets {pair[1]} ({d * 1000:.0f} mm, {i * DT:.2f} s)"
        off = _off_support(K)
        if off > 0.0:
            return f"the centre of mass {off * 1000:.0f} mm off the feet's support ({i * DT:.2f} s)"
    return None


def _approach_lifted(K, q_ready, q_pre, T, feet, z=0.95, n=6):
    """CARRY to the pre-address in T s in three parts when a plain blend cuts through the table: the bridge's arm
    lifts the bridge straight up to height z (its turn kept: IK at n points up, every pair kept 4 cm apart first),
    then the body and the cue's arm blend to the pre-address while the bridge stays up, then the bridge's arm sets
    the bridge down to it; min-jerk in each, the legs re-solved for the feet."""
    left = list(range(15, 22))
    others = ["base"] + [i for i in range(29) if i not in left]
    K.set(q_ready)
    g0, Rg = K.pose("groove")
    if g0[2] >= z:
        return None
    ways, q = [np.asarray(q_ready, float)], np.asarray(q_ready, float)
    for i in range(1, n + 1):
        aim = g0 + np.array([0.0, 0.0, (z - g0[2]) * i / n])
        q = K.solve(q, [[("clear", 0.04, None, (), 1.0)], [("groove", aim, Rg, (0, 1, 2), 1.0)]], q[K.qadr], iters=25,
                    k_nom=0.02, frozen=others)[0]
        ways.append(q)
    spl = CubicSpline(np.linspace(0.0, 1.0, n + 1), np.array(ways), axis=0, bc_type="clamped")
    q_up = ways[-1]
    q_mid = np.array(q_pre, float)
    q_mid[K.qadr[left]] = q_up[K.qadr[left]]
    m1, m2 = int(round(0.3 * T / DT)), int(round(0.45 * T / DT))
    m3 = int(round(T / DT)) - m1 - m2
    path = [spl(float(minjerk(i / m1))) for i in range(1, m1 + 1)]
    path += [_blend(K, q_up, q_mid, float(minjerk(i / m2))) for i in range(1, m2 + 1)]
    path += [_blend(K, q_mid, q_pre, float(minjerk(i / m3))) for i in range(1, m3 + 1)]
    for qq in path:
        qq[3:7] /= np.linalg.norm(qq[3:7])
    return _legs_along(K, path, q_ready, feet)


APPROACH_SPEED = 1.5                               # rad/s: the raised approach's fastest joint (faster, the arms' swing
                                                   # makes the feet slip and the robot no longer knows where it stands)
APPROACH_MAX_S = 6.0                               # s: no slower (its waypoints jump: not a way)


def _approach(K, q_ready, q_pre, T, feet, n=10, bump=0.15):
    """CARRY to the pre-address in T s when a plain blend would cut through the table: the dome and the groove along
    straight lines raised by a bump (bump sin(pi s)), the cue and the bridge turning evenly (slerp), every pair (the
    body, the tools, the table, the balls) kept 4 cm apart first (the IK's first level), the arms only (the base, the
    legs and the waist blended), at n waypoints; one min-jerk sweep along a joint-space spline through them, the legs
    re-solved for the feet."""
    ends = []
    for q in (q_ready, q_pre):
        K.set(q)
        ends.append({s: K.pose(s) for s in ("cue_dome", "groove")})
    turn = {s: Slerp([0.0, 1.0], Rotation.from_matrix([ends[0][s][1], ends[1][s][1]])) for s in ends[0]}
    ways, q = [q_ready], np.array(q_ready, float)
    for i in range(1, n):
        f = i / n
        up = np.array([0.0, 0.0, bump * math.sin(math.pi * f)])
        aims = [(s, ends[0][s][0] + f * (ends[1][s][0] - ends[0][s][0]) + up, turn[s](f).as_matrix(), (0, 1, 2), 1.0)
                for s in turn]
        q = np.r_[_blend(K, q_ready, q_pre, f)[:K.qadr[15]], q[K.qadr[15]:]]   # the base, legs and waist blended
        q, _ = K.solve(q, [[("clear", 0.04, None, (), 1.0)], aims], q[K.qadr], iters=25, k_nom=0.02,
                       frozen=["base"] + list(range(15)))      # (the arms stay near the last waypoint's)
        ways.append(q.copy())
    ways.append(q_pre)
    W = np.array(ways)
    spl = CubicSpline(np.linspace(0.0, 1.0, n + 1), W[:, K.qadr], axis=0, bc_type="clamped")
    f = np.linspace(0.0, 1.0, 201)                    # slow enough that no joint passes APPROACH_SPEED (min-jerk:
    speed = np.abs(spl(f, 1)).max() * 1.875           # its peak rate 1.875 x the mean)
    if speed / APPROACH_SPEED > APPROACH_MAX_S:
        return None
    T = max(T, speed / APPROACH_SPEED)
    m = int(round(T / DT))
    path = []
    for i in range(1, m + 1):
        f = float(minjerk(i / m))
        q = _blend(K, W[0], W[-1], f)
        q[K.qadr] = spl(f)
        path.append(q)
    return _legs_along(K, path, q_ready, feet)


def _stroke_traj(K, q_addr, c, u, xi, V_cmd):
    """From the address posture q_addr (kin qpos) every DT: the backswing, the pause, the forward stroke
    (stroke_profile) and a hold; (the trajectory, the forward stroke's first index in it, its contact time)."""
    xi_a, xi_g, xi_b, xi_f = xi
    up = np.arange(xi_a, xi_b + 0.0161, 0.008)
    dn = np.arange(xi_a, xi_f - 0.0161, -0.008)
    P1, r1 = arm_path(K, q_addr, c, u, up, iters=20)
    P2, r2 = arm_path(K, q_addr, c, u, dn, iters=20)
    r2 = r2[dn >= -0.08]                              # on the line until 3 cm after the speed's hold (the ball gone)
    if max(r1.max(), r2.max()) > 0.002:
        raise Infeasible(f"the right arm cannot follow the cue line ({max(r1.max(), r2.max()) * 1000:.1f} mm off)")
    xis = np.r_[dn[::-1], up[1:]]
    spl = CubicSpline(xis, np.vstack([P2[::-1], P1[1:]])[:, R_ARM], axis=0)

    def at(x):
        q = np.array(q_addr, float)
        q[K.qadr[R_ARM]] = spl(x)
        return q

    P = PHASES
    n = int(round(P["backswing"] / DT))
    traj = [at(xi_a + float(minjerk(i / n)) * (xi_b - xi_a)) for i in range(1, n + 1)]
    traj += [at(xi_b)] * int(round(P["pause"] / DT))
    k_stroke = len(traj)
    _, xs, _, _, t_hit = stroke_profile(xi_b, V_cmd, xi_f=xi_f, dt=DT)
    traj += [at(x) for x in xs[1:]]
    traj += [traj[-1]] * int(round(P["after"] / DT))
    return traj, k_stroke, t_hit


def _stroke_or_shorter(K, q_addr, c, u, xi, V_cmd):
    """_stroke_traj, the backswing shortened (to 60 %, then 35 %; not below what run_cap allows for V_cmd) if the
    right arm cannot follow the line that far: (trajectory, the forward stroke's index, the contact time, the
    distances used); a PLAYER bridge's pendulum (_pendulum). Raises Infeasible if none."""
    if K.bridge in PLAYER:
        return _pendulum(K, q_addr, c, u, xi, V_cmd)
    for short in (1.0, 0.6, 0.35):
        xs = (xi[0], xi[1], xi[0] + short * (xi[2] - xi[0]), xi[3])
        if short < 1.0 and V_cmd > run_cap(xs[2]):    # a shorter backswing would stroke too hard
            raise Infeasible(f"speed {V_cmd:.2f} m/s: the backswing the arm reaches is too short for it")
        try:
            return (*_stroke_traj(K, q_addr, c, u, xs, V_cmd), xs)
        except Infeasible as e:
            why = e
    raise why


# ---------------------------------------------------------------- the pendulum stroke (a player's stance)
SWING = (0.20, -0.09)                              # m behind the contact: the pendulum's backswing (at most; 6 cm short
                                                   # of the groove, the tip stays in the closed bridge) and its end
SWING_MIN = {"cloth": (0.12, -0.05), "hand": (0.06, -0.05)}   # m: the shortest backswing and follow-through (the
                                                   # elbow's range; the hand on the rail: a ball near the cushion
                                                   # leaves a short backswing, as a player's, and run_cap a slow stroke)


def _grip_offset(K: Kin) -> np.ndarray:
    """The grip point (on the cue's axis, the grip behind the dome) in the right wrist's frame (the kin cue welded)."""
    p, R = K.pose("cue_dome")
    b = K.m.body("right_wrist_yaw_link").id
    g = K.grip if K.grip is not None else ST.GRIP[K.bridge]
    return K.d.xmat[b].reshape(3, 3).T @ (p - g * R[:, 0] - K.d.xpos[b])


def real_cue(K: Kin, q0, q) -> tuple:
    """The real cue (its dome, its axis) with the robot at q on the pendulum from the address q0: through the grip
    point and the groove (which stays where q0 has it; the loose grip turns about the one, slides through the other)."""
    K.set(q0)
    off, G = _grip_offset(K), K.pose("groove")[0].copy()
    g = K.grip if K.grip is not None else ST.GRIP[K.bridge]
    b = K.m.body("right_wrist_yaw_link").id
    K.set(q)
    P = K.d.xpos[b] + K.d.xmat[b].reshape(3, 3) @ off
    ax = (G - P) / np.linalg.norm(G - P)
    return P + g * ax, ax


def xi_map(K: Kin, q0, c, u):
    """(elbow angles, the dome's distance behind the contact point at each: real_cue's), increasing in the distance,
    over the elbow's monotone range around q0's angle."""
    j = K.qadr[ELBOW]
    ths = np.linspace(max(K.lo[ELBOW], q0[j] - 1.4), min(K.hi[ELBOW], q0[j] + 1.4), 281)
    xs = []
    for th in ths:
        q = np.array(q0, float)
        q[j] = th
        xs.append(float((c - real_cue(K, q0, q)[0]) @ u))
    K.set(q0)
    xs = np.array(xs)
    i0 = int(np.argmin(np.abs(ths - q0[j])))
    sgn = np.sign(xs[min(i0 + 1, len(xs) - 1)] - xs[max(i0 - 1, 0)])
    lo = hi = i0
    while lo > 0 and np.sign(xs[lo] - xs[lo - 1]) == sgn:
        lo -= 1
    while hi < len(xs) - 1 and np.sign(xs[hi + 1] - xs[hi]) == sgn:
        hi += 1
    ths, xs = ths[lo:hi + 1], xs[lo:hi + 1]
    return (ths, xs) if sgn > 0 else (ths[::-1], xs[::-1])


def swing(K: Kin, q_addr, c, u, xi):
    """(xi_map, the backswing's and the follow-through's ends): xi's, as far as the elbow swings the dome. Raises
    Infeasible below SWING_MIN."""
    ths, xs = xi_map(K, q_addr, c, u)
    xi_b, xi_f = min(xi[2], xs[-1] - 0.003), max(xi[3], xs[0] + 0.003)
    b_min, f_min = SWING_MIN[K.bridge]
    if xi_b < b_min or xi_f > f_min:
        raise Infeasible(f"the elbow swings the dome {xs[0]:.3f}..{xs[-1]:.3f} m behind the contact: less than "
                         f"{f_min}..{b_min}")
    return (ths, xs), xi_b, xi_f


def _pendulum(K, q_addr, c, u, xi, V_cmd):
    """_stroke_or_shorter for a PLAYER bridge: the backswing, the pause, the forward stroke (stroke_profile) and a
    hold with the right elbow alone moving, the backswing shortened to the elbow's range (not below what run_cap
    allows for V_cmd): (trajectory, the forward stroke's index, its contact time, the distances)."""
    (ths, xs), xi_b, xi_f = swing(K, q_addr, c, u, xi)
    if xi_b < xi[2] and V_cmd > run_cap(xi_b):
        raise Infeasible(f"speed {V_cmd:.2f} m/s: the backswing the elbow reaches is too short for it")
    q_addr = np.asarray(q_addr, float)
    j = K.qadr[ELBOW]
    o = np.argsort(ths)
    x0 = float(np.interp(q_addr[j], ths[o], xs[o]))

    def at(x):
        q = q_addr.copy()
        q[j] = float(np.interp(x, xs, ths))
        return q
    P = PHASES
    n = int(round(P["backswing"] / DT))
    traj = [at(x0 + float(minjerk(i / n)) * (xi_b - x0)) for i in range(1, n + 1)]
    traj += [at(xi_b)] * int(round(P["pause"] / DT))
    k_stroke = len(traj)
    _, xx, _, _, t_hit = stroke_profile(xi_b, V_cmd, xi_f=xi_f, dt=DT)
    traj += [at(x) for x in xx[1:]]
    traj += [traj[-1]] * int(round(P["after"] / DT))
    return traj, k_stroke, t_hit, (x0, xi[1], xi_b, xi_f)


def bridge_press(K, q_addr) -> np.ndarray:
    """The left arm's torques (the arbiter's order) that press the bridge's groove down on its support with
    BRIDGE_PRESS_N at the address posture: J^T f (D21)."""
    K.set(np.asarray(q_addr, float))
    jg = np.zeros((3, K.m.nv))
    mujoco.mj_jacSite(K.m, K.d, jg, None, K.site["groove"])
    out = np.zeros(len(K.qadr))
    out[L_ARM] = -BRIDGE_PRESS_N * jg[2, np.asarray(K.vadr)[L_ARM]]
    return out


def _rows(K, bridge, ext_m, traj, prev, k_stroke, load=None, ramp=0, rest_from=0, right=None, press=None):
    """The arbiter's rows of a trajectory (kin qpos every DT; a row is the middle of each 10 ms): the targets,
    rate-limited from prev (the target before the first row), the joints' speeds, the feed-forward torques
    (feedforward() plus `load`, a static load the model misses; ramped in over `ramp` rows; the cue in the groove from
    traj index rest_from on, and from there `press` added: bridge_press; `right` (per traj index): the right foot's
    share in a step), the gains (STROKE_GAINS
    from 20 ms before the forward stroke at traj index k_stroke). Returns (rows, qd, tau, kp, kd)."""
    traj = np.array(traj)
    Q = traj[:, K.qadr]
    QD = np.gradient(Q, DT, axis=0)
    QDD = np.gradient(QD, DT, axis=0)
    mid = np.arange(1, len(Q) - 1, 2)
    arb = ST.world(bridge, ext_m).arb
    tau = feedforward(K, traj[mid], Q[mid], QD[mid], QDD[mid], rests=mid >= rest_from,
                      right=None if right is None else np.asarray(right)[mid]) + (0.0 if load is None else load)
    if press is not None:
        tau[mid >= rest_from] += press
    tau = np.clip(tau, -0.98 * arb.tau_max, 0.98 * arb.tau_max)
    if ramp:
        tau[:ramp] *= np.linspace(0.0, 1.0, ramp)[:, None]
    rows = np.clip(Q[mid], K.lo, K.hi)
    if ramp:
        rows[0] = prev                                # the first row continues the last target
    step = 0.98 * arb.speed * ST.BODY.dt              # the joints' speed limits, row to row (the arbiter's check)
    last = np.asarray(prev, float)
    for i in range(len(rows)):
        rows[i] = last = last + np.clip(rows[i] - last, -step, step)
    qd = np.clip(QD[mid], -0.98 * arb.speed, 0.98 * arb.speed)
    kp, kd = np.tile(GAINS[0], (len(rows), 1)), np.tile(GAINS[1], (len(rows), 1))
    k0 = max(0, (k_stroke - 1) // 2 - 2)              # the soft right arm from 20 ms before the forward stroke
    kp[k0:, ARMS], kd[k0:, ARMS] = STROKE_GAINS[0][ARMS], STROKE_GAINS[1][ARMS]
    sel = mid >= k_stroke - int(round((PHASES["backswing"] + PHASES["pause"]) / DT))
    if bridge in PLAYER and sel.any():               # the pendulum: from the backswing on, the feed-forward's change
        i0 = int(np.argmax(sel))                     # along the swing from the point-mass cue (kin_point); the right
        K.set(traj[mid[i0]])                         # arm stiff but its elbow
        (pd, Rd), (pg, _) = K.pose("cue_dome"), K.pose("groove")
        Kp = kin_point(bridge, K.grip if K.grip is not None else ST.GRIP[bridge], round(float((pd - pg) @ Rd[:, 0]), 3))
        m = mid[sel]
        tp = feedforward(Kp, traj[m], Q[m], QD[m], QDD[m])
        tau[sel] = np.clip(tau[i0] + tp - tp[0], -0.98 * arb.tau_max, 0.98 * arb.tau_max)
        R = np.array(R_ARM)
        kp[k0:, R], kd[k0:, R] = GAINS[0][R], GAINS[1][R]
        kp[k0:, ELBOW], kd[k0:, ELBOW] = STROKE_GAINS[0][ELBOW], STROKE_GAINS[1][ELBOW]
    return rows, qd, tau, kp, kd


def measured(K: Kin, sensors: dict, feet, foot: int | None = None) -> np.ndarray:
    """The kin qpos the robot infers from its own sensors: the joints (encoders), the pelvis's orientation (IMU),
    its position from the foot that has not turned (the one whose yaw, by the legs' forward kinematics, is closest to
    where the stance put it: the other may have twisted on the floor; or `foot`, 0 left, 1 right) being where the
    stance put it."""
    q = np.zeros(K.m.nq)
    q[3:7] = sensors["imu_quat"]
    q[K.qadr] = sensors["q"]
    K.set(q)
    yaw = lambda R: math.atan2(R[1, 0], R[0, 0])
    turn = [abs((yaw(K.pose(s)[1]) - yaw(R) + math.pi) % (2 * math.pi) - math.pi)
            for s, (_, R) in zip(("left_foot", "right_foot"), feet)]
    i = int(np.argmin(turn)) if foot is None else foot
    q[0:3] = np.asarray(feet[i][0]) - K.pose(("left_foot", "right_foot")[i])[0]
    K.set(q)
    return q


LANDED_RAMP = 30                                   # rows (0.3 s): the left leg's new targets ramped in
LANDED_EVERY = 5                                   # rows: the left leg solved at every 5th row, interpolated between


def foot_landed(ctx: dict, sensors: dict, k: int) -> dict:
    """After the step (StrokeController's call at ctx["k_feet"]): where the left foot came down, by the legs' forward
    kinematics from the right foot (on the floor all along) where the stance put it (it lands ~2 cm off: the body
    leans towards it while it swings); the left leg's targets from here on re-solved for the foot there (_legs_solve
    on the rows' postures, the base placed by the right leg: a fixed joint shift fitted upright misplaced it once the
    trunk leant, the legs pushed and the bridge struck the rail), ramped in over LANDED_RAMP rows, so the legs stop
    pushing the feet back towards the plan (both crept, the right ~8 mm by the stroke); the stance's feet put there
    for the look. k: this control step. Returns all the rows and the feet; ctx's are left as they were (a new run
    starts from them)."""
    K = kin(ctx["bridge"], ctx["grip_m"], ctx["ext_m"])
    feet = ctx["feet"]
    measured(K, sensors, feet, foot=1)
    p, R = K.pose("left_foot")                       # on the floor, flat: its x, y and yaw only (a slightly tilted
    p0, R0 = feet[0]                                 # right foot put it 3 mm into the floor once; the leg pushed and
    yaw = math.atan2(R[1, 0], R[0, 0]) - math.atan2(R0[1, 0], R0[0, 0])   # the robot fell)
    p, R = np.r_[p[:2], p0[2]], Rotation.from_euler("z", yaw).as_matrix() @ R0
    rows = ctx["rows"].copy()
    js = np.unique(np.r_[np.arange(k, len(rows), LANDED_EVERY), len(rows) - 1])
    path = []
    for j in js:
        q = np.zeros(K.m.nq)
        q[3], q[K.qadr] = 1.0, rows[j]
        path.append(q)
    left = np.array([q[K.qadr[:6]] for q in _legs_solve(K, path, path[0], [(p, R), feet[1]])])
    new = np.array([np.interp(np.arange(k, len(rows)), js, left[:, i]) for i in range(6)]).T
    w = np.minimum(np.arange(len(rows) - k) + 1, LANDED_RAMP)[:, None] / LANDED_RAMP
    rows[k:, :6] = np.clip(rows[k:, :6] + w * (new - rows[k:, :6]), K.lo[:6], K.hi[:6])
    ctx["log"]["landed_mm"] = [round(float(x) * 1000, 1) for x in p - p0] + [round(math.degrees(yaw), 2)]
    return {"rows": rows, "feet": [(p.copy(), R.copy()), feet[1]]}


LIFT = {"rest": 0.02, "hand": 0.0, "cloth": 0.0}   # m: the cue lifted over the groove's walls while the arms correct
                                                   # (the hand's closed bridge holds it in its channel)


def look_and_correct(ctx: dict, sensors: dict) -> dict:
    """The look (StrokeController's first call, once the address has settled): the
    robot reads its posture from its sensors (measured()), sees where its cue's dome and its bridge's groove are
    against the cue line, moves both arms to put them back on it (the cue lifted LIFT over the groove's walls on the
    way, so it drops into the groove even if it lay on the bridge's head), settles, and strokes from there
    (_stroke_traj on the measured posture). The legs and the waist keep the first plan (new targets there would
    release the stance's internal load and move the base); the arms' static load the model misses (what their PD
    carries at the hold: kp x (target - encoder) beyond the feed-forward) is fed forward from here on, so they reach
    their targets. The backswing is shortened if the right arm cannot follow the line from the corrected posture;
    None (the first plan kept) if it still cannot."""
    K = kin(ctx["bridge"], ctx["grip_m"], ctx["ext_m"])
    xi, k = ctx["xi"], ctx["k"]
    q = measured(K, sensors, ctx["feet"])
    c, u = ctx["c"], ctx["u"]
    goal = {"cue_dome": c - xi[0] * u, "groove": c - xi[1] * u}
    err = lambda: {s: round(float(np.linalg.norm(K.pose(s)[0] - g)) * 1000, 2) for s, g in goal.items()}
    ctx["log"]["before_mm"] = err()
    Ru = ST._rot_from_x(u)

    def on_line(q0, up):
        return K.solve(q0, [[("cue_dome", goal["cue_dome"] + up, Ru, (0,), 1.0),
                             ("groove", goal["groove"], Ru, (0, 2), 1.0)]], q[K.qadr], iters=60, k_nom=0.02,
                       frozen=["base"] + list(range(15)))[0]
    q_corr = on_line(q, 0.0)
    ctx["log"]["after_mm"] = err()
    q_up = on_line(q_corr, np.array([0.0, 0.0, LIFT[ctx["bridge"]]]))
    load = GAINS[0] * (ctx["rows"][k - 1] - sensors["q"])
    load[:15] = 0.0
    n = int(round(PHASES["correct"] / DT / 2))
    traj = [q + float(minjerk(i / n)) * (q_up - q) for i in range(1, n + 1)]
    traj += [q_up + float(minjerk(i / n)) * (q_corr - q_up) for i in range(1, n + 1)]
    traj += [q_corr.copy()] * int(round(PHASES["settle"] / DT))
    try:
        tail, k_stroke, _, xs = _stroke_or_shorter(K, q_corr, c, u, xi, ctx["V_cmd"])
    except Infeasible as e:                           # out of reach from the corrected posture: the first plan
        ctx["log"]["kept"] = str(e)
        return None
    ctx["log"]["backswing"] = round(xs[2], 3)
    k_stroke += len(traj)
    press = bridge_press(K, q_corr) if ctx["bridge"] in PLAYER else None
    rows, qd, tau, kp, kd = _rows(K, ctx["bridge"], ctx["ext_m"], [q] + traj + tail, ctx["rows"][k - 1], k_stroke + 1,
                                  load=load, press=press)
    first = np.arange(k, k + len(rows)).clip(max=len(ctx["rows"]) - 1)    # the legs and the waist: the first plan
    rows[:, :15], tau[:, :15], qd[:, :15] = ctx["rows"][first, :15], ctx["tau"][first, :15], ctx["qd"][first, :15]
    full = [q] + traj + tail
    ref = []                                          # where the dome and the groove are meant to be, row by row
    for i in range(1, len(full) - 1, 2):
        K.set(full[i])
        ref.append((K.pose("cue_dome")[0], K.pose("groove")[0]))
    return {"rows": rows, "qd": qd, "tau": tau, "kp": kp, "kd": kd, "ref": ref, "stroke_row": k_stroke // 2,
            "settled_row": len(traj) // 2}


class StrokeController:
    """The platform skill's closed loop (stage.run's controller; built by motion()). Every `period` control steps
    from the address hold's end: the first call is the look-and-correct (look_and_correct: the posture put back on
    the cue line from the robot's sensors, the rest of the stroke re-planned); every later one reads the posture again
    (measured(): encoders and IMU only), compares the cue's dome with where the re-planned stroke wants it now (across
    the line from the groove where it stands to the contact point; in the forward stroke, across the aim's line) and,
    before the forward stroke, the groove with the aim's line (sideways: the support sets its height), and shifts the
    arms' targets for the rest of the stroke (in the forward stroke the cue's arm only) by the damped-least-squares
    joint step that cancels a GAIN (GAIN_STROKE) share of the difference (an integral action: the shift accumulates).
    Its state: the re-planned stroke and the shift. Deterministic; a call costs a forward kinematics, two Jacobians
    and a 4 x 14 solve."""
    period = 3                                     # control steps (30 ms)
    GAIN = 0.5
    GAIN_STROKE = 0.8
    STEP_MAX = 0.02                                # rad: the largest shift of a joint in one call
    OFF_MAX = 0.15                                 # rad: ... in all

    def __init__(self, ctx: dict):
        self.ctx, self.plan, self.k0, self.off = ctx, None, None, np.zeros(29)
        self.landed = None                            # foot_landed()'s rows and feet (the step's)
        self.trace = None                             # a list: (row, stroking, dome err right, up, groove err, yaw
                                                      # rate) per call, mm and deg/s (diagnostics)

    def step(self, sensors: dict) -> dict | None:
        ctx, k = self.ctx, int(sensors["step"])
        if (self.k0 is not None and k < self.k0) or (self.landed is not None and k < ctx["k_feet"]):
            self.plan, self.k0, self.off, self.landed = None, None, np.zeros(29), None   # a new run of the same
            ctx["k"] = ctx["k_look"]                                                     # plan: start over
        if self.plan is None:
            if ctx.get("k_feet") is not None and self.landed is None and k >= ctx["k_feet"]:
                self.landed = foot_landed(ctx, sensors, k)
                P = {key: ctx[key][k:] for key in ("qd", "tau")}
                return {"rows": self.landed["rows"][k:], "kp": ctx["kp"][k:], "kd": ctx["kd"][k:], **P}
            if k < ctx["k"]:
                return None
            ctx["k"] = k
            self.plan, self.k0 = look_and_correct(dict(ctx, **(self.landed or {})), sensors) or {}, k
            return self.plan or None
        j = k - self.k0
        if not self.plan or j >= len(self.plan["ref"]) or ctx["bridge"] in PLAYER:   # (the pendulum: the look only; a
            return None                                  # correction moves the welded kin cue, which the pendulum
                                                         # turns with the forearm)
        if j < self.plan["settled_row"]:                 # the look's own correction still under way
            return None
        K = kin(ctx["bridge"], ctx["grip_m"], ctx["ext_m"])
        measured(K, sensors, ctx["feet"])             # (K is left at the measured posture)
        c, u = ctx["c"], ctx["u"]
        ref_d, ref_g = self.plan["ref"][j]
        g = K.pose("groove")[0]
        stroking = j >= self.plan["stroke_row"] - 2      # the forward stroke: the dome only, the bridge left alone
        w = u if stroking else (c - g) / np.linalg.norm(c - g)   # the line the dome is held on: the aim's in the
        e_d = c - ((c - ref_d) @ u) * w - K.pose("cue_dome")[0]   # forward stroke (the bridge follows the cue: a
        e_d -= (e_d @ w) * w                          # line through it would chase it), before it the one from the
                                                      # groove where it stands; across the line only
        right = np.cross(u, (0.0, 0.0, 1.0))
        right /= np.linalg.norm(right)
        e_g = (ref_g - g) @ right                     # the groove kept on the aim's line, sideways only
        cols = K.vadr[15:]
        jd, jg = np.zeros((3, K.m.nv)), np.zeros((3, K.m.nv))
        mujoco.mj_jacSite(K.m, K.d, jd, None, K.site["cue_dome"])
        mujoco.mj_jacSite(K.m, K.d, jg, None, K.site["groove"])
        rows_A = [(np.eye(3) - np.outer(w, w)) @ jd[:, cols]] + ([] if stroking else [right @ jg[:, cols]])
        A, e = np.vstack(rows_A), (e_d if stroking else np.r_[e_d, e_g])
        dq = A.T @ np.linalg.solve(A @ A.T + 1e-6 * np.eye(len(A)), e)
        if stroking:
            dq[:7] = 0.0
        gain = self.GAIN_STROKE if stroking else self.GAIN
        P = self.plan
        step = ST.world(ctx["bridge"], ctx["ext_m"]).arb.speed * ST.BODY.dt
        room = np.maximum(0.95 * step - np.abs(P["rows"][j] - P["rows"][max(j - 1, 0)]), 0.0)[15:]   # the arbiter's
        change = np.clip(gain * dq, -np.minimum(room, self.STEP_MAX), np.minimum(room, self.STEP_MAX))   # continuity
        self.off[15:] = np.clip(self.off[15:] + change, -self.OFF_MAX, self.OFF_MAX)
        if self.trace is not None:
            up = np.cross(right, u)
            self.trace.append((j, stroking, round(float(e_d @ right) * 1000, 2), round(float(e_d @ up) * 1000, 2),
                               round(float(e_g) * 1000, 2), round(math.degrees(float(sensors["imu_gyro"][2])), 2)))
        ctx["log"].setdefault("corrections", 0)
        ctx["log"]["corrections"] += 1
        ctx["log"]["last_err_mm"] = round(float(np.linalg.norm(np.r_[e_d, e_g])) * 1000, 2)
        rows = np.clip(P["rows"][j:] + self.off, K.lo + 0.005, K.hi - 0.005)
        return {"rows": rows, "qd": P["qd"][j:], "tau": P["tau"][j:], "kp": P["kp"][j:], "kd": P["kd"][j:]}


def stroke(bridge: str, ball, phi_deg, V_cmd, a=0.0, b=0.0) -> dict:
    """Round 1's fixed-template stroke (TEMPLATES): the plan from CARRY for a stroke at the ball (x, y) along phi
    with commanded speed V_cmd and offsets a, b (motion()), its "address" fit info added. Raises Infeasible."""
    T = TEMPLATES[bridge]
    c, u, _, _ = shot_frame(ball, phi_deg, T["theta"], a, b)
    stance = stance_of(bridge, c, phi_deg)
    _, q_addr, info = address(bridge, c, u, stance)
    if info["error"] > 0.003 or info["com"] > 0.02 or info["clear"] < 0.003:
        raise Infeasible(f"no address posture (IK error {info['error'] * 1000:.1f} mm, CoM {info['com'] * 1000:.0f} "
                         f"mm off, closest pair {info['clear'] * 1000:.1f} mm)")
    p = motion(bridge, None, c, u, q_addr, stance, (T["xi_a"], T["xi_g"], T["xi_b"], T["xi_f"]), V_cmd, T["theta"])
    p["address"] = info
    return p


# ---------------------------------------------------------------- the platform's API
POSTURES = {"rest": ("rest",), "hand": ("hand",), "cloth": ("cloth",)}   # a bridge's postures: the rest on the
                                                     # cloth, the hand's closed bridge on the rail top and on the cloth
                                                     # (the extender's long cue is out: the wrist cannot hold it level)


def posture(bridge: str, t: dict) -> str:
    """The posture a template plays: "hand", "cloth", "rest" or "extender" (the rest and a cue extender)."""
    return bridge if bridge != "rest" else "extender" if t["ext"] > 0 else "rest"


def calibration() -> dict:
    """The stored speed calibration per posture ({posture: {"commanded": [...], "measured": [...], "v_max": ...}};
    screen/measure_stroke.py writes it), {} if none."""
    try:
        return json.loads(CALIBRATION.read_text())
    except FileNotFoundError:
        return {}


V_MAX = {k: v["v_max"] for k, v in calibration().items() if v.get("v_max")}   # m/s per posture: the fastest
                                                                               # stroke that lands (measured)


BREAK_V = 1.75   # m/s: the break (is_break) with the closed bridge on the cloth, above its cap: 19 of 40 racks break
                 # legally from (W/2, 0.35) (from 0.30 the bridge's base lands on the rail after the step and the robot
                 # falls); the hardest stroke, the one whose aim matters least
RACK_R = 0.18    # m: a full rack's balls all lie this close to their centroid (the triangle's corners: 0.165 m)


def is_break(pos: dict) -> bool:
    """The table is the break's: 15 object balls, all still racked (within RACK_R of their centroid)."""
    obj = np.array([p for k, p in pos.items() if k != "cue"], float).reshape(-1, 2)
    return len(obj) == 15 and bool((np.linalg.norm(obj - obj.mean(0), axis=1) < RACK_R).all())


def template_cap(bridge: str, t: dict, brk: bool = False) -> float:
    """The fastest stroke a template plays: its posture's V_MAX (its stroke path's bound without one; BREAK_V for the
    cloth on the break), and run_cap of its backswing."""
    vm = BREAK_V if brk and bridge == "cloth" else V_MAX.get(posture(bridge, t), t["v_bound"])
    return min(vm, run_cap(t["xi_b"]))


def max_speed(pos: dict, phi: float, bridge: str) -> float:
    """The fastest speed plan() takes for this shot (the best template_cap of the templates that reach it; 0 if
    none). At most speed_cap(bridge)'s posture caps; lower when the cue ball is near a cushion (a short backswing)."""
    brk = is_break(pos)
    return max((template_cap(bridge, t, brk) for t in candidates(pos, phi, bridge)), default=0.0)


def speed_cap(bridge: str) -> float:
    """The speed every posture of the bridge strokes (the least of their V_MAX; a posture without a measurement
    counts as its templates' slowest stroke bound)."""
    return min(V_MAX.get(k, min((t["v_bound"] for t in reach(bridge) if posture(bridge, t) == k), default=math.inf))
               for k in POSTURES[bridge])


def commanded(post: str, V: float) -> float:
    """The commanded speed that meets V at the contact for a posture (the calibration's inverse; V itself without
    one)."""
    cal = calibration().get(post)
    if not cal or not cal.get("measured"):
        return float(V)
    m, c = np.r_[0.0, cal["measured"]], np.r_[0.0, cal["commanded"]]     # through 0: no clamp below the table
    if V > m[-1]:
        return float(c[-1] + (V - m[-1]) * (c[-1] - c[-2]) / (m[-1] - m[-2]))
    return float(np.interp(V, m, c))


def aim_bias(post: str, key: str, V: float, tid: int | None = None) -> float:
    """How far a posture's strokes at speed V land off the aimed phi (deg), a or b (key "phi", "a" or "b"; the
    calibration's c0 + c1 V, plus its offset for template tid if it has one; 0 without one): plan aims that much the
    other way."""
    cal = calibration().get(post, {})
    c0, c1 = cal.get(f"{key}_bias", (0.0, 0.0))
    return c0 + c1 * V + cal.get(f"{key}_template", {}).get(str(tid), 0.0)


PLAN_ROWS_MAX = 1500    # rows (10 ms): a plan fits the stroke's time (plugin.STROKE_S, 15 s); the step into a player's
                        # stance brings the cloth and the hand to contact at ~13 s (1 of 41 hand plans past it, 10-28)


def plan(pos: dict, phi: float, V: float, a: float, b: float, bridge: str) -> dict:
    """The stroke plan for a shot (plan_reach), or Infeasible: no template of the bridge reaches it (the message
    says why the last one failed), the speed is above what the postures that reach it stroke (the message starts
    with "speed"), or the plan is longer than PLAN_ROWS_MAX rows."""
    if bridge not in POSTURES:
        raise Infeasible(f"no bridge {bridge!r}")
    if "cue" not in pos:
        raise Infeasible("no cue ball")
    cands, brk = candidates(pos, phi, bridge), is_break(pos)
    fast = [t for t in cands if V <= template_cap(bridge, t, brk)]
    if cands and not fast:
        cap = max(template_cap(bridge, t, brk) for t in cands)
        raise Infeasible(f"speed {V:.2f} m/s above what this shot's {bridge} postures stroke ({cap:.2f} m/s)")
    p = plan_reach(pos, phi, V, a, b, bridge, cands=fast)
    if len(p["rows"]) > PLAN_ROWS_MAX:
        raise Infeasible(f"the stroke takes {len(p['rows']) / 100:.2f} s, more than the stroke's {PLAN_ROWS_MAX / 100:.0f} s")
    return p


def clear_at_address(bridge: str, p: dict, pos: dict, gap: float = 0.003) -> str | None:
    """None if at address (the plan's posture) the cue and the bridge are `gap` clear of the table (the rest's head
    excepted: it stands on it), the robot does not cut into it (it may lean on it), and all are `gap` clear of every
    ball; else why not."""
    W = ST.world(bridge, p.get("ext_m", 0.0))
    W.set_grip(p.get("grip_m"))
    m, d = W.m, mujoco.MjData(W.m)
    q = p["q_address"]
    d.qpos[W.root:W.root + 7] = q[:7]
    d.qpos[W.arb.qadr] = q[kin(bridge, p.get("grip_m"), p.get("ext_m", 0.0)).qadr]
    for e in W.eqs:
        grip.place(m, d, e)
    for bid, mc in W.mocap.items():
        xy = pos.get(bid)
        d.mocap_pos[mc] = ST.PARK if xy is None else (xy[0], xy[1], ST.BALL_Z)
    mujoco.mj_kinematics(m, d)
    head = {"bridge_foot_l", "bridge_foot_r", "bridge_head", "bridge_vl", "bridge_vr"} if bridge == "rest" else \
        {"bridge_base", "bridge_vl", "bridge_vr"}
    balls = [(W.ball_geom[k], f"ball {k}") for k in pos if k in W.ball_geom]
    for i, g in enumerate(W.gid):
        name_g = m.geom(int(g)).name
        need = 0.0 if W.parts[i] not in ("cue", "bridge") else None if name_g in head else gap   # the robot may lean on
        others = ([(t, m.geom(t).name) for t in W.table] if need is not None else []) + balls  # the table; the
        for o, name in others:                                                                   # rest's head stands
            lim = gap if o not in W.table else need
            if mujoco.mj_geomDistance(m, d, int(g), int(o), 0.02, None) < lim:
                return f"{W.parts[i]} within {lim * 1000:.0f} mm of {name}"
    return None


# ---------------------------------------------------------------- the fast check
@functools.lru_cache(maxsize=2)
def cloud(bridge: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The template's "reach model": points (and radii) of the robot, the cue and the bridge in the shot's frame
    (origin: the dome centre at the contact; x along the shot, y to its left, z up; b = 0), over CARRY at the stance,
    the address and the end of the backswing; and which points are the cue's front 0.1 m (they may be at the cue
    ball), and which are the cue's. From one IK solve (cached): every shot of the template has this posture, moved."""
    T, K = TEMPLATES[bridge], kin(bridge)
    c, u, _, _ = shot_frame((0.0, 0.0), 0.0, T["theta"])
    stance = stance_of(bridge, c, 0.0)
    q_ready, q_addr, _ = address(bridge, c, u, stance)
    P, _ = arm_path(K, q_addr, c, u, np.linspace(T["xi_a"], T["xi_b"], 6), iters=30)
    q_back = q_addr.copy()
    q_back[K.qadr] = P[-1]
    m, d = K.m, K.d
    pts, rad, front, cue = [], [], [], []
    for q in (q_ready, q_addr, q_back):
        K.set(q)
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            pair = any(g in (int(m.pair_geom1[i]), int(m.pair_geom2[i])) for i in range(m.npair))
            if not pair or m.body(b).name == "cue":
                continue
            Rg, xg = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = int(m.geom_dataid[g])
                v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                v = v[:: max(1, len(v) // 80)]
                pts.append(v @ Rg.T + xg)
                rad.append(np.zeros(len(v)))
                front.append(np.zeros(len(v), bool))
                cue.append(np.zeros(len(v), bool))
            else:                                     # the cue's cylinder, the bridge's boxes: their axis / centre
                half = m.geom_size[g]
                s = np.linspace(-1.0, 1.0, 9)[:, None]
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                    ax = int(np.argmax(half))
                    p = xg + s * half[ax] * Rg[:, ax]
                    r = np.full(len(s), float(np.sqrt(np.sum(np.delete(half, ax) ** 2))))
                else:
                    p = xg + s * half[1] * Rg[:, 2]
                    r = np.full(len(s), float(half[0]))
                pts.append(p)
                rad.append(r)
                front.append(np.zeros(len(s), bool))
                cue.append(np.zeros(len(s), bool))
        x = np.arange(ST.BUTT_X, ST.CAP_X, 0.01)              # the cue: its axis every 1 cm, the local radius
        Rc, xc = K.pose("cue_dome")[1], K.pose("cue_dome")[0]
        pts.append(xc + x[:, None] * Rc[:, 0])
        rad.append(ST.cue_radius(ST.TIP_R - x))
        front.append(x > -(0.1 + T["xi_b"]))
        cue.append(np.ones(len(x), bool))
    pts, rad, front, cue = np.vstack(pts), np.concatenate(rad), np.concatenate(front), np.concatenate(cue)
    return pts - c, rad, front, cue                   # the shot frame for phi = 0 is the world's axes


def feasible(pos: dict, phi: float, bridge: str, margin: float = 0.01, cue: bool = True) -> bool:
    """A fast check (no physics, a few ms) that the robot can play the cue ball at pos along phi with this bridge:
    with a reach model (round 2: the rest) some template passes template_ok; else round 1's single template's cloud
    clear of the table and the balls. Speed and spin are not checked (plan does). cue=False (round 1 only) leaves the
    cue out (where the body alone could stand: a diagnostic)."""
    if "cue" not in pos:
        return False
    if reach(bridge):
        return bool(candidates(pos, phi, bridge, first=True))
    if bridge not in TEMPLATES:
        return False
    T = TEMPLATES[bridge]
    pts, rad, front, is_cue = cloud(bridge)
    if not cue:
        pts, rad, front = pts[~is_cue], rad[~is_cue], front[~is_cue]
    c, _, _, _ = shot_frame(pos["cue"], phi, T["theta"])
    ph = math.radians(phi)
    Rz = np.array([[math.cos(ph), -math.sin(ph), 0.0], [math.sin(ph), math.cos(ph), 0.0], [0.0, 0.0, 1.0]])
    w = pts @ Rz.T + c
    r = rad + margin
    x0, x1, y0, y1 = ST.OUTLINE
    inside = (w[:, 0] > x0 - r) & (w[:, 0] < x1 + r) & (w[:, 1] > y0 - r) & (w[:, 1] < y1 + r)
    on_rail = ~((w[:, 0] > r) & (w[:, 0] < ST.W - r) & (w[:, 1] > r) & (w[:, 1] < ST.L - r))
    if np.any(inside & (w[:, 2] - r < ST.CLOTH_Z)) or np.any(inside & on_rail & (w[:, 2] - r < ST.RAIL_TOP)):
        return False
    for k, xy in pos.items():
        dd = np.linalg.norm(w - np.array([xy[0], xy[1], ST.BALL_Z]), axis=1) - r - ST.R
        if np.any((dd < 0) & ~front if k == "cue" else dd < 0):
            return False
    return True


def reachable(cue, phi_deg: float, balls: dict) -> bool:
    """Whether either bridge's template can play the cue ball at cue (x, y) along phi among balls (feasible)."""
    pos = {k: v for k, v in balls.items() if k != "cue"}
    pos["cue"] = (float(cue[0]), float(cue[1]))
    return any(feasible(pos, phi_deg, b) for b in BRIDGES)


FULL_TORQUE_SPEED = np.array([30.86, 30.86, 30.86, 30.86, 30.86, 15.3, 15.3])   # rad/s: the right arm's motors
                                                                                # (body.toml [motors]: X1)


def path_quality(bridge: str, grip_m, c, u, q_addr, xi, ext_m: float = 0.0) -> dict:
    """How well the right arm can stroke along the cue line from q_addr: the speed bound (each joint's full-torque
    speed over its rate along the line, rad per metre of stroke), the rates, the closest self pair along the path,
    the IK residual. xi = (address, groove, backswing, follow-through end). A PLAYER bridge: the pendulum's (the
    elbow's rate; its swing's ends "xi_b", "xi_f"; the residual inf if the elbow does not swing SWING_MIN)."""
    K = kin(bridge, grip_m, ext_m)
    if bridge in PLAYER:
        return _swing_quality(K, q_addr, c, u, xi)
    xi_a, _, xi_b, xi_f = xi
    up = np.arange(xi_a, xi_b + 0.0101, 0.004)
    dn = np.arange(xi_a, max(xi_f, -0.06) - 0.0101, -0.004)
    P1, r1 = arm_path(K, q_addr, c, u, up, iters=25)
    P2, r2 = arm_path(K, q_addr, c, u, dn, iters=25)
    P = np.vstack([P2[::-1], P1[1:]])[:, R_ARM]
    rates = np.abs(np.diff(P, axis=0)).max(0) / 0.004
    clear = math.inf
    for Pk in list(P1[::3]) + list(P2[::3]):
        q = np.asarray(q_addr, float).copy()
        q[K.qadr] = Pk
        K.set(q)
        clear = min(clear, K.min_clearance()[0])
    K.set(q_addr)
    return {"v_bound": float(np.min(FULL_TORQUE_SPEED / np.maximum(rates, 1e-6))), "rates": rates.round(2).tolist(),
            "clear": float(clear), "residual": float(max(r1.max(), r2.max()))}


def _swing_quality(K: Kin, q_addr, c, u, xi) -> dict:
    """path_quality of the pendulum: the elbow's rate where the stroke is at speed (rad per metre of the dome's travel,
    from CRUISE before the contact to 5 cm after it: stroke_profile), the closest self pair of the body along the swing
    (the kin cue, welded, turns with the forearm: its pairs are left out)."""
    try:
        (ths, xs), xi_b, xi_f = swing(K, q_addr, c, u, xi)
    except Infeasible:
        return {"v_bound": 0.0, "rates": [], "clear": 0.0, "residual": math.inf}
    sel = (xs >= -0.05) & (xs <= CRUISE)
    rate = float(np.abs(np.gradient(ths, xs))[sel].max())
    m, d = K.m, K.d
    cue, clear = m.body("cue").id, math.inf
    for x in np.linspace(xi_f, xi_b, 7):
        K.set(at_swing(K, q_addr, (ths, xs), x))
        mujoco.mj_collision(m, d)
        for i in range(d.ncon):
            cc = d.contact[i]
            k = K.pair_of.get((int(cc.geom[0]), int(cc.geom[1])))
            if k is None or K.world_pair[k] or cue in (m.geom_bodyid[cc.geom[0]], m.geom_bodyid[cc.geom[1]]):
                continue
            clear = min(clear, float(cc.dist))
    K.set(q_addr)
    return {"v_bound": float(FULL_TORQUE_SPEED[3] / rate), "rates": [round(rate, 2)], "clear": clear,
            "residual": 0.0, "xi_b": float(xi_b), "xi_f": float(xi_f), "swing": (ths, xs)}


def at_swing(K: Kin, q_addr, ths_xs, x) -> np.ndarray:
    """q_addr with the elbow where the pendulum has the dome x behind the contact point (xi_map's (ths, xs))."""
    q = np.array(q_addr, float)
    q[K.qadr[ELBOW]] = float(np.interp(x, ths_xs[1], ths_xs[0]))
    return q


# ---------------------------------------------------------------- the reach model (round 2)
# A template = an address posture fitted once in the shot's frame (no table; the cue ball at REF_BALL, the shot along
# +x) for a grip, a groove distance and the support the rest's head stands on (the cloth or the rail top, which sets the
# cue's elevation, elevation()); its cloud (points of the robot, the cue and the bridge in CARRY, at address and at the
# end of the backswing) moves with the shot. feasible() tests the clouds against the table and the balls; plan() refits
# the first template that passes with the real table and balls in the IK.
XIS = (0.15, 0.2, 0.25, 0.3, 0.35)
REACH = {   # families: (extender m, grip m, support, groove distances in fitting order (continuation), the design shot:
            # None: no table; (D, a): the table there, the cue ball D from the head cushion along the shot,
            # the shot a degrees off the cushion's normal; ("rail", a): the same with the bridge on the rail top
            # RAIL_V_Y from the cushion's nose)
    # (the rest's grips are behind the cue's balance point, 1.01 m behind the dome centre, as a player holds a cue on a
    # rest: the loose grip (stage.PIVOT) carries no moment, so the cue's front lies on the open head by its weight; a
    # grip in front of it lifts the front off the head: at 1.0 m, 5 of 22 strokes lost the head, 10-25)
    "rest": [(0.0, g, "cloth", XIS, None) for g in (1.15, 1.3, 1.42)]
            + [(0.0, 1.42, "cloth", XIS, (1.05, a)) for a in (-30, 0, 30)],
    # (no cue extender: its long cue held in the air loads the 5 N m wrists with 3-5 N m; the cue sags 2-7 cm off the
    # line and the stroke does not land, step 0 round Y)
    # (a player's closed bridge on the rail top: the cue ball near the cushion, nearer than the cloth's; the shorter
    # the groove's distance, the shorter the backswing: SWING_MIN)
    "hand": [(0.0, g, "rail", (0.26, 0.3, 0.22, 0.18, 0.15, 0.12), ("rail", a)) for g in (0.75, 0.9)
             for a in (-25, 0, 25, 50)],
    # (a player's closed bridge on the cloth: the cue ball 0.35-0.55 m from the cushion; nearer, the bridge is on the
    # cushion; further, the trunk leans past TILT_MAX; shots turned to the right (a < 0) put the robot's right side
    # over the table)
    "cloth": [(0.0, 0.9, "cloth", (0.26, 0.3, 0.22), (D, a)) for D in (0.35, 0.45, 0.55) for a in (-25, 0, 25, 50)],
}
RAIL_V_Y = -0.025                                  # m: the hand's V on the rail top, from the cushion's nose (design)
REACH_FILE = HERE / "reach_{}.npz"
TEMPLATE_KEYS = ("grip", "xi_g", "theta", "v_bound", "ext", "xi_b", "lean")   # a template's numbers (the npz's meta)
STANCE_LEAN = (0.25, 0.3)                          # (rad, weight): the address leans the torso forward (waist pitch;
                                                   # a template that cannot is fitted upright); the head lower still,
                                                   # over the cue line, puts the torso in the stroking arm's way
REF_BALL = (3.0, 3.0)
XI_A, XI_F = 0.04, -0.15
FIT_ERROR = {"cloth": 0.004, "hand": 0.004}         # m: the address's dome and groove this near their places (else
                                                   # 2 mm; a player's head, forearm and elbow trade against them, and
                                                   # the look puts them back)
FIT_CLEAR_WORLD = {"cloth": 0.0025, "hand": 0.0025}   # m: the cue this clear of the rail it crosses (else 4 mm, 3
                                                   # mm at a refit; a 3 deg cue crosses the head rail low)
SUPPORT_Z = {"cloth": ST.CLOTH_Z, "rail": ST.RAIL_TOP}
ROBOT, CUE, BRIDGE, FEET, CARRY = range(5)        # cloud point kinds


def _cloud_of(K: Kin, q, kinds_robot: int, c, xi_b: float, cue=None):
    """(points, radii, kinds, cue-front flags) of one posture: the robot's collision meshes (sampled), the cue's axis
    every 1 cm with its radius (cue: its (dome, axis) when the kin cue, welded, is not where the real one is: the
    pendulum's, real_cue), the bridge's geoms (their long axis, the half-diagonal as radius), the rest's feet."""
    m, d = K.m, K.d
    K.set(q)
    pts, rad, kind, front = [], [], [], []
    for g in range(m.ngeom):
        b = m.body(int(m.geom_bodyid[g])).name
        name = m.geom(g).name
        Rg, xg = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        if "_sc" in name and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            v = v[:: max(1, len(v) // 40)]
            p, r, kd = v @ Rg.T + xg, np.zeros(len(v)), kinds_robot
        elif "_sc" in name:                           # the feet's contact spheres
            p, r, kd = xg[None], np.array([float(m.geom_size[g][0])]), kinds_robot
        elif b == "bridge":
            half = m.geom_size[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                p, r = xg[None], np.array([float(half[0])])
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                ax = int(np.argmax(half))
                p = xg + np.linspace(-1.0, 1.0, 5)[:, None] * half[ax] * Rg[:, ax]
                r = np.full(5, float(np.sqrt(np.sum(np.delete(half, ax) ** 2))))
            else:                                     # the rest's shaft (a capsule)
                n = max(2, int(half[1] / 0.01))
                p = xg + np.linspace(-1.0, 1.0, n)[:, None] * half[1] * Rg[:, 2]
                r = np.full(n, float(half[0]))
            kd = kinds_robot if kinds_robot == CARRY else \
                (FEET if name.startswith("bridge_foot") or name == "bridge_base" else BRIDGE)
        else:
            continue
        pts.append(p)
        rad.append(r)
        kind.append(np.full(len(p), kd))
        front.append(np.zeros(len(p), bool))
    x = np.arange(ST.butt_x(K.ext), ST.CAP_X, 0.01)
    xc, ax = (K.pose("cue_dome")[0], K.pose("cue_dome")[1][:, 0]) if cue is None else cue
    pts.append(xc + x[:, None] * ax)
    rad.append(ST.cue_radius(ST.TIP_R - x))
    kind.append(np.full(len(x), kinds_robot if kinds_robot == CARRY else CUE))
    front.append(x > -(0.1 + xi_b))
    return np.vstack(pts), np.concatenate(rad), np.concatenate(kind), np.concatenate(front)


def design_shot(xi_g: float, theta: float, design):
    """The design shot's (cue ball (x, y), phi) on the table, away from the head cushion (REACH; None: no table)."""
    if design is None:
        return None
    D, a = design
    phi = 90.0 + a
    if D == "rail":
        c, u, _, _ = shot_frame((0.0, 0.0), phi, theta)
        return (ST.W / 2, RAIL_V_Y - float((c - xi_g * u)[1])), phi
    return (ST.W / 2, D * math.cos(math.radians(a))), phi


def xi_of(bridge: str, xi_g: float) -> tuple:
    """A template's (address, groove, backswing, follow-through end) distances behind the contact point: the tip 2
    cm ahead of the groove at the backswing's end (a PLAYER's pendulum: SWING's, 6 cm ahead)."""
    if bridge in PLAYER:
        return XI_A, xi_g, min(SWING[0], xi_g - 0.06), SWING[1]
    return XI_A, xi_g, min(max(xi_g - 0.05, XI_A + 0.05), xi_g - 0.02), XI_F


def _template(bridge, grip_m, xi_g, support, seeds, ext_m=0.0, design=None):
    """Fit one template from the seeds (kin qpos), at the design shot (REACH); the best by the stroke's speed bound
    among the clean ones that pass template_ok there (a PLAYER's: by the fit's residual, its player tasks in it):
    leaning (STANCE_LEAN) if any does, else upright (a PLAYER's: its own stance)."""
    for lean in ((None,) if bridge in PLAYER else (STANCE_LEAN, None)):
        t = _template_at(bridge, grip_m, xi_g, support, seeds, ext_m, design, lean)
        if isinstance(t, dict) or lean is None:
            return t


def _template_at(bridge, grip_m, xi_g, support, seeds, ext_m, design, lean):
    th = elevation(xi_g, SUPPORT_Z[support], bridge=bridge)
    c, u, _, _ = shot_frame(REF_BALL, 0.0, th)
    xi = xi_of(bridge, xi_g)
    K = kin(bridge, grip_m, ext_m)
    K.place_balls({})
    shot = design_shot(xi_g, th, design)
    best = None
    try:
        K.place_table(*(shot or (None,)))
        for q0 in seeds:
            q, info = fit_address(bridge, grip_m, c, u, XI_A, xi_g, q0, iters=400, ext_m=ext_m, lean=lean)
            if info["error"] > FIT_ERROR.get(bridge, 0.002) or info["clear"] < 0.004 or \
                    info["clear_world"] < FIT_CLEAR_WORLD.get(bridge, 0.004) or stance_ok(bridge, info):
                continue
            pq = path_quality(bridge, grip_m, c, u, q, xi, ext_m=ext_m)
            if pq["residual"] > 0.002 or pq["clear"] < 0.003:
                continue
            score = -info["task"] if bridge in PLAYER else pq["v_bound"]
            if best is None or score > best[3]:
                best = (q, info, pq, score)
    finally:
        K.place_table(None)
    if best is None:
        return None
    q, info, pq, _ = best
    st = info["stance"]
    clouds = []
    q_ready = ready_kin(K, bridge, st)
    if bridge in PLAYER:
        xi = (XI_A, xi_g, pq["xi_b"], pq["xi_f"])
        q_back = at_swing(K, q, pq["swing"], pq["xi_b"])
    else:
        P, _ = arm_path(K, q, c, u, np.linspace(XI_A, xi[2], 5), iters=25)
        q_back = q.copy()
        q_back[K.qadr] = P[-1]
    for qq, kd in ((q_ready, CARRY), (q, ROBOT), (q_back, ROBOT)):
        cue = real_cue(K, q, qq) if bridge in PLAYER and qq is q_back else None
        clouds.append(_cloud_of(K, qq, kd, c, xi[2], cue))
    pts, rad, kind, front = (np.concatenate(z) for z in zip(*clouds))
    t = {"grip": grip_m, "ext": ext_m, "xi_g": xi_g, "xi_b": xi[2], "support": support, "theta": th,
         "lean": lean[0] if lean else 0.0,
         "v_bound": pq["v_bound"], "rates": pq["rates"], "q": q - np.r_[c, np.zeros(K.m.nq - 3)],
         "stance": np.array(st) - np.r_[c[:2], 0.0], "pts": pts - c, "rad": rad, "kind": kind, "front": front}
    why = None if shot is None else template_ok(t, {"cue": shot[0]}, shot[1])
    return t if why is None else why


SEED = {"rest": (0.0, 0.0, 0.256, 2.128, 0.59, 0.094, -0.481, 1.717, -0.114, 0.196,   # waist, both arms of a good
                 1.152, -0.501, 0.239, -0.597, 1.767, -0.395, -0.777),                # address (the IK's seed)
        "cloth": (-1.008, -0.03, 0.395, -1.095, 1.281, 2.128, 2.074, 1.43, -0.554, -0.997, 0.206, -0.982, 0.836,
                  -0.032, 1.019, -1.093, -0.602)}                                      # (a player's, 0.35 m out)
SEED["hand"] = SEED["cloth"]                       # (a player's: the same V block on the rail top, 4 cm higher)
PLAYER_STANCE = (0.82, 0.21, 0.11)                 # (back, left, yaw) of that address's stance from the contact point


def _seeds(bridge, K, c, g, shot=None):
    """Seed postures for a family of grip g: the robot ready at a few stances around the cue line (at a design shot,
    0.3 m behind the head rail at least) with a good address's arms."""
    def table_y(back, left):                         # the stance's distance into the table (design shot)
        a = math.radians(shot[1])
        return shot[0][1] + math.sin(a) * (c[0] - back - REF_BALL[0]) + math.cos(a) * (c[1] + left - REF_BALL[1])
    out = []
    if bridge in PLAYER:                             # around a player's address: the stance moved and turned, and
        b0, l0, y0 = PLAYER_STANCE                   # restarts (the player tasks have many local minima)
        rng = np.random.default_rng(0)
        lo, hi = K.lo.copy(), K.hi.copy()
        for j, (a, b) in WAIST_RANGE.items():
            lo[j], hi[j] = a, b
        for k, (db, dl, dy) in enumerate(((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (-0.1, 0.0, 0.0), (0.0, 0.1, 0.0),
                                          (0.0, -0.1, 0.0), (0.0, 0.0, 0.3), (0.0, 0.0, -0.3))):
            back, left = b0 + db, l0 + dl
            while shot is not None and table_y(back, left) > -ST.RAIL_W - 0.3:
                back += 0.05
            q0 = ready_kin(K, bridge, (c[0] - back, c[1] + left, y0 + dy))
            q0[K.qadr[12:]] = SEED[bridge]
            out.append(q0)
            if k < 3:
                for _ in range(2):
                    qr = q0.copy()
                    qr[K.qadr] = np.clip(qr[K.qadr] + rng.normal(0.0, 0.35, 29), lo, hi)
                    out.append(qr)
        return out
    for back, left, yaw, rsp, wy, wp in ((g - 0.1, 0.32, -0.8, 1.0, 0.0, 0.0), (g + 0.05, 0.15, -0.8, 0.4, 0.0, 0.0),
                                         (g - 0.1, 0.15, -0.4, 0.4, 0.4, 0.0), (g, 0.35, -0.4, 0.7, 0.4, 0.0),
                                         (g, 0.2, -0.4, 1.3, 0.4, 0.0), (g - 0.25, 0.25, -0.8, 1.3, 0.0, 0.45),
                                         (g - 0.25, 0.4, -1.1, 1.3, 0.4, 0.45), (g, 0.25, 0.0, 0.7, 0.0, 0.0)):
        while shot is not None and table_y(back, left) > -ST.RAIL_W - 0.3:
            back += 0.05
        q0 = ready_kin(K, bridge, (c[0] - back, c[1] + left, yaw))
        q0[K.qadr[12:]] = SEED[bridge]
        q0[K.qadr[12]], q0[K.qadr[14]] = wy, wp
        q0[K.qadr[JOINTS.index("right_shoulder_pitch_joint")]] += rsp - 0.7
        out.append(q0)
    return out


def build_family(bridge: str, i: int, log=print) -> list:
    """The templates of the family REACH[bridge][i] (a seed search at its first groove distance and on the rail,
    continuation after)."""
    ext, g, support, xis, design = REACH[bridge][i]
    K = kin(bridge, g, ext)
    out, last = [], None
    for xg in xis:
        th = elevation(xg, SUPPORT_Z[support], bridge=bridge)
        c, _, _, _ = shot_frame(REF_BALL, 0.0, th)
        seeds = _seeds(bridge, K, c, g, design_shot(xg, th, design))
        cont = [] if last is None else [last["q"] + np.r_[c, np.zeros(K.m.nq - 3)]]
        t = _template(bridge, g, xg, support, cont + (seeds if last is None or support == "rail" else seeds[:3]),
                      ext, design)
        log(f"  {bridge} ext {ext} grip {g} xi_g {xg} {support} design {design}: " +
            (f"theta {t['theta']:.1f} v_bound {t['v_bound']:.2f}" if isinstance(t, dict) else str(t)))
        if isinstance(t, dict):
            out.append(t)
            last = t
    return out


def build_reach(bridge: str, log=print) -> list:
    """Fit every template of REACH[bridge] (build_family) and store them in REACH_FILE (the cached reach model)."""
    out = [t for i in range(len(REACH[bridge])) for t in build_family(bridge, i, log)]
    save_reach(bridge, out)
    return out


def save_reach(bridge: str, out: list) -> None:
    """Store templates as the reach model of a bridge (REACH_FILE)."""
    keys = TEMPLATE_KEYS
    np.savez_compressed(str(REACH_FILE).format(bridge), meta=np.array([[t[k] for k in keys] for t in out]),
                        support=np.array([t["support"] for t in out]),
                        **{f"{k}_{i}": (t[k].astype(np.float32) if k in ("pts", "rad") else
                                        t[k].astype(np.int8) if k == "kind" else t[k])
                           for i, t in enumerate(out) for k in ("q", "stance", "pts", "rad", "kind", "front")})
    reach.cache_clear()


@functools.lru_cache(maxsize=2)
def reach(bridge: str) -> list:
    """The cached reach model of a bridge (REACH_FILE; [] if not built)."""
    try:
        z = np.load(str(REACH_FILE).format(bridge))
    except FileNotFoundError:
        return []
    out = []
    for i, (row, sup) in enumerate(zip(z["meta"], z["support"])):
        t = dict(zip(TEMPLATE_KEYS, (float(v) for v in row)), support=str(sup), id=i)
        t.update({k: z[f"{k}_{i}"] for k in ("q", "stance", "pts", "rad", "kind", "front")})
        out.append(t)
    return out


CUE_FRONT_GAP, STEEP_DEG = 0.007, 15.0             # m: the stroking front of a cue STEEP_DEG or steeper this clear
                                                   # of the table (a steep stroke near a cushion otherwise strikes the
                                                   # rail)
CARRY_GAP = 0.015                                  # m: CARRY at the stance this clear of the table (legal_stance's
                                                   # 1 cm and room for the refit's stance shift)


def template_ok(t: dict, pos: dict, phi: float) -> str | None:
    """None if template t can play the cue ball at pos along phi (its cloud against the table and the balls), else
    why not: the robot below the rail top over the table (at address it may touch it: lean on it), the cue and the
    bridge 5 and 4 mm clear of the table (a steep cue's front, which strokes, CUE_FRONT_GAP), CARRY at the stance
    CARRY_GAP clear of it, the rest's feet on their support, everything 1 cm clear of the balls (the cue's front
    excepted for the cue ball)."""
    c, _, _, _ = shot_frame(pos["cue"], phi, t["theta"])
    ph = math.radians(phi)
    Rz = np.array([[math.cos(ph), -math.sin(ph), 0.0], [math.sin(ph), math.cos(ph), 0.0], [0.0, 0.0, 1.0]])
    w = t["pts"] @ Rz.T + c
    kind, r = t["kind"], t["rad"]
    x0, x1, y0, y1 = ST.OUTLINE
    front_gap = CUE_FRONT_GAP if t["theta"] >= STEEP_DEG else 0.005
    margin = np.select([kind == ROBOT, kind == CARRY, kind == FEET, kind == BRIDGE, t["front"]],
                       [0.0, CARRY_GAP, 0.0, 0.004, front_gap], 0.005)
    rr = r + margin
    inside = (w[:, 0] > x0 - rr) & (w[:, 0] < x1 + rr) & (w[:, 1] > y0 - rr) & (w[:, 1] < y1 + rr)
    over_play = (w[:, 0] > rr) & (w[:, 0] < ST.W - rr) & (w[:, 1] > rr) & (w[:, 1] < ST.L - rr)
    top = np.where(over_play, ST.CLOTH_Z, ST.RAIL_TOP)
    hit = inside & (w[:, 2] - rr < top - 1e-9) & (kind != FEET)
    if hit.any():
        return f"{['robot', 'cue', 'bridge', 'feet', 'CARRY'][int(kind[hit][0])]} meets the table"
    f = kind == FEET
    fx, fy = w[f, 0], w[f, 1]
    on_cloth = (fx > 0.01) & (fx < ST.W - 0.01) & (fy > 0.01) & (fy < ST.L - 0.01)
    on_rail = ~on_cloth & (fx > x0 + 0.01) & (fx < x1 - 0.01) & (fy > y0 + 0.01) & (fy < y1 - 0.01) & \
        ~((fx > -0.01) & (fx < ST.W + 0.01) & (fy > -0.01) & (fy < ST.L + 0.01))
    if f.any() and not (on_cloth.all() if t["support"] == "cloth" else on_rail.all()):
        return f"the rest's head not on the {t['support']}"
    for k, xy in pos.items():
        dd = np.linalg.norm(w - np.array([xy[0], xy[1], ST.BALL_Z]), axis=1) - r - ST.R - 0.01
        bad = (dd < 0) & ~t["front"] if k == "cue" else dd < 0
        if bad.any():
            return f"{['robot', 'cue', 'bridge', 'feet', 'CARRY'][int(kind[bad][0])]} on ball {k}"
    return None


V_BOUND_MIN = 1.0                                  # m/s: templates whose stroke path allows less are not used


def candidates(pos: dict, phi: float, bridge: str, first: bool = False) -> list:
    """The reach model's templates that pass template_ok for this shot: without the extender first (its long cue
    strokes less surely), the fastest stroke (stroke path and run_cap) first (first: stop at the first one)."""
    out = []
    for t in sorted(reach(bridge), key=lambda t: (t["ext"], -min(t["v_bound"], run_cap(t["xi_b"])))):
        if t["v_bound"] >= V_BOUND_MIN and template_ok(t, pos, phi) is None:
            out.append(t)
            if first:
                break
    return out


def placed(t: dict, c, phi: float, nq: int) -> np.ndarray:
    """A template's posture (kin qpos) moved to a cue line through c at azimuth phi."""
    ph = math.radians(phi)
    q = np.array(t["q"], float)
    Rz = np.array([[math.cos(ph), -math.sin(ph), 0.0], [math.sin(ph), math.cos(ph), 0.0], [0.0, 0.0, 1.0]])
    out = q.copy()
    out[:3] = np.asarray(c) + Rz @ q[:3]
    qz = np.array([math.cos(ph / 2), 0.0, 0.0, math.sin(ph / 2)])
    mujoco.mju_mulQuat(out[3:7], qz, q[3:7].copy())
    return out


def plan_reach(pos: dict, phi: float, V: float, a: float, b: float, bridge: str, tries: int = 6,
               cands: list | None = None) -> dict:
    """The plan from the reach model: the first candidate template (up to `tries`; the same bridge length, support
    (a player's: and stance) and grip tried once; a bridge length and support whose refit misses rules out all its
    grips) whose posture,
    refitted on the real table among the real balls (a, b move the cue line; phi and b aimed off by the posture's
    aim_bias), keeps every clearance, stands legally, has a clear way to the address and a clear address; its
    motion() at the speed commanded for V."""
    why = "no template reaches this shot"
    tried, missed = set(), set()
    for t in (candidates(pos, phi, bridge) if cands is None else cands):
        geom = (round(t["xi_g"], 3), t["support"])
        if bridge in PLAYER:                          # (a player's templates differ in their stance: the refit's seed)
            geom += tuple(np.round(t["stance"], 3))
        if geom in missed or geom + (t["grip"],) in tried:
            continue
        if len(tried) >= tries:
            break
        tried.add(geom + (t["grip"],))
        g, xg, ext = t["grip"], t["xi_g"], t["ext"]
        phi_aim, a_aim, b_aim = (x - aim_bias(posture(bridge, t), key, V, t.get("id"))
                                 for x, key in ((phi, "phi"), (a, "a"), (b, "b")))
        theta = elevation(xg, SUPPORT_Z[t["support"]], bridge=bridge, a=a_aim, b=b_aim)  # the groove on its support
        c, u, _, _ = shot_frame(pos["cue"], phi_aim, theta, a_aim, b_aim)
        K = kin(bridge, g, ext)
        K.place_balls(pos)
        q, info = fit_address(bridge, g, c, u, XI_A, xg, placed(t, c, phi_aim, K.m.nq), ext_m=ext,
                              lean=(t["lean"], STANCE_LEAN[1]) if t.get("lean") else None)
        if info["error"] > FIT_ERROR.get(bridge, 0.002) or info["feet"] > 0.003 or info["clear"] < 0.004 or \
                info["clear_world"] < FIT_CLEAR_WORLD.get(bridge, 0.003) or stance_ok(bridge, info):
            why = (f"refit: error {info['error'] * 1000:.1f} mm, feet {info['feet'] * 1000:.1f} mm, clearance "
                   f"{info['clear_world'] * 1000:.1f} mm" + (f", {stance_ok(bridge, info)}" if stance_ok(bridge, info)
                                                              else ""))
            missed.add(geom)
            continue
        w = ST.legal_stance(info["stance"], bridge, g, ext)
        if w:
            why = f"stance: {w}"
            continue
        try:
            p = motion(bridge, g, c, u, q, info["stance"], (XI_A, xg, t["xi_b"], xi_of(bridge, xg)[3]),
                       commanded(posture(bridge, t), V), theta, ext)
        except Infeasible as e:
            why = str(e)
            continue
        w = clear_at_address(bridge, p, pos)
        if w:
            why = f"address: {w}"
            continue
        p.update(address=info, template={k: t.get(k) for k in ("grip", "ext", "xi_g", "support", "theta", "v_bound", "id")},
                 posture=posture(bridge, t))
        return p
    raise Infeasible(why)


# ---------------------------------------------------------------- the reach table (for a player's own planning)
TABLE_FILE = HERE / "reach_table.npz"
TABLE_CELL, TABLE_DIR = 0.05, 5.0                  # m, deg: the table's cells and directions
RULE_KINDS = (("the cue", (1,)), ("the bridge", (2, 3)), ("the carried tools", (4,)), ("the body", (0,)))
RULE_PCT = 25.0                                    # %: the share of the templates' boxes the rule's box reaches


def _table_xy() -> tuple[np.ndarray, np.ndarray]:
    """The cells' centres on the cloth (x, y; kept R inside the cushions)."""
    xs = (np.arange(math.ceil(ST.W / TABLE_CELL)) + 0.5) * TABLE_CELL
    ys = (np.arange(math.ceil(ST.L / TABLE_CELL)) + 0.5) * TABLE_CELL
    return np.clip(xs, ST.R, ST.W - ST.R), np.clip(ys, ST.R, ST.L - ST.R)


@functools.lru_cache(maxsize=2)
def ball_boxes(bridge: str) -> list:
    """The ball rule's boxes: in the shot's frame (the cue ball's centre at the origin, x along the shot, y to its
    left; m), where a ball's centre blocks the shot: per part (RULE_KINDS) the box around each template's points
    between the cloth and a ball's top plus 1 cm, grown by R + 1 cm and the points' radius; the box a RULE_PCT share
    of the templates' boxes reach (feasible() picks among the templates: the box around them all blocks too much).
    [(part, x0, x1, y0, y1)]."""
    out = []
    for name, kinds in RULE_KINDS:
        ext = []
        for t in reach(bridge):
            c, _, _, _ = shot_frame((0.0, 0.0), 0.0, t["theta"])
            w, r = t["pts"] + c, t["rad"]
            band = (w[:, 2] - r < ST.BALL_Z + ST.R + 0.01) & (w[:, 2] + r > ST.CLOTH_Z) & np.isin(t["kind"], kinds)
            if band.any():
                e = ST.R + 0.01 + float(r[band].max())
                ext.append((w[band, 0].min() - e, w[band, 0].max() + e, w[band, 1].min() - e, w[band, 1].max() + e))
        if ext:
            E = np.array(ext)
            lo, hi = 100.0 - RULE_PCT, RULE_PCT
            x0, x1, y0, y1 = (round(float(np.percentile(E[:, i], p)), 3) for i, p in enumerate((lo, hi, lo, hi)))
            if x0 < x1 and y0 < y1:                   # (the share's box can be empty)
                out.append((name, x0, x1, y0, y1))
    return out


def ball_rule_blocks(pos: dict, phi: float, bridge: str) -> bool:
    """The plain-text ball rule: a ball other than the cue ball whose centre lies in one of ball_boxes (the shot's
    frame) blocks the shot."""
    cx, cy = pos["cue"]
    ph = math.radians(phi)
    ca, sa = math.cos(ph), math.sin(ph)
    for k, (x, y) in pos.items():
        if k == "cue":
            continue
        dx, dy = x - cx, y - cy
        u, v = ca * dx + sa * dy, -sa * dx + ca * dy
        if any(x0 <= u <= x1 and y0 <= v <= y1 for _, x0, x1, y0, y1 in ball_boxes(bridge)):
            return True
    return False


def build_reach_table(n_check: int = 1000, seed: int = 11, log=print, grid=None) -> dict:
    """feasible() on the empty table at every cell centre and direction per bridge, and how well the table (the
    nearest cell and direction) with the ball rule agrees with feasible() on n_check random shots (the cue ball and
    phi uniform; empty, and among 15 scattered balls); stored in TABLE_FILE. Rebuild it when the reach model
    changes. grid: the bridges' feasible() grids already computed (reach_rows' rows stacked)."""
    xs, ys = _table_xy()
    dirs = np.arange(0.0, 360.0, TABLE_DIR)
    grid = dict(grid or {})
    for br in BRIDGES:
        if br not in grid:
            grid[br] = reach_rows(br, range(len(xs)))
        log(f"  {br}: {grid[br].mean() * 100:.1f} % of cells x directions feasible")
    rng = np.random.default_rng(seed)
    agree = {f"{br}_{k}": 0 for br in BRIDGES for k in ("empty", "balls")}
    for _ in range(n_check):
        cue = (float(rng.uniform(ST.R, ST.W - ST.R)), float(rng.uniform(ST.R, ST.L - ST.R)))
        phi = float(rng.uniform(0.0, 360.0))
        balls = {}
        while len(balls) < 15:
            p = (float(rng.uniform(ST.R, ST.W - ST.R)), float(rng.uniform(ST.R, ST.L - ST.R)))
            if all(math.dist(p, q) > 2.2 * ST.R for q in list(balls.values()) + [cue]):
                balls[str(len(balls) + 1)] = p
        cell = (int(np.argmin(np.abs(xs - cue[0]))), int(np.argmin(np.abs(ys - cue[1]))),
                int(round(phi / TABLE_DIR)) % len(dirs))
        for br in BRIDGES:
            says = bool(grid[br][cell])
            agree[f"{br}_empty"] += says == feasible({"cue": cue}, phi, br)
            pos = dict(balls, cue=cue)
            agree[f"{br}_balls"] += (says and not ball_rule_blocks(pos, phi, br)) == feasible(pos, phi, br)
    pct = {k: round(100.0 * v / n_check, 1) for k, v in agree.items()}
    np.savez_compressed(TABLE_FILE, **{f"grid_{br}": np.packbits(g, axis=-1) for br, g in grid.items()},
                        agree=json.dumps(pct), n_check=n_check)
    reach_table.cache_clear()
    return pct


def reach_rows(bridge: str, rows) -> np.ndarray:
    """feasible() on the empty table for bridge at the cells of the given x rows, every direction (bool [x, y, dir])."""
    xs, ys = _table_xy()
    dirs = np.arange(0.0, 360.0, TABLE_DIR)
    return np.array([[[feasible({"cue": (xs[i], y)}, ph, bridge) for ph in dirs] for y in ys] for i in rows])


@functools.lru_cache(maxsize=1)
def reach_table() -> dict:
    """Where each bridge reaches on the empty table, JSON-able (TABLE_FILE; {} if not built): the cue ball at each
    cell centre (x_m, y_m: TABLE_CELL cells on the cloth) along each direction (dir_deg: every TABLE_DIR, phi as
    plan's), "1" if feasible() accepts it (feasible[bridge][i][j] is a string over the directions for cell (x_m[i],
    y_m[j])); the ball rule (text and boxes) and the agreement (%) of the table with feasible() (empty table: the
    nearest cell and direction; with balls: also the rule)."""
    try:
        z = np.load(TABLE_FILE)
    except FileNotFoundError:
        return {}
    xs, ys = _table_xy()
    dirs = np.arange(0.0, 360.0, TABLE_DIR)
    feas = {br: [["".join("1" if v else "0" for v in np.unpackbits(z[f"grid_{br}"][i, j])[:len(dirs)])
                  for j in range(len(ys))] for i in range(len(xs))] for br in BRIDGES}
    boxes = {br: [list(b) for b in ball_boxes(br)] for br in BRIDGES}
    rule = ("With balls on the table, a shot the table accepts is blocked when another ball's centre lies in one of "
            "the bridge's boxes, given in the shot's frame: the cue ball's centre at the origin, x along the shot, y "
            "to its left, metres (part, x0, x1, y0, y1; boxes that a quarter of the bridge's postures reach, so an "
            "approximation: feasible() decides). " +
            " ".join(f"{br}: " + "; ".join(f"{p} [{x0}, {x1}] x [{y0}, {y1}]" for p, x0, x1, y0, y1 in b) + "."
                     for br, b in boxes.items()))
    return {"cell_m": TABLE_CELL, "dir_deg": TABLE_DIR, "x_m": [round(float(x), 4) for x in xs],
            "y_m": [round(float(y), 4) for y in ys], "dirs_deg": [float(d) for d in dirs], "feasible": feas,
            "ball_rule": rule, "ball_boxes": boxes, "agreement_pct": json.loads(str(z["agree"])),
            "n_check": int(z["n_check"])}
