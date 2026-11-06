"""American football world: 8 v 8 (TEAM_SIZE) full Booster T1 humanoids, one football; the referee (af_referee.py,
a mixin) on the NFL rules mapped onto the T1 (the field scaled 1/3; the deviations are in sport.toml [[deviations]]).
Built from sports/flagfootball rc-14 (copied: a sport never imports another).

Everything that changes the world happens in World.advance() (one 20 ms control step = 4 physics steps of 5 ms) and in
World.command() (a robot's new command, applied at a control-step boundary). The referee's decisions are deterministic
functions of the simulator state, so the logged (step, robot, command) list replays a match bit-exactly in a fresh
process.

Coordinates: world frame of af_scene.py (team A attacks +x). A team's own frame is the world for A and the world turned
by 180 degrees about z for B; every team attacks +x in its own frame (no change of ends).

The robots (as flagfootball): the full Booster T1 under the body-realism rule A + B, the platform's PD every 5 ms behind
a 20 ms action latency, a 20 ms control step. Each robot's joint targets come once per control step from
  the joint level (the Engineer track): the program's rows of joint targets (every joint, the entry's order);
  the skill layer (the scripted teams, the practice player's team, the Athlete track): the platform's learned walking
      and get-up skills (skills.py, rl/skills/booster_t1_23dof) on a walk command, the throw, and the contact skills of
      af_skills.py (tackle, block, protect; INTERFACES §4) or, without them, the world's scripted arm overlays.

The ball, the hold, the grip and the catch are flagfootball rc-13's (FF-D3 / FF-D5 there): a held ball welded to one
forearm, slipping out above its hold's grip limit; a closed arm catches a ball in flight within CATCH_R. Here a ball
that slips out (a fumble) or a backward pass on the ground is LIVE (ball_state "loose"): the catch rule picks it up, a
downed robot touching it recovers it (af_referee).

Contacts: af_contact.Digest sums each control step's contacts (robot-robot impulses, head impulses, the ground, the
ball); World.contacts is the digest of the last control step (INTERFACES §5).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import deque

import numpy as np

import mujoco
import afconst as FC
import af_scene as SC
from af_scene import (BALL_R, END_X, HALF_L, HALF_W, ROBOTS, YD)  # noqa: F401 (re-exported)
import af_contact
import af_perf
from af_referee import Referee

HERE = os.path.dirname(os.path.abspath(__file__))
BODY, BODY_NAME, BW = SC.BODY, SC.BODY_NAME, SC.BW
JOINT_NAMES = list(BODY.joint_names)
NJ = len(JOINT_NAMES)
PHYS_DT = float(BODY.physics_dt)
CONTROL_DT = 0.02
SUB = int(round(CONTROL_DT / PHYS_DT))
TEAMS = ("A", "B")
SIDES = ("left", "right")
SHELL_BIT = SC.SHELL_BIT                # the robots' visible shells (af_scene): they touch only the ball (rc-13)
OTHER = {"A": "B", "B": "A"}
TEAM_ROBOTS = {t: tuple(r for r in ROBOTS if r[0] == t) for t in "AB"}
N = SC.TEAM_SIZE
REVISION = "amfootball-1"
HEAD_JOINTS = [j for j in JOINT_NAMES if "head" in j]
HEAD_HOLD = tuple(float(x) for x in BW["athlete_head"])
HEAD_OBS_POSE = tuple(float(x) for x in BW["skill_head_obs"])

# ---- the match (the referee's own numbers are in af_referee.py) ---------------------------------------------------------
HALF_S = float(os.environ.get("FOOTBALL_HALF_S", str(FC.HALF_S)))   # AF-D6: two halves of 10 minutes
PLACE_HOLD_S = 1.0                    # the joint level: a placed robot is held upright this long
# ---- the hold, the snap, the hand-off, the throw, the catch -------------------------------------------------------------
HANDOFF_M = 1.0                       # a hand-off: the two trunks within this
# the hold (FF-D5, rc-13: no clipping): the held ball lies along the forearm on its inner side (the hand link's +x, the
# side the elbow bends to), its surface clear of the forearm and the hand (the vendor's visual mesh: 7 mm; the
# collision capsule 8 mm, the hand sphere 14 mm), its long axis along the forearm; it collides with the holder's other
# parts as with everything else, so no part of the holder passes through it
HOLD_OFF = 0.112                      # the ball's centre this far from the forearm's axis (link +x) ...
HOLD_ALONG = 0.15                     # ... and this far from the elbow along the forearm (the hand sphere at 0.216)
HOLD_POS = {k: tuple(v) for k, v in FC.HOLD_POS.items()}   # in the hand link: (HOLD_OFF, -+HOLD_ALONG, 0)
HOLD_QUAT = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))   # the ball's long axis (its x) along the link's y
THROW_VMAX = float(os.environ.get("FOOTBALL_THROW_VMAX", str(FC.THROW_VMAX)))   # m/s: the skill layer's release
                                      # speed cap (B9: a joint-level step swing of the T1's right arm reaches 4.4-4.8 m/s
                                      # with the ball at a useful elevation; tests/test_b9)
THROW_WINDUP_S = FC.THROW_WINDUP_S    # the skill layer's throw: the robot stops and winds up this long
THROW_SD_DIR = math.radians(1.5)      # the throw's execution error (seeded): direction, and speed (relative)
THROW_SD_SPEED = 0.03
THROW_EXCLUDE_S = 0.0                 # rc-13: the thrown ball collides with its thrower at once (up to rc-12: not for
                                      # 0.25 s, so it could pass through the thrower's head or arm)
BALL_CD = 0.12                        # drag coefficient on the 0.15 m cross-section (a nose-first football; FF-D6)
CATCH_R = 0.12                        # FF-D5: a closed hand (or the two-arm cradle) takes a ball whose centre comes this
                                      # close (rc-4; 0.30 around a point ahead of the trunk up to rc-3)
CRADLE = (0.36, 0.0, 0.03)            # the cradle: between the forearms of CATCH_POSE, in the trunk frame (FK: the hands
                                      # 0.20 m apart, 0.41 m ahead at the chest)
CRADLE_HANDS_M = 0.15                 # rc-12: the cradle is a catch point only while both hands are within this of it
                                      # (CATCH_POSE: 0.114 m; a trunk-fixed point caught with the arms hanging, CATCHTEST)
                                      # rc-13: and both hands closed (the arms close around the ball)
CATCH_Z = FC.CATCH_Z
# the receiving arms (the skill layer's, rc-4): both arms forward and in at the chest, a cradle between the forearms
CATCH_POSE = {"left_shoulder_pitch_joint": -1.3, "left_shoulder_roll_joint": -1.6, "left_elbow_pitch_joint": -0.4,
              "left_elbow_yaw_joint": 0.5, "right_shoulder_pitch_joint": -1.3, "right_shoulder_roll_joint": 1.6,
              "right_elbow_pitch_joint": -0.4, "right_elbow_yaw_joint": -0.5}
RECEIVE_LEAD_S = THROW_WINDUP_S       # rc-12: the receiving arms rise this long before a skill throw's release (its
                                      # whole wind-up: the cradle needs both hands near it)
CATCH_POSE_M = 3.0                    # the skill layer holds CATCH_POSE while a pass is in the air this near, facing it
# the skill layer's holds (rc-13, 11-04: as real football): a runner TUCKS the ball (on the forearm, pressed to
# the flank: 7 mm from the trunk's shell, clear of the legs raised 0.7 rad by 0.033 m), the quarterback too (the
# TWO-HANDED hold in front of the belly, the other forearm 7 mm from the ball, is defined but off: QB_TWO_HANDS); the
# throw's wind-up lifts it on the throwing arm alone in front of the shoulder (THROW_ARM, the other arm let go). The
# right arm's (shoulder pitch, shoulder roll, elbow pitch, elbow yaw); the left mirrored (roll and elbow yaw negated)
TUCK_ARM = tuple(FC.TUCK_ARM)
CARRY_ARM = TUCK_ARM                  # (the name up to the first rc-13 draft)
TWOHAND_ARM = tuple(FC.TWOHAND_ARMS[f"right_{k}_joint"] for k in ("shoulder_pitch", "shoulder_roll", "elbow_pitch",
                                                                   "elbow_yaw"))   # the holding arm (FC.TWOHAND_ARMS)
TWOHAND_OTHER = tuple(FC.TWOHAND_ARMS[f"left_{k}_joint"] for k in ("shoulder_pitch", "shoulder_roll", "elbow_pitch",
                                                                   "elbow_yaw"))   # the other arm (as the left's)
THROW_ARM = (-1.72, 1.52, 0.08, -0.5)
QB_TWO_HANDS = False                  # the skill layer's quarterback tucks the ball too: the learned walking policy,
                                      # standing still with its arms brought into the two-handed hold (from the snap
                                      # or from the tuck), toppled within 2-5 s, and walking it lost the hold (one_arm);
                                      # the two-handed hold (TWOHAND_*, 120 N) is the Engineer's to use
HOLD_LEAD_RAD = 0.3                   # the tuck: the elbows wait until the shoulder pitch is this near the hold's (the
                                      # quarterback's two-handed hold moves all joints at once: led, it toppled the walk)
THROW_ARM_RATE = 15.0                 # rad/s: ... and to the wind-up (settled by the release: an arm still rising would
                                      # strike the ball it lets go)
HOLD_ARM_RATE = FC.HOLD_ARM_RATE      # rad/s: the holding arm's targets move to these at most this fast (a step of the
                                      # targets would whip the ball out of the hold)
SETTLE_S = 0.2                        # a caught ball is held where it is, softly, and drawn into the hold over this
SOFT_SOLREF, HOLD_SOLREF = 0.02, 0.004    # the weld's time constant at the catch, and the hold's (scene: 0.004)
CATCH_FACING = math.radians(70.0)
CATCH_EVERY_PHYSICS_STEP = os.environ.get("FOOTBALL_CATCH_PHYS", "1") == "1"
# the grip (FF-D5, rc-13; as basketball3x3 D18): each hand open or closed (a command); the hold is a weld, the ball
# slips out when holding it takes more than its hold's GRIP_LIMIT_N (on average over a control step); an opening hand lets go HAND_OPEN_S after its command
CATCH_VREL = 6.0                      # m/s: the ball's speed relative to the catching hand (the cradle: the hands' mean)
                                      # at most this (ESTIMATE: stopping 0.33 kg from 6 m/s within the arm's ~0.1 m of
                                      # give takes 0.33 x 6^2 / 0.2 = 59 N, the one-arm grip's limit)
# the grip limit depends on the hold (hold_kind, each control step from the geometry): the ball slips out when the hold
# takes more grip (grip_force: what the forearm bears, pressing the ball onto it, needs none) on average over a control
# step than (ESTIMATE: the T1 has no fingers; an E4310 (38.3 N m) clamps the ball at about 0.15-0.2 m with ~200-250 N,
# leather on the robot's plastic, friction ~0.3-0.4):
GRIP_LIMIT_N = dict(FC.GRIP_LIMIT_N)  # tuck 150 N: pinned between the forearm and the torso (two clamping surfaces);
                                      # two_hands 120 N: squeezed between both forearms; one_arm 60 N: on one forearm
                                      # away from the body (the wind-up, an arm held out): fumble-prone
TUCK_GAP = 0.02                       # tuck: the ball within this of the holder's trunk or waist (their shells or geoms)
TWOHAND_GAP = 0.03                    # two hands: the other arm closed and its forearm within this of the ball (L3 v L3: 9 mm median, 3 cm 90th percentile)
SLIP_GRACE_S = 0.6                    # no slip test this long after a snap or a hand-off puts the ball in a hand (the
                                      # holding arm moves to the carry; a catch: SETTLE_S)
HAND_OPEN_S = FC.HAND_OPEN_S          # an opening hand lets the ball go this long after its command (ESTIMATE: the arm's
                                      # clamp opening, as basketball3x3's Dex3-1)
RELEASE_JITTER_S = FC.RELEASE_JITTER_S   # that latency varies by N(0, this) per opening, each team its own seeded stream
                                      # (framework rule 11: the first team's 1, the other's 2; ESTIMATE)
AIR_MAX_S = 4.0                       # a ball in flight longer than this is dead (incomplete)
ROLL_W_MAX = 50.0                     # rad/s: a dead ball's spin while it rolls on out of play (amfootball-2) is held to
                                      # this: the ellipsoid tumbling end over end faster than ~90 rad/s diverges under
                                      # the implicitfast integrator at 5 ms (probe 11-06: 60 rad/s stays, 90 grows, 120
                                      # explodes within 2 s; an L3 v L3 game reset its world from a 166 rad/s pass)
TACKLE_SLOW_M = 1.2                   # the scripted tackle (no af_skills tackle): within this of its target the tackler
TACKLE_SLOW_V = 0.8                   # slows to this (m/s) with both arms forward (the AMFOOTBALL spike's WRAP)
# the reach pose (both arms forward and down: the hands about 0.3 m ahead of the trunk at hip-flag height): overlaid
# on the walking skill's arm targets while a pull runs
REACH_POSE = {"left_shoulder_pitch_joint": -0.6, "left_shoulder_roll_joint": -1.6, "left_elbow_pitch_joint": 0.0,
              "left_elbow_yaw_joint": -0.5, "right_shoulder_pitch_joint": -0.6, "right_shoulder_roll_joint": 1.6,
              "right_elbow_pitch_joint": 0.0, "right_elbow_yaw_joint": 0.5}
REACH_HAND = (0.30, 0.14, -0.13)      # the hands at the reach pose in the trunk frame (FK at rest: x ahead, |y|, z)
# ---- falls (as sports/soccer_hsl: the trunk below FALL_Z or tilted beyond FALL_TILT; up = UP_Z, UP_TILT, UP_HOLD_S)
FALL_Z = round(0.59 * float(BODY.decl["rest"]["base_z_m"]), 3)
FALL_TILT = math.radians(60.0)
UP_Z = round(0.85 * float(BODY.decl["rest"]["base_z_m"]), 3)
UP_TILT, UP_HOLD_S = math.radians(25.0), 1.0
FALL_SETTLE_S, GETUP_RUN_S, LIMP_S = 0.6, 10.0, 1.0
GETUP_STEP_S = 1.0                    # after a get-up the walking skill steps in place this long, then walks (soccer_hsl GETUPFIX)
# ---- contact (FF-D8; IFAF 2-11-3: contact = touching an opponent with impact) ----------------------------------------
ROBOT_R = float(BW["robot_r"])
TRAJ_MAX = 50
BENCH_Y = HALF_W + 0.6                # the team areas: beside the own side line (team A's at y < 0 in its frame)
LOCO_RANGE_DEFAULT = (np.array([-1.0, -1.0, -2.0]), np.array([3.0, 1.0, 2.0]))

_SKL = None


def skl_mod():
    global _SKL
    if _SKL is None:
        import skills as m
        _SKL = m
    return _SKL


def skill_npz(kind):
    return os.path.join(HERE, "rl", "skills", BODY_NAME, f"{kind}.npz")


def _loco_range():
    p = skill_npz("loco")
    if not os.path.isfile(p):
        return LOCO_RANGE_DEFAULT
    z = np.load(p, allow_pickle=False)
    return np.asarray(z["cmd_lo"], float), np.asarray(z["cmd_hi"], float)


WALK_LO, WALK_HI = _loco_range()
WALK_LO_P, WALK_HI_P = np.minimum(WALK_LO, 0.0), np.maximum(WALK_HI, 0.0)


def walk_physical(v):
    v = np.clip(np.asarray(v, float), -1.0, 1.0)
    return np.where(v >= 0.0, v * WALK_HI, -v * WALK_LO)


def walk_api(c):
    c = np.asarray(c, float)
    return np.where(c >= 0.0, c / WALK_HI, c / -WALK_LO)


ARM_KEYS = ("shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw")


def arm_pose(side, right, raw_left=False):
    """One arm's joint targets from the right arm's (pitch, roll, elbow pitch, elbow yaw); the left mirrored. raw_left:
    the values are the left arm's (mirrored for the right)."""
    mirror = side == ("right" if raw_left else "left")
    sg = (1.0, -1.0, 1.0, -1.0) if mirror else (1.0, 1.0, 1.0, 1.0)
    return {f"{side}_{k}_joint": sg[i] * float(right[i]) for i, k in enumerate(ARM_KEYS)}


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def yaw_of(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def to_team(team, xy):
    xy = np.asarray(xy, float)
    return xy.copy() if team == "A" else -xy


def from_team(team, xy):
    return to_team(team, xy)


def yaw_to_team(team, yaw):
    return float(yaw) if team == "A" else float(_wrap(yaw + np.pi))


def jdefault(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def _gravity_body(quat_wxyz):
    w, x, y, z = (float(v) for v in quat_wxyz)
    return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def tilt_of(quat_wxyz) -> float:
    g = _gravity_body(quat_wxyz)
    return float(math.acos(max(-1.0, min(1.0, -g[2]))))


def axis_rot(axis, a):
    x, y, z = (float(v) for v in axis)
    c, s = math.cos(a), math.sin(a)
    C = 1.0 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def _pose_T(pos, quat):
    T = np.eye(4)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    T[:3, :3], T[:3, 3] = R.reshape(3, 3), np.asarray(pos, float)
    return T


def _shift(p):
    T = np.eye(4)
    T[:3, 3] = p
    return T


def head_chain(m, prefix="A1:") -> dict:
    """The head camera's kinematic chain in the trunk's frame (as sports/soccer_hsl)."""
    jy, jp = (m.joint(prefix + j) for j in HEAD_JOINTS)
    by, bp = int(m.jnt_bodyid[jy.id]), int(m.jnt_bodyid[jp.id])
    cam = m.camera(prefix + "egocentric").id
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    A = _pose_T(m.body_pos[by], m.body_quat[by]) @ _shift(m.jnt_pos[jy.id])
    B = _shift(-m.jnt_pos[jy.id]) @ _pose_T(m.body_pos[bp], m.body_quat[bp]) @ _shift(m.jnt_pos[jp.id])
    C = _shift(-m.jnt_pos[jp.id]) @ _pose_T(m.cam_pos[cam], m.cam_quat[cam]) @ flip
    return dict(T_trunk_yaw=A.tolist(), yaw_axis=[float(x) for x in m.jnt_axis[jy.id]], T_yaw_pitch=B.tolist(),
                pitch_axis=[float(x) for x in m.jnt_axis[jp.id]], T_pitch_cam=C.tolist())


def chain_cam_to_trunk(ch, yaw, pitch):
    Ry, Rp = np.eye(4), np.eye(4)
    Ry[:3, :3] = axis_rot(ch["yaw_axis"], yaw)
    Rp[:3, :3] = axis_rot(ch["pitch_axis"], pitch)
    return np.asarray(ch["T_trunk_yaw"]) @ Ry @ np.asarray(ch["T_yaw_pitch"]) @ Rp @ np.asarray(ch["T_pitch_cam"])


class Robot:
    """Index helpers of one robot in the scene (prefix "A1:" ...)."""

    def __init__(self, m, name, idx):
        self.name, self.idx, self.team = name, idx, name[0]
        self.num = int(name[1:])
        p = self.prefix = name + ":"
        jid = [m.joint(p + n).id for n in JOINT_NAMES]
        self.jq = np.array([m.jnt_qposadr[j] for j in jid])
        self.jv = np.array([m.jnt_dofadr[j] for j in jid])
        self.lo, self.hi = m.jnt_range[jid, 0].copy(), m.jnt_range[jid, 1].copy()
        root = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                    and m.body(int(m.jnt_bodyid[j])).name == p + "trunk")
        self.rq, self.rv = int(m.jnt_qposadr[root]), int(m.jnt_dofadr[root])
        s = lambda n: int(m.sensor_adr[m.sensor(p + n).id])  # noqa: E731
        self.s_quat, self.s_gyro, self.s_acc = s("torso_quat"), s("torso_gyro"), s("accelerometer")
        self.imu = m.site(p + "imu").id
        self.trunk = m.body(p + "trunk").id
        heads = [i for i in range(m.nbody) if m.body(i).name.startswith(p) and "head" in m.body(i).name]
        self.head_body = max(heads) if heads else None
        bodies = self.bodies = {i for i in range(m.nbody) if m.body(i).name.startswith(p)}
        self.gset = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies and m.geom_contype[g]}
        self.cam = m.camera(p + "egocentric").id
        self.feet = (m.site(p + "left_foot").id, m.site(p + "right_foot").id)
        self.foot_body = (m.body(p + "left_ankle_roll_link").id, m.body(p + "right_ankle_roll_link").id)
        self.hand_site = {s_: m.site(p + f"{s_}_hand").id for s_ in ("left", "right")}
        self.hand_body = {s_: m.body(p + SC.HAND_LINK[s_]).id for s_ in ("left", "right")}
        # the geoms allowed on the ground for a runner: the feet and the hands (IFAF 4-1-2c)
        self.g_ok_ground = {g for g in self.gset if int(m.geom_bodyid[g]) in set(self.foot_body) | set(self.hand_body.values())}
        self.head = [JOINT_NAMES.index(j) for j in HEAD_JOINTS]
        self.arm = {j: JOINT_NAMES.index(j) for j in REACH_POSE}
        self.eq = {s_: m.equality(f"hold_{name}_{s_}").id for s_ in ("left", "right")}
        # rc-13 the hold's kind: the trunk / waist and each forearm, their shells and collision geoms
        solid = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies and m.geom_contype[g]]
        torso = {m.body(p + "trunk").id, m.body(p + "waist_yaw_link").id}
        self.torso_geoms = [g for g in solid if int(m.geom_bodyid[g]) in torso]
        self.arm_geoms = {s_: [g for g in solid if int(m.geom_bodyid[g]) == self.hand_body[s_]] for s_ in ("left", "right")}

    def xy(self, d):
        return d.qpos[self.rq:self.rq + 2].copy()

    def quat(self, d):
        return d.qpos[self.rq + 3:self.rq + 7].copy()

    def yaw(self, d):
        return yaw_of(d.qpos[self.rq + 3:self.rq + 7])

    def vel(self, d):
        return d.qvel[self.rv:self.rv + 2].copy()

    def height(self, d):
        return float(d.site_xpos[self.imu][2])

    def tilt(self, d):
        return tilt_of(d.qpos[self.rq + 3:self.rq + 7])

    def q(self, d):
        return d.qpos[self.jq].copy()

    def qd(self, d):
        return d.qvel[self.jv].copy()

    def w_body(self, d):
        return d.qvel[self.rv + 3:self.rv + 6].copy()


def _rest_joints():
    R = (BODY.decl["rest"].get("joints") or {})
    return np.array([float(R.get(j, 0.0)) for j in JOINT_NAMES])


class StandSkill:
    name = "stand"

    def __init__(self, default):
        self.default = np.asarray(default, float)
        self.cmd = np.zeros(3)

    def reset(self):
        self.cmd = np.zeros(3)

    def step(self, quat, w_b, q, qd, want=None):
        return self.default.copy()


def load_skills(lo=None, hi=None):
    SKL = skl_mod()
    names = [k for k in ("loco", "getup") if os.path.isfile(SKL.skill_path(BODY_NAME, k))]
    out = dict(SKL.load(BODY_NAME, JOINT_NAMES, lo, hi, tuple(names)))
    if "loco" not in out:
        out["loco"] = StandSkill(_rest_joints())
    import af_skills                                  # WS2's platform contact skills (INTERFACES §4); may replace loco
    out.update(af_skills.load(BODY_NAME, JOINT_NAMES, lo, hi, base=dict(out)) or {})
    return out


def _dist_point_box(p, centre, R, half):
    """distance from point p to a box (centre, rotation R, half sizes); 0 inside"""
    local = R.T @ (np.asarray(p, float) - centre)
    d = np.maximum(np.abs(local) - half, 0.0)
    return float(np.linalg.norm(d))


ABSENT_XY = (0.0, -5000.0)


def coach_module():
    """the scripted levels: af_coach (WS3) once it declares AF_READY, else WS1's stubs (af_stub)"""
    import af_coach
    if getattr(af_coach, "AF_READY", False) or os.environ.get("AMFOOTBALL_COACH") == "coach":
        return af_coach
    import af_stub
    return af_stub
SCRIPTED_LEVELS = (1, 2, 3)


class World(Referee):
    def __init__(self, seed=1, first="A", scripted=None, joint=(), absent=(), remote=(), draws=False, jitter=True,
                 half_s=None):
        """scripted: {team: level} the world's own scripted teams (af_coach.py; remote: decided in a platform seat's
        process); joint: the teams (or robots) under joint control (the Engineer track); absent: teams off the field
        (the practice opponent none); jitter: the hands' opening jitter (FF-D5; off in the feasibility tests)."""
        self.jitter = bool(jitter)
        self.half_s = float(HALF_S if half_s is None else half_s)   # a shorter game: goldens, tests (never a task's)
        self.remote = tuple(remote)
        self.coach_resets = 0
        self.m = SC.build_model()
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.absent = {r for r in ROBOTS if r in set(absent) or r[0] in set(absent)}
        self.seed, self.first = int(seed), first
        self.draws = bool(draws)
        self.rob = {r: Robot(m, r, i) for i, r in enumerate(ROBOTS)}
        self.joint = tuple(r for r in ROBOTS if r in set(joint) or r[0] in set(joint))
        bj = m.joint("ball")
        self._bq, self._bv = int(m.jnt_qposadr[bj.id]), int(m.jnt_dofadr[bj.id])
        self._bg = m.geom("ball").id
        self._bb = int(m.geom_bodyid[self._bg])
        self._floor = m.geom("floor").id
        self._geom_robot = {}
        for r in self.rob.values():
            for g in r.gset:
                self._geom_robot[g] = r.name
        for r in self.absent:
            rb = self.rob[r]
            for g in range(m.ngeom):
                if int(m.geom_bodyid[g]) in rb.bodies:
                    m.geom_contype[g] = m.geom_conaffinity[g] = 0
                    m.geom_rgba[g][3] = 0.0
        self.scripted = dict(scripted or {})
        if self.scripted:
            self.coaches = {t: coach_module().make_coach(t, lv) for t, lv in self.scripted.items()}
        else:
            self.coaches = {}
        self.pd = {r: BODY.pd(m, r + ":", PHYS_DT) for r in ROBOTS}
        self.rest_q = _rest_joints()
        self.base_z = float(BODY.decl["rest"]["base_z_m"])
        self.skl = {r: load_skills(rb.lo, rb.hi) if r not in self.joint and r not in self.absent else {}
                    for r, rb in self.rob.items()}
        self.tgt = {r: self.rest_q.copy() for r in ROBOTS}
        self._kin = mujoco.MjData(m)
        self.head_chain = head_chain(m)
        hd = self.rob["A1"].head
        self.head_lo = self.rob["A1"].lo[hd].copy()
        self.head_hi = self.rob["A1"].hi[hd].copy()
        self._jlo = {r: self.rob[r].lo.copy() for r in ROBOTS}
        self._jhi = {r: self.rob[r].hi.copy() for r in ROBOTS}
        from kit import aero
        self._aero = aero
        self._ball_aero = aero.Ball(diameter=2 * SC.BALL_A, cd=BALL_CD)
        fast = af_perf.enabled()                      # WS4: the batched paths (bit-identical; AMFOOTBALL_FASTPATH=0: off)
        self.digest = (af_contact.Digest if fast else af_contact.ReferenceDigest)(m, ROBOTS, self.rob, self._floor,
                                                                                  self._bg, PHYS_DT)
        self._bpd = af_perf.BatchPD(self.pd, ROBOTS) if fast else None
        if fast:
            af_perf.share_nets(self.skl.values())
        self.prof = {} if os.environ.get("AMFOOTBALL_PROFILE") == "1" else None
        self.k = 0
        self.reset()
        self.coach_resets = 0

    # ------------------------------------------------------------------ placement
    def place(self, name, x, y, yaw):
        """A robot upright at the rest pose at (x, y, yaw) (world frame): its PD, skills and command afresh."""
        if name in self.absent:
            x, y, yaw = ABSENT_XY[0] + 2.0 * self.rob[name].idx, ABSENT_XY[1], 0.0
        r, d = self.rob[name], self.d
        d.qpos[r.rq:r.rq + 3] = [x, y, self.base_z]
        d.qpos[r.rq + 3:r.rq + 7] = _yaw_quat(yaw)
        d.qpos[r.jq] = self.rest_q
        d.qvel[r.rv:r.rv + 6] = 0.0
        d.qvel[r.jv] = 0.0
        self.pd[name].reset(self.rest_q)
        for sk in self.skl[name].values():
            sk.reset()
        self.sk[name] = dict(mode="loco", k0=self.k)
        self.tgt[name] = self.rest_q.copy()
        self.prog[name] = dict(type="stand")
        self.fallen[name] = None
        if self.holder != name:                           # rc-13: a placed robot's hands are closed (ready to take a
            self.grip[name] = [True, True]                # ball; a command opens them)
            self.grip_ev[name] = []
        self.held_pose[name] = d.qpos[r.rq:r.rq + 7].copy()
        if getattr(self, "setv", None):                  # a placement is no motion for the false-start rule
            self.setv[name].clear()
        if name in self.joint:
            self.jrow[name] = self.rest_q.copy()
            self.jplan[name] = None
            self.held[name] = self.k + int(round(PLACE_HOLD_S / CONTROL_DT))

    def _set_ball_affinity(self, exclude=()):
        """The ball collides with the floor and every robot but `exclude` (all of them while it is dead): their
        collision geoms and their visible shells (SHELL_BIT)."""
        bits = 1
        for i, r in enumerate(ROBOTS):
            if r not in exclude and r not in self.absent:
                bits |= SC.robot_bit(i) | SHELL_BIT
        self.m.geom_conaffinity[self._bg] = bits

    def spot_ball(self, x, y=0.0):
        """The ball dead on the ground at (x, y) (world), lying along x; nobody holds it."""
        self.roll_k = None
        self._unhold()
        d = self.d
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, np.array([0.0, 1.0, 0.0]), 0.0)
        d.qpos[self._bq:self._bq + 7] = [x, y, BALL_R, 1, 0, 0, 0]
        d.qvel[self._bv:self._bv + 6] = 0.0
        self.ball_spot = np.array([x, y], float)
        self._set_ball_affinity(exclude=ROBOTS)          # a dead ball: the officials' (no robot moves it)

    def roll_ball(self, x, y, until_k):
        """A dead ball out of a play (AF-D4, amfootball-2): it keeps its motion (a held ball leaves the hand with the
        hand's velocity) under gravity and drag but out of play: it touches only the turf (no robot moves, kicks or
        holds it) until control step until_k, then the officials spot it at (x, y) (world)."""
        self._unhold()
        self.ball_spot = np.array([x, y], float)
        self.roll_k = int(until_k)
        self._set_ball_affinity(exclude=ROBOTS)

    def respot_ball(self, x, y):
        """the dead ball's spot changed (a dead-ball foul): moved there now, or when its roll ends"""
        if getattr(self, "roll_k", None) is not None:
            self.ball_spot = np.array([x, y], float)
        else:
            self.spot_ball(x, y)

    def _unhold(self):
        d = self.d
        for rb in self.rob.values():
            for eq in rb.eq.values():
                d.eq_active[eq] = 0
        self.holder, self.hold_side = None, None
        self.settle = None

    def _hold(self, name, side="right"):
        """The ball put into robot name's hand (side) at once (a snap, a hand-off, a placement): at the hold (HOLD_POS,
        HOLD_QUAT: along the forearm, clear of it), moving with the hand; that hand closes."""
        m, d = self.m, self.d
        self._unhold()
        rb = self.rob[name]
        eq = rb.eq[side]
        rel = np.zeros(11)
        rel[3:6] = HOLD_POS[side]
        rel[6:10] = HOLD_QUAT
        rel[10] = 1.0
        m.eq_data[eq] = rel
        m.eq_solref[eq] = [HOLD_SOLREF, 1.0]
        mujoco.mj_kinematics(m, d)
        hb = rb.hand_body[side]
        pos = d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ np.asarray(HOLD_POS[side])
        d.qpos[self._bq:self._bq + 3] = pos
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, d.xquat[hb], np.asarray(HOLD_QUAT))
        d.qpos[self._bq + 3:self._bq + 7] = q
        pv = self._point_vel(hb, pos)
        Rb = np.zeros(9)
        mujoco.mju_quat2Mat(Rb, q)
        d.qvel[self._bv:self._bv + 3] = pv[:3]
        d.qvel[self._bv + 3:self._bv + 6] = Rb.reshape(3, 3).T @ pv[3:]   # a free joint's spin is in its own frame
        d.eq_active[eq] = 1
        self.holder, self.hold_side = name, side
        self._tucked = {}
        self.grip[name][SIDES.index(side)] = True
        self.grip_ev[name] = [e for e in self.grip_ev[name] if e[1] != SIDES.index(side)]
        self.hold_k0 = self.k
        self._set_ball_affinity()                         # rc-13: every robot collides with the ball, its holder too

    def _hold_soft(self, name, side):
        """FF-D5 (rc-4, as baseball's glove and basketball's hands): the caught ball welded to the hand link WHERE IT IS
        (no jump), the weld soft (SOFT_SOLREF: it stops the ball and passes its momentum to the arm), then drawn into
        the hold (HOLD_POS, HOLD_QUAT) and stiffened over SETTLE_S (_settle_step): around the forearm's axis, never
        nearer to it than the hold (rc-13: the ball collides with the holder, so it does not pass through the arm)."""
        m, d = self.m, self.d
        self._unhold()
        rb = self.rob[name]
        eq = rb.eq[side]
        hb = rb.hand_body[side]
        R = d.xmat[hb].reshape(3, 3)
        rel_p = R.T @ (self.ball_pos() - d.xpos[hb])
        qh_inv = np.zeros(4)
        mujoco.mju_negQuat(qh_inv, d.xquat[hb])
        rel_q = np.zeros(4)
        mujoco.mju_mulQuat(rel_q, qh_inv, d.qpos[self._bq + 3:self._bq + 7])
        rel = np.zeros(11)
        rel[3:6], rel[6:10], rel[10] = rel_p, rel_q, 1.0
        m.eq_data[eq] = rel
        m.eq_solref[eq] = [SOFT_SOLREF, 1.0]
        d.eq_active[eq] = 1
        self.holder, self.hold_side = name, side
        self._tucked = {}
        self.hold_k0 = self.k
        q1, rout = self._settle_target(rel_q)
        self.settle = dict(k0=self.k, eq=eq, p0=rel_p.copy(), q0=rel_q / max(1e-12, float(np.linalg.norm(rel_q))),
                           q1=q1, rout=rout, p1=np.asarray(HOLD_POS[side], float))
        self._set_ball_affinity()

    def _settle_step(self):
        """Each control step of a catch's settling (rc-13: the ball collides with its holder, so it must not be drawn
        through the arm): the ball's long axis turns to the forearm's (the nearer of its two ends, the least turn; done
        by half the settling) while it moves around the forearm (the link's y) in cylinder coordinates, out to
        clear the forearm by its half length while it turns (a ball that is not along the forearm would jam on it),
        then in to the hold (HOLD_OFF); the weld stiffens (linear in time over SETTLE_S)."""
        st = getattr(self, "settle", None)
        if st is None:
            return
        f = min(1.0, (self.k - st["k0"] + 1) * CONTROL_DT / SETTLE_S)
        fo = min(1.0, 2.0 * f)
        m = self.m
        p0, p1 = st["p0"], st["p1"]
        r0, r1 = math.hypot(p0[0], p0[2]), math.hypot(p1[0], p1[2])
        a0, a1 = math.atan2(p0[2], p0[0]), math.atan2(p1[2], p1[0])
        rout = max(r0, st["rout"])
        rr = r0 + (rout - r0) * fo if f < 0.5 else rout + (r1 - rout) * (2.0 * f - 1.0)
        aa = a0 + f * _wrap(a1 - a0)
        p = np.array([rr * math.cos(aa), (1 - f) * p0[1] + f * p1[1], rr * math.sin(aa)])
        a, b = st["q0"], st["q1"]
        dot = float(a @ b)                         # the slerp from q0 to the hold's orientation
        if dot < 0:
            a, dot = -a, -dot
        th = math.acos(min(1.0, dot))
        if th < 1e-6:
            q = b.copy()
        else:
            q = (math.sin((1 - fo) * th) * a + math.sin(fo * th) * b) / math.sin(th)
        m.eq_data[st["eq"], 3:6] = p
        m.eq_data[st["eq"], 6:10] = q / max(1e-12, float(np.linalg.norm(q)))
        m.eq_solref[st["eq"]] = [SOFT_SOLREF + f * (HOLD_SOLREF - SOFT_SOLREF), 1.0]
        if f >= 1.0:
            self.settle = None

    @staticmethod
    def _settle_target(q0):
        """The hold's orientation nearest the caught one: the ball's long axis (its x) turned onto the forearm's (the
        link's y, either end: the ball is symmetric) by the least rotation; and how far out the ball must swing while
        it turns (HOLD_OFF along the forearm, its half length plus the forearm's radius across it)."""
        q0 = np.asarray(q0, float) / max(1e-12, float(np.linalg.norm(q0)))
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q0)
        u = R.reshape(3, 3)[:, 0]
        t = np.array([0.0, 1.0 if u[1] >= 0 else -1.0, 0.0])
        c = float(np.clip(u @ t, -1.0, 1.0))
        ax = np.cross(u, t)
        s_ = float(np.linalg.norm(ax))
        if s_ < 1e-9:
            q1 = q0.copy()
        else:
            ang = math.atan2(s_, c)
            qs = np.array([math.cos(ang / 2), *(math.sin(ang / 2) * ax / s_)])
            q1 = np.zeros(4)
            mujoco.mju_mulQuat(q1, qs, q0)
        rout = HOLD_OFF + (SC.BALL_C + 0.029 + 0.01 - HOLD_OFF) * s_
        return q1, rout

    def _point_vel(self, b, p):
        """(the linear velocity of the point p moving with body b, the body's angular velocity), world frame."""
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_XBODY, b, v, 0)
        out = np.zeros(6)
        out[:3] = v[3:] + np.cross(v[:3], np.asarray(p) - self.d.xpos[b])
        out[3:] = v[:3]
        return out

    def _body_vel(self, b):
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
        return v[3:].copy()

    # ------------------------------------------------------------------ reset
    def reset(self):
        self.k = 0
        self.prog = {r: dict(type="stand") for r in ROBOTS}
        self.sk = {r: dict(mode="loco", k0=0) for r in ROBOTS}
        self.fallen = {r: None for r in ROBOTS}
        self.held, self.held_pose, self.jrow, self.jplan = {}, {}, {}, {}
        self.acts = []
        self.score = {"A": 0, "B": 0}
        self.events, self.stops, self.scoring = [], [], []
        self.stopped, self.done, self.winner, self.end_reason = None, False, None, None
        self.period = 1                       # 1, 2, "ot", "ot_try"
        self.clock_s = 0.0                    # game time played in the period
        self.clock_running = False
        self.injured = {r: None for r in ROBOTS}     # dict(k, until_snap) when taken off
        self.up_k = {r: None for r in ROBOTS}
        self.holder, self.hold_side = None, None
        self.rule_q = []                      # rule acts of commands, executed at the end of the next step
        self._rules_reset()                   # af_referee: the referee's own state
        self.contacts = af_contact.ContactDigest()
        self.n = 0                            # physics steps (the hands' openings act at a physics step)
        self.hold_kind = None                 # rc-13: tuck | two_hands | one_arm (GRIP_LIMIT_N)
        self._tucked = {}                     # the skill layer's quarterback has tucked the ball since it got it
        self._ft = np.zeros(6)
        self.grip = {r: [True, True] for r in ROBOTS}        # each hand (left, right) closed? (closed until opened)
        self.grip_ev = {r: [] for r in ROBOTS}                # pending openings: (physics step, hand index)
        self.hold_k0 = 0                      # the control step a hold began (SLIP_GRACE_S)
        # FF-D5: each team's own stream for the hands' opening jitter, the first team's 1 and the other's 2 (framework
        # rule 11: the two matches of a pair swap them)
        self.hand_rng = {t: np.random.default_rng([self.seed, 7103, 1 if t == self.first else 2]) for t in TEAMS}
        self.ball_state = "dead"              # dead | held | air | loose (a fumble in the air)
        self.air = None                       # dict(k0, thrower, x0 (offence frame), forward)
        self.stats = {r: dict(carries=0, run_m=0.0, passes=0, completions=0, interceptions=0, catches=0, touchdowns=0,
                              tackles=0, recoveries=0, falls=0, fouls=0, injured=0, fumbles=0) for r in ROBOTS}
        self.team_stats = {t: dict(plays=0, first_downs=0, passes=0, completions=0, runs=0, penalties=0,
                                   turnovers=0, safeties=0, touchdowns=0, tries=0, tries_good=0, fumbles=0, punts=0,
                                   field_goals=0) for t in TEAMS}
        self.hist = deque(maxlen=40)
        self.review_hist = None
        self.rng = np.random.default_rng([self.seed, 7101])
        mujoco.mj_resetData(self.m, self.d)
        self._unhold()
        self.offense = self.first             # the team in possession (puts the ball in play)
        self.half_first = self.first
        self.ot = None
        self.state = "dead"
        self.play = None
        self._kickoff(self.first)             # the opening kickoff: the first team receives (AF-D3)
        self.dead_why = "start"
        mujoco.mj_forward(self.m, self.d)
        for c in self.coaches.values():
            c.reset()
        self.coach_resets += 1
        self._prev_xy = {r: self.rob[r].xy(self.d) for r in ROBOTS}
        self.snap_hist()

    # ------------------------------------------------------------------ the series and the downs
    def event(self, ev, **kw):
        e = dict(k=self.k, t=round(self.k * CONTROL_DT, 2), clock=round(self.clock_s, 1), period=self.period, ev=ev, **kw)
        self.events.append(e)
        return e

    # ------------------------------------------------------------------ commands
    def command(self, name, cmd):
        self.acts.append((self.k, name, cmd))
        self._set_prog(name, cmd)

    def _set_prog(self, name, cmd):
        t = cmd.get("type")
        self._grip_cmd(name, cmd)
        if name in self.joint:
            if t == "joints":
                self.jrow[name] = np.clip(np.asarray(cmd["q"], float), self._jlo[name], self._jhi[name])
                self.jplan[name] = None
            elif t == "traj":
                self.jplan[name] = (int(cmd["k0"]), np.asarray(cmd["q"], float))
            if cmd.get("ball"):
                self.ball_act(name, cmd["ball"])
            self._declarations(name, cmd)
            return
        busy = self.prog[name]["type"] == "throw"            # a wind-up runs to its end
        sa = cmd.get("stiff_arm") if cmd.get("stiff_arm") in ("left", "right") else None
        if t == "walk" and not busy:
            self.prog[name] = dict(type="walk", v=[float(x) for x in cmd["v"]], stiff_arm=sa)
        elif t == "throw":
            if self.holder == name and self.state == "play" and self.prog[name]["type"] != "throw":
                self.prog[name] = dict(type="throw", to=[float(x) for x in cmd["to"]],
                                       speed=float(cmd.get("speed") or THROW_VMAX), k0=self.k)
        elif t == "tackle" and not busy:
            to, tv = [float(x) for x in cmd["to"]], [float(x) for x in (cmd.get("tv") or [0.0, 0.0])]
            if self.prog[name]["type"] == "tackle":         # a re-issued tackle updates its target (no restart)
                self.prog[name].update(to=to, tv=tv, k_to=self.k)
            else:
                self.prog[name] = dict(type="tackle", to=to, tv=tv, k0=self.k, k_to=self.k)
                if "tackle" in self.skl[name]:
                    self.skl[name]["tackle"].reset()
        elif t == "block" and not busy:
            self.prog[name] = dict(type="block", v=[float(x) for x in (cmd.get("v") or [0.0, 0.0, 0.0])])
        elif t in ("snap", "handoff"):
            self.ball_act(name, {t: cmd.get("to")})
        elif t == "stand" and not busy:
            self.prog[name] = dict(type="stand")
        self._declarations(name, cmd)

    def _declarations(self, name, cmd):
        """the rule-level declarations of either level: the try's choice, a punt or a field goal (AF-D3); queued and
        executed at the end of the next control step (_rule_acts: a score or a unit's end happens inside a step)"""
        if cmd.get("try") in (1, 2):
            self.rule_q.append(("try", name, int(cmd["try"])))
        if cmd.get("kick") in ("punt", "field_goal"):
            self.rule_q.append(("kick", name, cmd["kick"]))

    def _rule_acts(self):
        """the queued rule acts of the step's commands, in their order (snap, hand-off, the try's choice, kicks)"""
        q, self.rule_q = self.rule_q, []
        for kind, name, arg in q:
            if self.stopped or self.done:
                break
            if kind == "snap":
                self._snap(name, arg)
            elif kind == "handoff":
                self._handoff(name, arg)
            elif kind == "try":
                self.choose_try(name[0], arg)
            elif kind == "kick" and not self.injured[name]:
                self.declare_kick(name[0], arg)

    def ball_act(self, name, act):
        """The rule-level ball actions of either level: {"snap": k}, {"handoff": k}, "release" (the joint level)."""
        team = name[0]
        if isinstance(act, dict) and "snap" in act:
            return self.rule_q.append(("snap", name, act["snap"]))
        if isinstance(act, dict) and "handoff" in act:
            return self.rule_q.append(("handoff", name, act["handoff"]))
        if act == "release" and self.holder == name and self.state == "play" and self.ball_state == "held":
            return self._set_hand(name, SIDES.index(self.hold_side), False)   # rc-13: the holding hand opens
        del team
        return None

    def _mate(self, name, k):
        try:
            r = f"{name[0]}{int(k)}"
        except (TypeError, ValueError):
            return None
        return r if r in self.rob and r != name else None

    def _tx(self, r):
        """robot r's trunk x in the offence's frame"""
        return float(to_team(self.offense, self.rob[r].xy(self.d))[0])

    def _handoff(self, name, k):
        if self.state != "play" or self.holder != name or self.play["passed"] or self.play["turnover"]:
            return
        to = self._mate(name, k)
        if to is None or self.injured[to] or self.fallen[to] is not None:
            return
        d = self.d
        if np.hypot(*(self.rob[name].xy(d) - self.rob[to].xy(d))) > HANDOFF_M:
            return
        if self._bx() >= self.los or self._tx(to) >= self.los or self.play["carried_beyond"]:
            return                                       # IFAF 7-1-5a: both behind the line, the ball not beyond it
        self._hold(to, "right")
        self.play["handed"] = True
        self.stats[to]["carries"] += 1
        self.event("handoff", team=name[0], robot=name, to=to)

    # ------------------------------------------------------------------ the throw and the release
    def _release(self, name, v, pos=None):
        """The ball leaves robot name's hand (its hand open): with velocity v (the skill layer's throw) or the velocity
        the hand gave it (an opening hand), from where it is (pos: tests only)."""
        d = self.d
        side = self.hold_side
        vh = self.ball_v() if v is None else np.asarray(v, float)     # rc-13: the velocity the hand gave the ball
        pos = d.qpos[self._bq:self._bq + 3].copy() if pos is None else np.asarray(pos, float)
        self._unhold()
        self.grip[name][SIDES.index(side)] = False
        d.qpos[self._bq:self._bq + 3] = pos
        d.qvel[self._bv:self._bv + 3] = vh
        if v is not None:
            d.qvel[self._bv + 3:self._bv + 6] = 0.0
        self._set_ball_affinity()                         # rc-13: the ball collides with its thrower too (no clipping)
        vx_t = float(to_team(name[0], vh[:2])[0])       # forward in the passing team's frame
        x0 = self._bx(pos)
        fwd = vx_t > 0.0
        self.air = dict(k0=self.k, thrower=name, x0=x0, forward=fwd, team=name[0],
                        holder_x=x0, excl=False, x0_team=float(to_team(name[0], pos[:2])[0]))
        self.ball_state = "air"
        self.stats[name]["passes"] += 1
        self.team_stats[name[0]]["passes"] += 1
        self.event("pass", team=name[0], robot=name, forward=fwd, speed=round(float(np.linalg.norm(vh)), 2))
        if fwd:
            p = self.play
            # IFAF 7-3-2: one forward pass, from behind the line, before any change of possession, before a runner
            # went beyond the line
            if p["passed"] or x0 > self.los or p["turnover"] or p.get("changed") or p["carried_beyond"]:
                return self._illegal_pass(name)
            p["passed"] = True
            p["forward"] = True
            p["passer"], p["release_k"] = name, self.k
            p["target"] = self._pass_target(name, pos, vh)

    def _pass_target(self, thrower, pos, v):
        """the pass's intended receiver for pass interference: the thrower's teammate nearest the point where the
        ball comes down to CATCH_Z (within 2 m), else None"""
        vh = float(np.hypot(v[0], v[1]))
        if vh < 1e-6:
            return None
        rng = self._flight_range(float(np.linalg.norm(v)), math.atan2(float(v[2]), vh), float(pos[2])) or 0.0
        land = np.asarray(pos[:2], float) + rng * np.asarray(v[:2], float) / vh
        best = None
        for r in TEAM_ROBOTS[thrower[0]]:
            if r == thrower or self.injured[r] or r in self.absent:
                continue
            dist = float(np.hypot(*(self.rob[r].xy(self.d) - land)))
            if dist <= 2.0 and (best is None or dist < best[0]):
                best = (dist, r)
        return None if best is None else best[1]

    def _flight_range(self, v, th, h0):
        """the horizontal distance at which a ball released at speed v, elevation th, from height h0 comes down to
        CATCH_Z (the drag of kit.aero.Ball, 5 ms steps); None if it never rises above it again"""
        k = 0.5 * 1.204 * BALL_CD * math.pi * SC.BALL_A ** 2 / SC.BALL_MASS
        x, z = 0.0, float(h0)
        vx, vz = v * math.cos(th), v * math.sin(th)
        dt = 0.005
        for _ in range(2000):
            sp = math.hypot(vx, vz)
            vx -= k * sp * vx * dt
            vz -= (9.81 + k * sp * vz) * dt
            x += vx * dt
            z += vz * dt
            if vz < 0 and z <= CATCH_Z:
                return x
        return x

    def _throw_velocity(self, name, to_t, speed, p0=None):
        """The skill layer's throw: the release velocity (world) that lands the ball at to_t (team frame) at CATCH_Z on
        the low arc at speed (capped at THROW_VMAX), with the drag (bisection on the elevation); a target out of reach
        gets the longest arc (it falls short). With the seeded execution error."""
        team = name[0]
        p0 = self.ball_pos() if p0 is None else np.asarray(p0, float)   # rc-13: from the ball in the wound-up hand
        tgt = from_team(team, to_t)
        dx = np.array([tgt[0] - p0[0], tgt[1] - p0[1]])
        R = float(np.hypot(*dx)) or 1e-6
        v = min(float(speed), THROW_VMAX)
        lo, hi = math.radians(-10.0), math.radians(45.0)
        if self._flight_range(v, hi, p0[2]) < R:
            th = hi
        else:
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if self._flight_range(v, mid, p0[2]) < R:
                    lo = mid
                else:
                    hi = mid
            th = 0.5 * (lo + hi)
        az = math.atan2(dx[1], dx[0])
        az += float(self.rng.normal(0.0, THROW_SD_DIR))
        v *= 1.0 + float(self.rng.normal(0.0, THROW_SD_SPEED))
        return np.array([v * math.cos(th) * math.cos(az), v * math.cos(th) * math.sin(az), v * math.sin(th)])

    # ------------------------------------------------------------------ physics
    def _skill_targets(self, name):
        r, sk, skl, d, k = self.rob[name], self.sk[name], self.skl[name], self.d, self.k
        quat, w, q, qd = r.quat(d), r.w_body(d), r.q(d), r.qd(d)
        if self.fallen[name] is not None:
            if sk["mode"] == "loco":
                sk.update(mode="settle", k0=k)
            el = (k - sk["k0"]) * CONTROL_DT
            if (sk["mode"] == "settle" and el >= FALL_SETTLE_S - 1e-9) or (sk["mode"] == "limp" and el >= LIMP_S - 1e-9):
                if "getup" in skl:
                    skl["getup"].reset()
                    sk.update(mode="getup", k0=k)
                else:
                    sk.update(mode="limp", k0=k)
            elif sk["mode"] == "getup" and el >= GETUP_RUN_S - 1e-9:
                sk.update(mode="limp", k0=k)
            if sk["mode"] == "getup":
                return skl["getup"].step(quat, w, q, qd)
            return q
        if sk["mode"] != "loco":
            skl["loco"].reset()
            skl["loco"].step_k = int(round(GETUP_STEP_S / CONTROL_DT))   # step in place before walking again
            sk.update(mode="loco", k0=k)
        qs, qds = q.copy(), qd.copy()
        if r.head:
            qs[r.head], qds[r.head] = HEAD_OBS_POSE[:len(r.head)], 0.0
        own = getattr(self, "_skill_arm", {}).get(name)
        if own is not None and self.holder == name and self.ball_state == "held" and self.prog[name]["type"] != "throw" \
                and "protect" not in skl:              # (af_skills' protect hides the held arms itself, WS2)
            ai = list(r.arm.values())                  # rc-13: a hold's arms are an overlay the walking policy does not
            qs[ai], qds[ai] = own, 0.0                 # know: it sees its own arm targets (as the head), standing still
        p = self.prog[name]                            # with the arms held otherwise toppled it within ~5 s (the throw's
                                                       # quick wind-up it must see: hidden, it toppled the thrower)
        want = np.zeros(3)
        rel = None
        if p["type"] in ("walk", "block"):
            want = walk_physical(p.get("v") or [0.0, 0.0, 0.0])
        elif p["type"] == "tackle":
            want, rel = self._tackle_walk(name, p)
        if p["type"] == "tackle" and "tackle" in skl:
            t = skl["tackle"].step(quat, w, qs, qds, want, rel)
            if skl["tackle"].done():
                self.prog[name] = dict(type="stand")
        elif p["type"] == "block" and "block" in skl:
            t = skl["block"].step(quat, w, qs, qds, want)
        elif self.holder == name and self.ball_state == "held" and p["type"] != "throw" and "protect" in skl:
            t = skl["protect"].step(quat, w, qs, qds, want, self.hold_side, p.get("stiff_arm"))
            if r.head:
                t[r.head] = HEAD_HOLD[:len(r.head)]
            return t
        else:
            t = skl["loco"].step(quat, w, qs, qds, want)
        if not hasattr(self, "_skill_arm"):
            self._skill_arm = {}
        self._skill_arm[name] = t[list(r.arm.values())].copy()
        if r.head:
            t[r.head] = HEAD_HOLD[:len(r.head)]
        if self.holder == name and self.ball_state == "held":   # rc-13: tucked, two-handed, or wound up
            prev = self.tgt.get(name)
            two = False
            side = self.hold_side
            other = "left" if side == "right" else "right"
            pl = self.play or {}
            if p["type"] == "throw":
                want, step = arm_pose(side, THROW_ARM), THROW_ARM_RATE * CONTROL_DT
            elif name == pl.get("qb") and not (pl.get("handed") or pl.get("passed") or pl.get("turnover")) \
                    and QB_TWO_HANDS and self._tucked.get(name):   # off: see QB_TWO_HANDS
                want = {**arm_pose(side, TWOHAND_ARM), **arm_pose(other, TWOHAND_OTHER, raw_left=True)}
                step = HOLD_ARM_RATE * CONTROL_DT
                two = True
            else:
                want, step = arm_pose(side, TUCK_ARM), HOLD_ARM_RATE * CONTROL_DT
            if p["type"] != "throw" and prev is not None and not two:  # rc-13: the tuck's shoulders lead (the ball swung forward
                q = d.qpos[r.jq]                               # first; elbows dragged it through the hip)
                lag = max(abs(float(q[r.arm[j]]) - want[j]) for j in want if j.endswith("shoulder_pitch_joint"))
                if lag > HOLD_LEAD_RAD:
                    want = {j: (x if "shoulder" in j else float(prev[r.arm[j]])) for j, x in want.items()}
            for j, x in want.items():
                i = r.arm[j]
                t[i] = x if prev is None else float(prev[i] + np.clip(x - prev[i], -step, step))
            if self.hold_kind == "tuck":
                self._tucked[name] = True

            sa = p.get("stiff_arm")
            if sa in SIDES and sa != self.hold_side and p["type"] != "throw":   # the free arm pushed out (a stiff arm)
                for j, i in r.arm.items():
                    if j.startswith(sa):
                        t[i] = REACH_POSE[j]
        elif p["type"] in ("tackle", "block") and not ({"tackle", "block"} & set(skl)):
            if p["type"] == "block" or rel is None or math.hypot(rel[0], rel[1]) <= TACKLE_SLOW_M:
                for j, i in r.arm.items():                 # the scripted wrap / block: both arms forward at the chest
                    t[i] = CATCH_POSE[j]
        elif self._receiving(name):
            for j, i in r.arm.items():
                t[i] = CATCH_POSE[j]
        return t

    def _tackle_walk(self, name, p):
        """The scripted tackle's walk (no af_skills tackle; the AMFOOTBALL spike's WRAP): turn to the commanded target
        point (`to`, the team's frame, led by `tv` over the time to reach it) and walk at it, slowing to TACKLE_SLOW_V
        inside TACKLE_SLOW_M. Returns (the physical walk command, rel = the target in the body frame (dx, dy, dvx, dvy))."""
        rb, d = self.rob[name], self.d
        team = name[0]
        to = np.asarray(from_team(team, p["to"]), float)
        tv = np.asarray(from_team(team, p.get("tv") or [0.0, 0.0]), float) - np.asarray(from_team(team, [0.0, 0.0]), float)
        me, yaw = rb.xy(d), rb.yaw(d)
        dist = float(np.hypot(*(to - me)))
        lead = min(1.0, dist / 1.5)
        aim = to + tv * lead
        rel_w = aim - me
        c, s_ = math.cos(yaw), math.sin(yaw)
        dx, dy = c * rel_w[0] + s_ * rel_w[1], -s_ * rel_w[0] + c * rel_w[1]
        vr = tv - rb.vel(d)
        dvx, dvy = c * vr[0] + s_ * vr[1], -s_ * vr[0] + c * vr[1]
        bearing = math.atan2(dy, dx)
        sp = TACKLE_SLOW_V if dist <= TACKLE_SLOW_M else 1.6
        sp *= max(0.0, math.cos(bearing))
        want = np.array([sp * math.cos(bearing), 0.6 * sp * math.sin(bearing), float(np.clip(2.5 * bearing, -2.0, 2.0))])
        want = np.clip(want, WALK_LO_P, WALK_HI_P)
        if "tackle" in self.skl[name]:                 # af_skills' tackle (WS2, INTERFACES §4): the target's trunk now
            age = (self.k - p.get("k_to", p.get("k0", self.k))) * CONTROL_DT   # (`to` led by `tv` over the command's
            tw = to + tv * age - me                                           # age) and its ground velocity, both in
            return want, (c * tw[0] + s_ * tw[1], -s_ * tw[0] + c * tw[1],    # the tackler's heading frame (the skill
                          c * tv[0] + s_ * tv[1], -s_ * tv[0] + c * tv[1])    # leads and closes in itself)
        return want, (dx, dy, dvx, dvy)

    def _receiving(self, name):
        """The skill layer's receiving arms (rc-4): a pass in the air within CATCH_POSE_M, the robot facing it (within
        CATCH_FACING), not its thrower; rc-12: from RECEIVE_LEAD_S before a skill throw's release on (the arms are up
        at the cradle by the catch: the cradle needs both hands near it)."""
        a = self.air
        p = self.prog[self.holder] if self.ball_state == "held" and self.holder not in (None, name) else {}
        if p.get("type") == "throw" and self.state == "play" and \
                (self.k - p["k0"]) * CONTROL_DT >= THROW_WINDUP_S - RECEIVE_LEAD_S - 1e-9:
            pass                                  # a throw winds up: the ball at the thrower's hand
        elif self.ball_state != "air" or a is None or a.get("thrower") == name:
            return False
        rb, d = self.rob[name], self.d
        rel = self.ball_pos()[:2] - rb.xy(d)
        dist = float(np.hypot(*rel))
        if dist > CATCH_POSE_M:
            return False
        return dist < 0.3 or abs(_wrap(math.atan2(rel[1], rel[0]) - rb.yaw(d))) <= CATCH_FACING

    def _joint_targets(self, name):
        plan, row = self.jplan.get(name), self.jrow[name]
        if plan is not None:
            k0, rows = plan
            j = min(self.k - k0, len(rows) - 1)
            if j >= 0:
                t = np.where(np.isfinite(rows[j]), rows[j], row)
                row = np.clip(t, self._jlo[name], self._jhi[name])
            if self.k - k0 >= len(rows) - 1:
                self.jplan[name] = None
        self.jrow[name] = row
        return row.copy()

    def _physics_tick(self):
        m, d = self.m, self.d
        self._settle_step()
        held = []
        for r, rb in self.rob.items():
            if r in self.absent or self.injured[r]:
                self.tgt[r] = self.rest_q.copy()
                held.append(rb)
            elif r in self.joint and r in self.jrow:
                self.tgt[r] = self._joint_targets(r)
                if self.held.get(r) is not None and self.k < self.held[r] and self.fallen[r] is None:
                    held.append(rb)
            else:
                self.tgt[r] = self._skill_targets(r)
        slip = [0.0, 0, None]
        self.hold_kind = self._hold_kind()
        dg = self.digest
        dg.begin()
        for _ in range(SUB):
            if self._bpd is not None:
                self._bpd.write(d, self.tgt)              # WS4: every robot's PD in one pass (bit-identical)
            else:
                for r in ROBOTS:
                    self.pd[r].write(d, self.tgt[r])
            self._hand_events()
            if self.ball_state in ("air", "loose") or self.roll_k is not None:
                self._aero.apply(m, d, self._bb, self._ball_aero, np.zeros(3))
            if self.roll_k is not None:                   # the rolling dead ball's spin held (ROLL_W_MAX)
                wb = d.qvel[self._bv + 3:self._bv + 6]
                sw = float(np.linalg.norm(wb))
                if sw > ROLL_W_MAX:
                    wb *= ROLL_W_MAX / sw
            else:
                d.xfrc_applied[self._bb] = 0.0
            mujoco.mj_step(m, d)
            self.n += 1
            self._slip_test(slip)
            dg.substep(d)
            if self.ball_state == "air" and self.air is not None and dg.cur.ball_floor:
                self.air["grounded"] = True               # a pass that touched the ground is caught by nobody
            if self.ball_state in ("air", "loose") and self.state == "play" and CATCH_EVERY_PHYSICS_STEP \
                    and not (self.air or {}).get("grounded"):
                c = self._catch(self.air)                 # rc-13: a closed arm takes the ball at the physics step it
                if c is not None:                         # comes within reach (a 5 m/s pass moves 10 cm per control
                    self._caught(c)                       # step: it could hit the arm's shell between two tests)
            for rb in held:
                d.qpos[rb.rq:rb.rq + 7] = self.held_pose[rb.name]
                d.qvel[rb.rv:rb.rv + 6] = 0.0
            if self.ball_state == "dead" and self.roll_k is None:    # the officials hold the dead ball at its spot
                d.qpos[self._bq:self._bq + 7] = [self.ball_spot[0], self.ball_spot[1], BALL_R, 1, 0, 0, 0]
                d.qvel[self._bv:self._bv + 6] = 0.0
        self.contacts = dg.finish()
        return self.contacts.pairs

    # ------------------------------------------------------------------ queries
    def ball_pos(self):
        return self.d.qpos[self._bq:self._bq + 3].copy()

    def ball_v(self):
        return self.d.qvel[self._bv:self._bv + 3].copy()

    def _bx(self, pos=None):
        p = self.ball_pos() if pos is None else pos
        return float(to_team(self.offense, p[:2])[0])

    def t(self):
        return self.k * CONTROL_DT

    def clock(self):
        return self.clock_s

    def _down(self, r):
        rb = self.rob[r]
        return rb.height(self.d) < FALL_Z or rb.tilt(self.d) > FALL_TILT

    def _standing(self, r):
        rb = self.rob[r]
        return rb.height(self.d) >= UP_Z and rb.tilt(self.d) <= UP_TILT

    def upright(self, r):
        return self.fallen[r] is None and not self.injured[r] and r not in self.absent

    # ------------------------------------------------------------------ the step
    def advance(self):
        if self.stopped or self.done:
            raise RuntimeError("the world is stopped")
        for t, c in self.coaches.items():
            if t in self.remote:
                continue
            got = c.decide(self)
            for name, cmd in got.items():
                if cmd is not None:
                    self._set_prog(name, cmd)
        self._skill_actions()
        pf = self.prof
        if pf is not None:
            import time as _time
            t0 = _time.perf_counter()
        self._physics_tick()
        if pf is not None:
            t1 = _time.perf_counter()
            pf["tick_ms"] = pf.get("tick_ms", 0.0) + 1000 * (t1 - t0)
        self.k += 1
        if self.clock_running:
            self.clock_s += CONTROL_DT
        self._referee()
        self._rule_acts()
        if pf is not None:
            pf["referee_ms"] = pf.get("referee_ms", 0.0) + 1000 * (_time.perf_counter() - t1)
            pf["steps"] = pf.get("steps", 0) + 1
        self.snap_hist()

    def _skill_actions(self):
        """The skill layer's arm actions at the step boundary: a throw winds up, then the ball leaves."""
        for r in ROBOTS:
            p = self.prog[r]
            if p["type"] == "throw":
                if self.holder != r or self.state != "play":
                    self.prog[r] = dict(type="stand")
                elif (self.k - p["k0"]) * CONTROL_DT >= THROW_WINDUP_S - 1e-9:
                    v = self._throw_velocity(r, p["to"], p["speed"])
                    self.prog[r] = dict(type="stand")
                    self._release(r, v)

    # ------------------------------------------------------------------ the referee
    def _in_bounds_runner(self, r):
        d = self.d
        for s in self.rob[r].feet:
            x, y = d.site_xpos[s][:2]
            if abs(y) >= HALF_W or abs(x) >= END_X:
                return False
        return True

    def _catch(self, a):
        """FF-D5: the robot that catches the ball in flight now, or None (rc-13: a closed hand or the cradle of two
        closed hands within CATCH_R, the ball within CATCH_VREL of that hand's velocity)."""
        d, m = self.d, self.m
        bp, bv = self.ball_pos(), self.ball_v()
        g = d.contact.geom[:d.ncon]                        # the bodies the ball touches now (an arm's shell or geoms)
        on = (g[:, 0] == self._bg) | (g[:, 1] == self._bg)
        touching = set(m.geom_bodyid[np.where(g[on, 0] == self._bg, g[on, 1], g[on, 0])].tolist())
        best = None
        for r in ROBOTS:
            if (r == a["thrower"] and (not a.get("fumble") or (self.k - a["k0"]) * CONTROL_DT < FC.FUMBLER_EXCLUDE_S)) \
                    or not self.upright(r) or not (self.grip[r][0] or self.grip[r][1]) or not self._in_bounds_runner(r):
                continue
            rb = self.rob[r]
            xy, yaw = rb.xy(d), rb.yaw(d)
            near = None
            for p, v, side in self._grip_points(r):
                dist = float(np.linalg.norm(bp - p))
                if rb.hand_body[side] in touching:         # rc-13: the ball on the closed arm itself (its forearm's
                    dist = 0.0                             # shell reaches beyond CATCH_R of the points near the elbow)
                if dist <= CATCH_R and float(np.linalg.norm(bv - v)) <= CATCH_VREL and (near is None or dist < near[0]):
                    near = (dist, side)
            if near is None:
                continue
            rel = bp[:2] - xy
            if float(np.hypot(*rel)) > 1e-6:
                ang = abs(_wrap(math.atan2(rel[1], rel[0]) - yaw))
                if ang > CATCH_FACING:
                    continue
            if best is None or near[0] < best[0]:
                best = (near[0], r, near[1])
        if best is None:
            return None
        self._catch_side = best[2]
        return best[1]

    def _catch_points(self, rb):
        """The capture points (FF-D5, rc-4): both hands and the forearms (two points along each, from the elbow's link
        to the hand), and the cradle between the forearms while both hands are within CRADLE_HANDS_M of it (rc-12: the
        cradle is a point fixed to the trunk; without the hands near it the arms are not around it); a ball within
        CATCH_R of one is in the arms. rc-13: only a closed arm's points take the ball (_grip_points)."""
        d, m = self.d, self.m
        cradle = d.xpos[rb.trunk] + d.xmat[rb.trunk].reshape(3, 3) @ np.asarray(CRADLE)
        pts, hands = [], []
        for side, s_ in rb.hand_site.items():
            h = d.site_xpos[s_].copy()
            e = d.xpos[int(m.body_parentid[rb.hand_body[side]])]
            pts += [h, e + (h - e) / 3.0, e + 2.0 * (h - e) / 3.0]
            hands.append(h)
        if all(float(np.linalg.norm(h - cradle)) <= CRADLE_HANDS_M for h in hands):
            pts.insert(0, cradle)
        return pts

    def _hand_vel(self, rb, side):
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_SITE, rb.hand_site[side], v, 0)
        return v[3:].copy()

    def _link_point_vel(self, b, p):
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_XBODY, b, v, 0)
        return v[3:] + np.cross(v[:3], p - self.d.xpos[b])

    def _grip_points(self, r):
        """(point, its velocity, the hand that takes the ball) for robot r's closed arms (the hand and two points along
        the forearm: the T1's grip is the arm's clamp) and, with both closed, the cradle (the nearer hand takes it; its
        velocity the hands' mean)."""
        rb, d = self.rob[r], self.d
        g = self.grip[r]
        out = []
        hp = {s_: d.site_xpos[rb.hand_site[s_]].copy() for s_ in SIDES}
        hv = {s_: self._hand_vel(rb, s_) for s_ in SIDES if g[SIDES.index(s_)]}
        for i, s_ in enumerate(SIDES):
            if g[i]:                                       # the closed arm: its hand and two points along its forearm
                out.append((hp[s_], hv[s_], s_))
                hb = rb.hand_body[s_]
                e = d.xpos[int(self.m.body_parentid[hb])]
                for u in (1.0 / 3.0, 2.0 / 3.0):
                    p = e + u * (hp[s_] - e)
                    out.append((p, self._link_point_vel(hb, p), s_))
        if g[0] and g[1]:
            cradle = d.xpos[rb.trunk] + d.xmat[rb.trunk].reshape(3, 3) @ np.asarray(CRADLE)
            if all(float(np.linalg.norm(hp[s_] - cradle)) <= CRADLE_HANDS_M for s_ in SIDES):
                bp = self.ball_pos()
                side = min(SIDES, key=lambda s_: float(np.linalg.norm(hp[s_] - bp)))
                out.insert(0, (cradle, 0.5 * (hv["left"] + hv["right"]), side))
        return out

    def _caught(self, r):
        """A ball in flight (a pass) or loose (a fumble, a backward pass) taken by robot r's arms: the referee decides
        what it means (af_referee._after_catch: a catch, an interception, a recovery, a touchdown)."""
        a = self.air
        side = getattr(self, "_catch_side", None) or min(SIDES, key=lambda s: float(np.linalg.norm(
            self.d.site_xpos[self.rob[r].hand_site[s]] - self.ball_pos())))
        self._hold_soft(r, side)
        self.ball_state = "held"
        self.air = None
        self.stats[r]["catches"] += 1
        return self._after_catch(r, a)

    # ------------------------------------------------------------------ the grip (FF-D5, rc-13)
    def _grip_cmd(self, name, cmd):
        """A command's grip fields: "grip" both hands, "grip_left" / "grip_right" one hand: "open" | "close"."""
        want = {}
        g = cmd.get("grip")
        if g in ("open", "close"):
            want = {0: g, 1: g}
        for i, s_ in enumerate(SIDES):
            v = cmd.get("grip_" + s_)
            if v in ("open", "close"):
                want[i] = v
        for i in sorted(want):
            self._set_hand(name, i, want[i] == "close")

    def _set_hand(self, name, i, closed):
        """Close a hand at once; open one: the hand holding the ball lets go HAND_OPEN_S later (with the team's jitter
        in a game, drawn now), an empty hand opens at once. A closing hand cancels its pending opening."""
        if closed:
            self.grip[name][i] = True
            self.grip_ev[name] = [e for e in self.grip_ev[name] if e[1] != i]
            return
        if not self.grip[name][i] or any(e[1] == i for e in self.grip_ev[name]):
            return
        if self.holder == name and self.hold_side == SIDES[i]:
            late = HAND_OPEN_S
            if self.jitter:
                late += RELEASE_JITTER_S * float(self.hand_rng[name[0]].standard_normal())
            self.grip_ev[name].append((self.n + max(1, int(round(max(0.0, late) / PHYS_DT))), i))
        else:
            self.grip[name][i] = False

    def _hand_events(self):
        """Before each physics step: the hands whose opening is due open; the one holding the ball lets it go (the ball
        keeps the velocity the hand gave it)."""
        for r in ROBOTS:
            ev = self.grip_ev[r]
            if not ev:
                continue
            due = [e for e in ev if e[0] <= self.n]
            if not due:
                continue
            self.grip_ev[r] = [e for e in ev if e[0] > self.n]
            for _, i in due:
                self.grip[r][i] = False
                if self.holder == r and self.hold_side == SIDES[i] and self.ball_state == "held":
                    if self.state == "play":
                        self._release(r, None)
                    else:
                        self._unhold()

    def grip_force(self):
        """The grip the hold takes now (N): the hold's force on the ball (the weld's translational rows) less what the
        forearm's surface bears: the ball lies on the forearm (HOLD_POS: on its +x side), so a force pressing it onto
        the forearm (along the link's +x) needs no grip; pulling it off the forearm, or along or around it, does."""
        if self.holder is None:
            return 0.0
        d = self.d
        hb = self.rob[self.holder].hand_body[self.hold_side]
        e = self.rob[self.holder].eq[self.hold_side]
        nefc = d.nefc
        sel = np.nonzero((d.efc_type[:nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id[:nefc] == e))[0]
        if len(sel) < 3:
            return 0.0
        f = -d.efc_force[sel[:3]]                          # on the ball
        n = d.xmat[hb].reshape(3, 3)[:, 0]                 # the forearm's surface normal under the ball
        fn = float(f @ n)
        return float(math.sqrt(max(0.0, float(f @ f) - fn * fn) + min(0.0, fn) ** 2))

    def _hold_kind(self):
        """How the ball is held now (GRIP_LIMIT_N): "tuck" (within TUCK_GAP of the holder's trunk or waist), "two_hands"
        (the other arm closed, its forearm within TWOHAND_GAP of the ball), else "one_arm"; None if nobody holds it."""
        h = self.holder
        if h is None or self.ball_state != "held":
            return None
        m, d, rb = self.m, self.d, self.rob[h]
        ft = self._ft
        if any(mujoco.mj_geomDistance(m, d, self._bg, g, TUCK_GAP + 0.01, ft) <= TUCK_GAP for g in rb.torso_geoms):
            return "tuck"
        other = 1 - SIDES.index(self.hold_side)
        if self.grip[h][other] and any(mujoco.mj_geomDistance(m, d, self._bg, g, TWOHAND_GAP + 0.01, ft) <= TWOHAND_GAP
                                       for g in rb.arm_geoms[SIDES[other]]):
            return "two_hands"
        return "one_arm"

    def _slip_test(self, acc):
        """After each physics step: a settled hold's grip (grip_force) summed into acc; after the control step's last
        physics step, a hold that took more than its kind's GRIP_LIMIT_N (hold_kind) on average over the step (20 ms: the arm's give; a 5 ms
        contact spike alone does not open the clamp) lets the ball slip out: a fumble."""
        if self.ball_state != "held" or self.holder is None or self.settle is not None or \
                (self.k - self.hold_k0) * CONTROL_DT < SLIP_GRACE_S - 1e-9:
            acc[:] = [0.0, 0, None]
            return
        if acc[2] not in (None, self.holder):
            acc[:] = [0.0, 0, None]
        acc[0] += self.grip_force()
        acc[1] += 1
        acc[2] = self.holder
        if acc[1] == SUB and acc[0] / SUB > GRIP_LIMIT_N[self.hold_kind]:
            self._fumble(self.holder, acc[0] / SUB)

    def _fumble(self, name, force):
        """The ball slips out of name's hand (the grip, flagfootball FF-D3 / FF-D5): a LIVE loose ball (AF-D7;
        af_referee._loose_step)."""
        self._unhold()
        team = name[0]
        x_t = float(to_team(team, self.ball_pos()[:2])[0])
        self.stats[name]["fumbles"] += 1
        self.team_stats[team]["fumbles"] += 1
        self.event("fumble", robot=name, team=team, x=round(x_t, 2), force_n=round(float(force), 1), hold=self.hold_kind)
        self._make_loose(name, team, x_t)

    # ------------------------------------------------------------------ dead ball, downs, scores
    def _tx_ball(self, team):
        """the ball's x in team's frame"""
        return float(to_team(team, self.ball_pos()[:2])[0])

        # no review after a safety (exploit X1: a side could concede one on purpose to buy 120 s of review time;
        # the reviews come after touchdowns with their try, half time and full time)

    # ------------------------------------------------------------------ falls and injuries
    # ------------------------------------------------------------------ periods, units, the end
    # ------------------------------------------------------------------ digests and summaries
    def snap_hist(self):
        self.hist.append(dict(k=self.k, qpos=self.d.qpos.copy()))

    def state_sha(self):
        h = hashlib.sha256()
        for a in (self.d.qpos, self.d.qvel, np.array([self.d.time, self.k, self.score["A"], self.score["B"]])):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        return h.hexdigest()

    def acts_sha(self):
        return hashlib.sha256(json.dumps(self.acts, sort_keys=True, default=jdefault).encode()).hexdigest()

    def summary(self):
        return dict(score=dict(self.score), winner=self.winner, end_reason=self.end_reason, steps=self.k,
                    scoring=self.scoring, stops=self.stops, stats=self.stats, team_stats=self.team_stats)

    # ------------------------------------------------------------------ what a team knows
    def self_state(self, name):
        d, r = self.d, self.rob[name]
        t = name[0]
        xy, v = r.xy(d), r.vel(d)
        yaw = r.yaw(d)
        q = d.sensordata[r.s_quat:r.s_quat + 4]
        w, x, y, z = q
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        p = self.prog[name]
        cmd = {"type": p["type"]}
        if p["type"] == "walk":
            cmd["v"] = p["v"]
        jp = [round(float(x_), 4) for x_ in d.qpos[r.jq]]
        txy, tv = to_team(t, xy), to_team(t, v)
        out = dict(robot=name, pose=dict(x=round(float(txy[0]), 3), y=round(float(txy[1]), 3),
                                         yaw=round(yaw_to_team(t, yaw), 4)),
                   velocity=dict(vx=round(float(tv[0]), 3), vy=round(float(tv[1]), 3)),
                   imu=dict(roll=round(roll, 4), pitch=round(pitch, 4), yaw=round(yaw_to_team(t, yaw), 4)),
                   trunk_height=round(r.height(d), 3), fallen=self.fallen[name] is not None,
                   injured=self.injured[name] is not None, has_ball=self.holder == name,
                   ball_hand=self.hold_side if self.holder == name else None, command=cmd, joint_pos=jp,
                   hold=self._hold_kind() if self.holder == name else None,
                   grip={s_: ("opening" if any(e[1] == i for e in self.grip_ev[name]) else
                              "closed" if self.grip[name][i] else "open") for i, s_ in enumerate(SIDES)})
        hands = {}
        for s_, sid in r.hand_site.items():
            hp = d.site_xpos[sid]
            hxy = to_team(t, hp[:2])
            hands[s_] = [round(float(hxy[0]), 3), round(float(hxy[1]), 3), round(float(hp[2]), 3)]
        out["hands"] = hands
        return out

    def joint_state(self, name):
        d, r = self.d, self.rob[name]
        t = name[0]
        q = d.qpos[r.rq + 3:r.rq + 7].copy()
        if t == "B":
            q = _quat_mul(np.array([0.0, 0.0, 0.0, 1.0]), q)
        v = d.qvel[r.rv:r.rv + 3].copy()
        vxy = to_team(t, v[:2])
        plan = self.jplan.get(name)
        return dict(joint_vel=[round(float(x), 4) for x in d.qvel[r.jv]], trunk_quat=[round(float(x), 6) for x in q],
                    gyro=[round(float(x), 5) for x in d.sensordata[r.s_gyro:r.s_gyro + 3]],
                    accelerometer=[round(float(x), 4) for x in d.sensordata[r.s_acc:r.s_acc + 3]],
                    trunk_pos_z=round(float(d.qpos[r.rq + 2]), 4),
                    trunk_vel=[round(float(vxy[0]), 4), round(float(vxy[1]), 4), round(float(v[2]), 4)],
                    row=[round(float(x), 5) for x in self.jrow.get(name, self.rest_q)],
                    plan_rows_left=0 if plan is None else max(0, len(plan[1]) - (self.k - plan[0])),
                    held_s=round(max(0, (self.held.get(name) or 0) - self.k) * CONTROL_DT, 2), step=self.k)

    def truth(self, team):
        """Privileged state in the team's frame (the scripted team, the references' truth variant, practice)."""
        d = self.d
        bp, bv = self.ball_pos(), self.ball_v()
        conv = (lambda x: float(x)) if team == self.offense else (lambda x: -float(x))
        out = dict(ball=to_team(team, bp[:2]), ball_z=float(bp[2]), ball_v=to_team(team, bv[:2]), ball_vz=float(bv[2]),
                   ball_state=self.ball_state, holder=self.holder, k=self.k, robots={}, los=conv(self.los),
                   to_gain=conv(self.to_gain),
                   loose_since_k=self.air["k0"] if self.ball_state == "loose" and self.air else None)
        touch = self.contacts.touch_any
        for r in ROBOTS:
            if r in self.absent:
                continue
            rb = self.rob[r]
            hp = d.xpos[rb.head_body] if rb.head_body is not None else d.xpos[rb.trunk]
            out["robots"][r] = dict(xy=to_team(team, rb.xy(d)), yaw=yaw_to_team(team, rb.yaw(d)),
                                    v=to_team(team, rb.vel(d)), fallen=self.fallen[r] is not None,
                                    injured=self.injured[r] is not None, head_xy=to_team(team, hp[:2]),
                                    contact=sorted(touch.get(r, ())))
        return out

    def truth_full(self, team):
        tr = self.truth(team)
        return dict(ball=[round(float(tr["ball"][0]), 4), round(float(tr["ball"][1]), 4), round(tr["ball_z"], 4)],
                    ball_v=[round(float(x), 4) for x in tr["ball_v"]], ball_vz=round(float(tr["ball_vz"]), 4),
                    ball_state=tr["ball_state"],
                    holder=None if tr["holder"] is None else ("us" if tr["holder"][0] == team else "them") + tr["holder"][1],
                    robots={("us" if n[0] == team else "them") + n[1:]: dict(
                        x=round(float(o["xy"][0]), 4), y=round(float(o["xy"][1]), 4), yaw=round(float(o["yaw"]), 4),
                        v=[round(float(o["v"][0]), 3), round(float(o["v"][1]), 3)], fallen=o["fallen"],
                        injured=o["injured"]) for n, o in tr["robots"].items()})

    def cam_to_trunk(self, head=None) -> list:
        m, d, r = self.m, self._kin, self.rob["A1"]
        d.qpos[:] = m.qpos0
        d.qpos[r.rq:r.rq + 7] = [0, 0, 0, 1, 0, 0, 0]
        d.qpos[r.jq] = self.rest_q
        h = BW["athlete_head"] if head is None else head
        for i, a in zip(r.head, h):
            d.qpos[r.jq[i]] = float(a)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        R = d.cam_xmat[r.cam].reshape(3, 3)
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = R[:, 0], -R[:, 1], -R[:, 2], d.cam_xpos[r.cam]
        return T.round(6).tolist()
