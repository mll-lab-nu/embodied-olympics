"""Robot-only physics (toolkit: /opt/ro/lib/robot_sim.py): one G1 of a role as this sport mounts it (robot_model.py:
the batter's bat in both hands, a fielder's glove on the left hand and its throwing hand on the right, the head
camera's tilt, the self-collision pairs) alone on flat ground, standing in the walking policy's stance with the
library's rest pose, or with the 29 joints you give it (e.g. those a pitch placed your robot with: the observation's
robots[R].joints; the legs on the walker or yours), driven by the robot library
code the match runs (bodies: the rig, FALCON on the legs, OpenArbiter with your gains within the caps and feed-forward
torques, the servo's motor curves and torque limits) at the match's steps (10 ms control steps of ten 1 ms physics steps, MuJoCo's implicitfast). No field,
ball, other robot or umpire: the match's world runs in the simulator, not in your container.

    from robot_sim import RobotSim
    sim = RobotSim("batter")                 # or "pitcher", "catcher", "fielder"; at (x, y) facing yaw (default the
                                             # match's place: the batter in its box, the pitcher behind the rubber, the
                                             # catcher in its box, the first baseman at its station); the legs
                                             # on the walker (legs="walk") or yours, held where they are ("agent");
                                             # joints=[29]: placed with these joints, its feet on the ground
    sim.command(q=Q, walk=None, qd=None, tau=None, kp=None, kd=None)   # as the match's joints action: None or why
                                             # it was refused (kp / kd within the caps, tau fed forward)
    sim.plan(groups, Q, QD=None, TAU=None, kp=None, kd=None)   # as the match's plan action (from the next step)
    robot_model.static_leg_torques(role, q)  # a stance's static leg torques (the match's placing feeds them forward)
    sim.step(n)                              # n control steps
    sim.observe()                            # OpenArbiter.observe: q, qd, tau, target, owners, walker, imu, base
    sim.site("bat_sweet"), sim.site("pocket")   # a site's position and velocity (world frame)
    sim.model, sim.data, sim.arb             # MuJoCo's model and data, the arbiter

numpy + mujoco only (the simulator's versions: [seat.low] pip).
"""
from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEAT = (HERE.parent / "sim").is_dir()                # the seat (/opt/ro/sim; the robot library /opt/robot) or the
for d in (HERE.parent / "sim", Path("/opt/robot")) if SEAT else (HERE.parents[1], HERE.parents[3]):   # repository
    if str(d) not in sys.path:                                                  # (the sport, its root)
        sys.path.insert(0, str(d))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import field as F  # noqa: E402
import robot_model as R  # noqa: E402
from bodies.control.opencontrol import OpenArbiter  # noqa: E402
from bodies.unitree_g1.body import STAND_Z  # noqa: E402

ROLES = {"batter": R.BATTER, "pitcher": R.PITCHER, "catcher": R.CATCHER, "fielder": R.FIELDERS[0]}


def first_station() -> tuple[float, float, float]:
    """The first baseman's default station (field.default_stations), facing the plate's middle (match.facing_home)."""
    x, y = F.default_stations()[0]
    return x, y, math.atan2(-y, F.PLATE_FRONT / 2 - x)


PLACES = {"batter": F.BATTER_SPOT, "pitcher": F.MOUND, "catcher": F.CATCHER,
          "fielder": first_station()}                 # the match's places (field.py: the seat's /opt/ro/sim/field.py)
WALKER = "falcon_legs"                               # the match's ([modes.low] walker): FALCON on the legs only
FOOT_Z = 0.035                                       # m: the soles' sites above the ground when placed with joints
                                                     # (the sites sit 3.5 cm above the soles' contact spheres' bottom)
SCENE = f"""<mujoco model="g1_alone">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{1.0 / R.B.substeps / 100}" integrator="implicitfast"/>
  <default/>
  <asset/>
  <worldbody>
    <geom name="ground" type="plane" size="40 40 0.1" rgba="0.24 0.5 0.24 1"/>
  </worldbody>
  <contact/>
  <equality/>
</mujoco>"""


class RobotSim:
    def __init__(self, role: str = "batter", x: float | None = None, y: float | None = None, yaw: float | None = None,
                 walker: str = WALKER, legs: str = "walk", joints=None):
        i = self.i = ROLES[role]
        p = self.prefix = R.prefix(i)
        root = ET.fromstring(SCENE)
        if i == R.BATTER:
            root.find("worldbody").append(R.bat_body(p, (0.0, 0.0, -2.0)))
        R.mount(root, i)
        self.model = m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        contact_bits(m, p)
        self.data = d = mujoco.MjData(m)
        self.rig = rig = R.B.rig(m, p, hand=None, walker=walker)
        self.arb = arb = OpenArbiter(rig, gains="capped", feedforward=True)
        x0, y0, yaw0 = PLACES[role]
        x, y, yaw = x0 if x is None else x, y0 if y is None else y, yaw0 if yaw is None else yaw
        rig.place(d, rig.rest, pos=(x, y, STAND_Z), yaw=yaw)    # the walking policy's stance, the rest pose
        if joints is not None:                         # the joints given: the feet put back on the ground
            q = np.asarray(joints, float)
            d.qpos[arb.qadr] = q
            rig.leg_targets = q[:12].copy()
            mujoco.mj_kinematics(m, d)
            low = min(d.site_xpos[s][2] for s in arb.foot_site.values())
            d.qpos[rig.fqadr + 2] -= low - FOOT_Z
        if i == R.BATTER:
            self._arm_bat()
        arb.reset(d, legs=legs)
        d.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(m, d)

    def _arm_bat(self):
        """The bat in the batter's hands (its left palm's grip pose; the hands' constraints on), as the match."""
        m, d, p = self.model, self.data, self.prefix
        mujoco.mj_kinematics(m, d)
        b = m.body(p + "left_wrist_yaw_link").id
        j = m.body_jntadr[m.body(p + "bat").id]
        qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, d.xquat[b], np.array(R.GRIP))
        d.qpos[qa:qa + 3] = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array(R.PALM)
        d.qpos[qa + 3:qa + 7] = q
        d.qvel[va:va + 6] = 0.0

    def command(self, q=None, walk=None, qd=None, tau=None, kp=None, kd=None) -> str | None:
        return self.arb.command(self.data, q=q, walk=walk, qd=qd, tau=tau, kp=kp, kd=kd)

    def plan(self, groups, Q, QD=None, TAU=None, kp=None, kd=None) -> str | None:
        return self.arb.plan(self.data, groups, Q, QD, TAU, kp, kd)

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self.arb.begin_step(self.data)
            for sub in range(1, self.arb.substeps + 1):
                self.arb.apply(self.data, sub)
                mujoco.mj_step(self.model, self.data)

    def observe(self) -> dict:
        return self.arb.observe(self.data)

    def site(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """A site of the robot's (without its prefix: bat_sweet, bat_knob, bat_tip, pocket, left_palm, right_palm):
        its world position and velocity."""
        s = self.model.site(self.prefix + name).id
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, s, v, 0)
        return self.data.site_xpos[s].copy(), v[3:].copy()


def contact_bits(m: mujoco.MjModel, prefix: str) -> None:
    """The robot's collision geoms (the library's, the bat's, the glove's and the hand's; not the kick's strike boxes)
    meet the ground, never their own robot (its self-collision pairs are explicit), as in the match."""
    root, mine = m.body(prefix + "pelvis").id, set()          # the robot's bodies: the pelvis's subtree
    for b in range(m.nbody):
        r = b
        while r not in (0, root):
            r = m.body_parentid[r]
        if r == root:
            mine.add(b)
    for g in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name == "ground":
            ct, ca = 0, 1
        elif name.endswith("_strike"):
            ct, ca = 0, 0
        elif name.startswith(prefix + "bat_") or (m.geom_bodyid[g] in mine and (
                m.geom_contype[g] or m.geom_conaffinity[g] or name[len(prefix):] in (*R.GLOVE_GEOMS, "hand"))):
            ct, ca = 1, 0
        else:
            continue
        m.geom_contype[g], m.geom_conaffinity[g] = ct, ca
    for b in range(m.nbody):
        gs = slice(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
        m.body_contype[b] = np.bitwise_or.reduce(m.geom_contype[gs], initial=0)
        m.body_conaffinity[b] = np.bitwise_or.reduce(m.geom_conaffinity[gs], initial=0)
