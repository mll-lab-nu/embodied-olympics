"""Robot-only physics (toolkit: /opt/ro/lib/robot_sim.py): one G1 of a role as this sport mounts it (robot_model.py:
the batter's bat in both hands, a fielder's glove on the left hand and its throwing hand on the right, the head
camera's tilt, the self-collision pairs) alone on flat ground, standing in the body's stance (body.toml [legs]) with
the library's rest pose, or with the 29 joints you give it (e.g. those a pitch placed your robot with: the observation's
robots[R].joints), its legs yours, held where they stand as the match's placing holds them (the stance gains 1000 /
20 with the stance's static torques fed forward), driven by the robot library code the match runs (bodies: the rig
with no walking policy, OpenArbiter with your gains and feed-forward torques, the servo's motor curves and torque
limits) at the match's steps (10 ms control steps of five 2 ms physics steps, MuJoCo's implicitfast, the elliptic
friction cone). No field, ball, other robot or umpire: the match's world runs in the simulator, not in your container.

    from robot_sim import RobotSim
    sim = RobotSim("batter")                 # or "pitcher", "catcher", "fielder"; at (x, y) facing yaw (default the
                                             # match's place: the batter in its box, the pitcher behind the rubber, the
                                             # catcher in its box, the first baseman at its station); its legs
                                             # yours, held where they stand (hold=False: at the platform's gains,
                                             # no torques fed forward); joints=[29]: placed with these joints, its
                                             # feet on the ground
    sim.command(q=Q, qd=None, tau=None, kp=None, kd=None)   # as the match's joints action: None or why it was
                                             # refused (any non-negative kp / kd, tau fed forward; no walk: there is
                                             # no walking policy)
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
from bodies.unitree_g1 import body as G1B  # noqa: E402
from bodies.unitree_g1.body import STAND_Z  # noqa: E402

R.B.substeps = int(round(R.B.dt / R.PHYS_S))  # the match's physics step (robot_model.PHYS_S; the match's robots.py
                                              # sets the same): every rig's arbiter and servo at it

ROLES = {"batter": R.BATTER, "pitcher": R.PITCHER, "catcher": R.CATCHER, "fielder": R.FIELDERS[0]}


def first_station() -> tuple[float, float, float]:
    """The first baseman's default station (field.default_stations), facing the plate's middle (match.facing_home)."""
    x, y = F.default_stations()[0]
    return x, y, math.atan2(-y, F.PLATE_FRONT / 2 - x)


PLACES = {"batter": F.BATTER_SPOT, "pitcher": F.MOUND, "catcher": F.CATCHER,
          "fielder": first_station()}                 # the match's places (field.py: the seat's /opt/ro/sim/field.py)
WALKER = "none"                                      # the match's ([modes.low] walker): no walking policy
HOLD_KP, HOLD_KD = [1000.0] * 12, [20.0] * 12        # the placing's hold of the legs (the platform's stance gains)
FOOT_Z = 0.035                                       # m: the soles' sites above the ground when placed with joints
                                                     # (the sites sit 3.5 cm above the soles' contact spheres' bottom)
SCENE = f"""<mujoco model="g1_alone">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{R.PHYS_S}" integrator="implicitfast" cone="{R.CONE}"/>
  <default/>
  <asset/>
  <worldbody>
    <geom name="ground" type="plane" size="40 40 0.1" rgba="0.24 0.5 0.24 1"/>
  </worldbody>
  <contact/>
  <equality/>
</mujoco>"""


class Stance:
    """No walking policy (the match's [modes.low] walker "none"): the walker's interface with nothing behind it, the
    legs' stance and PD of body.toml [legs] (the vendor's deployment stance and gains: where an agent's legs start)."""

    def __init__(self, D, **kw):
        Lg = D["legs"]
        self.default = np.array(Lg["stance"], float)
        self.kp, self.kd = np.array(Lg["kp"], float), np.array(Lg["kd"], float)

    def reset(self):
        pass

    def step(self, *args, **kw):
        return self.default.copy()

    def wrist_torque(self, kp):
        return np.zeros(14)

    def state(self):
        return np.zeros(0)


def rig_without_walker(m, prefix: str):
    """The robot library's rig with no walking policy. G1Rig builds its walker from body.walker_class, and the seat
    holds no walker's module ([seat.low] policies = []), so Stance stands in for that class while the rig is built
    (walker "agile": the branch that takes the policy's own kp / kd)."""
    saved = G1B.walker_class
    G1B.walker_class = lambda walker: Stance
    try:
        rig = R.B.rig(m, prefix, hand=None, walker="agile")
    finally:
        G1B.walker_class = saved
    rig.walker = WALKER
    return rig


class RobotSim:
    def __init__(self, role: str = "batter", x: float | None = None, y: float | None = None, yaw: float | None = None,
                 joints=None, hold: bool = True):
        i = self.i = ROLES[role]
        p = self.prefix = R.prefix(i)
        root = ET.fromstring(SCENE)
        if i == R.BATTER:
            root.find("worldbody").append(R.bat_body(p, (0.0, 0.0, -2.0)))
        R.mount(root, i)
        self.model = m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        contact_bits(m, p)
        self.data = d = mujoco.MjData(m)
        self.rig = rig = rig_without_walker(m, p)
        self.arb = arb = OpenArbiter(rig, gains="capped", feedforward=True)
        x0, y0, yaw0 = PLACES[role]
        x, y, yaw = x0 if x is None else x, y0 if y is None else y, yaw0 if yaw is None else yaw
        rig.place(d, rig.rest, pos=(x, y, STAND_Z), yaw=yaw)    # the body's stance (body.toml [legs]), the rest pose
        if joints is not None:                         # the joints given: the feet put back on the ground
            q = np.asarray(joints, float)
            d.qpos[arb.qadr] = q
            rig.leg_targets = q[:12].copy()
            mujoco.mj_kinematics(m, d)
            low = min(d.site_xpos[s][2] for s in arb.foot_site.values())
            d.qpos[rig.fqadr + 2] -= low - FOOT_Z
        if i == R.BATTER:
            self._arm_bat()
        arb.reset(d, legs="agent")
        if hold:                                       # as the match places a player's robot: its legs held there
            q = d.qpos[arb.qadr].copy()
            tau = R.static_leg_torques(i, q)
            why = arb.plan(d, ["legs"], [q[:12]], None, [tau], kp=HOLD_KP, kd=HOLD_KD)
            assert why is None, why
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

    def command(self, q=None, qd=None, tau=None, kp=None, kd=None) -> str | None:
        return self.arb.command(self.data, q=q, qd=qd, tau=tau, kp=kp, kd=kd)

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
