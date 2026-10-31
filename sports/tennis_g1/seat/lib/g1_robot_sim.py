"""Your G1 alone on a flat court, exactly as tennis_g1 mounts and drives it (no net, no ball, no opponent): the robot
library's G1 (bodies/unitree_g1) with the match's racket rigidly on its right wrist (rackets/tennis_racket_athlete.xml:
ATHLETE's connector-mounted racket, mounted by g1_racket.py), the same 1 ms physics, the same open-control arbiter (bodies/control/opencontrol.py OpenArbiter,
gains "capped": any non-negative kp / kd, a kp above the simulator's stability bound clipped to it, the damping
integrated implicitly, targets saturated at the ranges and speed limits, the motors' torque-speed curves; the joint
sensors' noise and quantum as in the match, bodies/sensing.py: sensing=seed, None for the exact state) and FALCON as
the optional walker of the legs. Use it to develop and test your control
(standing, stepping, the swing) off the match. Numpy and MuJoCo only.

    import sys; sys.path[:0] = ["/opt/ro", "/opt/ro/lib"]
    from g1_robot_sim import RobotSim, READY_Q
    s = RobotSim(x=0.45, y=-5.885)          # standing in the ready pose (the walker holds it until you command it)
    s.command(q=[...29...], kp=..., kd=...)  # = act joints (rows: one per control step); s.command(walk=[vx, vy, wz])
    s.step(n)                                # n control steps of 10 ms
    s.observe()                              # the robot's part of your match observation (world = your frame)
    s.set_state(pelvis_pos, pelvis_quat, q, pelvis_vel, gyro, qd)   # e.g. your robot's state from an observation
    s.model, s.data, s.arb                   # the MuJoCo model and data, the arbiter
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

import mujoco as mj

import os as _os
import sys as _sys
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

FLOOR_Z = 0.0
HAND, ARM, WALKER = "tennis_racket_athlete", "right", "falcon_legs"
# the ready pose of every point (29 joints, Unitree SDK order; = the match's g1world.READY_Q)
READY_Q = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
                    0.0, 0.0, 0.0,
                    0.2, 0.2, 0.0, 1.28, 0.0, 0.0, 0.0,
                    -0.4, -0.25, -1.0, 1.3, 0.6, 0.3, 1.0])
SCENE = """<mujoco model="g1_tennis_robot_only">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.001" integrator="implicitfast"/>
  <default/><asset/>
  <worldbody><geom name="floor" type="plane" size="30 30 0.1" contype="1" conaffinity="5"/></worldbody>
  <contact/>
</mujoco>"""


def robot_xml(x=0.0, y=0.0, yaw=math.pi / 2, self_collision=True) -> str:
    """The robot-only scene (MJCF): the floor and one G1 with the racket, as the match mounts it."""
    import g1_racket
    root = ET.fromstring(SCENE)
    g1_racket.mount(root, "", (x, y, FLOOR_Z), yaw, HAND, arm=ARM, self_collision=self_collision)
    return ET.tostring(root, encoding="unicode")


class RobotSim:
    def __init__(self, x=0.0, y=0.0, yaw=math.pi / 2, xml: str | None = None, sensing=0):
        from bodies import load_body
        from bodies.control.opencontrol import OpenArbiter
        self.model = m = mj.MjModel.from_xml_string(xml or robot_xml(x, y, yaw))
        self.data = d = mj.MjData(m)
        self.rig = load_body("unitree_g1").rig(m, "", arm=ARM, hand=None, walker=WALKER)   # the racket: g1_racket
        self.arb = OpenArbiter(self.rig, gains="capped", sensing=sensing)   # the match: its seed, stream 0
        self.site = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, "hand_center")
        self.hand = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "hand")
        j = self.rig.fqadr
        feet = [g for g in range(m.ngeom) if m.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE and m.geom_contype[g] == 1
                and m.geom_bodyid[g] > 0]
        d0 = mj.MjData(m)
        d0.qpos[self.arb.qadr] = READY_Q
        mj.mj_kinematics(m, d0)
        fz = min(d0.geom_xpos[g][2] - m.geom_size[g][0] for g in feet)
        self.stand_z = float(d0.qpos[j + 2] - (fz - FLOOR_Z))
        self.place(x, y, yaw)

    def place(self, x, y, yaw=math.pi / 2, q=None):
        """Standing still at (x, y) facing yaw in pose q (default the ready pose), the walker holding it."""
        m, d = self.model, self.data
        j = self.rig.fqadr
        mj.mj_resetData(m, d)
        d.qpos[j:j + 3] = [x, y, self.stand_z]
        d.qpos[j + 3:j + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        d.qpos[self.arb.qadr] = READY_Q if q is None else q
        self.rig.policy.reset()
        self.rig.walk.reset()
        self.arb.reset(d, legs="walk")
        self.arb.act.reset()
        mj.mj_forward(m, d)
        self.k = 0

    def set_state(self, pelvis_pos, pelvis_quat, q, pelvis_vel=None, gyro=None, qd=None):
        """The robot's state (e.g. from an observation: pelvis pos / quat (imu) / vel, gyro, q, qd); the arbiter
        holds the joints at q (the agent owns every group) until the next command."""
        m, d = self.model, self.data
        j, v = self.rig.fqadr, self.rig.fvadr
        d.qpos[j:j + 3] = pelvis_pos
        d.qpos[j + 3:j + 7] = pelvis_quat
        d.qpos[self.arb.qadr] = q
        d.qvel[:] = 0.0
        if pelvis_vel is not None:
            d.qvel[v:v + 3] = pelvis_vel
        if gyro is not None:
            d.qvel[v + 3:v + 6] = gyro
        if qd is not None:
            d.qvel[self.arb.vadr] = qd
        mj.mj_forward(m, d)
        self.arb.reset(d, legs="agent")
        self.arb.command(d, q=np.asarray(q, float))

    def command(self, q=None, walk=None, kp=None, kd=None, qd=None):
        """= the match's joints / walk act (None: taken from the next step; else the reason it was refused)."""
        return self.arb.command(self.data, q=q, walk=walk, kp=kp, kd=kd, qd=qd)

    def step(self, n=1, each=None):
        """n control steps; each(sim) after every physics step if given."""
        m, d = self.model, self.data
        for _ in range(int(n)):
            self.arb.begin_step(d)
            for i in range(1, self.arb.substeps + 1):
                self.arb.apply(d, i)
                mj.mj_step(m, d)
                if each is not None:
                    each(self)
            self.k += 1

    def racket(self):
        """(strings' centre, its velocity, the face normal, the shaft) in the world."""
        d = self.data
        v6 = np.zeros(6)
        mj.mj_objectVelocity(self.model, d, mj.mjtObj.mjOBJ_SITE, self.site, v6, 0)
        R = d.site_xmat[self.site].reshape(3, 3)
        return d.site_xpos[self.site].copy(), v6[3:].copy(), R[:, 0].copy(), R[:, 2].copy()

    def observe(self) -> dict:
        d, j, v = self.data, self.rig.fqadr, self.rig.fvadr
        R = d.xmat[self.rig.base_body].reshape(3, 3)
        c, cv, n, s = self.racket()
        q, qd = self.arb.measured(d)                     # the joint sensors' reading, as the match's observation
        return {"q": q, "qd": qd, "tau": self.arb.act.applied(d),
                "imu": {"quat": d.qpos[j + 3:j + 7].copy(), "gyro": d.qvel[v + 3:v + 6].copy(),
                        "gravity": R.T @ np.array([0.0, 0.0, -1.0])},
                "pelvis": {"pos": d.qpos[j:j + 3].copy(), "vel": d.qvel[v:v + 3].copy()},
                "racket_pos": c, "racket_normal": n, "racket_shaft": s, "racket_vel": cv,
                "owners": dict(self.arb.owner)}
