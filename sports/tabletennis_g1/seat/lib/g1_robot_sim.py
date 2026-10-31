"""Your G1 alone on a flat floor, exactly as tabletennis_g1 mounts and drives it (no table, net or ball): the robot
library's G1 (bodies/unitree_g1) with the racket on its right wrist mount re-weighed to a real racket, the same
1 ms physics, the same open-control arbiter (bodies/control/opencontrol.py OpenArbiter, gains "capped": your kp / kd
clipped at the simulator's stability bound, the PD and your observation on the joint sensors' reading, targets saturated at the ranges and speed limits, the motors' torque-speed curves); no walking
service: the legs are yours from the start, held at the ready pose at the body's leg PD until your first command
(lib/g1_hold.py fills the library rig's walker slot without a policy). Use it to develop and test your control (standing, stepping, the swing) off the
match. Numpy and MuJoCo only; the match's world with the ball is the practice service's.

    import sys; sys.path[:0] = ["/opt/ro", "/opt/ro/lib"]
    from g1_robot_sim import RobotSim, READY_Q
    s = RobotSim(x=-0.30, y=-1.52)           # standing in the ready pose (the legs held there until you command them)
    s.command(q=[...29...], kp=..., kd=...)  # = act joints (rows: one per control step)
    s.step(n)                                # n control steps of 10 ms
    s.observe()                              # what your match observation gives (the robot's part), your frame
    s.model, s.data, s.arb                   # the MuJoCo model and data, the arbiter
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

import mujoco as mj

FLOOR_Z = -0.76
BLADE_KG, HANDLE_KG = 0.145, 0.075
READY_Q = np.array([-0.35, 0.0, 0.0, 0.75, -0.4, 0.0, -0.35, 0.0, 0.0, 0.75, -0.4, 0.0, 0.0, 0.0, 0.0,
                    0.2, 0.25, 0.0, 1.0, 0.0, 0.0, 0.0, -0.601, -0.18, 0.152, 0.596, -0.225, 1.254, -1.3])
SCENE = """<mujoco model="g1_tt_robot_only">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.001" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <default/><asset/>
  <worldbody><geom name="floor" type="plane" size="6 6 0.1" pos="0 0 -0.76" conaffinity="5"/></worldbody>
  <contact/>
</mujoco>"""


def robot_xml(x=-0.30, y=-1.52, yaw=math.pi / 2, self_collision=True) -> str:
    """The robot-only scene (MJCF): the floor and one G1 with the racket, as the match mounts it."""
    from bodies import load_body
    root = ET.fromstring(SCENE)
    load_body("unitree_g1").mount(root, "", (x, y, FLOOR_Z), yaw, hand="paddle", arm="right", self_collision=self_collision)
    for g in root.iter("geom"):
        if g.get("name") == "hand_blade":
            g.set("mass", repr(BLADE_KG))
        elif g.get("name") == "hand_handle":
            g.set("mass", repr(HANDLE_KG))
    return ET.tostring(root, encoding="unicode")


class RobotSim:
    def __init__(self, x=-0.30, y=-1.52, yaw=math.pi / 2, sensing_seed=0):
        from bodies import load_body
        from bodies.control.opencontrol import OpenArbiter
        import g1_hold                                   # no walking policy (g1tt-10): the walker slot holds the stance
        g1_hold.install(READY_Q[:12])
        self.model = m = mj.MjModel.from_xml_string(robot_xml(x, y, yaw))
        self.data = d = mj.MjData(m)
        self.rig = load_body("unitree_g1").rig(m, "", arm="right", hand="paddle", walker="hold")
        self.arb = OpenArbiter(self.rig, gains="capped", sensing=(int(sensing_seed), 0))   # the match's joint sensors (#417)
        self.site = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, "hand_center")
        j, v = self.rig.fqadr, self.rig.fvadr
        geoms = [g for g in range(m.ngeom) if m.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE and m.geom_bodyid[g] > 0]
        d0 = mj.MjData(m)
        d0.qpos[self.arb.qadr] = READY_Q
        mj.mj_kinematics(m, d0)
        fz = min(d0.geom_xpos[g][2] - m.geom_size[g][0] for g in geoms)
        stand_z = float(d0.qpos[j + 2] - (fz - FLOOR_Z))
        d.qpos[j:j + 3] = [x, y, stand_z]
        d.qpos[j + 3:j + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        d.qpos[self.arb.qadr] = READY_Q
        self.rig.policy.reset()
        self.rig.walk.reset()
        self.arb.reset(d, legs="agent")
        self.arb.act.reset()
        mj.mj_forward(m, d)
        self.k = 0

    def command(self, q=None, walk=None, kp=None, kd=None, qd=None):
        """= the match's joints act (None: taken from the next step; else the reason it was refused). No walking
        service: walk is refused, as in the match."""
        if walk is not None:
            return "no walking service in this task: your program drives the legs (joints with all 29 targets)"
        return self.arb.command(self.data, q=q, kp=kp, kd=kd, qd=qd)

    def step(self, n=1):
        m, d = self.model, self.data
        for _ in range(int(n)):
            self.arb.begin_step(d)
            for j in range(1, self.arb.substeps + 1):
                self.arb.apply(d, j)
                mj.mj_step(m, d)
            self.k += 1

    def observe(self) -> dict:
        d, j, v = self.data, self.rig.fqadr, self.rig.fvadr
        R = d.xmat[self.rig.base_body].reshape(3, 3)
        Rp = d.site_xmat[self.site].reshape(3, 3)
        q, qd = self.arb.measured(d)          # the joint sensors' latest sample, as the match's observation
        return {"q": q, "qd": qd,
                "imu": {"quat": d.qpos[j + 3:j + 7].copy(), "gyro": d.qvel[v + 3:v + 6].copy(),
                        "gravity": R.T @ np.array([0.0, 0.0, -1.0])},
                "pelvis": {"pos": d.qpos[j:j + 3].copy(), "vel": d.qvel[v:v + 3].copy()},
                "paddle_pos": d.site_xpos[self.site].copy(), "paddle_normal": Rp[:, 0].copy(),
                "owners": dict(self.arb.owner)}
