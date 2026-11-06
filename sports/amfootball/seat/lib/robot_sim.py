"""robot_sim: one robot of the match under the joint interface, alone on the turf, executed exactly as the match
executes your rows (an optional Engineer tool: develop, test and train your own controllers on the CPU in your seat).

    from robot_sim import RobotSim
    s = RobotSim("booster_t1_23dof")       # /opt/robot/<body>_robot_only.xml (the match robot without visual meshes)
    st = s.reset(x=0.0, y=0.0, yaw=0.0)    # placed at the entry's rest pose and stand height; held 1 s like after a
                                           # referee's placement (hold_s=0: not held)
    st = s.step(row)                       # one 20 ms control step with your joint targets (JOINTS order) -> the state

The execution chain is the match's (soccer.World._physics_tick, game spec robot.joint_level): the row limited to the
joint ranges (no rate limit: the motors' curves bound the speed), then every 5 ms the platform's PD with the
entry's gains from the armature behind the 20 ms action latency, through the vendor's torque-speed curves and torque
limits (bodies/vendor_body.py JointPD with servo.Actuators: the robot library's own code). state() returns the joint
level's observation fields of the robot (joint_pos, joint_vel, trunk_quat, gyro, accelerometer, trunk_pos_z,
trunk_vel, row, held_s, pose, trunk_height, fallen), in the frame of this little world (no team frame). The world's
contacts with the ball, the goals and the other robots are not here; everything else is the same model, the same
contact parameters and the same 5 ms implicit-fast integration. Deterministic, no threads.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))):   # the seat; a repository checkout
    if os.path.isfile(os.path.join(_p, "bodies", "vendor_body.py")) and _p not in sys.path:
        sys.path.insert(0, _p)
from bodies import vendor_body as VB  # noqa: E402  (/opt/robot/lib/bodies: the robot library's PD and motor model)

BODIES = ("booster_t1_23dof", "booster_t2")
CONTROL_DT = 0.02
HOLD_S = 1.0                                    # the referee's hold after a placement
FALL_FRAC, FALL_TILT_DEG = 0.59, 60.0           # the match's fall rule: the trunk below 0.59 x the stand height or
                                                # tilted more than 60 degrees


def robot_xml(body):
    here = os.path.dirname(HERE)
    for p in (os.path.join(here, f"{body}_robot_only.xml"), f"/opt/robot/{body}_robot_only.xml"):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"{body}_robot_only.xml")


def _yaw_quat(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


class RobotSim:
    def __init__(self, body: str = "booster_t1_23dof", xml: str | None = None):
        if body not in BODIES:
            raise ValueError(f"body must be one of {BODIES}")
        self.body = VB.load(os.path.join(os.path.dirname(VB.__file__), body))
        self.m = m = mujoco.MjModel.from_xml_path(xml or robot_xml(body))
        self.d = mujoco.MjData(m)
        self.joints = list(self.body.joint_names)
        jid = [m.joint(n).id for n in self.joints]
        self.jq = np.array([m.jnt_qposadr[j] for j in jid])
        self.jv = np.array([m.jnt_dofadr[j] for j in jid])
        root = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
        self.rq, self.rv = int(m.jnt_qposadr[root]), int(m.jnt_dofadr[root])
        s = lambda n: int(m.sensor_adr[m.sensor(n).id])  # noqa: E731
        self.s_quat, self.s_gyro, self.s_acc = s("torso_quat"), s("torso_gyro"), s("accelerometer")
        self.imu = m.site("imu").id
        self.lo, self.hi = m.jnt_range[jid, 0].copy(), m.jnt_range[jid, 1].copy()
        self.dt = float(m.opt.timestep)
        self.sub = int(round(CONTROL_DT / self.dt))
        self.pd = self.body.pd(m, "", self.dt)
        R = self.body.decl["rest"]
        self.base_z = float(R["base_z_m"])
        self.rest = np.array([float((R.get("joints") or {}).get(j, 0.0)) for j in self.joints])
        self.reset()

    def reset(self, x=0.0, y=0.0, yaw=0.0, q=None, hold_s=HOLD_S):
        """Place the robot upright at (x, y, yaw) at the rest pose (or joints q) and the stand height, at rest; held
        hold_s seconds."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[self.rq:self.rq + 3] = [x, y, self.base_z]
        d.qpos[self.rq + 3:self.rq + 7] = _yaw_quat(yaw)
        d.qpos[self.jq] = self.rest if q is None else np.asarray(q, float)
        self.row = d.qpos[self.jq].copy()
        self.pd.reset(self.row)
        self.held_k = int(round(hold_s / CONTROL_DT))
        self.held_pose = d.qpos[self.rq:self.rq + 7].copy()
        self.k = 0
        mujoco.mj_forward(m, d)
        return self.state()

    def limit_row(self, row):
        """The match's row limiter: non-finite values keep the previous row, then the joint ranges."""
        t = np.asarray(row, float)
        t = np.where(np.isfinite(t), t, self.row)
        return np.clip(t, self.lo, self.hi)

    def step(self, row, n=1):
        """n control steps with the same row; returns the state after them."""
        m, d = self.m, self.d
        for _ in range(int(n)):
            self.row = self.limit_row(row)
            for _ in range(self.sub):
                self.pd.write(d, self.row)
                mujoco.mj_step(m, d)
                if self.k < self.held_k:
                    d.qpos[self.rq:self.rq + 7] = self.held_pose
                    d.qvel[self.rv:self.rv + 6] = 0.0
            self.k += 1
        return self.state()

    def fallen(self):
        w, x, y, _z = self.d.qpos[self.rq + 3:self.rq + 7]
        up = 1 - 2 * (x * x + y * y)
        return float(self.d.site_xpos[self.imu][2]) < FALL_FRAC * self.base_z or \
            math.degrees(math.acos(max(-1.0, min(1.0, up)))) > FALL_TILT_DEG

    def state(self):
        d = self.d
        q = d.qpos[self.rq + 3:self.rq + 7]
        w, x, y, z = q
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return dict(joint_pos=[float(v) for v in d.qpos[self.jq]], joint_vel=[float(v) for v in d.qvel[self.jv]],
                    trunk_quat=[float(v) for v in q], gyro=[float(v) for v in d.sensordata[self.s_gyro:self.s_gyro + 3]],
                    accelerometer=[float(v) for v in d.sensordata[self.s_acc:self.s_acc + 3]],
                    trunk_pos_z=float(d.qpos[self.rq + 2]), trunk_vel=[float(v) for v in d.qvel[self.rv:self.rv + 3]],
                    row=[float(v) for v in self.row], step=self.k,
                    held_s=round(max(0, self.held_k - self.k) * CONTROL_DT, 2),
                    pose=dict(x=float(d.qpos[self.rq]), y=float(d.qpos[self.rq + 1]), yaw=yaw),
                    trunk_height=float(d.site_xpos[self.imu][2]), fallen=self.fallen())


class _ParityReference:
    """RobotSim as the CPU reference of the GPU kit's parity test (bodies/gpu/parity.py, cpu="robot_sim:parity_reference")."""

    def __init__(self, model_path, chain):
        self.s = RobotSim(chain.body, xml=model_path)
        self.m, self.d = self.s.m, self.s.d

    def _st(self, st):
        return dict(joint_pos=st["joint_pos"], root_pos=[float(v) for v in self.d.qpos[self.s.rq:self.s.rq + 3]])

    def reset(self, q=None, hold_root_s=0.0, lift=0.0):
        st = self.s.reset(q=q, hold_s=hold_root_s)
        if lift:
            self.s.held_pose[2] += lift
            self.d.qpos[self.s.rq + 2] += lift
            mujoco.mj_forward(self.m, self.d)
            st = self.s.state()
        return self._st(st)

    def step(self, row):
        return self._st(self.s.step(row))


def parity_reference(model_path, chain):
    return _ParityReference(model_path, chain)
