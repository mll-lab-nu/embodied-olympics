"""kit.bodies: the robots, built from joints with speed and force limits, and the joint servo that drives them.

A robot is MJCF (bodies + actuators) plus its joint table. The players' low level is a sequence of joint targets at
RATE_HZ, within each joint's range, speed and acceleration limits; the servo (the same in every mode: layer 5 of the
control chain) follows the straight line between targets with a stiff PD law on position and velocity:
    force = kp (q_ref - q) + kd (dq_ref - dq),  |force| <= force_max
implemented as a MuJoCo `general` actuator (ctrl = q_ref + kd / kp dq_ref), so the damping is integrated implicitly.
A joint with `emf` is an electric motor instead: its speed limit is physical, not checked. The joint carries the
motor's back-EMF as damping force / vmax, so the torque left at speed w is force (1 - w / vmax), zero at the free speed
vmax; the force limit binds and a fast swing has to be built up joint by joint (the targets are checked against the
range only).
The joint elements come from the joint table (Joint.xml), so the MJCF and the table never disagree; angles in radians
(the world needs <compiler angle="radian"/>).

The robot of the G1 sports (the throwing events, beach volleyball, field hockey) is kit.g1's Unitree G1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

RATE_HZ = 100


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str                         # hinge (rad) | slide (m)
    axis: str                         # in its body's frame
    lo: float | None                  # range; None = unbounded (a turntable)
    hi: float | None
    vmax: float                       # rad/s or m/s
    amax: float                       # rad/s^2 or m/s^2
    force: float                      # N m or N
    kp: float
    kd: float
    armature: float
    drive: str = "position"           # position: the servo follows targets; motor: a force the sport sets each step
    emf: bool = False                 # an electric motor: vmax is its free speed (back-EMF damping), amax unused

    @property
    def damping(self) -> float:
        """The back-EMF damping of an `emf` joint (N m s/rad), else 0."""
        return self.force / self.vmax if self.emf else 0.0

    def xml(self) -> str:
        lim = "" if self.lo is None else f' range="{self.lo:g} {self.hi:g}"'
        damp = f' damping="{self.damping:g}"' if self.emf else ""
        return (f'<joint name="{self.name}" type="{self.kind}" axis="{self.axis}"{lim} armature="{self.armature:g}"'
                f'{damp}/>')

    def spec(self) -> dict:
        unit = "rad" if self.kind == "hinge" else "m"
        out = {"name": self.name, "unit": unit, "range": None if self.lo is None else [self.lo, self.hi]}
        if self.emf:
            return {**out, "max_torque": self.force, "free_speed": self.vmax}
        return {**out, "max_speed": self.vmax, "max_acceleration": self.amax}


@dataclass(frozen=True)
class Robot:
    name: str
    bodies: str                       # MJCF for <worldbody>
    joints: tuple[Joint, ...]
    hand: str                         # the body that holds the implement
    grip_pos: tuple                   # the implement's frame in the hand's frame
    grip_quat: tuple
    home: tuple                       # joint positions at rest
    feet: tuple = ()                  # the geoms that stand on the ground (any other part touching it is a fall)
    defaults: str = ""                # MJCF for <default>, <asset> and <contact> (a robot from a model file)
    assets: str = ""
    contact: str = ""
    geometry: dict = field(default_factory=dict)   # the lengths a planner needs (also in /spec)

    def actuators(self) -> str:
        return "".join(f'<general name="{j.name}" joint="{j.name}" gaintype="fixed" gainprm="{j.kp:g}" '
                       f'biastype="affine" biasprm="0 {-j.kp:g} {-j.kd:g}" forcelimited="true" '
                       f'forcerange="{-j.force:g} {j.force:g}"/>' if j.drive == "position" else
                       f'<motor name="{j.name}" joint="{j.name}" ctrllimited="true" ctrlrange="{-j.force:g} {j.force:g}"/>'
                       for j in self.joints)

    def spec(self) -> dict:
        return {"robot": self.name, "joints": [j.spec() for j in self.joints], "home": list(self.home),
                "control_rate_hz": RATE_HZ, "geometry": self.geometry}


class Servo:
    """Drives the robot's actuators along a target sequence (one row per 1 / RATE_HZ s, starting from home), with the
    joints' own gains until set_gains."""

    def __init__(self, model, robot: Robot):
        self.robot = robot
        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j.name) for j in robot.joints]
        self.qadr = np.array([model.jnt_qposadr[i] for i in ids])
        self.act = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, j.name) for j in robot.joints])
        self.damping = np.array([j.damping for j in robot.joints])
        self.defaults = (np.array([j.kp for j in robot.joints]), np.array([j.kd for j in robot.joints]))
        self.lead = self.lead_of(*self.defaults)

    def lead_of(self, kp, kd) -> np.ndarray:
        """How far ahead in time the servo's target runs (its damping and the motor's back-EMF over its stiffness), so
        that the joint follows the reference line; 0 for a joint without stiffness."""
        return np.divide(kd + self.damping, kp, out=np.zeros(len(kp)), where=kp > 0)

    def set_gains(self, model, kp, kd) -> None:
        """Each joint's stiffness kp and damping kd from now on (as a low-level motor command sets them)."""
        kp, kd = np.asarray(kp, float), np.asarray(kd, float)
        model.actuator_gainprm[self.act, 0] = kp
        model.actuator_biasprm[self.act, 1] = -kp
        model.actuator_biasprm[self.act, 2] = -kd
        self.lead = self.lead_of(kp, kd)

    def home(self, data) -> None:
        data.qpos[self.qadr] = self.robot.home
        data.ctrl[self.act] = self.robot.home

    def follow(self, data, targets: np.ndarray, t: float) -> None:
        """Set the servo for time t (s) along `targets` (N x joints; row k is the target at (k + 1) / RATE_HZ)."""
        q, dq = reference(np.asarray(self.robot.home), targets, t)
        data.ctrl[self.act] = q + self.lead * dq


def reference(home: np.ndarray, targets: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    """The straight line between targets at time t: (q_ref, dq_ref); before the first target the line starts at home,
    after the last it holds still."""
    s = t * RATE_HZ
    k = int(math.floor(s))
    if k >= len(targets):
        return targets[-1], np.zeros(len(home))
    a = home if k == 0 else targets[k - 1]
    b = targets[k]
    return a + (s - k) * (b - a), (b - a) * RATE_HZ


def check_targets(robot: Robot, targets, start=None) -> str | None:
    """Why a target sequence cannot be followed from `start` (default home, at rest), or None: a joint out of its
    range, faster than its speed limit, or changing speed faster than its acceleration limit (the servo follows any
    sequence within these limits closely; its force limit never binds then). An `emf` joint: its range only."""
    q = np.asarray(targets, float)
    if q.ndim != 2 or q.shape[1] != len(robot.joints) or not np.isfinite(q).all():
        return f"targets must be rows of {len(robot.joints)} finite numbers"
    v = np.diff(np.vstack([robot.home if start is None else start, q]), axis=0) * RATE_HZ
    a = np.abs(np.diff(np.vstack([np.zeros(len(robot.joints)), v]), axis=0)) * RATE_HZ
    for i, j in enumerate(robot.joints):
        if j.lo is not None and (q[:, i].min() < j.lo - 1e-9 or q[:, i].max() > j.hi + 1e-9):
            return f"joint {j.name} leaves its range [{j.lo}, {j.hi}]"
        if j.emf:
            continue
        if np.abs(v[:, i]).max() > j.vmax * (1 + 1e-6):
            return f"joint {j.name}: {np.abs(v[:, i]).max():.4g} per second > its speed limit {j.vmax}"
        if a[:, i].max() > j.amax * (1 + 1e-6):
            return f"joint {j.name}: {a[:, i].max():.4g} per second^2 > its acceleration limit {j.amax}"
    return None
