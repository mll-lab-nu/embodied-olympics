"""One robot's world: a Unitree G1 with its racket (robot.py) in MuJoCo, in the robot's own frame (its half y < 0, it
faces +y). The match (match.py) runs one World per robot in lockstep and keeps the shuttle itself: the two robots never
touch each other (the net is between them), so each robot's physics is its own model and a swing can be previewed on
an exact copy of its robot alone.

From beach volleyball's world.py: the same control chain (10 ms control steps of SUB physics steps of robot.PHYSICS_DT,
sport.toml [timing] physics_dt_s = 2 ms: SUB = 5; the robot only through the library's arbiter with FALCON on the legs;
commands walk / plan / release / walk_plan with goal and k0, waiting.py; navigate.py walks to a goal), the same
preview / solo / ahead machinery for planning swings on a copy of the world. The racket's side of the contact law (contact.py): the velocity and the effective mass
of the racket at a point, and the impulse the shuttle gives back.
"""
from __future__ import annotations

import copy
import math
import sys
import threading
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from bodies.control.arbiter import Arbiter
import navigate as NV
import waiting

import robot as RB

DT = 0.01
SUB = RB.B.substeps                 # robot physics steps per control step (sport.toml [timing] physics_dt_s)
H = DT / SUB
WALK, ARMS = 3, 14
LEGS, WAIST, ARM = slice(0, 12), slice(12, 15), slice(15, 29)
WALKER = "falcon_legs"                           # FALCON on the legs only: the arms (and the waist) wholly the sport's
ARM_KP, ARM_KD = 150.0, 10.0                     # the arms' plan gains (the pilot's hit-accuracy study: kp 400 -> 150)
PRE = "r0_"
FACE = math.pi / 2                               # facing the net (+y)
ARBITER_STATE = ("owner", "plans", "q_a", "q_b", "qd_des", "ff", "wrist_ff", "kp", "kd", "bias_mask", "cmd", "cmd_req",
                 "kicker", "k_walk", "step_i", "ho", "settle", "last_plan_step")
POLICY_STATE = ("action", "history", "heading", "targets")
KINEMATICS = {"body": ("xpos", "xquat", "xmat", "xipos", "ximat", "subtree_com", "cinert", "cvel"),
              "geom": ("geom_xpos", "geom_xmat"), "site": ("site_xpos", "site_xmat"),
              "dof": ("cdof", "cdof_dot")}
_SOLO = threading.local()


def arm_plan(arms_now, rows, speed) -> dict:
    q = np.asarray(rows, float)
    qd = np.clip(np.diff(np.vstack([arms_now, q]), axis=0) / DT, -np.asarray(speed), np.asarray(speed))
    return {"type": "plan", "groups": ["arms"], "q": q, "qd": qd, "kp": ARM_KP, "kd": ARM_KD}


def scene_xml() -> str:
    root = ET.fromstring(f"""<mujoco model="badminton_g1_robot">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{H}" integrator="implicitfast"/>
  <default/>
  <asset/>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 0.1" rgba="0.3 0.5 0.35 1" contype="1" conaffinity="5"/>
  </worldbody>
</mujoco>""")
    RB.mount(root, PRE)
    drop_pairs(root, PRE)
    return ET.tostring(root, encoding="unicode")


SHOULDER_HULL = [("torso_link_sc0", f"{s}_shoulder_roll_link_sc0") for s in ("left", "right")]


def drop_pairs(root: ET.Element, pre: str) -> int:
    """The self-collision pairs this sport leaves out (D9): the torso's collision geom is the convex hull of the torso
    with the shoulder pitch housings, and the shoulder roll link's small cylinder sits 1.7 cm from it at rest and
    inside it at any inward roll (a right shoulder roll of +0.05 rad already penetrates: measured), although the real
    G1 adducts its shoulders to +1.59 rad. The upper arm, elbow, forearm, wrist and racket keep every pair."""
    drop = {frozenset((pre + a, pre + b)) for a, b in SHOULDER_HULL}
    n = 0
    for contact in root.findall("contact"):
        for pair in list(contact.findall("pair")):
            if frozenset((pair.get("geom1"), pair.get("geom2"))) in drop:
                contact.remove(pair)
                n += 1
    return n


_MODEL = {}


def model() -> mujoco.MjModel:
    if "m" not in _MODEL:
        _MODEL["m"] = mujoco.MjModel.from_xml_string(scene_xml())
    return _MODEL["m"]


class World:
    def __init__(self, spec):
        self.spec = spec
        self.model = m = model()
        self.data = mujoco.MjData(m)
        self.rig = RB.B.rig(m, PRE, hand=RB.HAND, walker=WALKER, rest=[0.0, 0.0] + list(RB.READY))
        self.arb = Arbiter(self.rig)
        self.arm_rest = self.arb.rest[ARM].copy()
        self.pelvis = [self.rig.base_body]
        self.torso = [m.body(f"{PRE}torso_link").id]
        self.site = m.site(f"{PRE}{RB.SITE}").id
        self.racket_body = int(m.site_bodyid[self.site])
        self.rows, self.goals, self.pending = [None], [None], [None]
        self.waiting = [waiting.Waiting()]
        self.refused, self.placed = [None], [0]
        self.k = 0
        self._jac = (np.zeros((3, m.nv)), np.zeros((3, m.nv)))
        self.G = self.arb.GROUPS
        self.robot_bodies = self.arb.robot_bodies

    @property
    def m(self):
        return self.model

    @property
    def d(self):
        return self.data

    def stance(self):
        """The stance on the floor: (the midpoint of the feet, the pelvis's yaw)."""
        d = self.data
        fl, fr = d.site_xpos[self.arb.foot_site["left"]], d.site_xpos[self.arb.foot_site["right"]]
        P = d.xmat[self.pelvis[0]].reshape(3, 3)
        return np.array([(fl[0] + fr[0]) / 2, (fl[1] + fr[1]) / 2, 0.0]), math.atan2(P[1, 0], P[0, 0])

    @staticmethod
    def ready_arms():
        """Both arms' ready targets (left, right: the arbiter's order): the library's rest for the left, RB.READY."""
        return list(RB.B.decl["rest"]["other_arm"]) + list(RB.READY)

    # ------------------------------------------------------------------ the robot
    def place(self, i, x, y, yaw, arms=None):
        rig, arb, d = self.rig, self.arb, self.data
        d.qvel[:] = 0.0
        rig.place(d, rig.rest, pos=(x, y, RB.STAND_Z), yaw=yaw)
        d.qpos[arb.qadr[ARM]] = self.arm_rest if arms is None else arms
        arb.reset(d)
        self.rows[0] = self.goals[0] = self.pending[0] = self.refused[0] = None
        self.waiting[0] = waiting.Waiting()
        self.placed[0] += 1
        mujoco.mj_forward(self.model, d)

    def robot_state(self, i=0) -> dict:
        d, arb = self.data, self.arb
        P, T = d.xmat[self.pelvis[0]].reshape(3, 3), d.xmat[self.torso[0]].reshape(3, 3)
        p, z = d.xpos[self.pelvis[0]], d.xpos[self.torso[0]][2]
        r = self.rig
        v = d.qvel[r.fvadr:r.fvadr + 6]
        return {"x": float(p[0]), "y": float(p[1]), "z": float(z), "yaw": math.atan2(P[1, 0], P[0, 0]),
                "pitch": -math.asin(max(-1.0, min(1.0, T[2, 0]))), "roll": math.atan2(T[2, 1], T[2, 2]),
                "vx": float(v[0]), "vy": float(v[1]), "wz": float(P[:, 2] @ v[3:6]),
                "joints": [float(x) for x in d.qpos[arb.qadr]], "joint_speeds": [float(x) for x in d.qvel[arb.vadr]],
                "arm_targets": [float(x) for x in arb.target()[ARM]],
                "arm_target_rates": [float(x) for x in arb.qd_des[ARM]],
                "walk": [float(x) for x in arb.cmd], "fallen": self.fallen(0)}

    def fallen(self, i=0) -> bool:
        return bool(self.data.xpos[self.pelvis[0]][2] < RB.FALL_Z)

    def ground_xy(self, i=0) -> np.ndarray:
        return self.data.xpos[self.pelvis[0]][:2].copy()

    def feet(self) -> np.ndarray:
        d, a = self.data, self.arb
        return np.array([d.site_xpos[a.foot_site[s]] for s in ("left", "right")])

    def racket(self):
        """(head centre, face normal, head centre velocity) now."""
        d = self.data
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_SITE, self.site, v, 0)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3)[:, 0].copy(), v[3:].copy()

    # ------------------------------------------------------------------ the racket's side of the contact
    def point_jacobian(self, point) -> np.ndarray:
        jp, jr = self._jac
        mujoco.mj_jac(self.model, self.data, jp, jr, np.asarray(point, float), self.racket_body)
        return jp

    def point_velocity(self, point) -> np.ndarray:
        """The racket's velocity at a world point fixed to it."""
        return self.point_jacobian(point) @ self.data.qvel

    def effective_mass(self, point, direction) -> float:
        """The robot's effective mass at a point of the racket along a direction: 1 / (u' J M^-1 J' u)."""
        u = np.asarray(direction, float)
        u = u / np.linalg.norm(u)
        j = (u @ self.point_jacobian(point)).reshape(1, -1)
        x = np.zeros_like(j)
        mujoco.mj_solveM(self.model, self.data, x, j)
        return float(1.0 / max(1e-12, float(j @ x.T)))

    def apply_impulse(self, point, impulse) -> None:
        """The shuttle's impulse on the racket (N s, world) at a point: qvel += M^-1 J' impulse."""
        f = (np.asarray(impulse, float) @ self.point_jacobian(point)).reshape(1, -1)
        x = np.zeros_like(f)
        mujoco.mj_solveM(self.model, self.data, x, f)
        self.data.qvel[:] += x[0]

    # ------------------------------------------------------------------ commands
    def command(self, i, cmd) -> str | None:
        return None if self.waiting[0].send(cmd, self.k) else self.take(0, cmd)

    def take(self, i, cmd) -> str | None:
        arb, d = self.arb, self.data
        if cmd["type"] == "walk":
            self.rows[0] = self.goals[0] = None
            return arb.walk(d, cmd["v"])
        if cmd["type"] == "release":
            return arb.release(d, cmd["group"])
        if cmd["type"] == "plan" and "k0" not in cmd:
            return arb.plan(d, cmd["groups"], cmd["q"], cmd.get("qd"), cmd.get("tau"), cmd.get("kp"), cmd.get("kd"))
        if "q" in cmd:
            self.pending[0] = (cmd.get("k0", self.k), cmd)
            if why := self.send_plan(0):
                return why
        if "goal" in cmd:
            x, y, speed = cmd["goal"]
            self.rows[0] = None
            self.goals[0] = NV.Navigator(self.spec["walking"], x, y, speed, cmd.get("face"), cmd.get("hold_face", False))
        elif "v" in cmd:
            v = np.asarray(cmd["v"], float)
            self.goals[0] = None
            self.rows[0] = (cmd.get("k0", self.k), v) if v.ndim == 2 else None
            if v.ndim == 1:
                arb.walk(d, v)
        return None

    def send_plan(self, i=0) -> str | None:
        k0, c = self.pending[0]
        j = self.k - k0
        if j >= len(c["q"]):
            self.pending[0] = None
            return None
        cut = {k: c[k][j:] for k in ("q", "qd", "tau") if c.get(k) is not None}
        why = self.arb.plan(self.data, c["groups"], cut["q"], cut.get("qd"), cut.get("tau"), c.get("kp"), c.get("kd"))
        if why is not None and why.startswith("one plan per"):
            return None
        self.pending[0], self.refused[0] = None, why
        return why

    def walk_ahead(self, i=0):
        if self.goals[0] is not None:
            return NV.rows(self.goals[0], self.robot_state(0), 300)
        if self.rows[0] is None:
            return None
        k0, w = self.rows[0]
        return [list(r) for r in w[self.k - k0:]] or None

    # ------------------------------------------------------------------ one control step
    def begin(self) -> None:
        """The control step's commands and the arbiter's step (before the SUB physics substeps)."""
        d, arb = self.data, self.arb
        for c in self.waiting[0].due(self.k):
            self.refused[0] = self.take(0, c)
        if self.pending[0] is not None:
            self.send_plan(0)
        if self.goals[0] is not None:
            arb.walk(d, self.goals[0].step(self.robot_state(0), []))
        if self.rows[0] is not None:
            k0, w = self.rows[0]
            j = self.k - k0
            arb.walk(d, w[j] if j < len(w) else np.zeros(WALK))
            if j >= len(w):
                self.rows[0] = None
        arb.begin_step(d)

    def substep(self, sub: int) -> None:
        self.arb.apply(self.data, sub)
        mujoco.mj_step(self.model, self.data)
        self.rig.selfcol.update(self.data)

    def end(self) -> None:
        self.k += 1

    def step(self) -> None:
        self.begin()
        for sub in range(1, SUB + 1):
            self.substep(sub)
        self.end()

    # ------------------------------------------------------------------ copies, previews, snapshots
    def copy(self) -> "World":
        memo = {id(m): m for m in list(sys.modules.values()) if m is not None}
        memo[id(self.model)] = self.model
        return copy.deepcopy(self, memo)

    def preview(self, i, cmd, steps: int, lead: int = 0, after: int = 0, fail=None, early: bool = False) -> dict:
        """The robot alone `steps` steps after cmd (sent `lead` steps from now): the trunk (torso position, rotation,
        horizontal velocity), the tool (racket centre, face normal, centre velocity) at that step, the strongest
        self-collision (10 ms mean force) to `after` steps later, the fastest joint, a fall. fail = (self force,
        speed share): once past the contact step and beyond either (or fallen), it stops (the caller rejects it
        anyway: the rest could only raise them); early: also before the contact step (the caller then gets no trunk
        or tool: only for a swing it drops when it fails)."""
        w = self.solo(0)
        for _ in range(lead):
            w.step()
        w.command(0, cmd)
        w.rig.selfcol.reset()
        fast = 0.0
        trunk = tool = None
        fell = False
        for k in range(steps + after):
            w.step()
            fast = max(fast, w.over_speed(0))
            fell = fell or w.fallen(0)
            if k == steps - 1:
                t, d = w.torso[0], w.data
                v = np.zeros(6)
                mujoco.mj_objectVelocity(w.model, d, mujoco.mjtObj.mjOBJ_BODY, t, v, 0)
                trunk = (d.xpos[t].copy(), d.xmat[t].reshape(3, 3).copy(), v[3:5].copy())
                tool = w.racket()
            if fail is not None and (early or k >= steps - 1) and (fell or fast > fail[1] or
                                                                  w.rig.selfcol.peak_force_10ms > fail[0]):
                break
        return {"trunk": trunk, "tool": tool, "self_force": w.rig.selfcol.peak_force_10ms, "over_speed": fast,
                "fallen": fell}

    def over_speed(self, i=0) -> float:
        a = self.arb
        return float(np.max(np.abs(self.data.qvel[a.vadr]) / a.speed))

    def ahead(self, i, steps: int) -> dict:
        w = self.solo(0)
        for _ in range(steps):
            w.step()
        return w.robot_state(0)

    def solo(self, i=0) -> "World":
        """This thread's scratch World set to this one's exact state (previews run on it)."""
        if not hasattr(_SOLO, "w"):
            _SOLO.w = World(self.spec)
        w = _SOLO.w
        w.restore(self.snapshot())
        return w

    def snapshot(self) -> dict:
        """Everything that moves the robot on, as plain data (picklable: a plan worker restores it on its own World):
        MjData's state and last poses, the arbiter's and the walking policy's memory, the commands under way or
        waiting."""
        d, a = self.data, self.arb
        return {"k": self.k, "time": d.time, "qpos": d.qpos.copy(), "qvel": d.qvel.copy(), "act": d.act.copy(),
                "qacc_warmstart": d.qacc_warmstart.copy(), "qfrc_bias": d.qfrc_bias.copy(),
                "kin": {n: getattr(d, n).copy() for names in KINEMATICS.values() for n in names},
                "arb": {k: copy.deepcopy(getattr(a, k)) for k in ARBITER_STATE}, "tau": a.act.tau.copy(),
                "policy": {k: copy.deepcopy(getattr(a.rig.policy, k)) for k in POLICY_STATE},
                "cmds": copy.deepcopy((self.rows, self.goals, self.pending, self.waiting, self.refused)),
                "placed": list(self.placed), "selfcol": self.rig.selfcol.state() if hasattr(self.rig.selfcol, "state")
                else None}

    def restore(self, snap) -> None:
        d, a = self.data, self.arb
        self.k, d.time = snap["k"], snap["time"]
        for n in ("qpos", "qvel", "act", "qacc_warmstart", "qfrc_bias"):
            getattr(d, n)[:] = snap[n]
        for n, v in snap["kin"].items():
            getattr(d, n)[:] = v
        for k, v in snap["arb"].items():
            setattr(a, k, copy.deepcopy(v))
        a.act.tau = snap["tau"].copy()
        for k, v in snap["policy"].items():
            setattr(a.rig.policy, k, copy.deepcopy(v))
        self.rows, self.goals, self.pending, self.waiting, self.refused = copy.deepcopy(snap["cmds"])
        self.placed = list(snap["placed"])

    def digest_parts(self) -> list:
        d = self.data
        return [d.qpos, d.qvel]
