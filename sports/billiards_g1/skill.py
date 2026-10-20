"""The platform's stroke skill (draft): whole-body postures by IK, then the stroke rows.
"""
from __future__ import annotations

import functools
import math
import os
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import stage as ST

BODY = ST.BODY
JOINTS = ST.JOINTS
LEGS, WAIST, ARMS = ST.GROUPS["legs"], ST.GROUPS["waist"], ST.GROUPS["arms"]
L_ARM, R_ARM = ARMS[:7], ARMS[7:]


class Infeasible(Exception):
    """plan() cannot make this stroke (the reason in its message)."""


# ---------------------------------------------------------------- the kinematic model
@functools.lru_cache(maxsize=2)
def kin_model(bridge: str):
    """The robot alone (floating base, the library's robot_only_xml) with the cue and the bridge as rigid parts of its
    hands (their mass and inertia; no contacts) and the sites the IK aims: cue_dome (the cue's frame: the dome centre,
    x along the cue) on the right hand, groove (the bridge's frame) on the left hand."""
    root = ET.fromstring(BODY.robot_only_xml(hand=None, fixed_base=False))
    bodies = {b.get("name"): b for b in root.iter("body")}
    xc, ia, it = ST.cue_inertia()
    p, q = ST.cue_hold(bridge)
    rh = bodies["right_wrist_yaw_link"]
    c = ET.SubElement(rh, "body", name="cue_part", pos=ST._fmt(p), quat=ST._fmt(q))
    ET.SubElement(c, "inertial", pos=f"{xc:.9g} 0 0", mass=str(ST.CUE_M), diaginertia=f"{ia:.9g} {it:.9g} {it:.9g}")
    ET.SubElement(c, "site", name="cue_dome", size="0.01")
    p, q = ST.bridge_hold(bridge)
    lh = bodies["left_wrist_yaw_link"]
    b = ET.SubElement(lh, "body", name="bridge_part", pos=ST._fmt(p), quat=ST._fmt(q))
    ET.SubElement(b, "inertial", pos="0 0 0", mass=str(ST.BRIDGE_M[bridge]), diaginertia="1e-5 1e-5 1e-5")
    ET.SubElement(b, "site", name="groove", size="0.01")
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return m


class Kin:
    """Forward and inverse kinematics on kin_model(bridge): the base free, 29 joints in the arbiter's order."""

    def __init__(self, bridge: str):
        self.m = m = kin_model(bridge)
        self.d = mujoco.MjData(m)
        jid = [m.joint(j).id for j in JOINTS]
        self.qadr = np.array([m.jnt_qposadr[i] for i in jid])
        self.vadr = np.array([m.jnt_dofadr[i] for i in jid])
        self.lo, self.hi = m.jnt_range[jid, 0].copy(), m.jnt_range[jid, 1].copy()
        self.base = m.body("pelvis").id
        self.site = {n: m.site(n).id for n in ("left_foot", "right_foot", "cue_dome", "groove")}

    def set(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def pose(self, site):
        i = self.site[site]
        return self.d.site_xpos[i].copy(), self.d.site_xmat[i].reshape(3, 3).copy()

    def com(self):
        return self.d.subtree_com[self.base].copy()

    def _rows(self, tasks):
        """(J, e) of a list of tasks (site, pos or None, R or None, rot_axes, weight) at the current state."""
        m, d = self.m, self.d
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        J, e = [], []
        for site, pos, Rt, axes, w in tasks:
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
                e.append(w * sum(np.cross(Rc[:, k], np.asarray(Rt)[:, k]) for k in axes))
        return np.vstack(J), np.concatenate(e)

    def solve(self, qpos0, levels, q_nom, iters=60, margin=0.03, lam=1e-4, step=0.15, k_nom=0.3, frozen=(),
              lo=None, hi=None):
        """Whole-body IK, a task hierarchy solved by damped least squares: each level of `levels` (lists of tasks:
        (site | "com", pos (CoM: its floor point), R, rot_axes, weight); rot_axes: the target frame's axes to align)
        in the null space of the ones before, then the joints pulled towards q_nom. frozen: joint indices, "base"
        (all six), "base_rot" (its rotation), "base_yaw_roll" (all but its pitch about its own y). Joints stay in
        [lo + margin, hi - margin] (default the model's ranges): a joint at a bound that the step would push past it
        is held (an active set). Returns (qpos, the residual of each level)."""
        m = self.m
        nv = m.nv
        qpos = np.array(qpos0, float)
        lo = (self.lo if lo is None else np.asarray(lo, float)) + margin
        hi = (self.hi if hi is None else np.asarray(hi, float)) - margin
        free0 = np.ones(nv, bool)
        for j in frozen:
            k = {"base": range(6), "base_rot": range(3, 6), "base_yaw_roll": (3, 5)}.get(j, [self.vadr[j]]) \
                if isinstance(j, str) else [self.vadr[j]]
            free0[list(k)] = False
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
            qpos[self.qadr] = np.clip(qpos[self.qadr], lo, hi)
        self.set(qpos)
        return qpos, [float(np.linalg.norm(self._rows(t)[1])) for t in levels]

    def _step(self, levels, q, q_nom, free, lam, k_nom):
        nv = self.m.nv
        S = np.diag(free.astype(float))
        dv = np.zeros(nv)
        N = S
        for tasks in levels:
            J, e = self._rows(tasks)
            Jn = J @ N
            Jp = Jn.T @ np.linalg.inv(Jn @ Jn.T + lam * np.eye(len(e)))
            dv = dv + N @ (Jp @ (e - J @ dv))
            N = N @ (np.eye(nv) - Jp @ Jn)
        post = np.zeros(nv)
        post[self.vadr] = k_nom * (np.asarray(q_nom) - q)
        return dv + N @ post


# ---------------------------------------------------------------- draft stroke pieces (step 0)
def shot_frame(ball, phi_deg, theta_deg, a=0.0, b=0.0):
    """(c, u, right, up): the dome centre at contact and the cue's axes for a stroke at the ball (x, y)."""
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


def ready_kin(K: Kin, bridge: str, stance) -> np.ndarray:
    """The kin model's qpos of the robot standing ready at stance (the stage's settled CARRY, moved there)."""
    W = ST.world(bridge)
    W.place(stance, {})
    q = np.zeros(K.m.nq)
    q[0:7] = W.d.qpos[W.root:W.root + 7]
    q[K.qadr] = W.d.qpos[W.arb.qadr]
    return q


def arm_path(K: Kin, q0, c, u, xis, iters=40):
    """The right arm's joints with the dome at c - xi u (axis u), for each xi (solved in order, each from the last)."""
    Ru = ST._rot_from_x(u)
    fro = ["base"] + [i for i in range(29) if i not in R_ARM]
    q = np.array(q0, float)
    out, res = [], []
    for xi in xis:
        q, r = K.solve(q, [[("cue_dome", c - xi * u, Ru, (0,), 1.0)]], q[K.qadr], iters=iters, k_nom=0.0,
                       frozen=fro, step=0.3)
        out.append(q[K.qadr].copy())
        res.append(r[0])
    return np.array(out), np.array(res)


def feedforward(K: Kin, qpos_base, Q, QD, QDD):
    """Joint torques (rows x 29) that make the joints follow Q, QD, QDD with the base still and the feet carrying
    the base's wrench (min-norm split between the two feet): MuJoCo's inverse dynamics on the kin model."""
    m, d = K.m, K.d
    nv = m.nv
    fs = [K.site["left_foot"], K.site["right_foot"]]
    jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
    out = np.zeros((len(Q), 29))
    for i in range(len(Q)):
        d.qpos[:7] = qpos_base[:7]
        d.qpos[K.qadr] = Q[i]
        d.qvel[:] = 0.0
        d.qvel[K.vadr] = QD[i]
        d.qacc[:] = 0.0
        d.qacc[K.vadr] = QDD[i]
        mujoco.mj_inverse(m, d)
        tau = d.qfrc_inverse.copy()
        Js = []
        for s in fs:
            mujoco.mj_jacSite(m, d, jp, jr, s)
            Js.append(np.vstack([jp, jr]))
        A = np.hstack([J[:, :6].T for J in Js])                    # base rows: 6 x 12
        F = np.linalg.lstsq(A, tau[:6], rcond=None)[0]
        tj = tau[K.vadr] - sum(Js[k][:, K.vadr].T @ F[6 * k:6 * k + 6] for k in range(2))
        out[i] = tj
    return out
