"""The practice partner's model of its own body (practice_player/g1_kin.xml: the seat toolkit's robot-only G1 with the match's racket,
the meshes left out: the same kinematic tree, joints, inertias and racket site; written by practice_player/mkkin.py) and the
stroke it plays: a joints command for the waist and the right arm through a contact (position, face normal, racket
velocity at a given step), from rest at the backswing to rest after the follow-through, the targets offset by the
arm's own inverse dynamics (its base held still) so that the PD law tracks the plan. MuJoCo + numpy only.

Frames: everything here is in the partner's own frame (/spec frame: x right, y towards the opponent, z up), where its
robot's pelvis pose comes from the observation (pelvis.pos, imu.quat).
"""
from __future__ import annotations

import math
import os

import numpy as np

import mujoco as mj

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.01
WAIST = [12, 13, 14]
RARM = list(range(22, 29))
SW_FULL = WAIST + RARM                              # the stroke's joints (indices of the 29): the waist and the right arm
SW_YAW = [12] + RARM                                # ... the waist's roll and pitch kept (the walker's balance)
SW = SW_FULL
SWV = [12, 22, 23, 24, 25, 26]                      # the joints that carry the swing's speed (the wrist's pitch and yaw
                                                    # motors give 5 N m: they hold the racket's angle, not swing it)
FF = [12, 22, 23, 24, 25]                           # the joints whose targets carry the inverse dynamics' offset
UPPER = list(range(12, 29))                          # a 17-column joints command: waist and both arms
# the stroke's gains (the old caps' values, waist 500 / 15, arms 400 / 10; far below the stability bound since #417)
KP17 = np.array([500.0, 500.0, 500.0] + [200.0] * 4 + [100.0, 60.0, 60.0] + [400.0, 400.0, 400.0, 400.0, 150.0, 60.0, 60.0])
KD17 = np.array([15.0, 15.0, 15.0] + [5.0] * 4 + [2.0, 1.0, 1.0] + [10.0, 10.0, 10.0, 10.0, 3.0, 1.5, 1.5])
W_IK_J = {12: 0.8, 13: 2.5, 14: 2.5, 22: 1.0, 23: 1.0, 24: 1.0, 25: 1.0, 26: 1.5, 27: 3.0, 28: 3.0}   # the cost of
                                                    # moving each stroke joint (weak wrists)
W_V = np.array([0.5, 0.5, 1.5, 1.5, 1.0, 2.0])               # ... in the swing's speed (the waist's yaw and the
                                                             # shoulder's pitch carry it)
FF_MAX = 0.25                                                # rad: the largest feedforward offset of a target
SPEED_USE = 0.80                                    # of the joints' speed limits in a plan


class Body:
    def __init__(self, joints: list | None = None):
        self.m = mj.MjModel.from_xml_path(os.path.join(HERE, "g1_kin.xml"))
        self.d = mj.MjData(self.m)
        m = self.m
        names = joints or [mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
        self.qadr = np.array([m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)] for n in names])
        self.vadr = np.array([m.jnt_dofadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)] for n in names])
        jid = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n) for n in names]
        self.lo = np.array([m.jnt_range[j][0] for j in jid])
        self.hi = np.array([m.jnt_range[j][1] for j in jid])
        self.site = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, "hand_center")
        self.jp = np.zeros((3, m.nv))
        self.jr = np.zeros((3, m.nv))
        self.vlim = None                             # from /spec (interface speed limits) when given

    # ------------------------------------------------------------------ kinematics
    def set(self, pelvis, quat, q):
        d = self.d
        d.qpos[0:3] = pelvis
        d.qpos[3:7] = quat
        d.qpos[self.qadr] = q
        mj.mj_kinematics(self.m, d)
        mj.mj_comPos(self.m, d)

    def racket(self):
        """(strings' centre, face normal, shaft) at the pose last set."""
        R = self.d.site_xmat[self.site].reshape(3, 3)
        return self.d.site_xpos[self.site].copy(), R[:, 0].copy(), R[:, 2].copy()

    def jac(self, joints=None):
        mj.mj_jacSite(self.m, self.d, self.jp, self.jr, self.site)
        cols = self.vadr[SW if joints is None else joints]
        return self.jp[:, cols].copy(), self.jr[:, cols].copy()

    def ik(self, pelvis, quat, q0, c, n, iters=80, w_n=0.35, tol=0.01, q_nom=None, w_nom=0.08, sw=None):
        """Joint angles (29, only the stroke's joints moved) putting the strings' centre at c with the face normal n,
        pulled weakly towards q_nom (default q0); returns (q, position error m, normal error deg)."""
        SW = SW_FULL if sw is None else sw
        q = np.asarray(q0, float).copy()
        qn = np.asarray(q0 if q_nom is None else q_nom, float)[SW]
        Wi = 1.0 / np.array([W_IK_J[j] for j in SW])
        k = len(SW)
        for it in range(iters):
            self.set(pelvis, quat, q)
            p, nn, _ = self.racket()
            ep = c - p
            en = np.cross(nn, n)                      # the rotation that turns nn towards n (small angle)
            Jp, Jr = self.jac(SW)
            wn = w_nom if it < iters - 15 else 0.0    # the last iterations converge on the task alone
            J = np.vstack([Jp, w_n * Jr, wn * np.eye(k)])
            e = np.r_[ep, w_n * en, wn * (qn - q[SW])]
            if np.linalg.norm(ep) < tol * 0.2 and np.linalg.norm(en) < 0.01 and wn == 0.0:
                break
            JW = J * Wi
            dq = Wi * (J.T @ np.linalg.solve(JW @ J.T + 1e-3 * np.eye(len(e)), e))
            dq = np.clip(dq, -0.25, 0.25)
            q[SW] = np.clip(q[SW] + dq, self.lo[SW] + 0.02, self.hi[SW] - 0.02)
        self.set(pelvis, quat, q)
        p, nn, _ = self.racket()
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(nn @ n)))))
        return q, float(np.linalg.norm(c - p)), ang

    def joint_vel(self, pelvis, quat, q, v, w=None):
        """Velocities of the 29 joints (only SWV nonzero) giving the strings' centre the velocity v (and the racket
        the angular velocity w, default 0, weakly): weighted least norm."""
        self.set(pelvis, quat, q)
        Jp, Jr = self.jac(SWV)
        W = 1.0 / W_V
        if w is None:
            J, e = Jp, np.asarray(v, float)
        else:
            J, e = np.vstack([Jp, 0.15 * Jr]), np.r_[v, 0.15 * np.asarray(w, float)]
        JW = J * W
        out = np.zeros(29)
        out[SWV] = W * (J.T @ np.linalg.solve(JW @ J.T + 1e-4 * np.eye(len(e)), e))
        return out

    def effective_mass(self, pelvis, quat, q, n) -> float:
        """The whole robot's effective mass at the strings' centre along unit n (free base, as the world's impact)."""
        m, d = self.m, self.d
        self.set(pelvis, quat, q)
        mj.mj_crb(m, d)
        mj.mj_factorM(m, d)
        mj.mj_jacSite(m, d, self.jp, None, self.site)
        y = self.jp.T @ np.asarray(n, float)
        x = y.copy().reshape(1, -1)
        mj.mj_solveM(m, d, x, y.reshape(1, -1))
        return 1.0 / max(float(y @ x.ravel()), 1e-9)

    def inverse(self, pelvis, quat, Q, QD, QDD):
        """The stroke joints' torques (rows x 17 upper columns) of a planned motion with the pelvis held still."""
        m, d = self.m, self.d
        out = np.zeros((len(Q), 17))
        cols = self.vadr[UPPER]
        for i in range(len(Q)):
            d.qpos[0:3] = pelvis
            d.qpos[3:7] = quat
            d.qpos[self.qadr] = Q[i]
            d.qvel[:] = 0.0
            d.qvel[self.vadr] = QD[i]
            d.qacc[:] = 0.0
            d.qacc[self.vadr] = QDD[i]
            mj.mj_inverse(m, d)
            out[i] = d.qfrc_inverse[cols]
        return out


def hermite(q0, v0, q1, v1, T, t):
    s = np.clip(t / T, 0.0, 1.0)
    h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    d00, d10, d01, d11 = (6 * s ** 2 - 6 * s) / T, 3 * s ** 2 - 4 * s + 1, (-6 * s ** 2 + 6 * s) / T, 3 * s ** 2 - 2 * s
    return h00 * q0 + h10 * T * v0 + h01 * q1 + h11 * T * v1, d00 * q0 + d10 * v0 + d01 * q1 + d11 * v1


def min_jerk(a, b, s):
    s = np.clip(s, 0.0, 1.0)
    return a + (b - a) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)


LEG_KP = np.array([700.0, 700.0, 500.0, 900.0, 300.0, 300.0] * 2)   # the legs held during a stroke: the body's stand
LEG_KD = np.array([12.0, 12.0, 8.0, 15.0, 6.0, 6.0] * 2)            # gains (bodies/unitree_g1 body.toml handover)


def quat_yaw(quat, dyaw):
    """quat (w, x, y, z) turned by dyaw about the vertical (world) axis."""
    h = 0.5 * dyaw
    a = np.array([math.cos(h), 0.0, 0.0, math.sin(h)])
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = np.asarray(quat, float)
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def stroke(body: Body, pelvis, quat, q_now, target_now, c, n, v_r, n_c, t_swing=0.30, t_follow=0.25,
           q_contact=None, vlim=None, legs=False, lead=0):
    """A joints command (dict) whose rows start at the act's effect step: rest -> backswing (min-jerk, held), the
    swing (Hermite from rest at the backswing to the contact pose with the joint velocities giving v_r, contact at row
    n_c), the follow-through (to rest); the waist and right arm move, the left arm and the legs keep their targets (the
    legs stay with the walker: a 17-column command). Returns (cmd, info) or (None, why)."""
    vl = np.asarray(vlim if vlim is not None else np.full(29, 20.0), float)
    if q_contact is None:
        q_c, err, ang = body.ik(pelvis, quat, q_now, np.asarray(c, float), np.asarray(n, float))
        if err > 0.05 or ang > 12.0:
            return None, f"ik {err:.3f} m {ang:.1f} deg"
    else:
        q_c, err, ang = np.asarray(q_contact, float).copy(), 0.0, 0.0
    qd_c = body.joint_vel(pelvis, quat, q_c, np.asarray(v_r, float))
    n_s, n_f = int(round(t_swing / DT)), int(round(t_follow / DT))
    scale = 1.0
    lim = SPEED_USE * vl
    peak = float(np.max(np.abs(qd_c) / lim))
    if peak > 1.0:
        scale = 1.0 / peak
        qd_c = qd_c * scale
    q_b = q_c.copy()
    q_b = q_c - 0.5 * qd_c * t_swing                     # constant acceleration from rest to the contact
    q_f = q_c + 0.5 * qd_c * t_follow                    # constant deceleration to rest
    q_b[SW] = np.clip(q_b[SW], body.lo[SW] + 0.02, body.hi[SW] - 0.02)
    q_f[SW] = np.clip(q_f[SW], body.lo[SW] + 0.02, body.hi[SW] - 0.02)
    n_prep = n_c - n_s
    if n_prep < 15:
        return None, f"no time: contact in {n_c} steps"
    n_tot = n_c + n_f + 1
    if n_tot > 300:
        return None, "too long"
    start = np.asarray(target_now, float).copy()
    Q = np.zeros((n_tot, 29))
    QD = np.zeros((n_tot, 29))
    for i in range(n_tot):
        row = start.copy()
        vrow = np.zeros(29)
        if i < n_prep:
            s = (i + 1) / max(min(n_prep, 50), 1)
            row[SW] = min_jerk(start[SW], q_b[SW], s)
        elif i <= n_c:
            row[SW], vrow[SW] = hermite(q_b[SW], 0.0 * qd_c[SW], q_c[SW], qd_c[SW], t_swing, (i - n_prep) * DT)
        else:
            row[SW], vrow[SW] = hermite(q_c[SW], qd_c[SW], q_f[SW], 0.0 * qd_c[SW], t_follow, (i - n_c) * DT)
        Q[i], QD[i] = row, vrow
    QDD = np.gradient(QD, DT, axis=0)
    tau = body.inverse(pelvis, quat, Q, QD, QDD)
    off = np.zeros_like(tau)
    ff = [j - 12 for j in FF]
    off[:, ff] = np.clip(tau[:, ff] / KP17[ff], -FF_MAX, FF_MAX)   # the PD law's offset (feedforward via the target)
    T = Q[:, UPPER] + off
    if lead > 0:                                         # the targets lead the plan (the PD law's lag)
        T = np.vstack([T[lead:], np.repeat(T[-1:], lead, axis=0)])
    prev = np.asarray(target_now, float)[UPPER].copy()   # keep every row within the speed limits from the last target
    stepmax = 0.95 * vl[UPPER] * DT
    for i in range(len(T)):
        T[i] = prev + np.clip(T[i] - prev, -stepmax, stepmax)
        prev = T[i]
    dT = np.diff(np.vstack([np.asarray(target_now, float)[UPPER][None], Q[:, UPPER]]), axis=0)
    over = np.abs(dT) / (vl[UPPER] * DT)
    info = {"Q": Q, "q_c": q_c, "qd_c": qd_c, "scale": scale, "ik_err": err, "ik_ang": ang, "n_c": n_c,
            "speed_over": float(over.max()), "tau_max": np.abs(tau).max(0)}
    if legs:                                             # the legs held where they are, stiff (no walker in the stroke)
        L = np.repeat(np.asarray(q_now, float)[None, :12], len(T), axis=0)
        cmd = {"type": "joints", "q": np.round(np.hstack([L, T]), 5).tolist(),
               "qd": np.round(np.hstack([np.zeros((len(T), 12)), QD[:, UPPER]]), 4).tolist(),
               "kp": np.r_[LEG_KP, KP17].tolist(), "kd": np.r_[LEG_KD, KD17].tolist()}
    else:
        cmd = {"type": "joints", "q": np.round(T, 5).tolist(), "qd": np.round(QD[:, UPPER], 4).tolist(),
               "kp": KP17.tolist(), "kd": KD17.tolist()}
    return cmd, info
