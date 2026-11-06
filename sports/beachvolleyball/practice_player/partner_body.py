"""The practice partner's body model (practice_player/partner.py): its own kinematics of a G1's arms from /spec robot arm_chain, its
own inverse kinematics, and the joint rows of its strokes and tosses. numpy only.

  trunk      the trunk's frame (torso_link) from the observation: the pelvis's (x, y) and yaw, the waist's yaw joint,
             the trunk's height, roll and pitch; the head camera rides on it (/spec head_camera)
  Arm        forward kinematics of one arm (the palm's centre and face normal, the joints' axes and origins) and a
             damped least-squares IK of the palm's centre and normal
  swing      the rows of a swing: from a windup posture each joint along a minimum-jerk curve of its own duration and
             delay (or speeding up to a share of its speed limit), the rate fed forward
  toss       the server's arm (its left: the ball rests on the left palm): the palm, the ball on it, up and braking
             harder than gravity (the ball leaves it)
"""
from __future__ import annotations

import math

import numpy as np

DT = 0.01                                       # control step (s)
TORSO_BACK = 0.004                              # m: the trunk's origin behind the pelvis's (the waist joints)
WAIST_YAW = 12                                  # /spec robot joints: the waist's yaw
MARGIN = 0.03                                   # rad: the IK keeps this far inside each joint's range


def rot(axis, a):
    """The rotation by angle a about a unit axis."""
    x, y, z = axis
    c, s, C = math.cos(a), math.sin(a), 1.0 - math.cos(a)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def quat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def trunk(rob: dict):
    """(position, rotation) of robot rob's trunk (torso_link) in the world, from its observation."""
    yaw = float(rob["yaw"]) + float(rob["joints"][WAIST_YAW])
    R = rot((0, 0, 1), yaw) @ rot((0, 1, 0), float(rob["pitch"])) @ rot((1, 0, 0), float(rob["roll"]))
    c, s = math.cos(float(rob["yaw"])), math.sin(float(rob["yaw"]))
    p = np.array([float(rob["x"]) - TORSO_BACK * c, float(rob["y"]) - TORSO_BACK * s, float(rob["z"])])
    return p, R


class Arm:
    def __init__(self, chain: dict, side: str):
        self.side = side
        self.pos = [np.asarray(L["pos"], float) for L in chain["links"]]
        self.R0 = [quat(L["quat"]) for L in chain["links"]]
        self.axis = [np.asarray(L["axis"], float) for L in chain["links"]]
        rng = np.array([L["range"] for L in chain["links"]], float)
        self.lo, self.hi = rng[:, 0] + MARGIN, rng[:, 1] - MARGIN
        self.palm = np.asarray(chain["palm_pos"], float)

    def fk(self, q, tp, tR):
        """(palm centre, palm normal (+y face), joint origins (7, 3), joint axes (7, 3), elbow, wrist) in the world
        for joint angles q (7) and the trunk's frame (tp, tR)."""
        p, R = np.asarray(tp, float), np.asarray(tR, float)
        org, axs = np.zeros((7, 3)), np.zeros((7, 3))
        for i in range(7):
            p = p + R @ self.pos[i]
            R = R @ self.R0[i]
            org[i], axs[i] = p, R @ self.axis[i]
            R = R @ rot(self.axis[i], float(q[i]))
        return p + R @ self.palm, R[:, 1].copy(), org, axs, org[3], org[4]

    def ik(self, p, n, q0, tp, tR, yaw=None, pref=None, iters=60, tol=(0.004, 0.02)):
        """Joint angles that put the palm's centre at p with its normal along n (the +y face), from q0; yaw: the
        wrist's yaw held at this angle (else free); pref: a posture the redundancy drifts towards. (q, position
        error m, normal error rad)."""
        q = np.clip(np.asarray(q0, float).copy(), self.lo, self.hi)
        if yaw is not None:
            q[6] = yaw
        p, n = np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)
        free = np.ones(7, bool)
        if yaw is not None:
            free[6] = False
        W = np.array([1.0, 1.0, 1.0, 0.35, 0.35, 0.35])
        ep = en = 9.0
        for _ in range(iters):
            c, m, org, axs, _, _ = self.fk(q, tp, tR)
            e = np.r_[p - c, n - m]
            ep, en = float(np.linalg.norm(e[:3])), float(math.acos(max(-1.0, min(1.0, float(m @ n)))))
            if ep < tol[0] and en < tol[1]:
                break
            J = np.zeros((6, 7))
            for i in range(7):
                if free[i]:
                    J[:3, i] = np.cross(axs[i], c - org[i])
                    J[3:, i] = np.cross(axs[i], m)
            Jw, ew = J * W[:, None], e * W
            A = Jw @ Jw.T + 0.002 * np.eye(6)
            dq = Jw.T @ np.linalg.solve(A, ew)
            if pref is not None:
                Jp = Jw.T @ np.linalg.solve(A, Jw)
                dq += (np.eye(7) - Jp) @ (0.1 * (np.asarray(pref, float) - q) * free)
            q = np.clip(q + np.clip(dq, -0.4, 0.4), self.lo, self.hi)
            if yaw is not None:
                q[6] = yaw
        return q, ep, en


def hermite(q0, v0, q1, v1, T, n):
    """n rows (one per control step) of the cubic from (q0, v0) to (q1, v1) over T s, the first row one step on."""
    t = (np.arange(1, n + 1) * DT / T)[:, None]
    h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    q = h00 * q0 + h10 * T * v0 + h01 * q1 + h11 * T * v1
    d00, d10, d01, d11 = 6 * t ** 2 - 6 * t, 3 * t ** 2 - 4 * t + 1, -6 * t ** 2 + 6 * t, 3 * t ** 2 - 2 * t
    qd = (d00 * q0 + d10 * T * v0 + d01 * q1 + d11 * T * v1) / T
    return q, qd


MIRROR = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0])            # right-arm angles -> the left arm's mirror image


def minjerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4


def swing_rows(q_w, q_e, T, delay, n, share=None, vmax=None):
    """n rows of a swing from the windup q_w: each joint i towards q_e[i] from delay[i] s after the swing's start,
    along a minimum-jerk curve of T[i] s (T[i] = 0: it holds); or, given share[i] > 0, speeding up smoothly over T[i]
    s to share[i] of its speed limit vmax[i] and on at that speed until q_e[i] (a fast swing). (Q, QD)."""
    t = (np.arange(1, n + 1) * DT)[:, None]
    T, delay = np.asarray(T, float), np.asarray(delay, float)
    q_w, dq = np.asarray(q_w, float), np.asarray(q_e, float) - np.asarray(q_w, float)
    moves = T > 0
    s_, ds = minjerk((t - delay) / np.where(moves, T, 1.0))
    Q = q_w + np.where(moves, dq * s_, 0.0)
    QD = np.where(moves, dq * ds / np.where(moves, T, 1.0), 0.0)
    if share is not None:
        fast = (np.asarray(share, float) > 0) & moves
        w = np.asarray(share, float) * np.asarray(vmax, float) * np.sign(dq)
        u = np.clip((t - delay) / np.where(moves, T, 1.0), 0.0, None)
        ramp, _ = minjerk(u)                                     # the speed's share of w
        area = np.where(u < 1, (2.5 * u ** 4 - 3 * u ** 5 + u ** 6), 0.5 + (u - 1)) * T   # its integral (s)
        q = q_w + w * area
        done = np.abs(q - q_w) >= np.abs(dq)
        qf, vf = np.where(done, q_w + dq, q), np.where(done, 0.0, w * ramp)
        Q, QD = np.where(fast, qf, Q), np.where(fast, vf, QD)
    return Q, QD


def toss_rows(arm: Arm, q_now, tp, tR, height: float, accel: float = 25.0, brake: float = 30.0, settle: int = 25,
              lean=(0.0, 0.0)):
    """The server's toss: the palm under the ball up (its face kept; leaning lean = (dx, dy) per metre up) at
    `accel`, then braked at `brake` (harder than gravity: the ball lifts off with the palm's speed and rises about
    `height`), then held. (Q, QD, the step the braking starts at)."""
    c, m, *_ = arm.fk(q_now, tp, tR)
    up = m if m[2] > 0 else -m
    v = math.sqrt(2 * 9.81 * height)
    n1, n2 = int(math.ceil(v / accel / DT)), int(math.ceil(v / brake / DT))
    a1, a2 = v / (n1 * DT), v / (n2 * DT)
    z, vz, Z, VZ = 0.0, 0.0, [], []
    for k in range(n1 + n2 + settle):
        a = a1 if k < n1 else (-a2 if k < n1 + n2 else 0.0)
        vz = max(0.0, vz + a * DT) if k >= n1 else vz + a * DT
        z += vz * DT
        Z.append(z)
        VZ.append(vz)
    Q, q = [], np.asarray(q_now, float)
    for z in Z:
        q, _, _ = arm.ik(c + np.array([lean[0] * z, lean[1] * z, z]), up * np.sign(m @ up), q, tp, tR, iters=20)
        Q.append(q)
    Q = np.array(Q)
    return Q, np.gradient(Q, DT, axis=0), n1

