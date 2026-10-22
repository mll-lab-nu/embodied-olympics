"""The practice partner's body model (npc/partner.py): its own kinematics of a G1's arms from /spec robot arm_chain, its
own inverse kinematics, and the joint rows of its strokes and tosses. numpy only.

  trunk      the trunk's frame (torso_link) from the observation: the pelvis's (x, y) and yaw, the waist's yaw joint,
             the trunk's height, roll and pitch; the head camera rides on it (/spec head_camera)
  Arm        forward kinematics of one arm (the palm's centre and face normal, the joints' axes and origins) and a
             damped least-squares IK of the palm's centre and normal with the wrist's yaw held where it is asked
  stroke     the rows of one arm's stroke: the palm along a straight line through the contact point at the contact
             speed (IK along it), joined to where the arm is by a cubic in joint space and braked after it
  toss       the server's right arm: the palm, the ball on it, up and braking harder than gravity (the ball leaves it)
"""
from __future__ import annotations

import math

import numpy as np

DT = 0.01                                       # control step (s)
TORSO_BACK = 0.004                              # m: the trunk's origin behind the pelvis's (the waist joints)
WAIST_YAW = 12                                  # /spec robot joints: the waist's yaw
ARMS = slice(15, 29)                            # /spec robot joints: left arm 15-21, right arm 22-28
SIDES = {"left": slice(0, 7), "right": slice(7, 14)}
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


def standing_trunk(x, y, yaw, height):
    """The trunk's frame of a robot standing upright at (x, y) facing yaw (the waist straight)."""
    return np.array([x - TORSO_BACK * math.cos(yaw), y - TORSO_BACK * math.sin(yaw), height]), rot((0, 0, 1), yaw)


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


def keep_clear(arm: Arm, q, tp, tR, boxes, margin=0.03) -> bool:
    """Whether the arm's elbow, wrist and palm centre (and the forearm's middle) are outside the trunk's keep-out
    boxes (/spec robot keep_out, the trunk's frame) by margin."""
    c, _, org, _, elbow, wrist = arm.fk(q, tp, tR)
    for x in (elbow, 0.5 * (elbow + wrist), wrist, c):
        loc = tR.T @ (x - tp)
        for b in boxes:
            if np.all(loc > b[:, 0] - margin) and np.all(loc < b[:, 1] + margin):
                return False
    return True


SEEDS = ([0.0, -0.3, 0.0, 0.5, 0.0, 0.0, 0.0], [-1.0, -0.3, 0.5, 0.2, 0.0, 0.0, 0.0], [-1.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
         [0.5, -0.5, -0.5, 1.0, 0.0, 0.0, 0.0], [-0.6, -0.6, 0.0, 1.2, 1.2, 0.0, 0.0], [-0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
MIRROR = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0])            # right-arm angles -> the left arm's mirror image
SPEED_SHARE = 0.55                                                     # of a joint's speed limit at most in a stroke
EFFORT = np.array([1.0, 1.0, 1.0, 1.0, 4.0, 6.0, 6.0])                 # a stroke's joint speeds: the wrists' cost more


def contact(arm: Arm, p, n, face: int, heel: bool, seeds, tp, tR, boxes):
    """The arm's angles with the palm's centre at p and its face (+y: face 1, -y: -1) along n; heel: the wrist's yaw
    on the stop the ball's push meets (the forearm takes the impulse), else free. None if out of reach or into the
    body."""
    yaw = (arm.lo[6] - MARGIN if face > 0 else arm.hi[6] + MARGIN) if heel else None
    for seed in seeds:
        q, ep, en = arm.ik(p, face * np.asarray(n, float), seed, tp, tR, yaw=yaw, pref=seed)
        if ep < 0.008 and en < 0.04 and (not boxes or keep_clear(arm, q, tp, tR, boxes)):
            return q
    return None


def velocity(arm: Arm, q, tp, tR, v, heel: bool, limit):
    """The least-effort joint speeds (EFFORT-weighted) that move the palm's centre at v keeping its normal (the yaw
    still when heel); scaled down to SPEED_SHARE of the joints' limits. (qd, the share of v it reaches)."""
    c, m, org, axs, _, _ = arm.fk(q, tp, tR)
    k = 6 if heel else 7
    J = np.zeros((6, 7))
    for i in range(k):
        J[:3, i] = np.cross(axs[i], c - org[i])
        J[3:, i] = 0.3 * np.cross(axs[i], m)
    Wi = np.diag(1.0 / EFFORT)
    qd = Wi @ J.T @ np.linalg.solve(J @ Wi @ J.T + 1e-5 * np.eye(6), np.r_[v, np.zeros(3)])
    f = min(1.0, float(np.min(SPEED_SHARE * np.asarray(limit) / np.maximum(np.abs(qd), 1e-9))))
    return qd * f, f


def strike_rows(arm: Arm, q_from, n_in: int, q_c, qd_c, cruise: int = 4, follow: int = 3, brake: int = 12):
    """Rows (one per step from the next) of a stroke: from q_from at rest by a cubic over n_in steps to the cruise's
    start, the joints at constant speed qd_c through q_c (the contact, `cruise` steps after the cubic's end), braked to
    rest over `brake` steps after `follow` more. (Q, QD, the contact row's index)."""
    j = np.arange(-cruise, follow + 1)[:, None]
    path, qd_path = q_c + j * DT * qd_c, np.tile(qd_c, (len(j), 1))
    Qa, Va = hermite(np.asarray(q_from, float), np.zeros(7), path[0], qd_c, n_in * DT, n_in)
    Qb, Vb = hermite(path[-1], qd_c, path[-1] + qd_c * brake * DT / 2, np.zeros(7), brake * DT, brake)
    Q = np.clip(np.vstack([Qa[:-1], path, Qb]), arm.lo - MARGIN, arm.hi + MARGIN)
    return Q, np.vstack([Va[:-1], qd_path, Vb]), n_in - 1 + cruise


def ready_pose(arm: Arm, q_c, qd_c, n_in: int, cruise: int = 4):
    """Where a stroke starts from rest to ramp up evenly to qd_c over n_in steps (within the joints' ranges)."""
    return np.clip(q_c - qd_c * (cruise + n_in / 2) * DT, arm.lo, arm.hi)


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


def toss_rows(arm: Arm, q_now, tp, tR, height: float, accel: float = 25.0, brake: float = 30.0, settle: int = 25):
    """The server's toss: the palm under the ball straight up (its face kept) at `accel`, then braked at `brake`
    (harder than gravity: the ball lifts off with the palm's speed and rises about `height`), then held. (Q, QD, the
    step the braking starts at)."""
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
        q, _, _ = arm.ik(c + np.array([0.0, 0.0, z]), up * np.sign(m @ up), q, tp, tR, iters=20)
        Q.append(q)
    Q = np.array(Q)
    return Q, np.gradient(Q, DT, axis=0), n1


STRAIGHT = 1.45                                 # rad: the elbow nearly straight in a block (the G1's elbow: 0 = a right
                                                # angle, about 1.6 = straight)
BLOCK_REACH = 0.42                              # m: from the shoulder to the palm's face along a block's arm


def yaw_stop(arm: Arm, face: int = 1) -> float:
    """The wrist's yaw on the stop a ball's push on the face (+y: 1, -y: -1) meets."""
    return arm.lo[6] - MARGIN if face > 0 else arm.hi[6] + MARGIN


def block(arm: Arm, n, tp, tR, q0=None, p=None, boxes=()):
    """A block: the arm (nearly) straight along n with the palm's +y face along n and the wrist's yaw on its stop, so
    a ball's push goes up the arm into the body (a large effective mass). p: the palm's centre (else where the arm
    points it). (q, palm centre) or (None, None)."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    shoulder = tp + tR @ arm.pos[0]
    pref = np.array([0.0, 0.0, 0.0, STRAIGHT, 0.0, 0.0, 0.0])
    seeds = ([np.asarray(q0, float)] if q0 is not None else []) + [pref, np.array([-1.0, 0.0, 0.0, STRAIGHT, 0.0, 0.0, 0.0])]
    target = shoulder + BLOCK_REACH * n if p is None else np.asarray(p, float)
    best = None
    for seed in seeds:
        for _ in range(2 if p is None else 1):
            q, ep, en = arm.ik(target, n, seed, tp, tR, yaw=yaw_stop(arm), pref=pref, iters=60)
            c, *_ = arm.fk(q, tp, tR)
            if p is None:
                target = c                        # where a straight arm along n puts the palm
                seed = q
        if en < 0.05 and (p is None or ep < 0.02) and (not boxes or keep_clear(arm, q, tp, tR, boxes)):
            if best is None or abs(q[3] - STRAIGHT) < abs(best[0][3] - STRAIGHT):
                best = (q, c)
    return best if best is not None else (None, None)
