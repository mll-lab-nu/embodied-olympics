"""The practice player's strokes: a shot (the cue ball where it sees it, an aim, a speed) -> one low-level stroke
command with the mechanical bridge (the rest), from the seat's toolkit only (/srv/robot: the stroke stage, the stroke
codec, the robot library). Written for the practice player; it shares no code with the platform's stroke skill or the
reference.

  stance   the robot stands facing along the shot beside the grip point (STANCE_BACK behind it, STANCE_LEFT to its
           left: the cue passes by its right hip), feet side by side as the platform places it (no step)
  address  inverse kinematics on the stroke stage's own model (the waist and both arms; the legs keep the carry
           posture, the weight at most COM_AHEAD ahead of the ankles): the rest's notch on the cue line D_NOTCH behind
           the cue ball (its head PRESS into the cloth), the right hand's grip point on the line from the ball through
           the notch, its sleeve along that line
  path     worked out backwards from the address: the cue CUE_ABOVE up off the V, both tools turned upright about the
           hands (N_TURN steps), the hands to the front, then out to the sides; CARRY first; joint interpolation at
           MOVE_RAD_S, smoothed; a hold; the push: the grip point along the cue line, its speed ramped up over RAMP_M
  settle   rehearsals up to the end of the hold (the stroke stage plays the rows exactly as the match does): the notch,
           the grip point and the hand's cue axis corrected by what they measure until the cue lies in the V
  rehearse whole strokes: the aim and the speed corrected by the measured stroke (at most REHEARSALS); the best one is
           sent (compact columns, stroke_codec)
"""
from __future__ import annotations

import math
import time

import mujoco
import numpy as np

import stage as ST
import stroke_codec as Z
from kit import grip

BRIDGE = "rest"
NJ = ST.NJ
LEFT, RIGHT = np.arange(15, 22), np.arange(22, 29)   # the arms (the legs keep CARRY, the waist WAIST)
WAIST = (0.0, 0.0, 0.2)                 # rad: yaw, roll, pitch (a slight lean forward)
CLEAR = 0.002                           # m: the overlap a pose may have between the robot and its tools
APART, APART_W = 0.004, 3.0             # m: overlaps pushed this far apart in the inverse kinematics, their weight
COM_AHEAD, COM_W = 0.06, 3.0            # m: the weight ahead of the ankles at most, its weight in the IK
WAIST_W = 0.05                          # the waist's pull to WAIST in the inverse kinematics (per rad)
ROT_W = 0.3                             # m per rad in the inverse kinematics's error
D_NOTCH = (0.42, 0.32, 0.22)            # m: the notch behind the cue ball (first choice, then the others)
PRESS = 0.004                           # m: the head's feet this far below the cloth's top (the arm presses it down)
SEAT_ABOVE = 0.003                      # m: the hand's cue axis this far above the V's seat (the cue drops in)
CUE_ABOVE = 0.03                        # m: the cue this far above the V while the head comes down
GAP0 = 0.16                             # m: the tip behind the ball at the address (the push's run-up)
RAMP_M = 0.11                           # m: the push reaches its speed over this
GRIPS = (1.3, 1.15)                     # m: grip points tried (behind the tip)
STANCE_BACK, STANCE_LEFT = -0.1, 0.17   # m: the pelvis from the grip point (behind, to the left)
REHEARSALS = 4                          # whole strokes rehearsed at most
PHI_OK, V_OK = 0.5, 0.15                # deg, relative: a rehearsed stroke this near the shot may be sent
SETTLE_N, SETTLE_G = 0.002, 0.03        # m: the notch's and the grip point's errors that need no correction
SETTLE_ITERS = 4                        # rehearsals that bring the address onto the line
HOLD = 50                               # rows: the hold at the address before the push
ARM_STIFF = 8.0                         # the arms' gains over the stage's ready gains (the tools sag less)
WAIST_STIFF = 3.0                       # the waist's gains over the stage's ready gains
LEG_STIFF = 3.0                         # the legs' gains over the stage's ready gains
SIDE_OUT, HANDS_UP, FRONT = 0.30, 1.0, 0.25    # m: the hands' way in: from the stance's centre line, height, ahead
N_TURN = 12                             # keys: the tools turned upright on the way in
SMOOTH = 12                             # rows: half the moving average's window on the way in
MOVE_RAD_S = 1.2                        # rad/s: the way in's fastest joint (on average over a leg)
DT = 0.01


def _rot_err(Rn, Rt):
    return 0.5 * (np.cross(Rn[:, 0], Rt[:, 0]) + np.cross(Rn[:, 1], Rt[:, 1]) + np.cross(Rn[:, 2], Rt[:, 2]))


def _frame(x_axis, up=(0.0, 0.0, 1.0)):
    x = np.asarray(x_axis, float) / np.linalg.norm(x_axis)
    y = np.cross(up, x)
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


def _tilt(u, ang):
    """The rotation that tips the forward direction u up by ang (about the horizontal axis left of u)."""
    a = np.array([-u[1], u[0], 0.0])
    a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    Rm = np.eye(3) + math.sin(-ang) * K + (1 - math.cos(-ang)) * K @ K
    return Rm


def _slerp(R0, R1, t):
    q0, q1 = np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q0, R0.reshape(9))
    mujoco.mju_mat2Quat(q1, R1.reshape(9))
    if q0 @ q1 < 0:
        q1 = -q1
    w = math.acos(min(1.0, float(q0 @ q1)))
    q = q0 if w < 1e-9 else (math.sin((1 - t) * w) * q0 + math.sin(t * w) * q1) / math.sin(w)
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, q / np.linalg.norm(q))
    return out.reshape(3, 3)


def _smooth(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3 - 2 * s)


class Stroker:
    """The rest's world of the stroke stage, its own data for the inverse kinematics."""

    def __init__(self):
        self.W = W = ST.world(BRIDGE)
        self.m = m = W.m
        self.d = mujoco.MjData(m)
        self.qadr, self.vadr = np.asarray(W.arb.qadr), np.asarray(W.arb.vadr)
        self.lo, self.hi = np.asarray(W.arb.lo), np.asarray(W.arb.hi)
        self.lw, self.rw = m.body("left_wrist_yaw_link").id, m.body("right_wrist_yaw_link").id
        e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "bridge_grip")
        self.bp = np.array(m.eq_data[e, 3:6])
        Rb = np.zeros(9)
        mujoco.mju_quat2Mat(Rb, m.eq_data[e, 6:10])
        self.bR = Rb.reshape(3, 3)                    # the bridge frame in the left wrist's frame
        self.palm = np.asarray(ST.PALM, float)
        self.carry = ST.carry(BRIDGE)
        self.jp, self.jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.dc = mujoco.MjData(m)
        self.free = {0} | {m.body("ball_" + b).id for b in ST.BALLS}   # the world (floor, table) and the balls
        self.tool = {m.body("cue").id: self.rw, m.body("bridge").id: self.lw}   # a tool moves with its hand
        self.table = set(self.W.table)
        self.foot = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
        self.jcom = np.zeros((3, m.nv))
        self.m_robot = float(m.body_subtreemass[W.pelvis])
        self.tools_com = []                            # (hand, the tool's centre of mass in the hand's frame, mass)
        for eq, body in (("cue_grip", "cue"), ("bridge_grip", "bridge")):
            e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, eq)
            Rr = np.zeros(9)
            mujoco.mju_quat2Mat(Rr, m.eq_data[e, 6:10])
            b = m.body(body).id
            self.tools_com.append((int(m.eq_obj1id[e]), m.eq_data[e, 3:6] + Rr.reshape(3, 3) @ m.body_ipos[b],
                                   float(m.body_mass[b])))

    # ------------------------------------------------------------------ inverse kinematics
    def placed(self, stance, grip):
        """The qpos of the robot standing ready in CARRY at stance (rad yaw), holding the cue grip m behind the tip."""
        self.W.place(stance, {}, grip)
        return self.W.d.qpos.copy()

    def _pose(self, qpos):
        d = self.d
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)

    def ik(self, qpos, sel, left=None, right=None, iters=60, tol=2e-4, wrists=None, waist=False):
        """qpos with the joints sel (and the waist if waist) moved so that the rest's frame is left = (R, p) and the
        right grip point is right = (p, u) with the hand's cue axis (its y) along u; -> (qpos, residual: m, rad).
        The legs keep CARRY (the servo does not follow a leg's move: the robot slips)."""
        m, d = self.m, self.d
        sel = np.concatenate([np.arange(12, 15), sel]) if waist else np.asarray(sel)
        q, idx = qpos.copy(), self.qadr[sel]
        cols = self.vadr[sel]
        lo, hi = self.lo[sel] + 1e-3, self.hi[sel] - 1e-3
        res = 1.0
        v = np.zeros(m.nv)
        for _ in range(iters):
            self._pose(q)
            es, Js = [], []
            if left is not None:
                RL = d.xmat[self.lw].reshape(3, 3)
                pb = d.xpos[self.lw] + RL @ self.bp
                mujoco.mj_jac(m, d, self.jp, self.jr, pb, self.lw)
                es += [left[1] - pb, ROT_W * _rot_err(RL, left[0] @ self.bR.T)]
                Js += [self.jp[:, cols].copy(), ROT_W * self.jr[:, cols]]
            if right is not None:
                RR = d.xmat[self.rw].reshape(3, 3)
                pg = d.xpos[self.rw] + RR @ self.palm
                mujoco.mj_jac(m, d, self.jp, self.jr, pg, self.rw)
                y = RR[:, 1]                          # the axis error as a rotation (y x u), free about y itself
                es += [right[0] - pg, ROT_W * np.cross(y, right[1])]
                Js += [self.jp[:, cols].copy(), ROT_W * (np.eye(3) - np.outer(y, y)) @ self.jr[:, cols]]
            for b, (p, Rt) in (wrists or {}).items():  # a wrist's whole pose
                Rn = d.xmat[b].reshape(3, 3)
                mujoco.mj_jac(m, d, self.jp, self.jr, d.xpos[b], b)
                es += [p - d.xpos[b], ROT_W * _rot_err(Rn, Rt)]
                Js += [self.jp[:, cols].copy(), ROT_W * self.jr[:, cols]]
            res = float(np.linalg.norm(np.concatenate(es)))
            c, Jc = self.com()                         # the weight over the feet (ahead of the ankles at most
            ahead = (c[:2] - self.mid) @ self.fwd      # COM_AHEAD)
            if ahead > COM_AHEAD:
                es.append(np.array([COM_W * (COM_AHEAD - ahead)]))
                Js.append(COM_W * (self.fwd @ Jc[:2, cols])[None, :])
            if waist:                                  # the waist drawn weakly to WAIST (no needless twist)
                es.append(WAIST_W * (np.asarray(WAIST) - q[self.qadr[12:15]]))
                Js.append(WAIST_W * np.eye(3, len(cols)))
            push = self._apart(q, cols)
            if res < tol and not push:
                break
            for row, gap in push:                      # overlaps: their separation's rate, to be pushed apart
                es.append(np.array([APART_W * gap]))
                Js.append(APART_W * row[None, :])
            e, J = np.concatenate(es), np.vstack(Js)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(len(e)), e)
            n = np.abs(dq).max()
            if n > 0.2:
                dq *= 0.2 / n
            v[:] = 0.0
            v[cols] = dq
            mujoco.mj_integratePos(m, q, v, 1.0)
            q[idx] = np.clip(q[idx], lo, hi)
        return q, res

    def com(self):
        """The centre of mass of the robot and its tools (each tool where its hold puts it) and its Jacobian, at the
        last _pose."""
        m, d = self.m, self.d
        M = self.m_robot
        c = M * d.subtree_com[self.W.pelvis]
        mujoco.mj_jacSubtreeCom(m, d, self.jcom, self.W.pelvis)
        J = M * self.jcom
        for hand, off, mt in self.tools_com:
            p = d.xpos[hand] + d.xmat[hand].reshape(3, 3) @ off
            mujoco.mj_jac(m, d, self.jp, self.jr, p, hand)
            c, J = c + mt * p, J + mt * self.jp
        Mt = M + sum(t[2] for t in self.tools_com)
        return c / Mt, J / Mt

    def stand(self, q0, stance):
        """The feet where they stand at q0 (the weight is kept at most COM_AHEAD in front of the ankles' midpoint)."""
        self._pose(q0)
        d = self.d
        self.q_ref = q0.copy()
        self.feet = {b: (d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()) for b in self.foot}
        self.mid = 0.5 * (d.xpos[self.foot[0]] + d.xpos[self.foot[1]])[:2]
        self.fwd = np.array([math.cos(stance[2]), math.sin(stance[2])])

    def _apart(self, qpos, cols):
        """[(the rate of separation of an overlap per joint of cols, how far to push)] between the robot's parts and
        its tools (a tool moves with its hand)."""
        if self.clash(qpos) >= 0.0:
            return []
        m, d = self.m, self.dc
        out = []
        for c in range(d.ncon):
            dist = float(d.contact.dist[c])
            if dist >= 0.0:
                continue
            g1, g2 = d.contact.geom1[c], d.contact.geom2[c]
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            if b1 in self.free or b2 in self.free:
                continue
            p, n = d.contact.pos[c].copy(), d.contact.frame[c, :3].copy()      # n: from geom1 to geom2
            J = []
            for b in (b1, b2):
                mujoco.mj_jac(m, d, self.jp, self.jr, p, self.tool.get(int(b), int(b)))
                J.append(self.jp[:, cols].copy())
            out.append((n @ (J[1] - J[0]), APART - dist))
        return out

    def wrist_poses(self, qpos):
        """{wrist body: (position, orientation)} at qpos."""
        self._pose(qpos)
        return {b: (self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()) for b in (self.lw, self.rw)}

    def clash(self, qpos, table=False):
        """The deepest overlap (m, <= 0) between the robot's parts and its tools at qpos (the tools where the holds put
        them; contacts with the floor and the balls left out, with the table too unless table)."""
        m, d = self.m, self.dc
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        for e in self.W.eqs:
            grip.place(m, d, e)
        mujoco.mj_fwdPosition(m, d)
        worst = 0.0
        for c in range(d.ncon):
            b1, b2 = m.geom_bodyid[d.contact.geom1[c]], m.geom_bodyid[d.contact.geom2[c]]
            if b1 in self.free or b2 in self.free:
                g1, g2 = d.contact.geom1[c], d.contact.geom2[c]
                if not (table and (g1 in self.table or g2 in self.table)):
                    continue
            worst = min(worst, float(d.contact.dist[c]))
        return worst

    def best(self, qpos, sel, seeds, **tgt):
        """The solution from the seeds (rows of sel's joints) that converges, nearest its own seed's joints to
        CARRY and farthest from the joint limits; -> (qpos, residual)."""
        out = None
        for s in [qpos[self.qadr[sel]]] + list(seeds):   # from where it is first
            q = qpos.copy()
            q[self.qadr[sel]] = s
            q, r = self.ik(q, sel, iters=120, **tgt)
            if r > 2e-3 or self.clash(q) < -CLEAR:
                continue
            j = q[self.qadr[sel]]
            margin = np.minimum(j - self.lo[sel], self.hi[sel] - j).min()
            cost = float(np.sum((j - self.carry[sel]) ** 2)) - 4.0 * min(margin, 0.2)
            if out is None or cost < out[0]:
                out = (cost, q, r)
        return (qpos, 1.0) if out is None else (out[1], out[2])

    def joints(self, qpos):
        """The row (joint targets) of a pose: its waist and arms; the legs CARRY's targets plus the pose's change from
        where the robot settled under them (q_ref)."""
        j = np.asarray(qpos[self.qadr], float).copy()
        j[:12] = self.carry[:12] + j[:12] - self.q_ref[self.qadr[:12]]
        return np.clip(j, self.lo + 2e-3, self.hi - 2e-3)


# ---------------------------------------------------------------------- the geometry of a shot
def geometry(cue_xy, aim_deg, d_notch, gap, grip):
    """The cue line of a centre-ball shot: the notch (on the cloth, d_notch behind the ball), the cue's direction,
    the grip point gap behind contact, the bridge frame."""
    phi = math.radians(aim_deg)
    u = np.array([math.cos(phi), math.sin(phi), 0.0])
    ball = np.array([cue_xy[0], cue_xy[1], ST.BALL_Z])
    # the head's feet (HEAD_H below the notch axis) on the cloth, PRESS into it
    nz = ST.CLOTH_Z + ST.HEAD_H - PRESS
    n_xy = ball[:2] - d_notch * u[:2]
    notch = np.array([n_xy[0], n_xy[1], nz])
    c = ball - notch
    u3 = c / np.linalg.norm(c)
    tip0 = ball - (ST.R + ST.TIP_R + gap) * u3        # the dome centre gap behind contact
    grip_p = tip0 - grip * u3
    return {"u": u, "u3": u3, "ball": ball, "notch": notch, "R": _frame(u3), "grip": grip_p, "tip": tip0}


def stance_for(g, grip):
    """The stance (x, y, yaw rad) behind the grip point, left of the cue line."""
    u = g["u"][:2]
    left = np.array([-u[1], u[0]])
    p = g["grip"][:2] - STANCE_BACK * u + STANCE_LEFT * left
    return (float(p[0]), float(p[1]), math.atan2(u[1], u[0]))


def in_table(xy, margin):
    return (ST.OUTLINE[0] - margin < xy[0] < ST.OUTLINE[1] + margin and
            ST.OUTLINE[2] - margin < xy[1] < ST.OUTLINE[3] + margin)


def notch_ok(notch_xy):
    """The rest's head stands on the cloth, clear of the cushions."""
    return 0.05 < notch_xy[0] < ST.W - 0.05 and 0.05 < notch_xy[1] < ST.L - 0.05


WORK = [0]                              # its work so far: inverse-kinematics builds and stroke-stage runs (a budget's unit)


class Plan:
    """One stroke: its stance, grip, rows, joint speeds and gains (built by Builder.build)."""

    def __init__(self, stance, grip, rows, qd, t_contact_row):
        self.stance, self.grip, self.rows, self.qd, self.k_contact = stance, grip, rows, qd, t_contact_row
        self.kp, self.kd = GAINS


class Builder:
    def __init__(self):
        self.S = Stroker()

    def build(self, cue_xy, aim_deg, speed, d_notch, grip, dN=None, dG=None, dU=None):
        """The rows of one stroke, the rest's notch aimed dN off its place, the grip point dG off its and the right
        hand's cue axis dU off the cue line (the corrections a rehearsal measures): -> (Plan, "ok") or (None, why
        not)."""
        S = self.S
        g = geometry(cue_xy, aim_deg, d_notch, GAP0, grip)
        dN = np.zeros(3) if dN is None else np.asarray(dN, float)
        dG = np.zeros(3) if dG is None else np.asarray(dG, float)
        uh = g["u3"] + (np.zeros(3) if dU is None else np.asarray(dU, float))
        uh /= np.linalg.norm(uh)                         # the hand's cue axis (the sleeve holds the cue along it)
        stance = stance_for(g, grip)
        if in_table(stance[:2], 0.17):
            return None, "the stance is inside the table"
        if not notch_ok(g["notch"][:2]):
            return None, "the rest's head is off the cloth"
        why = ST.legal_stance(stance, BRIDGE, grip)
        if why:
            return None, why
        WORK[0] += 1                                     # the inverse kinematics from here on
        q0 = S.placed(stance, grip)
        S.stand(q0, stance)
        q0[S.qadr[12:15]] = WAIST
        up = np.array([0.0, 0.0, 1.0])
        L = lambda lift: (g["R"], g["notch"] + dN + lift * up)
        Rt = lambda lift: (g["grip"] + dG + lift * up, uh)
        # the address (the seeds' best), then the way in from it: raised, the head down with the cue above the V
        q_ad, r1 = S.best(q0, LEFT, SEEDS[0], left=L(0.0), waist=True)
        both = [np.concatenate([q_ad[S.qadr[LEFT]], s]) for s in SEEDS[1]]   # the right arm, the left kept on
        q_ad, r2 = S.best(q_ad, np.concatenate([LEFT, RIGHT]), both, left=L(0.0), right=Rt(0.0), waist=True)
        if max(r1, r2) > 0.01:
            return None, f"out of reach ({r1:.3f}, {r2:.3f})"
        # the way in, worked out backwards from the address in small steps (each from the last: a continuous path):
        # the cue up off the V, the tools turned upright (as carried) while the hands go in front of
        # the body, then out to the sides; CARRY last
        BOTH = np.concatenate([LEFT, RIGHT])
        back, q = [q_ad], q_ad
        for k in range(1, 4):
            q, r = S.ik(q, RIGHT, right=Rt(CUE_ABOVE * k / 3), iters=40)
            back.append(q)
        if r > 0.005:
            return None, f"no way in ({r:.3f})"
        qc = q0.copy()
        qc[S.qadr] = S.carry
        wc, wh = S.wrist_poses(qc), S.wrist_poses(q)
        yaw = stance[2]
        fwd, lft = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        base = np.array([stance[0], stance[1], HANDS_UP])
        side = {S.lw: 1.0, S.rw: -1.0}
        n_touch = len(back)                             # these touch the cloth (the rest's head on it)
        for k in range(1, N_TURN + 1):                  # the tools turned upright about the hands (their heads go up)
            t = k / N_TURN
            q, r = S.ik(q, BOTH, wrists={b: (wh[b][0], _slerp(wh[b][1], wc[b][1], t)) for b in side}, iters=40,
                        waist=True)
            back.append(q)
        front = {b: base + FRONT * fwd + side[b] * SIDE_OUT * lft for b in side}
        out = {b: base + side[b] * SIDE_OUT * lft for b in side}
        for k in range(1, 4):                           # upright, the hands to the front of the body, then the sides
            t = k / 3
            q, r = S.ik(q, BOTH, wrists={b: (wh[b][0] + t * (front[b] - wh[b][0]), wc[b][1]) for b in side},
                        iters=40, waist=True)
            back.append(q)
        q, r = S.ik(q, BOTH, wrists={b: (out[b], wc[b][1]) for b in side}, iters=60, waist=True)
        back.append(q)
        hit = [S.clash(k, table=True) for k in back[n_touch:]]
        if min(hit) < -CLEAR:
            return None, f"the way in touches the table (key {n_touch + int(np.argmin(hit))}, {min(hit):.3f} m)"
        keys = [qc] + back[::-1]
        self.keys = keys
        J = S.joints
        path = [J(k) for k in keys]
        if min(S.clash(k) for k in keys[1:]) < -CLEAR:
            return None, "the way in clashes"
        # through the keys at MOVE_RAD_S on the fastest joint of each leg, then smoothed (a moving average)
        t = np.concatenate([[0.0], np.cumsum([max(DT, np.abs(b - a).max() / MOVE_RAD_S)
                                              for a, b in zip(path[:-1], path[1:])])])
        self.key_t = t
        tt = np.arange(0.0, t[-1] + DT, DT)
        lin = np.column_stack([np.interp(tt, t, np.asarray(path)[:, j]) for j in range(NJ)])
        pad = np.vstack([np.repeat(lin[:1], SMOOTH, 0), lin, np.repeat(lin[-1:], 2 * SMOOTH, 0)])
        ker = np.ones(2 * SMOOTH + 1) / (2 * SMOOTH + 1)
        rows = [np.convolve(pad[:, j], ker, mode="valid") for j in range(NJ)]
        rows = list(np.column_stack(rows))
        rows += [path[-1]] * HOLD                        # a hold (the cue settles in the V)
        k_hold = len(rows)
        # the push: the grip point along the cue line, through the contact and a little beyond
        u3, x, k_contact, q = g["u3"], 0.0, None, q_ad
        step = S.W.arb.speed * DT * 0.9
        while x < GAP0 + 0.06:
            v = max(0.15, speed * (math.sqrt(max(x, 1e-4) / RAMP_M) if x < RAMP_M else 1.0))
            x += v * DT
            q, _ = S.ik(q, RIGHT, right=(g["grip"] + dG + x * u3, uh), iters=30)
            j = J(q)
            j = rows[-1] + np.clip(j - rows[-1], -step, step)
            rows.append(j)
            if k_contact is None and x >= GAP0:
                k_contact = len(rows)
        rows += [rows[-1]] * 30
        rows = Z.quantize(np.array(rows), Z.SCALES["rows"])
        qd = np.vstack([np.zeros(NJ), np.diff(rows, axis=0) / DT])
        lim = S.W.arb.speed * 0.98
        qd = Z.quantize(np.clip(qd, -lim, lim), Z.SCALES["qd"])
        plan = Plan(stance, grip, rows, qd, k_contact)
        plan.k_hold, plan.g = k_hold, g
        return plan, "ok"


SEEDS = tuple(np.random.default_rng(7 + i).uniform(ST.world(BRIDGE).arb.lo[sel], ST.world(BRIDGE).arb.hi[sel],
                                                    (24, 7)) for i, sel in enumerate((LEFT, RIGHT)))


def _gains():
    """The stage's ready gains with the legs LEG_STIFF times stiffer (the robot stands with its arms and tools reaching
    forward: its weight ~0.1 m ahead of the ankles)."""
    kp, kd = (np.array(x, float) for x in ST.READY_GAINS)
    kp[:12] *= LEG_STIFF
    kd[:12] *= LEG_STIFF
    kp[12:15] *= WAIST_STIFF
    kd[12:15] *= WAIST_STIFF
    kp[15:] *= ARM_STIFF
    kd[15:] *= ARM_STIFF
    return Z.quantize(kp, Z.SCALES["kp"]), Z.quantize(kd, Z.SCALES["kd"])


GAINS = _gains()


def rehearse(plan, pos):
    WORK[0] += 1
    return ST.run(pos, BRIDGE, plan.stance, plan.rows, qd=plan.qd, kp=plan.kp, kd=plan.kd, cap_s=15.0,
                  grip_m=plan.grip)


def measure(plan, pos):
    """A rehearsal up to the end of the hold: where the rest's notch and the right grip point really are then, and
    where the cue's axis crosses the rest's V (its offset from the seat, world frame)."""
    WORK[0] += 1
    k = plan.k_hold
    out = ST.run(pos, BRIDGE, plan.stance, plan.rows[:k], qd=plan.qd[:k], kp=plan.kp, kd=plan.kd, cap_s=k * DT,
                 grip_m=plan.grip, record=True)
    W = ST.world(BRIDGE)
    m, d = W.m, mujoco.MjData(W.m)
    d.qpos[:] = out["frames"][-1]
    mujoco.mj_kinematics(m, d)
    rw, b, c = m.body("right_wrist_yaw_link").id, m.body("bridge").id, m.body("cue").id
    Rb = d.xmat[b].reshape(3, 3)
    o, w = Rb.T @ (d.xpos[c] - d.xpos[b]), Rb.T @ d.xmat[c].reshape(3, 3)[:, 0]
    p = o - (o[0] / w[0]) * w                          # the cue's axis where it crosses the V's plane
    return {"notch": d.xpos[b].copy(), "grip": d.xpos[rw] + d.xmat[rw].reshape(3, 3) @ np.asarray(ST.PALM),
            "seat": Rb[:, 1] * p[1] + Rb[:, 2] * p[2], "seated": out["loose_s"] is not None, "out": out}


def plan_shot(B, cue_xy, aim_deg, speed, pos, grips=GRIPS, notches=D_NOTCH, log=None, deadline=None, far_ok=False,
              work_cap=None, accept=None):
    """The stroke command of a shot (the cue ball at cue_xy as seen, the others in pos for the touches): the first
    stance that reaches, its targets corrected by rehearsals (the notch onto the aim line, the grip point onto the
    line from the ball through the notch; then the aim and the speed by the measured stroke). -> (Plan, report) or
    (None, why not). It gives up at the deadline (time.monotonic()) or when WORK reaches work_cap, and when the cue
    touches another ball (the cue's
    line is the shot's, whatever the stance). far_ok: a clean stroke off the aim or speed (beyond PHI_OK, V_OK) will
    do too, when nothing nearer rehearsed (the caller plays its measured state out, pp_plan.confirm). accept(report):
    a clean stroke it accepts ends the rehearsals at once."""
    log = log if log is not None else []
    late = lambda: (deadline is not None and time.monotonic() > deadline) or \
        (work_cap is not None and WORK[0] >= work_cap)   # noqa: E731
    for grip in grips:
        for dn in notches:
            if late():
                return None, "out of time"
            if any(isinstance(x, tuple) and x[0] == "stroke" and isinstance(x[3], dict) and
                   any(t.get("by") == "cue" for t in x[3].get("touched") or []) for x in log):
                return None, "the cue touches another ball"
            plan, why = B.build(cue_xy, aim_deg, speed, dn, grip)
            log.append((grip, dn, why))
            if plan is None:
                continue
            dN, dG, dU, aim, v = np.zeros(3), np.zeros(3), np.zeros(3), aim_deg, speed
            for _ in range(SETTLE_ITERS):              # the address: the notch and the grip point where they belong
                if late():
                    return None, "out of time"
                M = measure(plan, pos)
                out, Na, Ga = M["out"], M["notch"], M["grip"]
                if out["fell"] is not None or out["refused"] is not None or out["touched"]:
                    log.append(("stroke", None, None, {"touched": out["touched"], "fell": out["fell"]}))
                    break
                g = plan.g
                u = g["u"]
                lat = np.array([-u[1], u[0], 0.0])
                eN = (lat @ (Na - g["notch"])) * lat           # the notch off the aim line (sideways)
                Gw = Na - np.linalg.norm(Ga - Na) * (g["ball"] - Na) / np.linalg.norm(g["ball"] - Na)
                eG = Gw - Ga
                eS = np.zeros(3) if M["seated"] else M["seat"] - SEAT_ABOVE * np.array([0.0, 0.0, 1.0])
                log.append(("settle", round(float(np.linalg.norm(eN)), 4), round(float(np.linalg.norm(eG)), 4),
                            M["seated"], np.round(M["seat"] * 1000, 1).tolist()))
                if M["seated"] and np.linalg.norm(eN) < SETTLE_N and np.linalg.norm(eG) < SETTLE_G:
                    break
                # the cue follows the hand's axis (the sleeve): turned by its miss at the V over the grip-V distance
                dN, dG, dU = dN - eN, dG + eG, dU - eS / np.linalg.norm(Na - Ga)
                plan, why = B.build(cue_xy, aim, v, dn, grip, dN, dG, dU)
                if plan is None:
                    log.append(("settle", why))
                    break
            if plan is None:
                continue
            best = clean = None
            for _ in range(REHEARSALS):                # the stroke: its direction and speed
                if late():
                    break
                out = rehearse(plan, pos)
                ok = out["contact"] and out["fell"] is None and not out["touched"] and out.get("in_groove") \
                    and (out.get("bridge_load_n") or 0.0) >= 0.5
                if not ok:
                    log.append(("stroke", plan.k_hold * DT, plan.k_contact * DT,
                                {k: out.get(k) for k in ("contact", "fell", "touched", "refused", "in_groove",
                                                         "bridge_load_n")}))
                    break
                e_phi = (out["phi"] - aim_deg + 180.0) % 360.0 - 180.0
                e_v = out["V0"] / speed - 1.0
                log.append(("stroke", round(e_phi, 3), round(e_v, 3), round(out["a"], 3), round(out["b"], 3)))
                near = abs(e_phi) < PHI_OK and abs(e_v) < V_OK
                if near and (best is None or abs(e_phi) + 5 * abs(e_v) < best[0]):
                    best = (abs(e_phi) + 5 * abs(e_v), plan, out)
                if clean is None or abs(e_phi) + 5 * abs(e_v) < clean[0]:
                    clean = (abs(e_phi) + 5 * abs(e_v), plan, out)
                if accept is not None and accept(out):
                    return plan, out
                if abs(e_phi) < 0.08 and abs(e_v) < 0.03:
                    break
                aim, v = aim - e_phi, v / (1.0 + e_v)
                plan, why = B.build(cue_xy, aim, v, dn, grip, dN, dG, dU)
                if plan is None:
                    break
            if best is None and far_ok:
                best = clean
            if best is not None:
                return best[1], best[2]
    return None, "no stroke reaches"


def reachable(cue_xy, aim_deg):
    """Whether some grip and notch of the shot puts the robot where it may stand (outside the table, 1 cm clear of it
    in CARRY: stage.legal_stance), without building the stroke."""
    for grip in GRIPS:
        for dn in D_NOTCH:
            g = geometry(cue_xy, aim_deg, dn, GAP0, grip)
            stance = stance_for(g, grip)
            if not in_table(stance[:2], 0.17) and notch_ok(g["notch"][:2]) and \
                    ST.legal_stance(stance, BRIDGE, grip) is None:
                return True
    return False


def check(body):
    """Why the arbiter would refuse the act body (stage.check_plan on its decoded columns), or None."""
    try:
        rows = Z.decode(body["rows_z"], Z.SCALES["rows"], ST.NJ)
        qd = Z.decode(body["qd_z"], Z.SCALES["qd"], ST.NJ)
    except ValueError as e:
        return f"columns: {e}"
    return ST.check_plan(BRIDGE, (body["stance"][0], body["stance"][1], math.radians(body["stance"][2])), rows, qd,
                         body["kp"], body["kd"], grip_m=body["grip_m"])


def command(plan, extra=None):
    """The act body of a plan (compact columns)."""
    body = {"type": "stroke", "bridge": BRIDGE, "stance": [round(plan.stance[0], 6), round(plan.stance[1], 6),
                                                           round(math.degrees(plan.stance[2]), 6)],
            "rows_z": Z.encode(plan.rows, Z.SCALES["rows"]), "qd_z": Z.encode(plan.qd, Z.SCALES["qd"]),
            "kp": [round(float(x), 4) for x in plan.kp], "kd": [round(float(x), 4) for x in plan.kd],   # one row: all
            "grip_m": round(plan.grip, 6)}
    body.update(extra or {})
    return body
