"""The platform's stroke skill (the high-level mode and the scripted opponent): from a shot (phi, V, a, b) and a
bridge to the joint rows that stage.run executes, by inverse kinematics and inverse dynamics on the robot alone.

    import skill as SK
    p = SK.plan(pos, phi, V, a, b, "hand")      # {"stance", "rows", "qd", "tau", "kp", "kd", "theta", ...}
    out = stage.run(pos, "hand", p["stance"], p["rows"], qd=p["qd"], kp=p["kp"], kd=p["kd"], tau=p["tau"])
    SK.feasible(pos, phi, "hand")               # a fast geometric check (no physics) for a shot planner
    SK.reachable(cue_xy, phi, balls)            # feasible with either bridge (eightball.REACH)
    SK.Infeasible                               # raised by plan(): unreachable, the body or the bridge on a ball or
                                                # the table, speed above the cap, no template for the bridge

The stroke (stroke()): a template posture per bridge, fixed in the shot's frame (TEMPLATES: where the robot stands
behind the cue line, the cue's elevation, the bridge and stroke distances) fitted by whole-body IK (Kin.fit: the feet
where CARRY left them, the centre of mass over the feet, the cue's dome centre and the groove on the cue line, every
self-collision and held-tool pair 6 mm apart); the phases from CARRY: pre-address (cue raised 0.1 m and pulled back,
the bridge raised 3 cm), address (the cue in the groove, the dome xi_a behind the contact point), backswing, pause,
forward stroke and follow-through. Only the right arm moves in the stroke: its joints along the cue line by IK
(arm_path), timed by stroke_profile (a flat-topped acceleration bump, then V held through the contact). Every row
carries the inverse-dynamics torques (feedforward: MuJoCo's mj_inverse with the base still and the feet carrying the
base's wrench) as the arbiter's torque feed-forward, and the joint speeds as its velocity feed-forward; the gains are
low on the stroking arm (GAINS: a 10 ms zero-order-hold target at kp x qd x 5 ms would saturate the 5 N m wrists).

Why the grip is where it is (stage.GRIP, stage.CUE_IN_HAND): the G1's shoulder is only ~0.25 m above the cue (cloth
0.74 m, shoulder 1.08 m standing), its arm is 0.19 + 0.10 + 0.16 m and its wrists are 5 N m motors. The cue lies
across the palm (the fist's other axis loads the weak wrist pitch with the stroke's push at a 0.12 m lever and
makes the wrist counter-rotate the arm at ~9 rad per metre of stroke, i.e. its 15 rad/s full-torque limit at
1.7 m/s); the hand-bridge grip is 0.75 m behind the dome (0.27 m in front of the cue's balance point): further back
the two hands (bridge 0.30 m behind the contact, grip at the right hip) no longer fit the G1's span, further forward
the butt-heavy cue's weight torque grows past what the wrist can hold while it also pushes the stroke. The rest
grip is near the butt (1.15 m: behind the balance point, as with a real rest the cue's front lies on the head).

Deterministic: fixed iteration counts, no randomness; the same shot gives the same rows.
"""
from __future__ import annotations

import functools
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

import stage as ST
from kit import grip

HERE = Path(__file__).resolve().parent
BODY = ST.BODY
JOINTS = ST.JOINTS
LEGS, WAIST, ARMS = ST.GROUPS["legs"], ST.GROUPS["waist"], ST.GROUPS["arms"]
L_ARM, R_ARM = ARMS[:7], ARMS[7:]
CALIBRATION = HERE / "stroke_calibration.json"   # commanded -> measured speed per bridge (screen/measure_stroke.py)


class Infeasible(Exception):
    """plan() cannot make this stroke (the reason in its message)."""


# ---------------------------------------------------------------- the templates
# Per bridge: the robot's floor point `back` m behind the contact point and `left` m to the left of the cue line,
# facing `yaw` rad from the shot direction (+ = left; the closed stance turns the body towards the cue line); the cue
# elevation theta (deg); the dome at address (xi_a), the groove (xi_g), the backswing (xi_b) and the follow-through's
# end (xi_f), m behind the contact point; the IK's seed (waist and arms). Found by a screen of grips x stances
# (docs/screening/billiards_g1/step0/summary.md): the right arm's joint rates along the stroke, collision-free.
TEMPLATES = {
    "hand": {"back": 0.62, "left": 0.28, "yaw": -0.8, "theta": 6.0, "xi_a": 0.04, "xi_g": 0.30, "xi_b": 0.17,
             "xi_f": -0.15, "seed": {"waist_pitch_joint": 0.25, "waist_yaw_joint": 0.4,
                                     "right_shoulder_pitch_joint": 0.4, "right_elbow_joint": 0.0,
                                     "left_shoulder_pitch_joint": -0.6, "left_shoulder_roll_joint": -0.3,
                                     "left_elbow_joint": 0.8}},
    "rest": {"back": 1.05, "left": 0.32, "yaw": -0.8, "theta": 6.0, "xi_a": 0.04, "xi_g": 0.25, "xi_b": 0.17,
             "xi_f": -0.15, "seed": {"waist_pitch_joint": 0.25, "waist_yaw_joint": 0.4,
                                     "right_shoulder_pitch_joint": 0.4, "right_elbow_joint": 0.0,
                                     "left_shoulder_pitch_joint": 0.0, "left_shoulder_roll_joint": 0.3,
                                     "left_elbow_joint": 0.3}},
}
BRIDGES = tuple(TEMPLATES)
WAIST_RANGE = {12: (-1.2, 1.2), 13: (-0.05, 0.05), 14: (-0.05, 0.52)}   # yaw, roll (kept level), pitch
# the plan's gains: legs, waist and the left arm stiff (they hold still); the stroking right arm soft
GAINS = (np.r_[[800.0] * 12, [400.0] * 3, [300.0] * 7, [100.0, 100.0, 100.0, 100.0, 60.0, 30.0, 30.0]],
         np.r_[[20.0] * 12, [12.0] * 3, [8.0] * 7, [6.0, 6.0, 6.0, 6.0, 3.0, 1.5, 1.5]])
PHASES = {"pre": 2.5, "pre_hold": 0.5, "address": 0.8, "address_hold": 0.5, "backswing": 0.5, "pause": 0.3,
          "after": 0.3}                          # s
DT = 0.005                                       # the trajectory's sampling (two per 10 ms row: the row is its middle)
IK_MARGIN = 0.04                                 # m: pairs closer than this are seen by the IK's collision terms
CLEAR = 0.006                                    # m: the IK keeps every pair this far apart


# ---------------------------------------------------------------- the kinematic model
@functools.lru_cache(maxsize=2)
def kin_model(bridge: str):
    """The robot alone (floating base, the library's robot_only_xml with its self-collision pairs) holding the cue and
    the bridge rigidly at the welds' poses (their mass, inertia and geoms; stage.cue_xml, stage.bridge_xml), the held
    tools' pairs with the body (stage.held_pairs), every pair seen IK_MARGIN ahead; the sites the IK aims: cue_dome
    (the cue's frame: the dome centre, x along the cue) and groove (the bridge's frame)."""
    root = ET.fromstring(BODY.robot_only_xml(hand=None, fixed_base=False))
    bodies = {b.get("name"): b for b in root.iter("body")}
    asset, inner = ST.cue_xml()
    for el in ET.fromstring(f'<a>{asset}<material name="bridge" rgba="0.75 0.75 0.78 1"/></a>'):
        root.find("asset").append(el)
    for name, hand, (p, q), xml, site in (("cue", "right_wrist_yaw_link", ST.cue_hold(bridge), inner, "cue_dome"),
                                          ("bridge", "left_wrist_yaw_link", ST.bridge_hold(bridge),
                                           ST.bridge_xml(bridge), "groove")):
        body = ET.fromstring(f'<body name="{name}" pos="{ST._fmt(p)}" quat="{ST._fmt(q)}">{xml}'
                             f'<site name="{site}" size="0.01"/></body>')
        for g in body.iter("geom"):
            g.set("contype", "0")
            g.set("conaffinity", "0")
        bodies[hand].append(body)
    if root.find("contact") is None:
        ET.SubElement(root, "contact")
    ST.held_pairs(root, "cue", "right_wrist_yaw_link")
    ST.held_pairs(root, "bridge", "left_wrist_yaw_link")
    for pr in root.find("contact").iter("pair"):
        pr.set("margin", str(IK_MARGIN))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Kin:
    """Forward and inverse kinematics and dynamics on kin_model(bridge): the base free, 29 joints in the arbiter's
    order. A task is (site | "com" | "joints" | "clear", pos, R, rot_axes, weight): a site's position and the axes
    rot_axes of its frame aligned with R's; the centre of mass's floor point; {joint index: target}; every pair at
    least pos apart."""

    def __init__(self, bridge: str):
        self.m = m = kin_model(bridge)
        self.d = mujoco.MjData(m)
        jid = [m.joint(j).id for j in JOINTS]
        self.qadr = np.array([m.jnt_qposadr[i] for i in jid])
        self.vadr = np.array([m.jnt_dofadr[i] for i in jid])
        self.lo, self.hi = m.jnt_range[jid, 0].copy(), m.jnt_range[jid, 1].copy()
        self.base = m.body("pelvis").id
        self.site = {n: m.site(n).id for n in ("left_foot", "right_foot", "cue_dome", "groove")}
        pair_of = {}
        for i in range(m.npair):
            g1, g2 = int(m.pair_geom1[i]), int(m.pair_geom2[i])
            pair_of[(g1, g2)] = pair_of[(g2, g1)] = i
        self.pair_of = pair_of

    def set(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def pose(self, site):
        i = self.site[site]
        return self.d.site_xpos[i].copy(), self.d.site_xmat[i].reshape(3, 3).copy()

    def com(self):
        return self.d.subtree_com[self.base].copy()

    def clearance(self, d_min):
        """(J, e) rows pushing apart every pair closer than d_min at the current pose (MuJoCo's collision detection
        with the pairs' IK_MARGIN): d(dist)/dv = n . (J(body2, p) - J(body1, p)), e = d_min - dist."""
        m, d = self.m, self.d
        mujoco.mj_collision(m, d)
        J, e = [], []
        j1, j2 = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist >= d_min:
                continue
            mujoco.mj_jac(m, d, j1, None, c.pos, int(m.geom_bodyid[c.geom[0]]))
            mujoco.mj_jac(m, d, j2, None, c.pos, int(m.geom_bodyid[c.geom[1]]))
            J.append(c.frame[:3] @ (j2 - j1))
            e.append(d_min - c.dist)
        return (np.array(J), np.array(e)) if J else (np.zeros((0, m.nv)), np.zeros(0))

    def min_clearance(self):
        """(distance, geom names) of the closest pair within IK_MARGIN at the current pose (inf if none)."""
        m, d = self.m, self.d
        mujoco.mj_collision(m, d)
        best = (math.inf, None)
        name = lambda g: m.geom(g).name or m.body(m.geom_bodyid[g]).name
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist < best[0]:
                best = (float(c.dist), (name(c.geom[0]), name(c.geom[1])))
        return best

    def _rows(self, tasks):
        """(J, e) of a list of tasks at the current state (e = target - value, both weighted)."""
        m, d = self.m, self.d
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        J, e = [], []
        for site, pos, Rt, axes, w in tasks:
            if site == "joints":
                for j, v in pos.items():
                    row = np.zeros(m.nv)
                    row[self.vadr[j]] = w
                    J.append(row[None])
                    e.append(np.array([w * (v - d.qpos[self.qadr[j]])]))
                continue
            if site == "clear":
                Jc, ec = self.clearance(pos)
                J.append(w * Jc)
                e.append(w * ec)
                continue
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
        return np.vstack(J) if J else np.zeros((0, m.nv)), np.concatenate(e) if e else np.zeros(0)

    def solve(self, qpos0, levels, q_nom, iters=60, margin=0.03, lam=1e-4, step=0.15, k_nom=0.3, frozen=()):
        """Damped-least-squares IK of a task hierarchy: each level of `levels` (lists of tasks) in the null space of
        the ones before, then the joints pulled towards q_nom. frozen: joint indices and "base" (its six dofs), kept.
        Joints stay in their ranges less `margin`: one at a bound that the step would push past is held (an active
        set). Returns (qpos, the residual of each level)."""
        m = self.m
        nv = m.nv
        qpos = np.array(qpos0, float)
        lo, hi = self.lo + margin, self.hi - margin
        free0 = np.ones(nv, bool)
        for j in frozen:
            free0[list(range(6)) if j == "base" else [self.vadr[j]]] = False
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
        dv = np.zeros(nv)
        N = np.diag(free.astype(float))
        for tasks in levels:
            J, e = self._rows(tasks)
            if not len(e):
                continue
            Jn = J @ N
            Jp = Jn.T @ np.linalg.inv(Jn @ Jn.T + lam * np.eye(len(e)))
            dv = dv + N @ (Jp @ (e - J @ dv))
            N = N @ (np.eye(nv) - Jp @ Jn)
        post = np.zeros(nv)
        post[self.vadr] = k_nom * (np.asarray(q_nom) - q)
        return dv + N @ post

    def fit(self, q0, tasks, q_nom=None, w_nom=0.003, clear=CLEAR, w_clear=20.0, margin=0.02, lo=None, hi=None,
            iters=150):
        """Bounded nonlinear least squares over the base (6) and the 29 joints (scipy's trust-region reflective, the
        joints' ranges as bounds): the weighted tasks, every pair kept `clear` apart (a penalty w_clear (clear - dist)
        on each closer pair), the joints pulled towards q_nom. Returns (qpos, {"task": the tasks' residual norm,
        "clear": the closest pair's distance})."""
        m, d = self.m, self.d
        nv = m.nv
        q0 = np.array(q0, float)
        lo = (self.lo if lo is None else np.asarray(lo, float)) + margin
        hi = (self.hi if hi is None else np.asarray(hi, float)) - margin
        lb, ub = np.full(nv, -np.inf), np.full(nv, np.inf)
        base0 = q0[self.qadr]
        lb[self.vadr], ub[self.vadr] = np.minimum(lo - base0, 0.0), np.maximum(hi - base0, 0.0)
        nom = None if q_nom is None else np.asarray(q_nom, float)
        jn = np.zeros((len(JOINTS), nv))
        jn[np.arange(len(JOINTS)), self.vadr] = w_nom
        j1, j2 = np.zeros((3, nv)), np.zeros((3, nv))

        def qpos_of(x):
            q = q0.copy()
            mujoco.mj_integratePos(m, q, x, 1.0)
            return q

        def both(x):                                  # residual r = value - target: dr/dv = J (MuJoCo's)
            self.set(qpos_of(x))
            J, e = self._rows(tasks)
            Jc, ec = np.zeros((m.npair, nv)), np.zeros(m.npair)
            mujoco.mj_collision(m, d)
            for i in range(d.ncon):
                c = d.contact[i]
                k = self.pair_of.get((int(c.geom[0]), int(c.geom[1])))
                if k is None or c.dist >= clear or clear - c.dist <= ec[k] / w_clear:
                    continue
                mujoco.mj_jac(m, d, j1, None, c.pos, int(m.geom_bodyid[c.geom[0]]))
                mujoco.mj_jac(m, d, j2, None, c.pos, int(m.geom_bodyid[c.geom[1]]))
                Jc[k] = -w_clear * (c.frame[:3] @ (j2 - j1))
                ec[k] = w_clear * (clear - c.dist)
            r, Jr = [-e, ec], [J, Jc]
            if nom is not None:
                r.append(w_nom * (d.qpos[self.qadr] - nom))
                Jr.append(jn)
            return np.concatenate(r), np.vstack(Jr)

        res = least_squares(lambda x: both(x)[0], np.zeros(nv), jac=lambda x: both(x)[1], bounds=(lb, ub),
                            method="trf", max_nfev=iters, x_scale=1.0, xtol=1e-10, ftol=1e-10, gtol=1e-10)
        q = qpos_of(res.x)
        self.set(q)
        return q, {"task": float(np.linalg.norm(self._rows(tasks)[1])), "clear": self.min_clearance()[0]}


@functools.lru_cache(maxsize=2)
def kin(bridge: str) -> Kin:
    return Kin(bridge)


# ---------------------------------------------------------------- the shot's geometry
def shot_frame(ball, phi_deg, theta_deg, a=0.0, b=0.0):
    """(c, u, right, up): the dome centre at the contact and the cue's axes, for a stroke at the ball (x, y): the dome
    sphere touches the ball sphere (|c - ball| = R + TIP_R) with c's offset across the axis R (a right + b up)."""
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


def stance_of(bridge: str, c, phi_deg) -> tuple:
    """The template's stance (x, y, yaw) for a cue line through c at azimuth phi."""
    T = TEMPLATES[bridge]
    ph = math.radians(phi_deg)
    xh, yh = np.array([math.cos(ph), math.sin(ph)]), np.array([-math.sin(ph), math.cos(ph)])
    p = np.asarray(c)[:2] - T["back"] * xh + T["left"] * yh
    return float(p[0]), float(p[1]), float(ph + T["yaw"])


def ready_kin(K: Kin, bridge: str, stance) -> np.ndarray:
    """The kin model's qpos of the robot standing ready at stance (the stage's settled CARRY, moved there)."""
    W = ST.world(bridge)
    W.place(stance, {})
    q = np.zeros(K.m.nq)
    q[0:7] = W.d.qpos[W.root:W.root + 7]
    q[K.qadr] = W.d.qpos[W.arb.qadr]
    return q


def address(bridge: str, c, u, stance):
    """(q_ready, q_address, fit info): the address posture for the cue line (c, u) from the robot ready at stance:
    the feet where CARRY left them, the centre of mass 4.5 cm in front of their midpoint, the dome xi_a and the
    groove xi_g behind c on the line (the groove's V opening upwards), every pair CLEAR apart."""
    T, K = TEMPLATES[bridge], kin(bridge)
    q0 = ready_kin(K, bridge, stance)
    K.set(q0)
    lf, rf = K.pose("left_foot"), K.pose("right_foot")
    yaw = stance[2]
    mid = 0.5 * (lf[0] + rf[0])[:2] + 0.045 * np.array([math.cos(yaw), math.sin(yaw)])
    qg = q0.copy()
    for j, v in T["seed"].items():
        qg[K.qadr[JOINTS.index(j)]] = v
    Ru = ST._rot_from_x(u)
    lo, hi = K.lo.copy(), K.hi.copy()
    for j, (a, b) in WAIST_RANGE.items():
        lo[j], hi[j] = a, b
    tasks = [("left_foot", lf[0], lf[1], (0, 1, 2), 10.0), ("right_foot", rf[0], rf[1], (0, 1, 2), 10.0),
             ("com", mid, None, (), 3.0), ("cue_dome", c - T["xi_a"] * u, Ru, (0,), 3.0),
             ("groove", c - T["xi_g"] * u, Ru, (0, 2), 3.0)]
    q, info = K.fit(qg, tasks, q_nom=qg[K.qadr], lo=lo, hi=hi)
    K.set(q)
    info["error"] = max(float(np.linalg.norm(K.pose("cue_dome")[0] - (c - T["xi_a"] * u))),
                        float(np.linalg.norm(K.pose("groove")[0] - (c - T["xi_g"] * u))),
                        float(np.linalg.norm(K.pose("left_foot")[0] - lf[0])),
                        float(np.linalg.norm(K.pose("right_foot")[0] - rf[0])))
    info["com"] = float(np.linalg.norm(K.com()[:2] - mid))
    return q0, q, info


# ---------------------------------------------------------------- the motion
def arm_path(K: Kin, q0, c, u, xis, iters=40, k_nom=0.05):
    """The right arm's joints with the dome at c - xi u (axis u), for each xi (solved in order, each from the last,
    the arm's redundancy pulled towards q0's). Returns (joints per xi, residuals)."""
    Ru = ST._rot_from_x(u)
    fro = ["base"] + [i for i in range(29) if i not in R_ARM]
    q = np.array(q0, float)
    nom = np.asarray(q0, float)[K.qadr]
    out, res = [], []
    for xi in xis:
        q, r = K.solve(q, [[("cue_dome", c - xi * u, Ru, (0,), 1.0)]], nom, iters=iters, k_nom=k_nom,
                       frozen=fro, step=0.3)
        out.append(q[K.qadr].copy())
        res.append(r[0])
    return np.array(out), np.array(res)


def legs_for(K: Kin, qpos, feet):
    """qpos with the leg joints that keep the feet at `feet` [(pos, R), (pos, R)] (the base and upper body as given)."""
    lv = [[("left_foot", feet[0][0], feet[0][1], (0, 1, 2), 1.0), ("right_foot", feet[1][0], feet[1][1], (0, 1, 2),
                                                                     1.0)]]
    q, _ = K.solve(qpos, lv, qpos[K.qadr], iters=8, k_nom=0.0, frozen=["base"] + list(range(12, 29)), step=0.3,
                   margin=0.0)
    return q


def minjerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def _bump(n, edge):
    """A flat-topped bump on [0, 1] (raised-cosine edges of width `edge`), n samples."""
    t = np.linspace(0.0, 1.0, n)
    w = np.ones(n)
    up, dn = t < edge, t > 1 - edge
    w[up] = 0.5 - 0.5 * np.cos(np.pi * t[up] / edge)
    w[dn] = 0.5 - 0.5 * np.cos(np.pi * (1 - t[dn]) / edge)
    return w


def stroke_profile(xi_b, V, cruise=0.02, past=0.05, xi_f=-0.15, dt=0.001, edge=0.3):
    """The dome's distance behind the contact point over the forward stroke: from rest at xi_b the acceleration
    rises, holds and falls (a flat-topped bump: its peak only 1 / (1 - edge) of its mean, the least force for the run)
    until the speed is V `cruise` before the contact; V held to `past` after it; then a stop at xi_f. Returns
    (t, xi, xi_dot, xi_ddot, the contact time)."""
    n = 2001
    w = _bump(n, edge)
    W = np.concatenate([[0.0], np.cumsum((w[1:] + w[:-1]) / 2)]) / (n - 1)
    shape = W / W[-1]                                 # v / V over the normalised time
    mean = (np.sum(shape) - (shape[0] + shape[-1]) / 2) / (n - 1)
    Ta = (xi_b - cruise) / (V * mean)
    Tc = (cruise + past) / V
    Td = (-past - xi_f) / (V * (1 - mean))
    t = np.arange(0.0, Ta + Tc + Td + dt / 2, dt)
    s = np.linspace(0.0, 1.0, n)
    v = np.where(t < Ta, V * np.interp(t / Ta, s, shape),
                 np.where(t < Ta + Tc, V, V * (1 - np.interp(np.clip((t - Ta - Tc) / Td, 0, 1), s, shape))))
    acc = np.gradient(v, dt)
    xi = xi_b - np.concatenate([[0.0], np.cumsum((v[1:] + v[:-1]) / 2 * dt)])
    return t, xi, -v, -acc, Ta + cruise / V


def feedforward(K: Kin, qpos_base, Q, QD, QDD):
    """Joint torques (rows x 29) that make the joints follow Q, QD, QDD with the base still and the feet carrying
    the base's wrench (min-norm split between the two feet): MuJoCo's inverse dynamics on the kin model."""
    m, d = K.m, K.d
    nv = m.nv
    fs = [K.site["left_foot"], K.site["right_foot"]]
    jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
    out = np.zeros((len(Q), 29))
    flags = m.opt.disableflags
    m.opt.disableflags = flags | mujoco.mjtDisableBit.mjDSBL_CONTACT       # the IK's margins are not contacts
    for i in range(len(Q)):
        d.qpos[:7] = qpos_base[i][:7]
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
        out[i] = tau[K.vadr] - sum(Js[k][:, K.vadr].T @ F[6 * k:6 * k + 6] for k in range(2))
    m.opt.disableflags = flags
    return out


def _segment(K, qa, qb, T, feet):
    """Joint-space minimum-jerk from qa to qb (base interpolated) every DT; the legs re-solved for the feet."""
    n = int(round(T / DT))
    out = []
    for i in range(1, n + 1):
        s = float(minjerk(i / n))
        q = qa.copy()
        q[:3] = qa[:3] + s * (qb[:3] - qa[:3])
        q[3:7] = (1 - s) * qa[3:7] + s * qb[3:7]
        q[3:7] /= np.linalg.norm(q[3:7])
        q[K.qadr] = qa[K.qadr] + s * (qb[K.qadr] - qa[K.qadr])
        out.append(legs_for(K, q, feet))
    return out


def stroke(bridge: str, ball, phi_deg, V_cmd, a=0.0, b=0.0) -> dict:
    """The whole plan from CARRY for a stroke at the ball (x, y) along phi with commanded speed V_cmd and offsets
    a, b: {"stance", "rows", "qd", "tau", "kp", "kd", "t_contact_s" (planned, from the first row), "theta",
    "address" (the fit's info)}. Raises Infeasible if the posture or the stroke path cannot be reached."""
    T, K = TEMPLATES[bridge], kin(bridge)
    c, u, _, _ = shot_frame(ball, phi_deg, T["theta"], a, b)
    stance = stance_of(bridge, c, phi_deg)
    q_ready, q_addr, info = address(bridge, c, u, stance)
    if info["error"] > 0.003 or info["com"] > 0.02 or info["clear"] < 0.003:
        raise Infeasible(f"no address posture (IK error {info['error'] * 1000:.1f} mm, CoM {info['com'] * 1000:.0f} "
                         f"mm off, closest pair {info['clear'] * 1000:.1f} mm)")
    K.set(q_ready)
    feet = [K.pose("left_foot"), K.pose("right_foot")]
    Ru = ST._rot_from_x(u)
    lift = np.array([0.0, 0.0, 1.0])
    q_pre, _ = K.solve(q_addr, [[("cue_dome", c - (T["xi_a"] + 0.10) * u + 0.10 * lift, Ru, (0,), 1.0),
                                 ("groove", c - T["xi_g"] * u + 0.03 * lift, Ru, (0, 2), 1.0)]],
                       q_addr[K.qadr], iters=80, k_nom=0.02, frozen=["base"] + list(range(15)))
    xi_a, xi_b, xi_f = T["xi_a"], T["xi_b"], T["xi_f"]
    up = np.arange(xi_a, xi_b + 0.0101, 0.004)
    dn = np.arange(xi_a, xi_f - 0.0101, -0.004)
    P1, r1 = arm_path(K, q_addr, c, u, up, iters=30)
    P2, r2 = arm_path(K, q_addr, c, u, dn, iters=30)
    if max(r1.max(), r2.max()) > 0.002:
        raise Infeasible(f"the right arm cannot follow the cue line ({max(r1.max(), r2.max()) * 1000:.1f} mm off)")
    xis = np.r_[dn[::-1], up[1:]]
    spl = CubicSpline(xis, np.vstack([P2[::-1], P1[1:]])[:, R_ARM], axis=0)

    def at(xi):
        q = q_addr.copy()
        q[K.qadr[R_ARM]] = spl(xi)
        return q

    P = PHASES
    traj = [q_ready.copy()]
    traj += _segment(K, q_ready, q_pre, P["pre"], feet)
    traj += [traj[-1]] * int(round(P["pre_hold"] / DT))
    traj += _segment(K, q_pre, q_addr, P["address"], feet)
    traj += [q_addr.copy()] * int(round(P["address_hold"] / DT))
    n = int(round(P["backswing"] / DT))
    traj += [at(xi_a + float(minjerk(i / n)) * (xi_b - xi_a)) for i in range(1, n + 1)]
    traj += [at(xi_b)] * int(round(P["pause"] / DT))
    k_stroke = len(traj)
    _, xs, _, _, t_hit = stroke_profile(xi_b, V_cmd, xi_f=xi_f, dt=DT)
    traj += [at(x) for x in xs[1:]]
    traj += [traj[-1]] * int(round(P["after"] / DT))
    traj = np.array(traj)
    Q = traj[:, K.qadr]
    QD = np.gradient(Q, DT, axis=0)
    QDD = np.gradient(QD, DT, axis=0)
    mid = np.arange(1, len(Q) - 1, 2)                 # the middle of each 10 ms row
    arb = ST.world(bridge).arb
    tau = feedforward(K, traj[mid], Q[mid], QD[mid], QDD[mid])
    tau = np.clip(tau, -0.98 * arb.tau_max, 0.98 * arb.tau_max)
    tau[:10] *= np.linspace(0.0, 1.0, 10)[:, None]    # from CARRY's hold (no feed-forward) in 0.1 s
    rows = np.clip(Q[mid], K.lo, K.hi)
    rows[0] = ST.carry(bridge)                        # the first row continues CARRY's target
    step = 0.98 * arb.speed * ST.BODY.dt              # the joints' speed limits, row to row (the arbiter's check)
    for i in range(1, len(rows)):
        rows[i] = rows[i - 1] + np.clip(rows[i] - rows[i - 1], -step, step)
    qd = np.clip(QD[mid], -0.98 * arb.speed, 0.98 * arb.speed)
    return {"stance": stance, "rows": rows, "qd": qd, "tau": tau, "kp": GAINS[0].copy(), "kd": GAINS[1].copy(),
            "t_contact_s": k_stroke * DT + t_hit, "theta": T["theta"], "address": info, "q_address": q_addr}


# ---------------------------------------------------------------- the platform's API
def calibration(bridge: str) -> dict | None:
    """The stored speed calibration of a bridge ({"commanded": [...], "measured": [...], "v_max": ...}) or None."""
    try:
        return json.loads(CALIBRATION.read_text()).get(bridge)
    except FileNotFoundError:
        return None


def commanded(bridge: str, V: float) -> float:
    """The commanded speed that meets V at the contact (the calibration's inverse; V itself without one)."""
    cal = calibration(bridge)
    if not cal:
        return float(V)
    return float(np.interp(V, cal["measured"], cal["commanded"]))


def plan(pos: dict, phi: float, V: float, a: float, b: float, bridge: str) -> dict:
    """The stroke plan for a shot (stroke(), its speed calibrated), or Infeasible: no template for the bridge, the
    speed above the bridge's cap, the robot not clear of the table in CARRY at the stance, the address posture or
    the stroke unreachable, the robot, the cue or the bridge on the table or on a ball at address."""
    if bridge not in TEMPLATES:
        raise Infeasible(f"no bridge {bridge!r}")
    cal = calibration(bridge)
    if cal is None or cal.get("v_max") is None:
        raise Infeasible(f"no measured stroke for the {bridge} bridge (screen/measure_stroke.py)")
    if V > cal["v_max"]:
        raise Infeasible(f"speed {V:.2f} m/s above the {bridge} bridge's cap {cal['v_max']:.2f} m/s")
    if "cue" not in pos:
        raise Infeasible("no cue ball")
    p = stroke(bridge, pos["cue"], phi, commanded(bridge, V), a, b)
    why = ST.legal_stance(p["stance"], bridge)
    if why:
        raise Infeasible(f"stance: {why}")
    why = clear_at_address(bridge, p, pos)
    if why:
        raise Infeasible(f"address: {why}")
    return p


def clear_at_address(bridge: str, p: dict, pos: dict, gap: float = 0.005) -> str | None:
    """None if at address (the plan's posture) the robot, the cue and the bridge are `gap` clear of the table and of
    every ball, else why not."""
    W = ST.world(bridge)
    m, d = W.m, mujoco.MjData(W.m)
    q = p["q_address"]
    d.qpos[W.root:W.root + 7] = q[:7]
    d.qpos[W.arb.qadr] = q[kin(bridge).qadr]
    for e in W.eqs:
        grip.place(m, d, e)
    for bid, mc in W.mocap.items():
        xy = pos.get(bid)
        d.mocap_pos[mc] = ST.PARK if xy is None else (xy[0], xy[1], ST.BALL_Z)
    mujoco.mj_kinematics(m, d)
    others = [(t, m.geom(t).name) for t in W.table] + [(W.ball_geom[k], f"ball {k}") for k in pos if k in W.ball_geom]
    for i, g in enumerate(W.gid):
        for o, name in others:
            if mujoco.mj_geomDistance(m, d, int(g), int(o), gap * 2, None) < gap:
                return f"{W.parts[i]} within {gap * 1000:.0f} mm of {name}"
    return None


# ---------------------------------------------------------------- the fast check
@functools.lru_cache(maxsize=2)
def cloud(bridge: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The template's "reach model": points (and radii) of the robot, the cue and the bridge in the shot's frame
    (origin: the dome centre at the contact; x along the shot, y to its left, z up; b = 0), over CARRY at the stance,
    the address and the end of the backswing; and which points are the cue's front 0.1 m (they may be at the cue
    ball), and which are the cue's. From one IK solve (cached): every shot of the template has this posture, moved."""
    T, K = TEMPLATES[bridge], kin(bridge)
    c, u, _, _ = shot_frame((0.0, 0.0), 0.0, T["theta"])
    stance = stance_of(bridge, c, 0.0)
    q_ready, q_addr, _ = address(bridge, c, u, stance)
    P, _ = arm_path(K, q_addr, c, u, np.linspace(T["xi_a"], T["xi_b"], 6), iters=30)
    q_back = q_addr.copy()
    q_back[K.qadr] = P[-1]
    m, d = K.m, K.d
    pts, rad, front, cue = [], [], [], []
    for q in (q_ready, q_addr, q_back):
        K.set(q)
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            pair = any(g in (int(m.pair_geom1[i]), int(m.pair_geom2[i])) for i in range(m.npair))
            if not pair or m.body(b).name == "cue":
                continue
            Rg, xg = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = int(m.geom_dataid[g])
                v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                v = v[:: max(1, len(v) // 80)]
                pts.append(v @ Rg.T + xg)
                rad.append(np.zeros(len(v)))
                front.append(np.zeros(len(v), bool))
                cue.append(np.zeros(len(v), bool))
            else:                                     # the cue's cylinder, the bridge's boxes: their axis / centre
                half = m.geom_size[g]
                s = np.linspace(-1.0, 1.0, 9)[:, None]
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                    ax = int(np.argmax(half))
                    p = xg + s * half[ax] * Rg[:, ax]
                    r = np.full(len(s), float(np.sqrt(np.sum(np.delete(half, ax) ** 2))))
                else:
                    p = xg + s * half[1] * Rg[:, 2]
                    r = np.full(len(s), float(half[0]))
                pts.append(p)
                rad.append(r)
                front.append(np.zeros(len(s), bool))
                cue.append(np.zeros(len(s), bool))
        x = np.arange(ST.BUTT_X, ST.CAP_X, 0.01)              # the cue: its axis every 1 cm, the local radius
        Rc, xc = K.pose("cue_dome")[1], K.pose("cue_dome")[0]
        pts.append(xc + x[:, None] * Rc[:, 0])
        rad.append(ST.cue_radius(ST.TIP_R - x))
        front.append(x > -(0.1 + T["xi_b"]))
        cue.append(np.ones(len(x), bool))
    pts, rad, front, cue = np.vstack(pts), np.concatenate(rad), np.concatenate(front), np.concatenate(cue)
    return pts - c, rad, front, cue                   # the shot frame for phi = 0 is the world's axes


def feasible(pos: dict, phi: float, bridge: str, margin: float = 0.01, cue: bool = True) -> bool:
    """A fast check (no physics, ~1 ms) that the template can play the cue ball at pos along phi: the robot in CARRY,
    at address and at the backswing (cloud) clear of the table body (below the cloth over the outline, below the rail
    top over the rails) and of every ball but the cue ball's front. Speed and spin are not checked (plan does).
    cue=False leaves the cue out (where the body alone could stand: a diagnostic)."""
    if bridge not in TEMPLATES or "cue" not in pos:
        return False
    T = TEMPLATES[bridge]
    pts, rad, front, is_cue = cloud(bridge)
    if not cue:
        pts, rad, front = pts[~is_cue], rad[~is_cue], front[~is_cue]
    c, _, _, _ = shot_frame(pos["cue"], phi, T["theta"])
    ph = math.radians(phi)
    Rz = np.array([[math.cos(ph), -math.sin(ph), 0.0], [math.sin(ph), math.cos(ph), 0.0], [0.0, 0.0, 1.0]])
    w = pts @ Rz.T + c
    r = rad + margin
    x0, x1, y0, y1 = ST.OUTLINE
    inside = (w[:, 0] > x0 - r) & (w[:, 0] < x1 + r) & (w[:, 1] > y0 - r) & (w[:, 1] < y1 + r)
    on_rail = ~((w[:, 0] > r) & (w[:, 0] < ST.W - r) & (w[:, 1] > r) & (w[:, 1] < ST.L - r))
    if np.any(inside & (w[:, 2] - r < ST.CLOTH_Z)) or np.any(inside & on_rail & (w[:, 2] - r < ST.RAIL_TOP)):
        return False
    for k, xy in pos.items():
        dd = np.linalg.norm(w - np.array([xy[0], xy[1], ST.BALL_Z]), axis=1) - r - ST.R
        if np.any((dd < 0) & ~front if k == "cue" else dd < 0):
            return False
    return True


def reachable(cue, phi_deg: float, balls: dict) -> bool:
    """Whether either bridge's template can play the cue ball at cue (x, y) along phi among balls (feasible)."""
    pos = {k: v for k, v in balls.items() if k != "cue"}
    pos["cue"] = (float(cue[0]), float(cue[1]))
    return any(feasible(pos, phi_deg, b) for b in BRIDGES)
