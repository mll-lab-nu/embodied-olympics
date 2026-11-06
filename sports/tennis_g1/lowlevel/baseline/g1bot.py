"""The scripted baseline G1 player of tennis_g1 (PLACEHOLDER opponent and the first feasibility data; not the B9
upper bound). It uses only what a seat's toolkit gives (numpy, MuJoCo, the robot-only model and simulator
seat/lib/g1_robot_sim.py, the kinematics library bodies/control/kinematics.py) plus its own ball model (ballmodel.py,
the published physics), and reads one view per decision (own frame):

    snap = {k, point, role, half, serve_phase, serve {phase, open_k, deadline_k, toss, ...}, expect, ball_id,
            ball {p, v, w, mode, k} (the platform side: the true state, a declared privilege; a camera player: its
            estimate), robot {q, qd, target, pelvis, pelvis_vel, quat, yaw, racket_pos, ..., blocked, legs}}
    Bot.decide(snap) -> [commands]   (joints / walk / toss, taking effect at snap.k + 1)

How it plays (a swing = joint rows for the waist's yaw and the right arm, the legs held stiff at the body's stand
gains: no walker during a stroke):
  the swing  the contact pose by IK (position and face normal; the shoulder's roll kept off the torso), an arc about
             the body's vertical axis through it with the face turning with it (the speed whose normal part the
             impact law needs: the strings' restitution with its own effective mass at the contact), rows by
             speed-limited differential IK (0.85 x the joints' limits), checked for self-collision, the targets
             offset by gravity, then LEARNT: iterative learning control on rehearsals in the toolkit's robot-only
             simulator from the robot's own state (ILC on the waist, shoulder, elbow and wrist roll; the wrist's pitch
             and yaw, 5 N m motors, saturate and are left alone)
  serve      at its spot: the arm to the swing's backswing first; then the swing, rehearsed without the ball, and the
             toss that brings the ball to the strings at the instant of the racket's path that would send it nearest
             the target (deep in the service court diagonally opposite); up to SERVE_ITERS rehearsals with the ball,
             each correcting the aimed velocity
  return     the ball's flight predicted; the earliest contact after its bounce at 0.35-1.00 m it can walk to
             (FALCON: 0.75 m/s ahead, 0.42-0.46 m/s sideways measured); the stance with the contact at its forehand;
             the swing aimed at the middle of the opponent's court, rehearsed with the ball (REHEARSALS)
  between    back to a spot behind its baseline, the racket to the ready pose
What it achieves is measured, not assumed (WORKLOG): with the junior racket the rehearsals predict the match's hit to a
few cm/s (the same deterministic physics) but the aim does not converge reliably; with ATHLETE's racket (the default
since 2026-10-21 16:20: 0.30 kg at the head centre) few swings pass its rehearsals (the head whips the 5 N m wrist
past its speed limit, the learning leaves 0.45-1.0 rad of shoulder error even at 30 % speed): one serve in a game, at
a racket speed of 2.7 m/s; most serves end in undue delay.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent.parent / "seat" / "lib", Path("/opt/ro/lib"), Path("/opt/ro")):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))

import ballmodel as BM  # noqa: E402

DT = 0.01
WAIST_YAW = 12
RARM = list(range(22, 29))
SWING_J = [WAIST_YAW] + RARM                       # the swing's joints (indices in the 29)
UPPER = list(range(12, 29))                        # the 17 upper-body columns of a joints command
KP_UP = np.array([500.0, 500.0, 500.0] + [300.0, 300.0, 300.0, 300.0, 100.0, 60.0, 60.0] + [400.0] * 7)
KP_FULL = np.r_[np.zeros(12), [500.0, 500.0, 500.0], [300.0, 300.0, 300.0, 300.0, 100.0, 60.0, 60.0], [400.0] * 7]
KD_UP = np.array([15.0, 15.0, 15.0] + [6.0, 6.0, 6.0, 6.0, 2.0, 1.0, 1.0] + [10.0] * 7)
T_SWING = 0.25                                     # backswing -> contact
T_FOLLOW = 0.25                                    # contact -> follow-through end
T_PREP_MIN = 0.30                                  # ready -> backswing (min-jerk) at least
PREP_STEPS = 60                                    # ready -> backswing in at most 0.6 s, then held
ILC_ITERS, ILC_GAIN, ILC_TOL = 6, 0.8, 0.025          # the swing's learning (rehearsals)
FF_VEL, FF_ACC = 0.0, 0.0                          # the inverse dynamics' velocity / acceleration terms in the
                                                   # offsets: none (gravity only; the learning corrects the rest)
LEG_KP = [700.0, 700.0, 500.0, 900.0, 300.0, 300.0] * 2   # its legs held during a stroke (the body's stand gains,
LEG_KD = [12.0, 12.0, 8.0, 15.0, 6.0, 6.0] * 2            # body.toml [lowlevel.handover]): no walker in a stroke
KP29 = np.r_[LEG_KP, [500.0, 500.0, 500.0], [300.0, 300.0, 300.0, 300.0, 100.0, 60.0, 60.0], [400.0] * 7]
KD29 = np.r_[LEG_KD, [15.0, 15.0, 15.0], [6.0, 6.0, 6.0, 6.0, 2.0, 1.0, 1.0], [10.0] * 7]
CONTACT_Z = (0.35, 1.00)                           # the contact heights it takes
FH_OFFSET = np.array([0.65, 0.35])                 # the strings' centre at contact from the pelvis (right, ahead)
WALK_V = np.array([0.70, 0.40])                    # its planning speeds (ahead, sideways), below FALCON's measured
SERVE_TOSS = dict(off=np.array([0.65, 0.35]), z=0.90, height=0.35, contact_z=0.90)   # the serve's toss
RECEIVE_X, RECEIVE_Y = 0.25, 0.70                  # its receiving spot (x: towards the box; y: of the half-length)
WALK_MIN = 0.25                                    # FALCON's dead band is 0.2 (body.toml [walk.falcon])
SWING_LIM = np.array([1.0] + [np.inf] * 7)          # the waist's yaw within +-1 rad (balance)
SWING_HI = np.array([1.0, np.inf, -0.15] + [np.inf] * 5)   # the shoulder's roll kept out from the torso
IK_WINV = np.array([0.5, 1.0, 1.0, 1.0, 1.0, 0.8, 0.4, 0.4])   # the IK prefers the waist, shoulder and elbow to the
                                                             # wrist (its pitch and yaw motors give 5 N m)
REHEARSALS = 4
SERVE_ITERS = 6
SCALES = (1.0, 0.75, 0.55, 0.4, 0.3)               # the swing's speed scales tried
STRUNG = (0.1235, 0.163)                           # the strung area's half axes (/spec racket)
# forehand seeds of the swing joints (29 wide; only SWING_J used): the racket out to the right, the face forward
FH_SEEDS = []
for _arm in ([-0.2, -0.5, 0.3, 0.8, 0.3, 0.0, 0.3], [-0.6, -0.4, 0.6, 1.0, -0.5, 0.2, 0.5],
             [0.2, -0.6, 0.0, 0.5, 0.8, -0.3, 0.0]):
    _q = np.zeros(29)
    _q[22:29] = _arm
    FH_SEEDS.append(_q)


def min_jerk(a, b, s):
    s = np.clip(s, 0.0, 1.0)
    return a + (b - a) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)


def hermite(q0, v0, q1, v1, T, t):
    s = np.clip(t / T, 0.0, 1.0)
    h00 = 2 * s ** 3 - 3 * s ** 2 + 1
    h10 = s ** 3 - 2 * s ** 2 + s
    h01 = -2 * s ** 3 + 3 * s ** 2
    h11 = s ** 3 - s ** 2
    d00 = (6 * s ** 2 - 6 * s) / T
    d10 = 3 * s ** 2 - 4 * s + 1
    d01 = (-6 * s ** 2 + 6 * s) / T
    d11 = 3 * s ** 2 - 2 * s
    return h00 * q0 + h10 * T * v0 + h01 * q1 + h11 * T * v1, d00 * q0 + d10 * v0 + d01 * q1 + d11 * v1


def frame_of(normal, shaft):
    z = np.asarray(shaft, float)
    z = z / np.linalg.norm(z)
    x = np.asarray(normal, float)
    x = x - (x @ z) * z
    x = x / np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


def yaw_quat(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


class Robot:
    """The robot-only model (kinematics, effective mass) and its simulator (rehearsals)."""

    def __init__(self):
        import g1_robot_sim as S
        from bodies.control.kinematics import Kinematics
        self.S = S
        xml = S.robot_xml(0.0, 0.0, math.pi / 2)
        fd, path = tempfile.mkstemp(suffix=".xml", prefix="g1bot_")
        with os.fdopen(fd, "w") as f:
            f.write(xml)
        try:
            self.K = Kinematics(path)
        finally:
            os.unlink(path)
        self.sim = S.RobotSim(xml=xml)
        import mujoco as mj
        self.mj = mj
        m = self.K.m
        self.hand = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "hand")
        self.vlim = np.array(self.sim.arb.speed, float)
        self.lo, self.hi = self.K.lo.copy(), self.K.hi.copy()

    def ik(self, pelvis, yaw, q0, c, R, iters=40):
        """The swing joints (waist yaw, right arm) putting the strings' centre at c with the face normal R[:, 0] (the
        shaft free): damped least squares on 5 rows (position, the normal's two tilts), from q0 and two forehand seeds;
        returns (q, position error, normal error in degrees) of the best."""
        best = None
        for seed in (q0, *FH_SEEDS):
            q = np.asarray(q0, float).copy()
            q[SWING_J] = np.asarray(seed, float)[SWING_J]
            q, err, ang = self._ik1(pelvis, yaw, q, np.asarray(c, float), np.asarray(R, float)[:, 0], iters)
            if best is None or err + ang / 100.0 < best[1] + best[2] / 100.0:
                best = (q, err, ang)
            if err < 0.01 and ang < 3.0:
                break
        return best

    def _ik1(self, pelvis, yaw, q, c, n_t, iters, max_dq=None):
        """Damped least squares from q (max_dq: the total change per joint is clipped to it: a row's speed limit)."""
        K = self.K
        J = np.array(SWING_J)
        quat = yaw_quat(yaw)
        lo, hi = np.maximum(self.lo[J] + 0.15, -SWING_LIM), np.minimum(self.hi[J] - 0.15, SWING_HI)
        q_start = q[J].copy()
        if max_dq is not None:
            lo, hi = np.maximum(lo, q_start - max_dq), np.minimum(hi, q_start + max_dq)
        for _ in range(iters):
            K.set_state(pelvis, quat, q)
            p, Rg = K.site_pose("hand_center")
            n = Rg[:, 0]
            ep = c - p
            er = np.cross(n, n_t)
            Jp, Jr = K.site_jacobian("hand_center", joints=J)
            A = np.vstack([Jp, 0.5 * Jr])
            e = np.r_[ep, 0.5 * er]
            Wi = IK_WINV
            dq = Wi * (A.T @ np.linalg.solve((A * Wi) @ A.T + 2e-3 * np.eye(6), e))
            mx = np.abs(dq).max()
            if mx > 0.3:
                dq *= 0.3 / mx
            q[J] = np.clip(q[J] + dq, lo, hi)
        K.set_state(pelvis, quat, q)
        p, Rg = K.site_pose("hand_center")
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(Rg[:, 0] @ n_t)))))
        return q, float(np.linalg.norm(p - c)), ang

    def feedforward(self, Q, QD, pelvis, yaw):
        """The rows' targets offset by the torques the motion needs (inverse dynamics of the robot-only model, the
        pelvis held): q_cmd = q + tau / kp on the upper body (no feed-forward torque is allowed: the PD's own error
        carries it), the offsets within +-0.6 rad."""
        mj, m, d = self.mj, self.K.m, self.K.d
        K = self.K
        out = []
        n = len(Q)
        quat = yaw_quat(yaw)
        for i in range(n):
            qdd = (QD[min(i + 1, n - 1)] - QD[max(i - 1, 0)]) / (DT * (min(i + 1, n - 1) - max(i - 1, 0) or 1))
            d.qpos[K.fq:K.fq + 3] = pelvis
            d.qpos[K.fq + 3:K.fq + 7] = quat
            d.qpos[K.qadr] = Q[i]
            d.qvel[:] = 0.0
            d.qvel[K.vadr] = QD[i] * FF_VEL
            d.qacc[:] = 0.0
            d.qacc[K.vadr] = qdd * FF_ACC
            mj.mj_inverse(m, d)
            tau = d.qfrc_inverse[K.vadr]
            q = np.asarray(Q[i], float).copy()
            q[12:29] += np.clip(tau[12:29] / KP_FULL[12:29], -0.3, 0.3)
            out.append(q)
        return out

    def min_self(self, Q, pelvis, yaw) -> float:
        """The smallest self-collision distance over the poses Q (the library's pairs)."""
        K = self.K
        quat = yaw_quat(yaw)
        out = 1.0
        for q in Q:
            K.set_state(pelvis, quat, q)
            out = min(out, float(K.min_self_distance()[0]))
        return out

    def jacobian(self):
        Jp, _ = self.K.site_jacobian("hand_center", joints=np.array(SWING_J))
        return Jp

    def effective_mass(self, n):
        """The robot's effective mass at the strings' centre along n (pelvis free: the whole floating robot)."""
        mj, m, d = self.mj, self.K.m, self.K.d
        p = d.site_xpos[self.K._sid("hand_center")]
        jp = np.zeros((3, m.nv))
        mj.mj_jac(m, d, jp, None, p, self.hand)
        y = jp.T @ n
        x = np.zeros(m.nv)
        mj.mj_solveM(m, d, x.reshape(1, -1), y.reshape(1, -1))
        return 1.0 / max(float(y @ x), 1e-9)


class Bot:
    def __init__(self, level=1, seed=0, privileged=True, spec=None):
        self.level, self.seed, self.privileged = int(level), int(seed), bool(privileged)
        self.spec = spec or default_spec()
        c = self.spec["court"]
        self.court_x, self.court_y = float(c["singles_half_width"]), float(c["half_length"])
        self.service_y = float(c["service_line"])
        self.bm = BM.BallModel.from_spec(self.spec)
        self.e_strings = float(self.spec["racket"]["e_strings"])
        self.strung = tuple(self.spec["racket"].get("strung_half_axes_m") or STRUNG)
        self.ball_r = float(self.spec["ball"]["radius_m"])
        self.ready_q = np.asarray(self.spec["ready_pose"], float)
        self.R = None
        self.dry = False
        self.serve_qb = None
        self.dbg = []
        self.point = None
        self.stats = {"decisions": 0, "serves_planned": 0, "returns_planned": 0, "no_contact": 0, "ik_fail": 0,
                      "rehearsals": 0, "planned_racket_speed": [], "rehearsed_racket_speed": []}
        self._reset()

    def _robot(self):
        if self.R is None:
            self.R = Robot()
        return self.R

    def _reset(self):
        self.tossed = None                 # (k of the serve's plan, serve_no) of this point
        self.prep = None                   # (k the arm is at the serve's backswing, serve_no)
        self.toss_cmd = None
        self.ball_plan = None              # the ball the current plan is for: (ball_id, contact k, ...)
        self.swing_sent = None             # the step its swing rows end
        self.walk_cmd = None
        self.walk_goal = None
        self.home = None

    # ------------------------------------------------------------------ decide
    def decide(self, snap) -> list:
        self.stats["decisions"] += 1
        if snap["point"] != self.point:
            self.point = snap["point"]
            self._reset()
        rob = snap["robot"]
        if rob.get("blocked") or rob.get("fallen"):
            return []
        k = int(snap["k"])
        if snap["role"] == "server" and snap["serve_phase"] and snap["state"] in ("ready", "rest", "toss"):
            return self._serve(snap, k)
        if snap["expect"] == "you" and snap["state"] in ("live", "toss") and snap["ball"]["mode"] == "live":
            return self._receive(snap, k)
        return self._recover(snap, k)

    # ------------------------------------------------------------------ the serve
    def _serve(self, snap, k):
        """Two stages: the arm to the serve's backswing (planned without the ball) and the robot settled; then the toss
        and the swing together (the plan from the robot's state then)."""
        sv = snap["serve"]
        rob = snap["robot"]
        if sv["phase"] != "open" or sv["toss"] is not None:
            return []
        if self.swing_sent is not None and k <= self.swing_sent:
            return []                                       # a swing (with or without its toss) is under way
        spot = np.asarray(snap.get("spot") or rob["pelvis"][:2], float)
        if float(np.linalg.norm(np.asarray(rob["pelvis"][:2], float) - spot)) > 0.20 or \
                abs(float(rob["yaw"]) - math.pi / 2) > 0.25:
            self.prep = None                                # back to the spot first (a stroke may have moved it)
            return self._walk_to(rob, k, spot)
        if self.walk_cmd is not None and any(self.walk_cmd) and rob.get("legs") == "walk":
            return self._walk_to(rob, k, None)
        if self.prep is None or self.prep[1] != sv["serve_no"] or (self.tossed is not None and k > self.swing_sent):
            plan = self._serve_plan(snap, k, dry=True)
            if plan is None:
                return []
            rows = plan["q"]
            qb = np.asarray(rows[-1], float)
            q_now = np.asarray(rob["target"], float)[12:29]
            prep = [min_jerk(q_now, self.serve_qb if self.serve_qb is not None else qb, (i + 1) / 50.0)
                    for i in range(50)]
            self.serve_qb = qb if self.serve_qb is None else self.serve_qb
            self.prep = (k + 50, sv["serve_no"])
            self.tossed = None
            self.swing_sent = None
            return [{"type": "joints", "q": [[round(float(x), 5) for x in r] for r in prep],
                     "kp": KP_UP.tolist(), "kd": KD_UP.tolist(), "walk": [0.0, 0.0, 0.0]}]
        if k < self.prep[0] + 20:
            return []
        if float(np.hypot(*np.asarray(rob["pelvis_vel"], float)[:2])) > 0.12 and \
                sv["deadline_k"] - k > 120:
            return []                                       # settle (the toss needs the server at rest)
        plan = self._serve_plan(snap, k)
        self.tossed = (k, sv["serve_no"])
        if plan is None:
            self.swing_sent = k + 30
            return []
        self.stats["serves_planned"] += 1
        return [self.toss_cmd, plan]

    def _serve_plan(self, snap, k, dry=False):
        """The serve's swing for a toss sent now (dry: only its backswing, the swing's first rows)."""
        sv = snap["serve"]
        rob = snap["robot"]
        pel = np.asarray(rob["pelvis"], float)
        yaw = float(rob["yaw"])
        sgn = 1.0 if snap["half"] == "right" else -1.0
        T = SERVE_TOSS
        off = T["off"]
        toss_p = np.array([pel[0] + off[0], pel[1] + off[1], T["z"]])
        toss_p[1] = min(toss_p[1], -self.court_y - self.ball_r - 0.02)
        vz = self.bm.toss_vz(T["height"])
        W = []
        P, V, _, _ = self.bm.rollout(toss_p, (0.0, 0.0, vz), (0.0, 0.0, 0.0), n_max=3000, stop_bounces=1, spins=W)
        idx = next((i for i in range(len(P)) if V[i][2] < 0 and P[i][2] <= T["contact_z"]), None)
        if idx is None:
            return None
        k_proj = k + 1 + 10
        k_c = k_proj + int(round((idx + 1) * 0.001 / DT))
        p_c, v_in = P[idx], V[idx]
        target = np.array([-sgn * self.court_x * 0.45, self.service_y * 0.62, 0.0])
        v_out = self._aim(p_c, target, max_speed=14.0)
        if v_out is None:
            return None
        rest = (k_proj - k) * 10                            # ms from the snapshot to the projection

        def ball_at(i):
            if i <= rest:
                return toss_p, np.zeros(3), np.zeros(3)
            j = i - rest - 1
            return (P[j], V[j], np.asarray(W[j])) if j < len(P) and j < len(W) else (None, None, None)

        def inside(x, y):
            return (-self.court_x <= sgn * x <= 0.0) and 0.0 < y <= self.service_y

        if dry:
            self.dry = True
            try:
                pl = self._plan(rob, k, p_c, v_in, v_out, k_c, pel[:2], yaw)
            finally:
                self.dry = False
            if pl is None:
                return None
            rows = pl[0]
            n_hold = len(rows) - int(round((T_SWING + T_FOLLOW) / DT)) - 1
            return {"q": [r[12:29] for r in rows[:max(n_hold, 1)]]}
        # "toss to the racket": the swing first, then the toss that brings the ball to the strings at the swing's
        # fastest instant near the planned contact (the toss device can place it anywhere within its reach)
        best = None
        v_aim = np.asarray(v_out, float).copy()
        for it in range(SERVE_ITERS):
            pl = self._plan(rob, k, p_c, v_in, v_aim, k_c, pel[:2], yaw)
            if pl is None:
                break
            rows, qd_rows, info = pl
            path = self._racket_path(rob, rows, qd_rows)
            i_c = (k_c - k) * 10
            win = [x for x in path if abs(x[0] - i_c) <= 80]
            if not win:
                break
            i_s, c_s, n_s, v_s = self._best_instant(win, target, inside)
            want = c_s + n_s * (self.ball_r + 0.012)
            toss = self._toss_for(want, i_s - rest, pel)
            if toss is None:
                break
            tp, th, P2, V2, W2 = toss

            def ball_at2(i, tp=tp, P2=P2, V2=V2, W2=W2):
                if i <= rest:
                    return tp, np.zeros(3), np.zeros(3)
                j = i - rest - 1
                return (P2[j], V2[j], np.asarray(W2[j])) if j < len(P2) and j < len(W2) else (None, None, None)
            res = self._rehearse(rob, rows, qd_rows, k, ball_at2)
            self.stats["rehearsals"] += 1
            land = res["land"]
            err = 9.0 if res["hit"] is None else (5.0 if land is None else float(np.hypot(land[0] - target[0],
                                                  land[1] - target[1])) + (0.0 if inside(*land) else 3.0))
            err += 6.0 if res.get("double") else 0.0
            if best is None or err < best[0]:
                best = (err, rows, qd_rows, info, res, tp, th)
            if res["hit"] is None or (land is not None and inside(*land) and err < 0.8):
                break
            v_aim = self._reaim(v_aim, v_out, np.asarray(res["hit"]["v_out"], float))
        if best is None:
            return None
        err, rows, qd_rows, info, res, tp, th = best
        self.toss_cmd = {"type": "toss", "pos": [round(float(x), 5) for x in tp], "height": round(float(th), 4)}
        self.stats["planned_racket_speed"].append(round(info["v_r"], 3))
        if res["hit"] is not None:
            self.stats["rehearsed_racket_speed"].append(round(float(res["hit"]["racket_speed"]), 3))
        self.swing_sent = k + len(rows)
        self.last_plan = {"k": k, "k_c": k_c, "rehearsal": None if res["hit"] is None else
                          {"hit_k": round(k + res["hit"]["i"] / 10.0, 1), "racket": round(res["hit"]["racket_speed"], 2),
                           "v_out": np.round(res["hit"]["v_out"], 2).tolist(), "land": res["land"]}}
        return {"type": "joints", "q": [[round(float(x), 5) for x in r] for r in rows],
                "qd": [[round(float(x), 4) for x in r] for r in qd_rows],
                "kp": KP29.tolist(), "kd": KD29.tolist()}

    @staticmethod
    def _reaim(v_aim, v_want, v_got):
        """The next aim: the aimed velocity turned (azimuth and elevation) and scaled by the error of the rehearsed
        exit velocity against the one wanted (a secant step on the direction, a ratio on the speed)."""
        def sph(v):
            return math.atan2(v[1], v[0]), math.atan2(v[2], math.hypot(v[0], v[1])), float(np.linalg.norm(v))
        a0, e0, s0 = sph(v_aim)
        aw, ew, sw = sph(v_want)
        ag, eg, sg = sph(v_got)
        da = (aw - ag + math.pi) % (2 * math.pi) - math.pi
        a, e = a0 + 0.9 * da, float(np.clip(e0 + 0.9 * (ew - eg), -0.6, 1.3))
        s = float(np.clip(s0 * (sw / max(sg, 0.5)) ** 0.9, 2.0, 16.0))
        return s * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])

    def _best_instant(self, win, target, inside):
        """The instant of the racket's path whose strings would send a dropped ball (falling at 2.5 m/s) nearest the
        target (in the area first), predicted by the impact law with a typical apparent restitution."""
        best = None
        v_in = np.array([0.0, 0.0, -2.5])
        for x in win[::2]:
            i, c, n, v = x
            u = v_in - v
            if float(u @ n) >= -0.5:
                continue
            u2, w2 = self.bm.impact(tuple(u), (0.0, 0.0, 0.0), tuple(n), 0.42, 0.4)
            v_out = np.asarray(u2) + v
            land, clear, _ = self.bm.landing(c + n * self.ball_r, v_out, w2)
            if land is None:
                continue
            e = float(np.hypot(land[0] - target[0], land[1] - target[1])) + (0.0 if inside(*land) else 3.0)
            if best is None or e < best[0]:
                best = (e, x)
        if best is None:
            return max(win, key=lambda x: float(np.linalg.norm(x[3])))
        return best[1]

    def _racket_path(self, rob, rows, qd_rows):
        """The strings' centre, normal and velocity at every 1 ms of the swing in the robot-only simulator:
        [(ms after the snapshot, centre, normal, velocity)]."""
        R = self._robot()
        sim = R.sim
        out = []
        try:
            self._start(sim, rob)
            if sim.command(q=rows, qd=qd_rows, kp=KP29, kd=KD29):
                return out
        except Exception:  # noqa: BLE001
            return out
        st = {"i": 10}

        def each(_s):
            st["i"] += 1
            c, v, n, _ = sim.racket()
            out.append((st["i"], c, n, v))
        for _ in range(len(rows)):
            sim.step(1, each=each)
        return out

    def _toss_for(self, want, t_ms, pel):
        """The toss (pos, height, its flight P, V, W) whose ball centre is at `want` t_ms after the projection, on
        its way down; within the device's reach (behind the baseline, 0.3-1.9 m high, 0.9 m of the pelvis)."""
        if t_ms < 60:
            return None
        xy = np.asarray(want[:2], float).copy()
        xy[1] = min(xy[1], -self.court_y - self.ball_r - 0.01)
        if float(np.hypot(*(xy - np.asarray(pel[:2], float)))) > 0.88:
            return None
        z_w = float(want[2])
        t = t_ms * 0.001
        best = None
        for z0 in (z_w + 0.02, z_w + 0.15, z_w + 0.3):
            if not 0.3 <= z0 <= 1.9:
                continue
            lo, hi = 0.0, 1.5
            for _ in range(30):                             # the ball's height at t rises with the toss height
                h = 0.5 * (lo + hi)
                z_t = self._toss_z(z0, h, t_ms)
                lo, hi = (h, hi) if z_t < z_w else (lo, h)
            h = 0.5 * (lo + hi)
            if abs(self._toss_z(z0, h, t_ms) - z_w) < 0.01 and self._toss_vz_sign(z0, h, t_ms) < 0:
                best = (z0, h)
                break
        if best is None:
            return None
        z0, h = best
        tp = np.array([xy[0], xy[1], z0])
        W = []
        P, V, _, _ = self.bm.rollout(tp, (0.0, 0.0, self.bm.toss_vz(h)), (0.0, 0.0, 0.0), n_max=3000, stop_bounces=1,
                                     spins=W)
        return tp, h, P, V, W

    def _toss_z(self, z0, h, t_ms):
        P, V, _, _ = self.bm.rollout((0.0, -20.0, z0 + 10.0), (0.0, 0.0, self.bm.toss_vz(h)), (0.0, 0.0, 0.0),
                                     n_max=int(t_ms), stop_bounces=1)
        return float(P[-1][2]) - 10.0 if len(P) else z0

    def _toss_vz_sign(self, z0, h, t_ms):
        P, V, _, _ = self.bm.rollout((0.0, -20.0, z0 + 10.0), (0.0, 0.0, self.bm.toss_vz(h)), (0.0, 0.0, 0.0),
                                     n_max=int(t_ms), stop_bounces=1)
        return float(V[-1][2]) if len(V) else 0.0

    # ------------------------------------------------------------------ receiving
    def _receive(self, snap, k):
        b = snap["ball"]
        p, v, w = (np.asarray(b[x], float) for x in ("p", "v", "w"))
        rob = snap["robot"]
        pel = np.asarray(rob["pelvis"], float)
        yaw = float(rob["yaw"])
        bid = snap["ball_id"]
        if self.swing_sent is not None and self.ball_plan is not None and self.ball_plan[0] == bid:
            if k <= self.swing_sent:
                return self._walk_to(rob, k, None)          # the swing is under way: stand still
        need_new = self.ball_plan is None or self.ball_plan[0] != bid
        Ws = []
        P, V, bounces, net = self.bm.rollout(p, v, w, n_max=3500, stop_bounces=2, spins=Ws)
        self.flight = (k, P, V, Ws)
        if need_new or (k - self.ball_plan[3] >= 10 and self.swing_sent is None):
            choice = self._contact(P, V, bounces, net, pel[:2], k)
            if choice is None:
                self.stats["no_contact"] += 1
                self.ball_plan = (bid, None, None, k)
                return self._walk_to(rob, k, None)
            k_c, p_c, v_in = choice
            stance = p_c[:2] - FH_OFFSET * np.array([1.0, 1.0])
            if need_new:
                self.swing_sent = None
            self.ball_plan = (bid, k_c, (p_c, v_in), k)
            self.walk_goal = stance
        bid, k_c, pc, _ = self.ball_plan
        if k_c is None:
            return self._walk_to(rob, k, None)
        p_c, v_in = pc
        lead = int(round((T_SWING + T_PREP_MIN + 0.12) / DT))
        if self.swing_sent is None and k_c - k <= lead:
            target = np.array([0.0, self.court_y * 0.55, 0.0])
            v_out = self._aim(p_c, target, max_speed=16.0)
            cmds = self._walk_to(rob, k, None, force=True)
            kf, P, V, Ws = self.flight

            def ball_at(i):
                j = i - 1
                return (P[j], V[j], np.asarray(Ws[j])) if 0 <= j < len(P) and j < len(Ws) else (None, None, None)

            def inside(x, y):
                return abs(x) <= self.court_x and 0.0 < y <= self.court_y

            if v_out is not None:
                plan = self._swing(snap, k, p_c, v_in, v_out, k_c, pel[:2], yaw, ball_at, target, inside)
                if plan is not None:
                    self.stats["returns_planned"] += 1
                    plan["walk"] = [0.0, 0.0, 0.0]
                    return [plan]
            self.swing_sent = k_c + int(T_FOLLOW / DT)
            return cmds
        if self.swing_sent is None and k_c - k <= lead + 25:
            return self._walk_to(rob, k, None)              # stop walking before the swing
        return self._walk_to(rob, k, self.walk_goal)

    def _contact(self, P, V, bounces, net, pel_xy, k):
        """The earliest contact after the bounce on its side it can walk to: (k_c, ball centre, velocity)."""
        if net or not bounces:
            return None
        i_b, bx, by = bounces[0]
        if by > 0:                                          # it bounces on the opponent's side: none to play
            return None
        i_end = bounces[1][0] if len(bounces) > 1 else len(P) - 1
        best = None
        for i in range(i_b + 30, i_end, 10):
            z = P[i][2]
            if not (CONTACT_Z[0] <= z <= CONTACT_Z[1]) or P[i][1] > -0.5:
                continue
            stance = P[i][:2] - FH_OFFSET
            dx, dy = abs(stance[0] - pel_xy[0]), abs(stance[1] - pel_xy[1])
            t_walk = dx / WALK_V[1] + dy / WALK_V[0] + 0.35
            t = (i + 1) * 0.001
            slack = t - (t_walk + 0.15)
            if slack >= 0:
                return k + int(round(t / DT)), P[i].copy(), V[i].copy()
            if best is None or slack > best[0]:
                best = (slack, k + int(round(t / DT)), P[i].copy(), V[i].copy())
        return None if best is None else best[1:]

    def _walk_to(self, rob, k, goal, force=False):
        """FALCON's velocity command towards goal (own frame), or a stop."""
        if goal is None:
            cmd = [0.0, 0.0, 0.0]
        else:
            pel = np.asarray(rob["pelvis"], float)
            yaw = float(rob["yaw"])
            e = np.asarray(goal, float) - pel[:2]
            c, s = math.cos(yaw), math.sin(yaw)
            fwd, left = e[0] * c + e[1] * s, -e[0] * s + e[1] * c          # in the robot's frame
            vx = float(np.clip(1.6 * fwd, -0.8, 0.8)) if abs(fwd) > 0.06 else 0.0
            vy = float(np.clip(1.6 * left, -0.5, 0.5)) if abs(left) > 0.06 else 0.0
            sp = math.hypot(vx, vy)
            if 0.0 < sp < WALK_MIN:                         # FALCON stands for a speed below 0.2 m/s
                vx, vy = vx * WALK_MIN / sp, vy * WALK_MIN / sp
            dyaw = (math.pi / 2 - yaw + math.pi) % (2 * math.pi) - math.pi
            wz = float(np.clip(1.5 * dyaw, -0.8, 0.8)) if abs(dyaw) > 0.08 else 0.0
            if 0.0 < abs(wz) < WALK_MIN:
                wz = math.copysign(WALK_MIN, wz)
            cmd = [round(vx, 3), round(vy, 3), round(wz, 3)]
        if not force and cmd == self.walk_cmd and rob.get("legs") == "walk":
            return []
        self.walk_cmd = cmd
        return [{"type": "walk", "v": cmd}]

    def _recover(self, snap, k):
        rob = snap["robot"]
        out = []
        if self.swing_sent is not None and k > self.swing_sent:
            q_now = np.asarray(rob["target"], float)
            rows = [min_jerk(q_now[12:29], self.ready_q[12:29], (i + 1) / 60.0) for i in range(60)]
            out.append({"type": "joints", "q": [[round(float(x), 5) for x in r] for r in rows],
                        "kp": KP_UP.tolist(), "kd": KD_UP.tolist()})
            self.swing_sent = None
        if snap["role"] == "receiver" and snap["serve_phase"]:
            sgn = 1.0 if snap["half"] == "right" else -1.0  # the red ball bounces low: receive inside the court
            goal = np.array([sgn * RECEIVE_X * self.court_x, -RECEIVE_Y * self.court_y])
        else:
            goal = np.array([0.0, -RECEIVE_Y * self.court_y])
        if snap["state"] in ("live", "toss", "ready", "rest"):
            out += self._walk_to(rob, k, goal)
        else:
            out += self._walk_to(rob, k, None)
        return out

    # ------------------------------------------------------------------ aiming and swinging
    def _aim(self, p_c, target, max_speed=16.0):
        """The slowest outgoing velocity (from p_c) that lands near target clearing the net by 0.15 m or more."""
        p_c = np.asarray(p_c, float)
        d = np.asarray(target, float)[:2] - p_c[:2]
        az = math.atan2(d[1], d[0])
        dist = float(np.linalg.norm(d))
        best = None
        for el in np.radians(np.arange(-4.0, 53.0, 3.0)):
            lo, hi = 2.0, max_speed
            if self._range(p_c, az, el, hi) < dist:
                continue
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                if self._range(p_c, az, el, mid) < dist:
                    lo = mid
                else:
                    hi = mid
            v = hi * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            land, clear, _ = self.bm.landing(p_c, v)
            if land is None or clear is None or clear < 0.25:
                continue
            if best is None or hi < best[0]:
                best = (hi, v)
        return None if best is None else best[1]

    def _range(self, p, az, el, s):
        v = s * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        land, _, _ = self.bm.landing(p, v)
        if land is None:
            return 0.0
        return float(np.hypot(land[0] - p[0], land[1] - p[1]))

    def _swing(self, snap, k, p_c, v_in, v_out, k_c, pel_xy, yaw, ball_at=None, target=None, inside=None):
        """The joints command of a swing through the contact (module docstring), or None. ball_at(i) -> (p, v, w) of
        the ball i ms after the snapshot; target / inside(x, y): the landing wanted and the area that counts. Up to
        REHEARSALS rehearsals in the robot-only simulator, each correcting the plan: no hit -> the timing and the
        contact point by the closest approach; a hit landing elsewhere -> the aimed velocity by the error."""
        R = self._robot()
        rob = snap["robot"]
        v_aim = np.asarray(v_out, float).copy()
        p_aim = np.asarray(p_c, float).copy()
        shift = 0
        best = None
        for it in range(REHEARSALS):
            plan = self._plan(rob, k, p_aim, v_in, v_aim, k_c - shift, pel_xy, yaw)
            if plan is None:
                break
            rows, qd_rows, info = plan
            if ball_at is None:
                best = (0.0, rows, qd_rows, info, None)
                break
            res = self._rehearse(rob, rows, qd_rows, k, ball_at)
            self.stats["rehearsals"] += 1
            if res["hit"] is None:
                score = 10.0 + (res["closest"] or 1.0)
                if best is None or score < best[0]:
                    best = (score, rows, qd_rows, info, res)
                if res["closest_k"] is not None:
                    shift += int(res["closest_k"] - (k_c - shift - (k + 1)))
                    p_aim = p_aim + res["miss"]
                continue
            land = res["land"]
            if land is None:
                err = 5.0
            else:
                err = float(np.hypot(land[0] - target[0], land[1] - target[1])) + (0.0 if inside(*land) else 3.0)
            if res.get("double"):
                err += 6.0
            if best is None or err < best[0]:
                best = (err, rows, qd_rows, info, res)
            if land is not None and inside(*land) and err < 0.8:
                break
            dv = v_out - np.asarray(res["hit"]["v_out"], float)
            v_aim = v_aim + 0.8 * dv
        if best is None:
            return None
        _, rows, qd_rows, info, res = best
        self.stats["planned_racket_speed"].append(round(info["v_r"], 3))
        if res is not None and res["hit"] is not None:
            self.stats["rehearsed_racket_speed"].append(round(float(res["hit"]["racket_speed"]), 3))
        self.swing_sent = k + len(rows)
        self.last_plan = {"k": k, "k_c": k_c, "rehearsal": None if res is None or res["hit"] is None else
                          {"hit_k": round(k + res["hit"]["i"] / 10.0, 1), "racket": round(res["hit"]["racket_speed"], 2),
                           "v_out": np.round(res["hit"]["v_out"], 2).tolist(), "land": res["land"]}}
        return {"type": "joints", "q": [[round(float(x), 5) for x in r] for r in rows],
                "qd": [[round(float(x), 4) for x in r] for r in qd_rows],
                "kp": KP29.tolist(), "kd": KD29.tolist()}

    def _plan(self, rob, k, p_c, v_in, v_out, k_c, pel_xy, yaw):
        """The swing for one aim: the contact pose (IK), the racket's velocity from the impact law (the robot's own
        effective mass), and the rows of an arc swing through it (_arc_rows)."""
        R = self._robot()
        n = np.asarray(v_out, float) - np.asarray(v_in, float)
        n = n / np.linalg.norm(n)
        pel = np.r_[np.asarray(pel_xy, float), float(rob["pelvis"][2])]
        shaft = np.array([1.0, 0.25, 0.15])
        shaft = shaft - (shaft @ n) * n
        c_t = np.asarray(p_c, float) - n * self.ball_r
        q_c, err, ang = R.ik(pel, yaw, np.asarray(rob["q"], float).copy(), c_t, frame_of(n, shaft))
        if err > 0.06 or ang > 15.0:
            self.stats["ik_fail"] += 1
            return None
        m_eff = R.effective_mass(n)
        e = self.e_strings
        eA = max(0.0, (e - self.bm.m / m_eff) / (1 + self.bm.m / m_eff))
        vin_n = float(np.asarray(v_in) @ n)
        vr_n = (float(np.asarray(v_out) @ n) + eA * vin_n) / (1 + eA)
        v_r = vr_n * n + (np.asarray(v_in) - vin_n * n)
        rows, qd_rows, sc = self._arc_rows(rob, k, k_c, c_t, n, v_r, q_c, pel, yaw)
        if rows is None:
            return None
        return rows, qd_rows, {"v_r": float(np.linalg.norm(v_r)) * sc, "eA": eA, "m_eff": m_eff}

    def _arc_rows(self, rob, k, k_c, c_t, n, v_r, q_c, pel, yaw):
        """An arc swing: the strings' centre turns about a vertical axis (radius r, the axis on the body's side of the
        contact, perpendicular to the racket's horizontal velocity) with the face turning with it, rising or sinking
        linearly; the angle a Hermite from rest at the backswing to the contact's rate at the contact, then to rest at
        the follow-through's end; IK at every 10 ms row (warm-started), the joint velocities by differences; then
        slowed down until every row keeps 0.9 x the joints' speed limits. Rows from k + 1; returns (rows, qd rows,
        the speed scale)."""
        R = self._robot()
        J = np.array(SWING_J)
        rc = np.array([c_t[0] - pel[0], c_t[1] - pel[1], 0.0])
        r = float(np.linalg.norm(rc))
        if r < 0.3:
            return None, None, 1.0
        t_dir = np.cross([0.0, 0.0, 1.0], rc / r)              # counter-clockwise tangent at the contact
        sgn = 1.0 if float(t_dir @ n) >= 0 else -1.0             # turn so the racket moves along the face normal
        tn = abs(float(t_dir @ n))
        if tn < 0.35:
            return None, None, 1.0
        sh = float(v_r @ n) / tn                                 # the arc speed whose normal part is v_r . n
        centre = np.array([pel[0], pel[1], c_t[2]])
        q_now = np.asarray(rob["target"], float).copy()
        q_now[0:12] = np.asarray(rob["q"], float)[0:12]          # the legs held where they are (no walker)
        for sc in SCALES:
            w = sc * sh / r
            vz = 0.0
            th_b, th_f = -0.5 * w * T_SWING, 0.5 * w * T_FOLLOW
            k0 = k + 1
            n_sw, n_fo = int(round(T_SWING / DT)), int(round(T_FOLLOW / DT))
            k_b = k_c - n_sw
            n_prep = k_b - k0
            if n_prep < int(round(0.12 / DT)) or k_c + n_fo - k0 > 299:
                self.dbg.append(("arc_time", n_prep, k_c + n_fo - k0))
                return None, None, 1.0

            def pose(t):                                    # t from the contact (s)
                if t <= 0:
                    th, _ = hermite(th_b, 0.0, 0.0, w, T_SWING, t + T_SWING)
                else:
                    th, _ = hermite(0.0, w, th_f, 0.0, T_FOLLOW, t)
                a = sgn * th
                ca, sa = math.cos(a), math.sin(a)
                Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
                p = centre + Rz @ (c_t - centre)
                p[2] = c_t[2] + vz * (th / w if w > 1e-6 else 0.0)
                return p, Rz @ n
            qs = {}
            q = q_c.copy()
            ok = True
            mdq = 0.85 * R.vlim[J] * DT
            qs[k_c] = q_c.copy()
            for i in range(1, n_sw + 1):                    # backwards from the contact to the backswing
                p, nn = pose(-i * DT)
                q, err, _ = R._ik1(pel, yaw, q, p, nn, 4, mdq)
                qs[k_c - i] = q.copy()
                if err > 0.10 and i < n_sw // 3:
                    ok = False
            q = q_c.copy()
            for i in range(1, n_fo + 1):
                p, nn = pose(i * DT)
                q, err, _ = R._ik1(pel, yaw, q, p, nn, 4, mdq)
                qs[k_c + i] = q.copy()
            if not ok:
                self.dbg.append(("arc_ik", sc))
                continue
            qb = qs[k_b]
            rows = []
            for kk in range(k0, k_c + n_fo + 1):
                row = q_now.copy()
                if kk <= k_b:
                    row[J] = min_jerk(q_now[J], qb[J], (kk - k0 + 1) / max(min(n_prep, PREP_STEPS), 1))
                else:
                    row[J] = qs[kk][J]
                rows.append(row)
            Q = np.array(rows)
            if R.min_self(Q[::3], pel, yaw) < 0.0:
                self.dbg.append(("selfcol", sc))
                continue
            dQ = np.diff(np.vstack([q_now[None], Q]), axis=0)
            if np.all(np.abs(dQ[:, J]) <= 0.9 * R.vlim[J] * DT):
                qd = np.vstack([dQ[1:], dQ[-1:]]) / DT
                qd[:max(n_prep - 1, 0)] = 0.0
                self._last_rows = rows
                if self.dry:
                    return list(Q), list(qd), sc
                cmd = self._ilc(rob, Q, qd, R.feedforward(Q, qd, pel, yaw))
                if cmd is None:
                    self.dbg.append(("ilc", sc))
                    continue
                return cmd, list(qd), sc
            bad = np.abs(dQ[:, J]) / (R.vlim[J] * DT)
            self.dbg.append(("arc_speed", sc, round(float(bad.max()), 2), int(np.argmax(bad.max(0))),
                             int(np.argmax(bad.max(1))), n_prep, [round(float(x), 2) for x in bad.max(1)]))
        return None, None, 1.0

    def _start(self, sim, rob):
        """The robot-only simulator at the robot's state (the snapshot), then one control step of the command in force
        (a command takes effect one step after the state it answers)."""
        sim.set_state(rob["pelvis"], rob["quat"], rob["q"], rob.get("pelvis_vel"), rob.get("gyro"), rob["qd"])
        sim.command(q=np.asarray(rob["target"], float)[12:29], walk=[0.0, 0.0, 0.0])
        sim.step(1)

    def _ilc(self, rob, Q, QD, cmd0):
        """Iterative learning control on rehearsals: the commanded rows corrected by the joints' tracking error
        until the swing's joints follow Q within ILC_TOL (or None: it cannot; a joint over 0.95 x its speed)."""
        R = self._robot()
        sim = R.sim
        J = np.array(SWING_J[:-2])                 # the wrist's pitch and yaw (5 N m) are not learnt: they saturate
        cmd = np.array(cmd0, float)
        vl = R.vlim * DT
        best = None
        for it in range(ILC_ITERS):
            self._start(sim, rob)
            if sim.command(q=cmd, qd=QD, kp=KP29, kd=KD29):
                return None
            qa = np.zeros_like(Q)
            over = 0.0
            for i in range(len(Q)):
                sim.step(1)
                qa[i] = sim.data.qpos[sim.arb.qadr]
                over = max(over, float(np.max(np.abs(sim.data.qvel[sim.arb.vadr]) / R.vlim)))
            e = Q - qa
            err = float(np.max(np.abs(e[:, J])))
            self.stats["rehearsals"] += 1
            if best is None or err < best[0]:
                best = (err, cmd.copy(), over)
            if err < ILC_TOL:
                break
            cmd[:, J] += ILC_GAIN * e[:, J]
            for i in range(1, len(cmd)):                      # keep the rows within the speed limits
                cmd[i] = np.clip(cmd[i], cmd[i - 1] - 0.98 * vl, cmd[i - 1] + 0.98 * vl)
        if best[2] > 0.97 or best[0] > 0.25:
            return None
        return list(best[1])

    def _rehearse(self, rob, rows, qd_rows, k, ball_at):
        """The swing in the robot-only simulator from the robot's state, against the ball's predicted path (ball_at):
        one control step holding (the command takes effect at k + 1), then the rows; the swept strings test at every
        1 ms step with the impact law (the robot-only model's effective mass). Returns {hit: {v_out, racket_speed,
        ...} or None, land, closest, closest_k, miss}."""
        R = self._robot()
        sim = R.sim
        mj = R.mj
        out = {"hit": None, "land": None, "closest": None, "closest_k": None, "miss": None, "double": False}
        try:
            self._start(sim, rob)
            why = sim.command(q=rows, qd=qd_rows, kp=KP29, kd=KD29)
            if why:
                return out
        except Exception:  # noqa: BLE001
            return out
        d, m = sim.data, sim.model
        st = {"i": 10, "prev": None, "best": (1e9, None, None), "after": None}

        def each(_s):
            st["i"] += 1
            if out["hit"] is not None:                      # after the hit: the ball's own flight, a second contact?
                h = out["hit"]
                dt_s = (st["i"] - h["i"]) * 0.001
                pb = h["p"] + h["v_out"] * dt_s
                c = d.site_xpos[sim.site]
                Rm = d.site_xmat[sim.site].reshape(3, 3)
                rr = pb - c
                if dt_s > 0.006 and abs(float(rr @ Rm[:, 0])) < self.ball_r and \
                        (float(rr @ Rm[:, 1]) / self.strung[0]) ** 2 + (float(rr @ Rm[:, 2]) / self.strung[1]) ** 2 <= 1.3:
                    out["double"] = True
                return
            pb, vb, wb = ball_at(st["i"])
            if pb is None:
                return
            c = d.site_xpos[sim.site].copy()
            Rm = d.site_xmat[sim.site].reshape(3, 3).copy()
            dd = float(np.linalg.norm(c - pb))
            if dd < st["best"][0]:
                st["best"] = (dd, st["i"], pb - c)
            prev, st["prev"] = st["prev"], (c, Rm, np.asarray(pb, float))
            if prev is None:
                return
            c0, R0, p0 = prev
            n0, n1 = R0[:, 0], Rm[:, 0]
            s0, s1 = float((p0 - c0) @ n0), float((pb - c) @ n1)
            side = 1.0 if s0 >= 0 else -1.0
            a0, a1 = side * s0, side * s1
            if not (a0 >= self.ball_r > a1):
                return
            f = (a0 - self.ball_r) / (a0 - a1)
            pc = c0 + f * (c - c0)
            ps = p0 + f * (np.asarray(pb) - p0)
            nn = n0 + f * (n1 - n0)
            nn /= np.linalg.norm(nn)
            rr = ps - pc
            la, lb = float(rr @ Rm[:, 1]), float(rr @ Rm[:, 2])
            rho2 = (la / self.strung[0]) ** 2 + (lb / self.strung[1]) ** 2
            if rho2 > 1.0:
                return
            pt = pc + (rr - (rr @ nn) * nn)
            v6 = np.zeros(6)
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, sim.hand, v6, 0)
            v_pt = v6[3:] + np.cross(v6[:3], pt - d.xipos[sim.hand])
            n_out = side * nn
            jp = np.zeros((3, m.nv))
            mj.mj_jac(m, d, jp, None, pt, sim.hand)
            y = jp.T @ n_out
            x = np.zeros(m.nv)
            mj.mj_solveM(m, d, x.reshape(1, -1), y.reshape(1, -1))
            m_eff = 1.0 / max(float(y @ x), 1e-9)
            e = self.e_strings * (1.0 - 0.25 * rho2)
            eA = max(0.0, (e - self.bm.m / m_eff) / (1 + self.bm.m / m_eff))
            u2, w2 = self.bm.impact(tuple(np.asarray(vb) - v_pt), tuple(wb), tuple(n_out), eA, 0.4)
            v_o = np.asarray(u2) + v_pt
            out["hit"] = {"v_out": v_o, "w_out": np.asarray(w2), "p": pt + n_out * (self.ball_r + 0.0005),
                          "racket_speed": float(np.linalg.norm(v_pt)), "i": st["i"], "rho": math.sqrt(rho2)}

        n_after = 0
        for _ in range(len(rows)):
            sim.step(1, each=each)
            if out["hit"] is not None:
                n_after += 1
                if n_after > 6 or out["double"]:
                    break
        if out["hit"] is not None:
            h = out["hit"]
            land, clear, _ = self.bm.landing(h["p"], h["v_out"], h["w_out"])
            out["land"] = None if land is None else (float(land[0]), float(land[1]))
        dd, i, miss = st["best"]
        if i is not None:
            out["closest"], out["closest_k"], out["miss"] = dd, (i - 10) // 10, miss
        return out

    def report(self) -> dict:
        s = dict(self.stats)
        for key in ("planned_racket_speed", "rehearsed_racket_speed"):
            a = s.pop(key)
            s[key.replace("speed", "speed_mean")] = round(float(np.mean(a)), 3) if a else None
            s[key.replace("speed", "speed_max")] = round(float(np.max(a)), 3) if a else None
        return s


def default_spec() -> dict:
    """The numbers the bot needs from /spec, from the simulator's modules (the platform side)."""
    sim = HERE.parent.parent / "sim"
    if str(sim) not in sys.path:
        sys.path.append(str(sim))
    import ball as BL
    import court as CO
    import g1world as GW
    return {"court": CO.describe(), "ready_pose": GW.READY_Q.tolist(),
            "racket": {"e_strings": BL.E_STRINGS, "strung_half_axes_m": [BL.STRUNG_A, BL.STRUNG_B]},
            "ball": {"radius_m": BL.BALL_R, "mass_kg": BL.BALL_M, "drag_cd": BL.C_D, "court_restitution": BL.E_COURT,
                     "court_friction": BL.MU_COURT, "tangent_retention": BL.RETENTION}}
