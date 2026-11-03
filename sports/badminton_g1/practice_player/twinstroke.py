"""G1PPTWIN (11-03): the practice player's learned rally controller, trained in the GPU twin with the shuttle
(seat/shuttle_gpu.ShuttleTwin; trainer diag/pptwin_train.py, a platform diagnostic). The practice player reads the
shuttle's true state (sport.toml [devworld.practice_player] truth_state); this is our own program, so it may be
trained any way we like (the "nothing given" rule is about what a seat receives).

What it does: from the serve's delivery (receiving) or just after its own serve (the third stroke) to the end of the
point, every control step (10 ms):
  * a learned policy (an MLP, rl/g1_twinstroke.npz) reads the robot's state (IMU, joints, racket, its court position)
    and the shuttle's true state with its predicted descent through three heights, and outputs 12 numbers: a pelvis
    target offset (2) from the planner's point (the shuttle's descent through 1.1 m minus the canned stroke's head
    offset, or home between shots), the waist (3, added to the walking policy's waist) and the right arm (7);
  * the platform's walking policy (walker_g1.py, rl/g1_walk.npz, every 2 control steps) drives the legs towards that
    target with the Engineer reference's position controller (engref.EngReference.command, the faster walker's limits);
  * everything else (placement, the receive stance, standing before the serve, its own serves) is the truth practice
    player's (truthpartner.TruthPartner: engref with the true flight).

The same functions build the observation and the rows in the twin (torch, batched) and here (numpy, one robot):
obs_of / rows_of / command / walker_obs / through_points. TwinStrokePartner is the practice player class.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

DT = 0.01
GRAV, V_TERM = 9.81, 6.8                          # the shuttle (court.py / g1kit: K_DRAG = g / V_TERM^2)
K_DRAG = GRAV / V_TERM ** 2
SHUTTLE_DT = 0.001
THROUGH_Z = (0.7, 1.1, 1.5)                       # m: the heights whose descent the observation holds
PLAN_Z = 1                                        # index into THROUGH_Z: the planner's height (the canned stroke's 1.1 m)
HIT_REL = (0.726, -0.027)                         # the canned forehand's head from the pelvis at contact (g1kit 77)
HOME = (-0.55, -1.70)                             # the pelvis between shots (G1GATE 11-03: 1.70 m from the net)
TGT_SCALE = 0.6                                   # m per unit action: the pelvis target's offset
WAIST_SCALE = (0.8, 0.12, 0.2)                    # rad per unit action, added to the walker's waist (yaw, roll, pitch)
ARM_SCALE = 1.2                                   # rad per unit action, right arm (7) around the rest pose
ACT_DIM = 12
ACT_CLIP = 2.0
UB_WAIST = slice(12, 15)
R_ARM = slice(22, 29)
L_ARM = slice(15, 22)
REST_Q = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0, 0.0, 0.0, 0.0, 0.2, 0.2, 0.0, 1.28,
                   0.0, 0.0, 0.0, 0.2, -0.2, 0.0, -0.9, 0.0, 0.0, 0.0])
# engref's position controller with the faster walker's limits (EngReference.command, V2_LIMITS, V_MAX 1.4)
V_FWD, V_BACK, V_SIDE, A_MAX = 1.8, 1.1, 1.0, 3.0
V_MAX, K_POS, V_LAG, ARRIVE_S, DEAD, W_MAX, YAW_K = 1.4, 3.0, 0.15, 0.15, 0.03, 0.8, 4.0
OBS_DIM = 3 + 3 + 2 + 2 + 1 + 29 + 29 + 2 + ACT_DIM + 3 + 3 + 1 + 3 + 3 + 3 * len(THROUGH_Z) + 2
POLICY_PATH = os.environ.get("TWINSTROKE_POLICY") or os.path.join(HERE, "rl", "g1_twinstroke.npz")


# ---------------------------------------------------------------------------------------------- array shims
class _NP:
    T = False
    atan2, sin, cos, sqrt, abs = np.arctan2, np.sin, np.cos, np.sqrt, np.abs
    minimum, maximum, where = np.minimum, np.maximum, np.where

    @staticmethod
    def clip(x, lo, hi):
        return np.clip(x, lo, hi)

    @staticmethod
    def stack(a):
        return np.stack(a, -1)

    @staticmethod
    def cat(a):
        return np.concatenate(a, -1)

    @staticmethod
    def f(x):
        return np.asarray(x, np.float64)


class _TH:
    T = True

    def __init__(self):
        import torch
        self.t = torch
        self.atan2, self.sin, self.cos, self.sqrt, self.abs = torch.atan2, torch.sin, torch.cos, torch.sqrt, torch.abs
        self.minimum, self.maximum, self.where = torch.minimum, torch.maximum, torch.where

    def clip(self, x, lo, hi):
        return self.t.clamp(x, lo, hi)

    def stack(self, a):
        return self.t.stack(a, -1)

    def cat(self, a):
        return self.t.cat(a, -1)

    def f(self, x):
        return x.float()


_th = None


def xp_of(x):
    global _th
    if type(x).__module__.startswith("torch"):
        if _th is None:
            _th = _TH()
        return _th
    return _NP


def wrap(xp, a):
    return xp.atan2(xp.sin(a), xp.cos(a))


def rf(xp, yaw, vx, vy):
    """World xy -> the robot's heading frame (x right, y forward; the robot faces +y at yaw pi/2)."""
    c, s = xp.cos(yaw), xp.sin(yaw)
    return s * vx - c * vy, c * vx + s * vy


# ---------------------------------------------------------------------------------------------- the controller
def command(me_x, me_y, vx, vy, yaw, tx, ty, t_rem):
    """engref.EngReference.command, batched (numpy or torch, shape (n,)): the walking command (forward, left, yaw rate)
    towards the pelvis target (tx, ty), arriving ARRIVE_S before t_rem."""
    xp = xp_of(me_x)
    ex, ey = tx - me_x - V_LAG * vx, ty - me_y - V_LAG * vy
    d = xp.sqrt(ex * ex + ey * ey)
    wz = xp.clip(YAW_K * wrap(xp, math.pi / 2 - yaw), -W_MAX, W_MAX)
    sp = xp.minimum(xp.maximum(K_POS + 0 * d, 1.0 / xp.maximum(t_rem - ARRIVE_S, 0.2 + 0 * d)) * d,
                    xp.sqrt(2 * A_MAX * d))
    dd = xp.maximum(d, 1e-6 + 0 * d)
    ux, uy = ex / dd * sp, ey / dd * sp
    c, s = xp.cos(yaw), xp.sin(yaw)
    f = xp.clip(c * ux + s * uy, -V_BACK, V_FWD)
    lft = xp.clip(-s * ux + c * uy, -V_SIDE, V_SIDE)
    n = xp.sqrt(f * f + lft * lft)
    sc = xp.minimum(1.0 + 0 * n, V_MAX / xp.maximum(n, 1e-6 + 0 * n))
    f, lft = f * sc, lft * sc
    n = xp.sqrt(f * f + lft * lft)
    small = n < 0.12
    up = 0.12 / xp.maximum(n, 1e-6 + 0 * n)
    f = xp.where(small, f * up, f)
    lft = xp.where(small, lft * up, lft)
    dead = d < DEAD
    f = xp.where(dead, 0 * f, f)
    lft = xp.where(dead, 0 * lft, lft)
    wz = xp.where(dead & (xp.abs(wz) <= 0.1), 0 * wz, wz)
    return xp.stack([f, lft, wz])


def plan_target(me_x, me_y, yaw, mine, thr_x, thr_y, thr_t, a0, a1):
    """The pelvis target: (the planner's point: the descent through THROUGH_Z[PLAN_Z] minus the stroke's head offset
    turned with the pelvis; home when no shot is coming or it never comes down through that height) + TGT_SCALE x
    the policy's offset (court frame), and the time left (s)."""
    xp = xp_of(me_x)
    dy = yaw - math.pi / 2
    c, s = xp.cos(dy), xp.sin(dy)
    rx, ry = c * HIT_REL[0] - s * HIT_REL[1], s * HIT_REL[0] + c * HIT_REL[1]
    ok = mine & (thr_t > 0)
    bx = xp.where(ok, thr_x - rx, HOME[0] + 0 * me_x)
    by = xp.where(ok, thr_y - ry, HOME[1] + 0 * me_y)
    tx = bx + TGT_SCALE * a0
    ty = xp.minimum(by + TGT_SCALE * a1, -0.35 + 0 * by)          # never up to the net
    t_rem = xp.where(ok, thr_t, 1.0 + 0 * thr_t)
    return tx, ty, t_rem


def rows_of(rest, walk15, a):
    """The 29 joint targets: the walker's legs (12) and waist (3) + the policy's waist offset, the left arm at rest, the
    right arm at rest + ARM_SCALE x action. rest (29,), walk15 (n, 15), a (n, 12)."""
    xp = xp_of(a)
    if xp.T:
        r = rest.expand(a.shape[0], -1).clone()
        ws = xp.t.as_tensor(WAIST_SCALE, device=a.device)
    else:
        r = np.repeat(np.asarray(rest, float)[None], a.shape[0], 0)
        ws = np.asarray(WAIST_SCALE)
    r[:, :15] = walk15
    r[:, UB_WAIST] = r[:, UB_WAIST] + ws * a[:, 2:5]
    r[:, R_ARM] = r[:, R_ARM] + ARM_SCALE * a[:, 5:12]
    return r


def obs_of(s: dict):
    """The policy's observation (batch first; numpy or torch). s: grav (3, pelvis frame), gyro (3, pelvis frame),
    vxy (2, world), xy (2, the pelvis on the court, own frame), yaw, jp (29: joints - rest), jv (29), phase (the
    walker's gait phase, 0-1), last (12), rk (3: the racket head, court frame), rkv (3), mine (bool), sp, sv (3: the
    shuttle), thr (n, len(THROUGH_Z), 3: the descent points x, y and the time left, s; t <= 0: none), origin (2: where
    the incoming shot was first seen)."""
    xp = xp_of(s["yaw"])
    yaw = s["yaw"]
    m = s["mine"]
    m = m.float() if xp.T else m.astype(np.float64)
    vx, vy = rf(xp, yaw, s["vxy"][:, 0], s["vxy"][:, 1])
    px, py = s["xy"][:, 0], s["xy"][:, 1]
    rkx, rky = rf(xp, yaw, s["rk"][:, 0] - px, s["rk"][:, 1] - py)
    rvx, rvy = rf(xp, yaw, s["rkv"][:, 0], s["rkv"][:, 1])
    spx, spy = rf(xp, yaw, s["sp"][:, 0] - px, s["sp"][:, 1] - py)
    svx, svy = rf(xp, yaw, s["sv"][:, 0], s["sv"][:, 1])
    ph = 2 * math.pi * s["phase"]
    parts = [s["grav"], s["gyro"] * 0.25, xp.stack([vx, vy]), xp.stack([px, py]), wrap(xp, yaw - math.pi / 2)[:, None],
             s["jp"], s["jv"] * 0.05, xp.stack([xp.sin(ph), xp.cos(ph)]), s["last"],
             xp.stack([rkx, rky, s["rk"][:, 2] - 1.0]), xp.stack([rvx, rvy, s["rkv"][:, 2]]) * 0.2, m[:, None]]
    sh = [xp.stack([spx, spy, s["sp"][:, 2] - 1.0]), xp.stack([svx, svy, s["sv"][:, 2]]) * 0.2]
    thr = s["thr"]
    for i in range(len(THROUGH_Z)):
        t = thr[:, i, 2]
        ok = (t > 0)
        okf = ok.float() if xp.T else ok.astype(np.float64)
        tx, ty = rf(xp, yaw, thr[:, i, 0] - px, thr[:, i, 1] - py)
        sh.append(xp.stack([tx * okf, ty * okf, xp.clip(t, -0.2, 3.0)]))
    sh.append(s["origin"] * 0.5)
    out = xp.cat(parts + [x * m[:, None] for x in sh])
    return out


def through_points(p, v, t_max=4.0):
    """The true flight (court.py's 1 ms semi-implicit Euler) from p, v ((3,), own frame): for each THROUGH_Z the point
    where it first comes down through that height and the time (s); (-1 where it does not, e.g. it is already below)."""
    p = [float(x) for x in p]
    v = [float(x) for x in v]
    out = np.zeros((len(THROUGH_Z), 3))
    out[:, 2] = -1.0
    got = [False] * len(THROUGH_Z)
    t = 0.0
    for _ in range(int(t_max / SHUTTLE_DT)):
        vx, vy, vz = v
        c = K_DRAG * math.sqrt(vx * vx + vy * vy + vz * vz) * SHUTTLE_DT
        vx -= c * vx
        vy -= c * vy
        vz -= GRAV * SHUTTLE_DT + c * vz
        q = (p[0] + vx * SHUTTLE_DT, p[1] + vy * SHUTTLE_DT, p[2] + vz * SHUTTLE_DT)
        for i, z in enumerate(THROUGH_Z):
            if not got[i] and vz < 0 and p[2] > z >= q[2]:
                f = (p[2] - z) / (p[2] - q[2])
                out[i] = (p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1]), t + f * SHUTTLE_DT)
                got[i] = True
        t += SHUTTLE_DT
        p, v = q, (vx, vy, vz)
        if q[2] <= 0 or all(got):
            break
    return out


# ---------------------------------------------------------------------------------------------- the walker (numpy)
def walker_obs(grav, gyro, vxy, yaw, cmd, jp, jv, arm_t, last15, phase, lean, cmd_scale):
    """walker_g1.Walker.obs, batched (numpy or torch): the walking policy's observation (schema g1walk/2)."""
    xp = xp_of(yaw)
    c, s = xp.cos(yaw), xp.sin(yaw)
    v = xp.stack([c * vxy[:, 0] + s * vxy[:, 1], -s * vxy[:, 0] + c * vxy[:, 1]])
    ph = 2 * math.pi * phase
    return xp.cat([gyro * 0.25, grav, v, cmd * cmd_scale, jp, jv * 0.05, arm_t, last15,
                   xp.stack([xp.sin(ph), xp.cos(ph)]), 2.0 * lean[:, None]])


class MLP:
    """An exported actor (observation normaliser + ELU MLP) with numpy."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.mean, self.std, self.eps = z["norm_mean"].astype(float), z["norm_std"].astype(float), float(z["norm_eps"])
        self.W = []
        i = 0
        while f"W{i}" in z:
            self.W.append((z[f"W{i}"].astype(float), z[f"b{i}"].astype(float)))
            i += 1
        self.meta = json.loads(str(z["meta"])) if "meta" in z.files else {}

    def __call__(self, obs):
        x = (np.asarray(obs, np.float64) - self.mean) / (self.std + self.eps)
        for i, (W, b) in enumerate(self.W):
            x = x @ W.T + b
            if i + 1 < len(self.W):
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x


# ---------------------------------------------------------------------------------------------- the practice player
import truthpartner as TP  # noqa: E402
import walker_g1 as WK  # noqa: E402


class TwinStrokePartner(TP.TruthPartner):
    """The truth practice player with the learned rally controller from the serve's delivery (receiving) or
    TAKEOVER_S after its own serve, to the next placement. Call it every control step (sport.toml every = 1)."""

    every_s = 0.01
    TAKEOVER_S = float(os.environ.get("TWINSTROKE_TAKEOVER_S", "0.3"))

    def __init__(self, spec, seat, seed=0, policy=None):
        super().__init__(spec, seat, seed)
        self.pol = MLP(policy or POLICY_PATH)
        self.wk = WK.Walker()
        self.cmd_scale = np.asarray(self.wk.cmd_scale, float)
        self.active = False
        self.placed_seen = None
        self.reset_ctl()
        self.tstats = {"calls": 0, "active_calls": 0, "takeovers": 0, "ctl_s": []}

    def reset_ctl(self):
        self.last = np.zeros((1, ACT_DIM))
        self.walk15 = REST_Q[:15].copy()
        self.wk.reset()
        self.k_ctl = 0
        self.mine_prev = False
        self.thr = np.zeros((len(THROUGH_Z), 3))
        self.thr[:, 2] = -1.0
        self.thr_k = 0
        self.origin = np.zeros(2)

    def act(self, view):
        import time
        st = dict(view.get("state") or {})
        rb = st.get("robot") or {}
        jl = rb.get("joint_layer") or {}
        self.tstats["calls"] += 1
        if jl.get("placed") is not None and jl.get("placed") != self.placed_seen:
            self.placed_seen = jl.get("placed")
            self.active = False
        if jl.get("down"):
            self.active = False
        if not self.active:
            bs = st.get("ball_state")
            tsp = st.get("t_since_played")
            go = (bs == "coming to you") or (bs == "going to the opponent" and st.get("you_serve") and tsp is not None
                                              and float(tsp) >= self.TAKEOVER_S)
            if not go or jl.get("down") or len(rb.get("joints") or []) != 29:
                return super().act(view)
            self.active = True
            self.reset_ctl()
            self.tstats["takeovers"] += 1
        t0 = time.perf_counter()
        out = self.control(st, rb, jl)
        self.tstats["active_calls"] += 1
        self.tstats["ctl_s"].append(time.perf_counter() - t0)
        return out

    def control(self, st, rb, jl):
        k = int(st.get("step", 0))
        tr = rb.get("practice_truth") or {}
        mine = bool(tr.get("live")) and st.get("ball_state") == "coming to you"
        sp = np.asarray(tr.get("shuttle_pos") or [0.0, 0.0, -5.0], float)
        sv = np.asarray(tr.get("shuttle_vel") or [0.0, 0.0, 0.0], float)
        if mine and not self.mine_prev:                  # a new shot coming: its true descent, once
            self.thr = through_points(sp, sv)
            self.thr_k = k
            self.origin = sp[:2].copy()
        self.mine_prev = mine
        thr = self.thr.copy()
        el = (k - self.thr_k) * DT
        thr[:, 2] = np.where(self.thr[:, 2] > 0, self.thr[:, 2] - el, -1.0)
        if not mine:
            sp, sv = np.zeros(3), np.zeros(3)
        imu = jl.get("imu") or {}
        q = np.asarray(imu.get("quat") or [1.0, 0.0, 0.0, 0.0], float)
        yaw = WK.yaw_of(q)
        grav = np.asarray(imu.get("gravity") or WK.quat_inv_rotate(q, np.array([0.0, 0.0, -1.0])), float)
        gyro = np.asarray(imu.get("gyro") or [0.0, 0.0, 0.0], float)
        joints = np.asarray(rb["joints"], float)
        jv = np.asarray(rb["joint_speeds"], float)
        tg = np.asarray(jl.get("targets") or joints, float)
        vxy = np.array([float(rb.get("vx", 0.0)), float(rb.get("vy", 0.0))])
        xy = np.array([float(rb.get("x", 0.0)), float(rb.get("y", -1.6))])
        rk = np.asarray(st.get("racket_pos") or [0.0, 0.0, 1.0], float)
        rkv = np.asarray(st.get("racket_vel") or [0.0, 0.0, 0.0], float)
        s = {"grav": grav[None], "gyro": gyro[None], "vxy": vxy[None], "xy": xy[None], "yaw": np.array([yaw]),
             "jp": (joints - REST_Q)[None], "jv": jv[None], "phase": np.array([self.wk.phase]), "last": self.last,
             "rk": rk[None], "rkv": rkv[None], "mine": np.array([mine]), "sp": sp[None], "sv": sv[None],
             "thr": thr[None], "origin": self.origin[None]}
        a = np.clip(self.pol(obs_of(s))[:, :ACT_DIM], -ACT_CLIP, ACT_CLIP)
        if self.k_ctl % 2 == 0:                          # the walker: every 2 control steps
            tx, ty, t_rem = plan_target(xy[:1], xy[1:], np.array([yaw]), np.array([mine]), thr[None, PLAN_Z, 0],
                                        thr[None, PLAN_Z, 1], thr[None, PLAN_Z, 2], a[:, 0], a[:, 1])
            cmd = command(xy[:1], xy[1:], vxy[:1], vxy[1:], np.array([yaw]), tx, ty, t_rem)[0]
            o = walker_obs(grav[None], gyro[None], vxy[None], np.array([yaw]), cmd[None], (joints - self.wk.rest)[None],
                           jv[None], (tg[15:29] - self.wk.rest[15:29])[None], self.wk.action[None],
                           np.array([self.wk.phase]), np.zeros(1), self.cmd_scale)[0]
            act = np.clip(self.wk.pol.forward(o), -10.0, 10.0)
            self.wk.action = act
            self.wk.phase = (self.wk.phase + self.wk.dt / self.wk.period_of(cmd)) % 1.0
            self.walk15 = self.wk.rest[:15] + self.wk.scale * act
        self.k_ctl += 1
        self.last = a
        row = rows_of(REST_Q, self.walk15[None], a)[0]
        return {"type": "plan", "groups": ["legs", "waist", "arms"], "q": [[round(float(x), 5) for x in row]]}
