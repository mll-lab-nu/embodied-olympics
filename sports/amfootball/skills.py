"""The Athlete track's skill layer on the full-body robots (bodies/booster_t1_23dof, bodies/booster_t2): learned skill
policies (rl/skills/<body>/<skill>.npz, trained in mjlab on the same body entry: the vendor model, the platform PD from
the armature, the vendor torque-speed curves, 5 ms physics, 20 ms policy step, 20 ms action latency) run here in
NumPy float64 (deterministic on every machine).

Every skill is a policy over every joint of the body (legs, waist, arms, head): one control step (20 ms) maps the
robot's own sensing (the trunk's projected gravity and angular velocity, the joint positions and speeds, its own last
action) plus the skill's command to joint targets, target = default + scale * clip(a, -5, 5), clipped to the joint
ranges. The world feeds the targets to the body's JointPD (bodies/vendor_body.py) at every physics step; the PD's
latency queue delays them by one control step, as in training.

Skills (the observation layouts must stay equal to the trainers' (RLSKILL, kept outside the repository)):
  kick, receive, dribble  train_ball.py: see BallSkill (a residual over the robot's own Loco instance).
  loco   train_loco_fb.py: g_b, 0.25 w_b, cmd (vx, vy, wz), q - default, 0.05 qd, last action, the gait clock
         (sin, cos) and its frequency / 3 (zero when the command is zero). The command moves toward the requested
         one at CMD_ACC per second (the walking command's rate limit); the clock's frequency rises with the speed.
  getup  train_getup.py: g_b, 0.25 w_b, q - default, 0.05 qd, last action.
"""
from __future__ import annotations

import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.join(HERE, "rl", "skills")
CTRL_DT = 0.02
CMD_ACC = np.array([2.0, 2.0, 4.0])
ACT_CLIP = 5.0


class Net:
    """rsl_rl actor MLP (observation normaliser, ELU hidden layers, linear output), float64"""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.z = z
        self.mean, self.std = np.asarray(z["mean"], np.float64), np.asarray(z["std"], np.float64)
        self.eps = float(z["eps"])
        n = sum(1 for k in z.files if k.startswith("w") and k[1:].isdigit())
        self.W = [np.asarray(z[f"w{i}"], np.float64) for i in range(n)]
        self.b = [np.asarray(z[f"b{i}"], np.float64) for i in range(n)]

    def __call__(self, x):
        x = (np.asarray(x, np.float64) - self.mean) / (self.std + self.eps)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x


def gravity_body(quat_wxyz):
    """world gravity direction (0, 0, -1) in the trunk frame"""
    w, x, y, z = (float(v) for v in quat_wxyz)
    # R^T (0, 0, -1): minus the third row of R
    return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


class Skill:
    """one skill policy on one robot; step() returns the joint targets of this control step"""

    name = ""

    def __init__(self, path, joint_names, lo, hi):
        self.path = path
        self.net = Net(path)
        z = self.net.z
        if [str(j) for j in z["joints"]] != list(joint_names):
            raise ValueError(f"{path}: joint order differs from the body entry")
        self.default = np.asarray(z["default"], np.float64)
        self.scale = np.asarray(z["scale"], np.float64)
        self.lo, self.hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        self.n = len(joint_names)
        self.act = np.zeros(self.n)
        self.body = str(z["body"])
        self.revision = str(z["body_revision"])

    def reset(self):
        self.act = np.zeros(self.n)

    def _targets(self, a):
        self.act = np.clip(a, -ACT_CLIP, ACT_CLIP)
        return np.clip(self.default + self.scale * self.act, self.lo, self.hi)


class Loco(Skill):
    name = "loco"

    def __init__(self, path, joint_names, lo, hi):
        super().__init__(path, joint_names, lo, hi)
        z = self.net.z
        self.cmd_lo, self.cmd_hi = np.asarray(z["cmd_lo"], float), np.asarray(z["cmd_hi"], float)
        self.hz_walk, self.hz_run = (float(v) for v in z["hz"])
        self.run_max = float(z["run_max"])
        self.reset()

    def reset(self):
        super().reset()
        self.cmd = np.zeros(3)
        self.phase = 0.0
        self.step_k = 0                         # control steps left stepping in place (set after a get-up)

    def hz(self, cmd):
        sp = math.hypot(cmd[0], cmd[1])
        return self.hz_walk + (self.hz_run - self.hz_walk) * min(max(sp / self.run_max, 0.0), 1.0)

    def obs(self, quat, w_b, q, qd):
        mv = 1.0 if np.abs(self.cmd).sum() > 0.05 or self.step_k > 0 else 0.0
        ph = 2 * math.pi * self.phase
        return np.concatenate([gravity_body(quat), 0.25 * np.asarray(w_b, float), self.cmd, q - self.default,
                               0.05 * np.asarray(qd, float), self.act,
                               [math.sin(ph) * mv, math.cos(ph) * mv, self.hz(self.cmd) * mv / 3.0]])

    def action(self, quat, w_b, q, qd, want):
        """one control step of the walking policy: its action (clipped), the command and the clock advanced. While
        .step_k > 0 (the hand-over after a get-up) it steps in place: the command held at zero, the gait clock running
        as when walking (soccer_hsl's fix of 11-03: the get-up ends in a twisted crouch that a standing hand-over
        snaps back into a fall)."""
        a = np.clip(self.net(self.obs(quat, w_b, q, qd)), -ACT_CLIP, ACT_CLIP)
        want = np.zeros(3) if self.step_k > 0 else np.clip(np.asarray(want, float), self.cmd_lo, self.cmd_hi)
        st = CMD_ACC * CTRL_DT
        self.cmd = np.minimum(np.maximum(want, self.cmd - st), self.cmd + st)
        if np.abs(self.cmd).sum() > 0.05 or self.step_k > 0:
            self.phase = math.fmod(self.phase + self.hz(self.cmd) * CTRL_DT, 1.0)
        else:
            self.phase = 0.0
        self.step_k = max(0, self.step_k - 1)
        self.act = a
        return a

    def step(self, quat, w_b, q, qd, want):
        """want: the requested (vx, vy, wz) in m/s, m/s, rad/s (clipped to the trained range)"""
        return self._targets(self.action(quat, w_b, q, qd, want))


class Getup(Skill):
    name = "getup"

    def __init__(self, path, joint_names, lo, hi):
        super().__init__(path, joint_names, lo, hi)
        self.stand_z = float(self.net.z["stand_z"])

    def obs(self, quat, w_b, q, qd):
        return np.concatenate([gravity_body(quat), 0.25 * np.asarray(w_b, float), q - self.default,
                               0.05 * np.asarray(qd, float), self.act])

    def step(self, quat, w_b, q, qd):
        return self._targets(self.net(self.obs(quat, w_b, q, qd)))


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _yaw(quat):
    w, x, y, z = (float(v) for v in quat)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class BallSkill(Skill):
    """kick / receive / dribble (train_ball.py): a residual over the robot's own walking policy (the Loco instance the
    world runs for that robot, the same npz the skill was trained over: checked by its sha256) plus the walking
    command the skill asks for. Observation: g_b, 0.25 w_b, q - default, 0.05 qd, the last action (NJ + 3), the
    walking command, the clock (sin, cos; zero when still), the ball in the trunk's heading frame (x, y, z - R, vx,
    vy), the task's 8 slots. One call of step() per control step from the command on; .done when the skill hands
    back (the world's walking control resumes with the walking policy's state as the skill left it)."""

    NTASK = 8

    def __init__(self, path, joint_names, lo, hi, loco: Loco):
        super().__init__(path, joint_names, lo, hi)
        z = self.net.z
        import hashlib
        sha = hashlib.sha256(open(loco.path, "rb").read()).hexdigest()
        if str(z["loco_sha"]) != sha:
            raise ValueError(f"{path}: trained over another walking policy ({str(z['loco_sha'])[:12]} != {sha[:12]})")
        self.loco = loco
        self.cmd_scale = np.asarray(z["cmd_scale"], float)
        self.res_clip = float(z["res_clip"])
        self.task_max = int(z["task_max"])
        self.template = bool(int(z["kick_template"])) if "kick_template" in z.files else False
        self.na = self.n + 3 + (2 if self.template else 0)
        self.act = np.zeros(self.na)
        self.done = True
        self.t = 0
        self.first = False

    def start(self):
        self.act = np.zeros(self.na)
        self.t = 0
        self.first = True
        self.done = False

    def ball_obs(self, root_xy, yaw, ball_pos, ball_vel):
        c, s = math.cos(yaw), math.sin(yaw)
        rx, ry = ball_pos[0] - root_xy[0], ball_pos[1] - root_xy[1]
        return np.array([c * rx + s * ry, -s * rx + c * ry, ball_pos[2] - BALL_R, c * ball_vel[0] + s * ball_vel[1],
                         -s * ball_vel[0] + c * ball_vel[1]])

    def task_obs(self, yaw):
        raise NotImplementedError

    def obs(self, quat, w_b, q, qd, root_xy, ball_pos, ball_vel):
        L = self.loco
        mv = 1.0 if np.abs(L.cmd).sum() > 0.05 else 0.0
        ph = 2 * math.pi * L.phase
        yaw = _yaw(quat)
        return np.concatenate([gravity_body(quat), 0.25 * np.asarray(w_b, float), q - self.default,
                               0.05 * np.asarray(qd, float), self.act, L.cmd, [math.sin(ph) * mv, math.cos(ph) * mv],
                               self.ball_obs(root_xy, yaw, ball_pos, ball_vel), self.task_obs(yaw)])

    def bookkeep(self, root_xy, yaw, ball_pos, ball_vel, foot_pos, start=False):
        """the task's state from the world after the last physics (train_ball.r_book)"""

    def over(self):
        """the hand-back condition, checked after the step counter advanced (train_ball Ball._phases)"""
        return self.t >= self.task_max

    def step(self, quat, w_b, q, qd, root_xy, ball_pos, ball_vel, foot_pos):
        """quat: trunk (wxyz); root_xy: the trunk free joint's x, y; ball_pos (3), ball_vel (2: x, y) world;
        foot_pos: the world positions of the feet's collision geoms (k, 3). Returns the joint targets."""
        yaw = _yaw(quat)
        self._yaw = yaw
        L = self.loco
        if self.first:                       # the command's step: no action yet (train_ball: act zeroed at start)
            self.first = False
            self.bookkeep(root_xy, yaw, ball_pos, ball_vel, foot_pos, start=True)
            return self.loco._targets(L.action(quat, w_b, q, qd, np.zeros(3)))
        self.bookkeep(root_xy, yaw, ball_pos, ball_vel, foot_pos)
        a = self.net(self.obs(quat, w_b, q, qd, root_xy, ball_pos, ball_vel))
        self.act = np.clip(a, -ACT_CLIP, ACT_CLIP)
        self.t += 1
        if self.done or self.over():
            self.done = True
            return self.loco._targets(L.action(quat, w_b, q, qd, np.zeros(3)))
        want = np.clip(self.act[self.n:self.n + 3], -1.0, 1.0) * self.cmd_scale
        la = L.action(quat, w_b, q, qd, want)
        res = np.clip(self.act[:self.n], -self.res_clip, self.res_clip)
        tg = self.default + self.scale * (la + res)
        self.shape_targets(tg, ball_pos, foot_pos)
        return np.clip(tg, self.lo, self.hi)

    def shape_targets(self, tg, ball_pos, foot_pos):
        """a skill's own change of this step's targets before the joint-range clip (Kick: the swing template)"""


class Kick(BallSkill):
    """kick / pass: aim (world angle, rad), the target ball speed (m/s; the launch speed off the foot, soccer.KICK_SPEED:
    passes 0.5-3.5, strong 6.0), the foot preference (0 right, 1 left, 2 either). Hands back KICK_AFTER steps after the
    strike or at task_max."""
    name = "kick"

    def __init__(self, path, joint_names, lo, hi, loco):
        super().__init__(path, joint_names, lo, hi, loco)
        z = self.net.z
        self.kick_after = int(z["kick_after"])
        self.aim, self.vt, self.pref = 0.0, 1.0, 2
        self.struck, self.t_strike, self.bv_prev = False, 0, np.zeros(2)
        self.sw_t, self.sw_leg, self.sw_amp = -1, 0, 0.0
        if self.template:              # the swing template (train_ball.py KICK_TEMPLATE): trigger + amplitude actions
            self.tpl_t = np.asarray(z["tpl_t"], float)
            self.tpl_back, self.tpl_fwd, self.tpl_fwd_a = (np.asarray(z[k], float) for k in ("tpl_back", "tpl_fwd", "tpl_fwd_a"))
            self.tpl_rearm = float(z["tpl_rearm"]) if "tpl_rearm" in z.files else 1e9
            self.gate_ahead = np.asarray(z["gate_ahead"], float) if "gate_ahead" in z.files else np.array([-1e9, 1e9])
            self.gate_side = float(z["gate_side"]) if "gate_side" in z.files else 1e9
            names = list(joint_names)
            self.tpl_j = [[names.index(f"{side}_{j}") for j in ("hip_pitch_joint", "knee_pitch_joint", "ankle_pitch_joint")]
                          for side in ("left", "right")]

    def command(self, aim, speed, pref=2):
        self.aim, self.vt, self.pref = float(aim), float(speed), int(pref)
        self.sw_t, self.sw_leg, self.sw_amp = -1, 0, 0.0
        self.start()

    def shape_targets(self, tg, ball_pos, foot_pos):
        if not self.template:
            return
        n = self.n
        if self.sw_t < 0 and self.act[n + 3] > 0:                       # the trigger: the leg nearer the ball
            fp = np.asarray(foot_pos, float)
            k = len(fp) // 2
            b = np.asarray(ball_pos, float)
            dl = np.sqrt(((fp[:k] - b) ** 2).sum(-1)).min()
            dr = np.sqrt(((fp[k:] - b) ** 2).sum(-1)).min()
            leg = 1 if dr < dl else 0
            h = np.array([math.cos(self._yaw), math.sin(self._yaw)])
            rel = b[:2] - (fp[k:, :2] if leg else fp[:k, :2]).mean(0)
            ahead, side = float(rel @ h), abs(float(rel[1] * h[0] - rel[0] * h[1]))
            if self.gate_ahead[0] < ahead < self.gate_ahead[1] and side < self.gate_side:   # the gate: ball at that foot
                self.sw_leg = leg
                self.sw_amp = (float(np.clip(self.act[n + 4], -1.0, 1.0)) + 1.0) / 2.0
                self.sw_t = 0
        if self.sw_t >= 0:
            tau = self.sw_t * CTRL_DT
            if tau < self.tpl_t[1]:
                off = self.tpl_back * (0.6 + 0.4 * self.sw_amp) if tau < self.tpl_t[0] else \
                    self.tpl_fwd + self.tpl_fwd_a * self.sw_amp
                idx = self.tpl_j[self.sw_leg]
                tg[idx] = self.default[idx] + off
            self.sw_t += 1
            if self.sw_t * CTRL_DT >= self.tpl_t[1] + self.tpl_rearm and not self.struck:
                self.sw_t = -1                                              # re-armed until the strike

    def bookkeep(self, root_xy, yaw, ball_pos, ball_vel, foot_pos, start=False):
        bv = np.asarray(ball_vel, float)[:2]
        if start:
            self.struck = False
        elif not self.struck:
            fd = np.sqrt(((np.asarray(foot_pos, float) - np.asarray(ball_pos, float)[None]) ** 2).sum(-1)).min()
            if np.hypot(*(bv - self.bv_prev)) > 0.3 and np.hypot(*bv) > 0.3 and fd < 0.25:
                self.struck, self.t_strike = True, self.t
        self.bv_prev = bv.copy()

    def task_obs(self, yaw):
        ar = _wrap(self.aim - yaw)
        pref = np.zeros(3)
        pref[self.pref] = 1.0
        out = [[math.cos(ar), math.sin(ar), self.vt / 6.0], pref, [self.t * CTRL_DT, float(self.struck)]]
        if self.template:
            prog = -1.0 if self.sw_t < 0 else min(self.sw_t * CTRL_DT / self.tpl_t[1], 1.0)
            leg = 0.0 if self.sw_t < 0 else 1.0 - 2.0 * self.sw_leg
            out.append([prog, leg])
        return np.concatenate(out)

    def over(self):
        return (self.struck and self.t >= self.t_strike + self.kick_after) or self.t >= self.task_max


class Receive(BallSkill):
    """receive / trap a rolling ball: stop it at the control point ctrl_pt ahead of the trunk (speed < 0.3 m/s within
    0.4 m for 0.3 s: .ok); .failed when it gets past the robot (behind its trunk within 1.5 m) or rolls > 2.5 m away
    after passing within 1 m (train_ball.py also counts a timeout without control as a failure)."""
    name = "receive"

    def __init__(self, path, joint_names, lo, hi, loco):
        super().__init__(path, joint_names, lo, hi, loco)
        self.ctrl_pt = float(self.net.z["ctrl_pt"])
        self.ok = self.failed = self.near = False
        self.hold = 0

    def command(self):
        self.ok = self.failed = self.near = False
        self.hold = 0
        self.start()

    def bookkeep(self, root_xy, yaw, ball_pos, ball_vel, foot_pos, start=False):
        if start:
            return
        h = np.array([math.cos(yaw), math.sin(yaw)])
        rel = np.asarray(ball_pos, float)[:2] - np.asarray(root_xy, float)
        dc = float(np.hypot(*(rel - self.ctrl_pt * h)))
        sp = float(np.hypot(*np.asarray(ball_vel, float)[:2]))
        self.near = self.near or dc < 1.0
        dist = float(np.hypot(*rel))
        if ((rel @ h) < -0.4 and dist < 1.5) or (self.near and dist > 2.5):     # past the robot, or away after near
            self.failed = True
        self.hold = self.hold + 1 if (dc < 0.4 and sp < 0.3) else 0
        self.ok = self.ok or self.hold >= 15

    def task_obs(self, yaw):
        return np.array([self.t * CTRL_DT, 1.0, 0, 0, 0, 0, 0, 0])

    def over(self):
        return self.ok or self.failed or self.t >= self.task_max


class Dribble(BallSkill):
    """dribble: the requested ball velocity (world x, y; 0.3-1.2 m/s) — set it any time with command(); no time
    limit; .failed (and over) when the ball is lost (> 1.5 m)."""
    name = "dribble"

    def __init__(self, path, joint_names, lo, hi, loco):
        super().__init__(path, joint_names, lo, hi, loco)
        self.vd = np.zeros(2)
        self.failed = False
        self.task_max = 10 ** 9

    def command(self, vd, restart=True):
        self.vd = np.asarray(vd, float)[:2].copy()
        if restart or self.done:
            self.failed = False
            self.start()

    def bookkeep(self, root_xy, yaw, ball_pos, ball_vel, foot_pos, start=False):
        if not start and np.hypot(*(np.asarray(ball_pos, float)[:2] - np.asarray(root_xy, float))) > 1.5:
            self.failed = True

    def task_obs(self, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        vdb = np.array([c * self.vd[0] + s * self.vd[1], -s * self.vd[0] + c * self.vd[1]])
        return np.array([vdb[0], vdb[1], float(np.hypot(*vdb)), 1.0, 0, 0, 0, 0])

    def over(self):
        return self.failed


BALL_R = 0.11
KINDS = {"loco": Loco, "getup": Getup}
BALL_KINDS = {"kick": Kick, "receive": Receive, "dribble": Dribble}


def skill_path(body, skill, version=None):
    d = os.path.join(SKILL_DIR, body)
    return os.path.join(d, f"{skill}.npz" if version is None else f"{skill}_{version}.npz")


def load(body, joint_names, lo, hi, skills=("loco", "getup")):
    """{name: Skill} for one robot (each robot keeps its own instances: the last action and the clock are its own);
    ball skills (kick, receive, dribble) wrap that robot's loco instance"""
    out = {s: KINDS[s](skill_path(body, s), joint_names, lo, hi) for s in skills if s in KINDS}
    for s in skills:
        if s in BALL_KINDS:
            out[s] = BALL_KINDS[s](skill_path(body, s), joint_names, lo, hi, out["loco"])
    return out
