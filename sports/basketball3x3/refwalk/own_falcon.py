"""The reference program's own walking (low-15, STANDARDS C4 of 2026-11-03): the Engineer seat gets no walking or
balance controller, so our reference program brings its own, FALCON's released G1 policy run inside the program on
the robot's observed state. It is part of the reference program (the oracle's solution files: [modes.low]
oracle_files), never in the seat image or the practice sandbox, as tennis_g1's reference brings its trained networks.

The policy is the robot library's (bodies/unitree_g1/falcon.py, walker "falcon_legs": the legs only, the arm actor's
output not applied and fed back as 0) with its released weights (falcon_g1_29dof.npz: a byte copy of
bodies/unitree_g1/policy/falcon_g1_29dof.npz, MIT, LICENSE.falcon) and its parameters (FALCON below: [walk.falcon] of
bodies/unitree_g1/falcon.toml; tests/test_basketball3x3.py test_reference_walks_on_its_own_falcon checks both against
the library). Source: LeCAR-Lab/FALCON, Y. Zhang et al., "FALCON: Learning Force-Adaptive Humanoid
Loco-Manipulation", arXiv:2505.06776.

OwnLegs is one robot's walker as the match's open-control arbiter ran it for a seat up to low-14 (the walk command,
FALCON on the legs at its PD, running in the shadow while the program's rows have the legs, its history filled at a
placement), driven from the program's side: every world step it reads the robot's observed state (pose quat, the
pelvis's body angular velocity, the joints' sensor reading and their targets in force) and gives the next world
step's leg targets as a legs-group plan (two rows: FALCON's 50 Hz targets held over the step's two 10 ms control
steps, at its gains). A command takes effect at the next world step, so the targets apply where the arbiter's own
walker applied them, one policy tick after the state it read (in-process and when the live loop keeps up).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N_LOWER, N_ARM, N_FRAME = 15, 14, 115
# [walk.falcon] of bodies/unitree_g1/falcon.toml (g1-7), and the G1's joystick range ([limits.walk] command_max of
# bodies/unitree_g1/body.toml), which the arbiter clipped a walk command to before FALCON saw it
FALCON = dict(
    weights="falcon_g1_29dof.npz",
    rate_hz=50,
    history=5,
    default_angles=[-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0] + [0.0] * 17,
    kp=[100, 100, 100, 200, 20, 20, 100, 100, 100, 200, 20, 20],
    kd=[2.5, 2.5, 2.5, 5.0, 0.2, 0.1, 2.5, 2.5, 2.5, 5.0, 0.2, 0.1],
    action_scale=0.25,
    action_clip=100.0,
    obs_scales=dict(ang_vel=0.25, dof_vel=0.05, base_height=2.0),
    base_height_m=0.75,
    command_max=[1.0, 1.0, 1.0],
    speed_min_m_s=0.2,
    turn_min_rad_s=0.2,
    heading_gain=0.5,
    heading_error_max_rad=1.0,
)
JOYSTICK_MAX = (0.8, 0.5, 1.57)
CPS = 2  # control steps (10 ms rows) per 20 ms world step


def mlp(layers, x):
    """An actor: Gemm + ELU per hidden layer, a linear output (bodies/unitree_g1/falcon.py mlp)."""
    for k, (w, b) in enumerate(layers):
        x = w @ x + b
        if k < len(layers) - 1:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
    return x


def gravity_in(quat):
    w, x, y, z = quat
    return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)])


def heading_of(quat):
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Falcon:
    """FALCON on the legs only (bodies/unitree_g1/falcon.py Falcon(decl, arm_actor=False)), line for line."""

    def __init__(self, F=FALCON, weights=None):
        z = np.load(weights or HERE / F["weights"])
        self.lower, self.upper = (
            [(z[f"{a}_w{k}"].astype(float), z[f"{a}_b{k}"].astype(float)) for k in range(4)] for a in ("lower", "upper")
        )
        self.default_all = np.array(F["default_angles"], float)
        self.default = self.default_all[:12]
        self.kp, self.kd = np.array(F["kp"], float), np.array(F["kd"], float)
        self.scale, self.clip = float(F["action_scale"]), float(F["action_clip"])
        self.history_len = int(F["history"])
        S = F["obs_scales"]
        self.s_ang, self.s_vel, self.s_height = S["ang_vel"], S["dof_vel"], S["base_height"]
        self.height = float(F["base_height_m"])
        self.cmd_max = np.array(F["command_max"], float)
        self.speed_min, self.turn_min = float(F["speed_min_m_s"]), float(F["turn_min_rad_s"])
        self.k_heading, self.heading_err_max = float(F["heading_gain"]), float(F["heading_error_max_rad"])
        self.dt = 1.0 / float(F["rate_hz"])
        self.reset()

    def reset(self):
        self.action = np.zeros(N_LOWER + N_ARM)
        self.history = np.zeros(self.history_len * N_FRAME)
        self.heading = None
        self.targets = self.default_all[:N_LOWER].copy()

    def command(self, cmd):
        c = np.clip(np.asarray(cmd, float), -self.cmd_max, self.cmd_max)
        if math.hypot(c[0], c[1]) < self.speed_min:
            c[0:2] = 0.0
            if abs(c[2]) < self.turn_min:
                c[2] = 0.0
        return c

    def frame(self, quat, gyro, q, dq, cmd, arms, waist_yaw):
        c = self.command(cmd)
        stepping = bool(np.any(c != 0.0))
        yaw = heading_of(quat)
        wz = 0.0
        if stepping:
            ref = yaw if self.heading is None else self.heading + c[2] * self.dt
            err = (ref - yaw + math.pi) % (2 * math.pi) - math.pi
            err = min(max(err, -self.heading_err_max), self.heading_err_max)
            wz = min(max(c[2] + self.k_heading * err, -self.cmd_max[2]), self.cmd_max[2])
            heading = yaw + err
        else:
            heading = None
        f = np.empty(N_FRAME)
        f[0:29] = self.action
        f[29:32] = np.asarray(gyro, float) * self.s_ang
        f[32] = wz
        f[33] = self.height * self.s_height
        f[34:36] = c[0:2]
        f[36] = float(stepping)
        f[37:40] = (waist_yaw, 0.0, 0.0)
        f[40:69] = np.asarray(q, float) - self.default_all
        f[69:98] = np.asarray(dq, float) * self.s_vel
        f[98:101] = gravity_in(quat)
        f[101:115] = arms
        return f, heading

    def forward(self, obs):
        return np.clip(np.r_[mlp(self.lower, obs), mlp(self.upper, obs)], -self.clip, self.clip)

    def step(self, quat, gyro, q, dq, cmd, arms, waist_yaw):
        f, self.heading = self.frame(quat, gyro, q, dq, cmd, arms, waist_yaw)
        self.history = np.r_[self.history[N_FRAME:], f]
        self.action = self.forward(self.history)
        self.action[N_LOWER:] = 0.0  # the legs only: the arm actor's output is never applied, so it is not fed back
        self.targets = self.default_all[:N_LOWER] + self.scale * self.action[:N_LOWER]
        return self.targets


class OwnLegs:
    """One robot's own walker (the module text). Per world step: tick(state) with the robot's observed state, then
    wrap(body) turns the program's command for that step (None, or the walk / joints / plan / release / grip it would
    have sent to the arbiter's walker up to low-14) into the command it sends now:
      * walk {v}, release legs, or joints with walk: FALCON has the legs (v its command; release: 0); the waist and
        arm targets of a joints command with walk go with FALCON's leg rows in a plan of all three groups;
      * joints with 29 targets or a plan with the legs: the program's rows have the legs (FALCON in the shadow) until
        they run out; the program then gives them back with a walk;
      * anything else (a waist / arm plan, 17 joint targets, a grip, nothing): FALCON's legs plan goes with it (a plan
        or joints command gets the legs rows; a grip or nothing becomes the legs plan alone).
    A placement (place()) gives FALCON the legs, fresh, its history filled with the first observed frame (the
    arbiter's warm start). The legs are FALCON's from the first command after a placement (until then the platform's
    plain hold)."""

    def __init__(self, robot=None):
        """robot: the game spec's robot (/spec robot, g1_spec.json): the legs' speed limits (a plan's first row stays
        within them of the target in force, as the arbiter checks) and the default gains of the other groups."""
        self.f = Falcon()
        self.kp = [float(x) for x in self.f.kp]
        self.kd = [float(x) for x in self.f.kd]
        robot = robot or {}
        rg = robot.get("range_rad")
        self.lo = self.hi = None
        if rg:
            R = np.asarray(rg, float)[:12]
            self.lo, self.hi = R[:, 0], R[:, 1]
        sp = robot.get("speed_limit_rad_s")
        self.step_max = (np.asarray(sp[:12], float) * 0.01 * (1.0 - 1e-3)) if sp else None
        pl = robot.get("plan") or {}
        self.def_kp = [float(x) for x in pl.get("default_kp", [])] or None
        self.def_kd = [float(x) for x in pl.get("default_kd", [])] or None
        self.prev = None  # the legs' target in force (the observed joints.target)
        self.place()

    def place(self):
        self.f.reset()
        self.cmd = np.zeros(3)
        self.active = True  # FALCON has the legs
        self.warm = True
        self.target = None  # the leg targets for the next world step
        self.refused = 0

    @property
    def stepping(self) -> bool:
        return bool(self.active and np.any(self.f.command(self.cmd) != 0.0))

    def tick(self, st):
        """One policy tick on the robot's observed state (the end of the world step just run): the leg targets for
        the next world step (also in the shadow, while the program's rows have the legs)."""
        quat = np.asarray(st["pose"]["quat"], float)
        gyro = np.asarray(st["velocity"]["angular_body"], float)
        q = np.asarray(st["joints"]["q"], float)
        dq = np.asarray(st["joints"]["dq"], float)
        tgt = np.asarray(st["joints"]["target"], float)
        self.prev = tgt[:12].copy()
        arms, waist_yaw = tgt[15:29], float(tgt[12])
        cmd = self.cmd if self.active else np.zeros(3)
        if self.warm:
            fr, _ = self.f.frame(quat, gyro, q, dq, cmd, arms, waist_yaw)
            self.f.history = np.tile(fr, self.f.history_len)
            self.warm = False
        self.target = self.f.step(quat, gyro, q, dq, cmd, arms, waist_yaw)[:12].copy()
        return self.target

    def _legs_row(self):
        """FALCON's targets for the next step, within the joint ranges (a plan is refused beyond them: the arbiter's
        own walker sent FALCON's targets unchecked, which only pushed a joint harder into its limit) and the speed limits
        of the legs' target in force (the continuity rule for a plan's first row); held over both control steps."""
        t = np.asarray(self.target, float)
        if self.lo is not None:
            t = np.clip(t, self.lo, self.hi)
        if self.prev is not None and self.step_max is not None:
            t = np.clip(t, self.prev - self.step_max, self.prev + self.step_max)
        return [round(float(x), 5) for x in t]

    def legs_plan(self):
        r = self._legs_row()
        return {"type": "plan", "groups": ["legs"], "q": [r] * CPS, "kp": self.kp, "kd": self.kd}

    def _gains(self, v, mine, default, cols):
        """FALCON's leg gains, then the program's for its columns (one number, a list, or the platform's default)."""
        if isinstance(v, list):
            return mine + [float(x) for x in v[-cols:]]
        if v is not None:
            return mine + [float(v)] * cols
        return mine + (default[-cols:] if default else [])

    def wrap(self, body):
        """The command to send this world step for the program's `body` (the class text); None: nothing to send."""
        b = body if isinstance(body, dict) else None
        t = (b or {}).get("type")
        lim = np.array(JOYSTICK_MAX)
        if t == "walk" or (t == "release" and b.get("group") == "legs"):
            v = b.get("v", (0.0, 0.0, 0.0)) if t == "walk" else (0.0, 0.0, 0.0)
            self.cmd, self.active = np.clip(np.asarray(v, float), -lim, lim), True
            return self.legs_plan()
        if t == "joints":
            q = b.get("q")
            rows = q if (q and isinstance(q[0], list)) else [q]
            full = bool(rows) and len(rows[0]) == 29
            if b.get("walk") is not None:
                self.cmd, self.active = np.clip(np.asarray(b["walk"], float), -lim, lim), True
            elif full:  # the program's rows take the legs (a throw, a pick-up): FALCON in the shadow
                self.active = False
                return b
            if not self.active:
                return b
            # 17 targets (or joints with walk): one joints command of all 29, FALCON's leg row on every row (a joints
            # command saturates at the limits, as the program's own command would)
            leg = self._legs_row()
            wa = [list(r)[-17:] for r in rows]
            out = {k: v for k, v in b.items() if k not in ("walk", "q", "qd", "tau", "kp", "kd")}
            out["q"] = [leg + w for w in wa]
            kp = self._gains(b.get("kp"), self.kp, self.def_kp, 17)
            kd = self._gains(b.get("kd"), self.kd, self.def_kd, 17)
            if len(kp) == 29 and len(kd) == 29:
                out["kp"], out["kd"] = kp, kd
            for k in ("qd", "tau"):
                v = b.get(k)
                if isinstance(v, list) and v and isinstance(v[0], list):
                    out[k] = [[0.0] * 12 + list(r)[-17:] for r in v]
                elif isinstance(v, list) and v:
                    out[k] = [0.0] * 12 + list(v)[-17:]
            return out
        if t == "plan":
            groups = list(b.get("groups") or [])
            if "legs" in groups:
                self.active = False
                return b
            if not self.active:
                return b
            n, cols = len(b["q"]), len(b["q"][0])
            leg = self._legs_row()
            out = dict(b)
            out["groups"] = ["legs"] + groups
            out["q"] = [leg + list(r) for r in b["q"]]
            kp = self._gains(b.get("kp"), self.kp, self.def_kp, cols)
            kd = self._gains(b.get("kd"), self.kd, self.def_kd, cols)
            out["kp"], out["kd"] = kp, kd
            for k in ("qd", "tau"):
                v = b.get(k)
                if isinstance(v, list) and v and isinstance(v[0], list):
                    out[k] = [[0.0] * 12 + list(r) for r in v]
            return out
        if t == "grip" or not self.active:  # a grip alone this step (the legs keep last step's target)
            return b
        return self.legs_plan() if b is None else b
