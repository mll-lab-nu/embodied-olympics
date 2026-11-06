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

    def forward_legs(self, obs):
        """low-17 (x1 speed): forward() for step(): the arm actor's output is never applied nor fed back (step sets it
        to 0), so it is not computed: the same leg targets and history, bit for bit, at half the policy's cost."""
        return np.clip(np.r_[mlp(self.lower, obs), np.zeros(N_ARM)], -self.clip, self.clip)

    def step(self, quat, gyro, q, dq, cmd, arms, waist_yaw):
        f, self.heading = self.frame(quat, gyro, q, dq, cmd, arms, waist_yaw)
        self.history = np.r_[self.history[N_FRAME:], f]
        self.action = self.forward_legs(self.history)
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

    GROUPS = {"legs": slice(0, 12), "waist": slice(12, 15), "arms": slice(15, 29)}

    def __init__(self, robot=None, upper_ff=None):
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
        tl = robot.get("torque_limit_nm")
        self.tau_max = np.asarray(tl[:12], float) * (1.0 - 1e-3) if tl else None
        sp = robot.get("speed_limit_rad_s")
        self.step_max = (np.asarray(sp[:12], float) * 0.01 * (1.0 - 1e-3)) if sp else None
        pl = robot.get("plan") or {}
        self.def_kp = [float(x) for x in pl.get("default_kp", [])] or None
        self.def_kd = [float(x) for x in pl.get("default_kd", [])] or None
        hg = robot.get("hold_gains") or {}
        self.hold_kp = [float(x) for x in hg.get("kp", [0.0] * 29)]
        self.hold_kd = [float(x) for x in hg.get("kd", [0.0] * 29)]
        # upper_ff(q, quat) -> the 17 gravity torques of the waist and the arms (builtin_players Gravity.upper): the
        # body's hold the arbiter gave a placed robot's waist and arms until the player commanded them (its servo gains
        # with gravity compensation), now the program's own (the seat's placement holds them by plain PD only)
        self.upper_ff = upper_ff
        self.prev = None  # the legs' target in force (the observed joints.target)
        # low-17 (x1): the live loop's act latency (s): a command decided on the state of step k takes effect at
        # k + 1 + lead / dt, so the policy ticks on the state carried that far ahead (_ahead); 0 in process and at x5
        self.lead_s = 0.0
        self.place()

    def place(self):
        self.f.reset()
        self.cmd = np.zeros(3)
        self.active = True  # FALCON has the legs
        self.warm = True
        self.target = None  # the leg targets for the next world step
        self.tau = [0.0] * 12  # the legs' feed-forward that makes up for a clipped target (_legs_row)
        self.held = {"waist": self.upper_ff is not None, "arms": self.upper_ff is not None}  # held as the body held them
        self.held_q = None  # their targets at the placement (the carry pose for the check ball's holder)
        self.upper_tau = None
        self.refused = 0
        self.last_obs = None  # low-17: (step, dq, gyro) of the last reading (_ahead's acceleration)
        self.sent_row = None  # low-17: the legs row of the last command sent (in force when the next one takes effect)

    @property
    def stepping(self) -> bool:
        return bool(self.active and np.any(self.f.command(self.cmd) != 0.0))

    AHEAD_ACC = 1.0  # low-17: the share of the last two readings' acceleration _ahead carries (0: the speeds alone)

    def _ahead(self, st, k):
        """low-17 (x1): the observed state carried lead_s ahead, to the world step the command takes effect at, so
        the policy ticks where it ticks in process (one policy tick after the state it acts from): the joints at their
        speeds plus the acceleration between the last two readings (one world step apart), the attitude turned by
        the pelvis's body angular velocity; the legs' target in force there is the legs row sent last."""
        L = float(self.lead_s)
        j, pose, vel = st["joints"], st["pose"], st["velocity"]
        q, dq = np.asarray(j["q"], float), np.asarray(j["dq"], float)
        w = np.asarray(vel["angular_body"], float)
        acc, wacc = np.zeros_like(dq), np.zeros(3)
        lo = self.last_obs
        if lo is not None and k is not None and lo[0] is not None and 0 < int(k) - int(lo[0]) <= 2:
            gap = (int(k) - int(lo[0])) * CPS * 0.01  # the readings' world steps apart (CPS 10 ms rows each)
            acc = self.AHEAD_ACC * (dq - lo[1]) / gap
            wacc = self.AHEAD_ACC * (w - lo[2]) / gap
        self.last_obs = (k, dq.copy(), w.copy())
        q2 = q + dq * L + 0.5 * acc * L * L
        dq2 = dq + acc * L
        th = w * L + 0.5 * wacc * L * L
        a = float(np.linalg.norm(th))
        qw, qx, qy, qz = (float(x) for x in pose["quat"])
        if a > 1e-12:
            c, sn = math.cos(a / 2), math.sin(a / 2) / a
            rw, rx, ry, rz = c, th[0] * sn, th[1] * sn, th[2] * sn
            quat = [qw * rw - qx * rx - qy * ry - qz * rz, qw * rx + qx * rw + qy * rz - qz * ry,
                    qw * ry - qx * rz + qy * rw + qz * rx, qw * rz + qx * ry - qy * rx + qz * rw]
        else:
            quat = [qw, qx, qy, qz]
        tgt = list(j["target"])
        if self.sent_row is not None:
            tgt[:12] = list(self.sent_row)
        return {**st, "pose": {**pose, "quat": quat}, "velocity": {**vel, "angular_body": list(w + wacc * L)},
                "joints": {**j, "q": list(q2), "dq": list(dq2), "target": tgt}}

    def ahead_state(self, st, k=None):
        """low-17 (x1): the robot's whole observed state carried lead_s ahead for the program's decisions (_ahead's
        joints, attitude and the legs' target in force; the pelvis moved by its linear velocity, its yaw from the
        carried attitude); the state itself without a lead."""
        if self.lead_s <= 0.0:
            return st
        L = float(self.lead_s)
        out = self._ahead(st, k)
        pose, v = dict(out["pose"]), (st.get("velocity") or {}).get("linear")
        if v is not None:
            for i, key in enumerate(("x", "y", "z")):
                if key in pose:
                    pose[key] = round(float(pose[key]) + L * float(v[i]), 4)
        pose["yaw"] = round(heading_of(out["pose"]["quat"]), 4)
        return {**out, "pose": pose}

    def tick(self, st, k=None):
        """One policy tick on the robot's observed state (the end of the world step just run): the leg targets for
        the next world step (also in the shadow, while the program's rows have the legs). low-17: under a lead
        (lead_s > 0, the live x1 loop) on the state carried that far ahead (_ahead; k: the state's world step)."""
        if self.lead_s > 0.0:
            st = self._ahead(st, k)
        quat = np.asarray(st["pose"]["quat"], float)
        gyro = np.asarray(st["velocity"]["angular_body"], float)
        q = np.asarray(st["joints"]["q"], float)
        dq = np.asarray(st["joints"]["dq"], float)
        tgt = np.asarray(st["joints"]["target"], float)
        # where a plan's first row is checked from (the arbiter's continuity rule): the legs' target in force, or
        # where the joints are when the legs come from anything but a plan or a hold
        self.prev = (tgt[:12] if (st.get("owners") or {}).get("legs", "plan") in ("plan", "hold") else q[:12]).copy()
        self.q_legs = q[:12].copy()
        arms, waist_yaw = tgt[15:29], float(tgt[12])
        if any(self.held.values()):
            if self.held_q is None:
                self.held_q = [round(float(x), 5) for x in tgt[12:29]]
            self.upper_tau = [round(float(x), 4) for x in self.upper_ff(q, quat)]
        cmd = self.cmd if self.active else np.zeros(3)
        if self.warm:
            fr, _ = self.f.frame(quat, gyro, q, dq, cmd, arms, waist_yaw)
            self.f.history = np.tile(fr, self.f.history_len)
            self.warm = False
        self.target = self.f.step(quat, gyro, q, dq, cmd, arms, waist_yaw)[:12].copy()
        return self.target

    def _legs_row(self):
        """FALCON's targets for the next step as a plan row, held over both control steps: within the joint ranges (a
        plan is refused beyond them; the arbiter's own walker sent FALCON's targets unchecked) and the speed limits from
        the legs' target in force (the continuity rule for a plan's first row). What a clipped target loses goes as a
        feed-forward torque (self.tau = kp (FALCON's target - the row's), within the torque limits), so the PD torque
        is FALCON's own: kp (target - q) - kd qd."""
        t0 = np.asarray(self.target, float)
        t = t0
        if self.lo is not None:  # (1e-5 inside: the rounding below stays in range)
            t = np.clip(t, self.lo + 1e-5, self.hi - 1e-5)
        if self.prev is not None and self.step_max is not None:
            t = np.clip(t, self.prev - self.step_max, self.prev + self.step_max)
        row = np.round(t, 5)
        tau = np.asarray(self.kp) * (t0 - row)
        if self.tau_max is not None:
            tau = np.clip(tau, -self.tau_max, self.tau_max)
        self.tau = [round(float(x), 4) for x in tau]
        self.sent_row = [float(x) for x in row]  # low-17 (_ahead: the target in force at the next command's step)
        return [float(x) for x in row]

    def _held(self, skip=()):
        """The held groups (not in skip) as plan columns: [(group, row, kp, kd, tau)], in the body's order."""
        out = []
        if self.held_q is None or self.upper_tau is None:
            return out
        for g in ("waist", "arms"):
            if self.held.get(g) and g not in skip:
                sl = self.GROUPS[g]
                o = sl.start - 12
                n = sl.stop - sl.start
                out.append((g, self.held_q[o:o + n], self.hold_kp[sl], self.hold_kd[sl], self.upper_tau[o:o + n]))
        return out

    def legs_plan(self):
        r = self._legs_row()
        cols = [("legs", r, self.kp, self.kd, self.tau)] + self._held()
        out = {"type": "plan", "groups": [c[0] for c in cols], "q": [sum((c[1] for c in cols), [])] * CPS,
               "kp": sum((list(c[2]) for c in cols), []), "kd": sum((list(c[3]) for c in cols), [])}
        tau = sum((list(c[4]) for c in cols), [])
        if any(tau):
            out["tau"] = [tau] * CPS
        return out

    def _from_where_they_are(self, b, rows):
        """A joints command that takes the legs from FALCON: its leg columns saturated at the speed limits from where
        the legs are (the measured joints), row after row, as the arbiter saturated a command taking the legs from its
        own walker (OpenArbiter.command take: from the walker, from where it is; low-14's throws and pick-ups ran so);
        from FALCON's own plan the arbiter would saturate them from the target in force instead."""
        if self.step_max is None or getattr(self, "q_legs", None) is None:
            return b
        prev = np.asarray(self.q_legs, float)
        out_rows = []
        for r in rows:
            r = list(r)
            lg = np.clip(np.asarray(r[:12], float), prev - self.step_max, prev + self.step_max)
            prev = lg
            out_rows.append([round(float(x), 5) for x in lg] + r[12:])
        out = dict(b)
        out["q"] = out_rows if isinstance(b["q"][0], list) else out_rows[0]
        return out

    def _gains(self, v, mine, default, cols):
        """FALCON's leg gains, then the program's for its columns (one number, a list, or the platform's default)."""
        if isinstance(v, list):
            return mine + [float(x) for x in v[-cols:]]
        if v is not None:
            return mine + [float(v)] * cols
        return mine + (default[-cols:] if default else [])

    def step(self, st, body, k=None):
        """One world step: the program's command `body` for it (None, or what it would have sent to the arbiter's
        walker), its robot's observed state `st` (k: its world step, for _ahead); returns the command to send. The
        command first sets what FALCON runs on (its walking command, whether it has the legs), then FALCON ticks on
        the state, as the arbiter's walker ticked at the boundary where the command took effect."""
        self.intent(body)
        self.tick(st, k)
        out = self.emit(body)
        if self.handover or not self.active:  # the program's rows have the legs: no legs row of ours in force
            self.sent_row = None
        return out

    def intent(self, body):
        """What `body` does to the walker: a walk (or release legs, or joints with walk) gives FALCON the legs with
        its command (clipped to the joystick range: a release's is 0); 29 joint targets or a plan with the legs give
        them to the program's rows (FALCON in the shadow on a zero command, as the arbiter's)."""
        b = body if isinstance(body, dict) else None
        t = (b or {}).get("type")
        lim = np.array(JOYSTICK_MAX)
        self.handover = False  # FALCON gives the legs to the program's rows this step
        if t == "walk" or (t == "release" and b.get("group") == "legs"):
            v = b.get("v", (0.0, 0.0, 0.0)) if t == "walk" else (0.0, 0.0, 0.0)
            self.cmd, self.active = np.clip(np.asarray(v, float), -lim, lim), True
        elif t == "joints" and b.get("walk") is not None:
            self.cmd, self.active = np.clip(np.asarray(b["walk"], float), -lim, lim), True
        elif t == "joints":
            q = b.get("q")
            rows = q if (q and isinstance(q[0], list)) else [q]
            if rows and len(rows[0]) == 29:
                self.handover, self.active = self.active, False
        elif t == "plan" and "legs" in list(b.get("groups") or []):
            self.handover, self.active = self.active, False
        if t == "joints" and b.get("q") is not None:
            self.held = {"waist": False, "arms": False}
        elif t == "plan":
            for g in b.get("groups") or []:
                if g in self.held:
                    self.held[g] = False

    def wrap(self, body):
        """intent() and emit() without a tick (the target of the last tick)."""
        self.intent(body)
        return self.emit(body)

    def emit(self, body):
        """The command to send this world step for the program's `body` (the class text); None: nothing to send."""
        b = body if isinstance(body, dict) else None
        t = (b or {}).get("type")
        if t == "walk" or (t == "release" and b.get("group") == "legs"):
            return self.legs_plan()
        if t == "joints":
            q = b.get("q")
            rows = q if (q and isinstance(q[0], list)) else [q]
            full = bool(rows) and len(rows[0]) == 29
            if full and b.get("walk") is None and self.handover:
                return self._from_where_they_are(b, rows)
            if (full and b.get("walk") is None) or not self.active:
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
                pre = self.tau if k == "tau" else [0.0] * 12
                if isinstance(v, list) and v and isinstance(v[0], list):
                    out[k] = [pre + list(r)[-17:] for r in v]
                elif isinstance(v, list) and v:
                    out[k] = [pre + list(v)[-17:] for _ in wa]
                elif k == "tau" and any(self.tau):
                    out[k] = [self.tau + [0.0] * 17 for _ in wa]
            return out
        if t == "plan":
            groups = list(b.get("groups") or [])
            if "legs" in groups or not self.active:
                return b
            cols = len(b["q"][0])
            n = len(b["q"])
            leg = self._legs_row()
            held = self._held(skip=groups)  # (a held waist goes before the program's arms: the body's order)
            hw = [h for h in held if h[0] == "waist"]
            ha = [h for h in held if h[0] == "arms"]
            pk = self._gains(b.get("kp"), [], self.def_kp, cols)
            pd = self._gains(b.get("kd"), [], self.def_kd, cols)
            prog = ("prog", None, pk, pd, None)
            order = [("legs", leg, self.kp, self.kd, self.tau)] + hw + [prog] + ha
            out = dict(b)
            out["groups"] = ["legs"] + [h[0] for h in hw] + groups + [h[0] for h in ha]
            out["q"] = [sum((list(c[1]) if c[0] != "prog" else list(r) for c in order), []) for r in b["q"]]
            out["kp"] = sum((list(c[2]) for c in order), [])
            out["kd"] = sum((list(c[3]) for c in order), [])
            qd, tau = b.get("qd"), b.get("tau")
            if isinstance(qd, list) and qd and isinstance(qd[0], list):
                out["qd"] = [sum(([0.0] * len(c[1]) if c[0] != "prog" else list(r) for c in order), []) for r in qd]
            trows = tau if (isinstance(tau, list) and tau and isinstance(tau[0], list)) else [[0.0] * cols] * n
            out["tau"] = [sum((list(c[4]) if c[0] != "prog" else list(r) for c in order), []) for r in trows]
            if not any(any(r) for r in out["tau"]):
                out.pop("tau")
            return out
        if t == "grip" or not self.active:  # a grip alone this step (the legs keep last step's target)
            return b
        return self.legs_plan() if b is None else b
