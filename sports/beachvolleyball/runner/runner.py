"""The beach volleyball runner (v2): a legs-only walking-and-running policy for the G1 (29 DOF) with a pelvis height
command (crouch to 0.55 m: low digs), pure numpy at run time, with the walker API of bodies/unitree_g1/falcon.py and
agile.py, so a rig or an arbiter can drive the legs with it:

    from sports.beachvolleyball.runner.runner import Runner, install
    pol = Runner()                                  # runner_g1.npz beside this file
    install(arb, pol, cap=(2.0, 0.8, 0.5, 1.57), accel=(2.0, 2.0, 4.0))   # on an Arbiter / OpenArbiter (see install)
    pol.set_height(0.60)                            # the pelvis height command (m, 0.55-0.80), held until changed
    targets = pol.step(quat, gyro, q, dq, cmd)      # every 20 ms: the 12 leg targets (Unitree's order); cmd (vx, vy,
                                                    # wz) or (vx, vy, wz, height)

Trained in mjlab (MuJoCo Warp, PPO; the recipe and the numbers: README.md) on the match's robot model (train/prep_model.py):
the legs on PD at Unitree's deployment walking gains (body.toml [walk] kp / kd), every torque through Unitree's
torque-speed curves ([motors]) and the URDF effort, the waist and arms moved at random by a stand-in player
(swings, raised arms, sudden motions at the joint speed limits), impulses at the palms and pushes, the legs'
self-collision on (capsules around the thighs, shins and ankles) and penalised, the legs' positive mechanical power
penalised above 2.3 kW (10 ms mean) and 0.9 kW (1 s mean).

The observation is what the robot measures, the last 5 frames of each term (oldest first), terms in this order:
    pelvis angular velocity (rad/s, pelvis frame: the IMU gyro)      3
    gravity (0, 0, -1) in the pelvis frame                           3
    command (vx, vy m/s; wz rad/s; robot frame; pelvis height m)    4
    q - default (29 joints, Unitree's motor order)                   29
    joint speeds (rad/s)                                             29
    last action (12)                                                 12
normalised by the training's running mean and standard deviation ((x - mean) / (std + 0.01)), then an MLP
400 -> 512 -> 256 -> 128 (ELU) -> 12; leg targets = stance + 0.25 x action. The first frame after reset() fills the
history (as mjlab's history buffer after a reset). The waist and arm targets are not inputs (the policy reads the
measured joints); step() accepts falcon.py's arms / waist_yaw arguments and ignores them.

The command cap is a parameter (cap: forward, backward, sideways, turn): the command is clipped to it here; the world's
rate limit (accel) lives in the arbiter (install). The training range: forward 3.3 m/s, back 1.6, sideways 1.4,
turn 2.5 rad/s, pelvis height 0.55-0.80 m (at a speed above 0.8 m/s at least 0.55 + 0.15 per m/s more, above 2 m/s
the nominal 0.78).
The height is not in the arbiter's walking command: set Runner.height (or pass a 4th command value). Deterministic:
plain float64 numpy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "runner_g1.npz"
N_LEG, N_JOINT = 12, 29
# The platform's use (world.py World.give: the scripted pair, the upper-bound receivers; never a player's robot): the
# command cap (forward, backward, sideways m/s, turn rad/s; no fall in 80 x 20 s of random commands inside it with the
# arms moving at random and 5 N s palm impulses: README) and its rate limit (vx, vy, wz per s); the navigator's model
# of the runner (navigate.py: its walking table and lags), calibrated in the match's world by navcal.py (README)
CAP = (3.0, 1.2, 1.0, 1.57)                         # v2: validate.py's v2 envelope (no fall in 80 x 20 s); the
ACCEL = (5.0, 5.0, 10.0)                            # navigator caps forward and backward apart (vx_back_max_m_s)
WALKING = {"vx_max_m_s": 3.0, "vx_back_max_m_s": 1.2, "vy_max_m_s": 1.0, "wz_max_rad_s": 1.57, "accel_m_s2": 5.0,
           "stand_trunk_m": 0.78, "vy_gain": 0.93, "min_speed_m_s": 0.3, "min_turn_rad_s": 0.9,
           "heading_gain_1_s": 3.0}
LAG = (0.2, 0.3, 0.25)                              # s: speeding up forwards, slowing down (or backwards), sideways
                                                    # (v1's; navcal.py fit on v2: 0.45 / 0.65 / 0.3, slower to 20 cm)
HEIGHT_RANGE = (0.55, 0.80)                         # m: the pelvis height command (v2), its training range
HEIGHT_NOMINAL = 0.78                               # m: the walking height (the match's stand_trunk_m)


def height_floor(speed: float) -> float:
    """The lowest pelvis height the runner trained with at a walking speed |(vx, vy)| (m/s): 0.55 up to 0.8 m/s, then
    0.15 m higher per m/s, the nominal height from 2.3 m/s (above 2 m/s it only trained at the nominal height)."""
    return min(HEIGHT_NOMINAL, HEIGHT_RANGE[0] + 0.15 * max(0.0, float(speed) - 0.8))


def mlp(layers, x):
    """Linear + ELU per hidden layer, a linear output (as falcon.py)."""
    for k, (w, b) in enumerate(layers):
        x = w @ x + b
        if k < len(layers) - 1:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
    return x


def gravity_in(quat):
    """(0, 0, -1) in the frame of the quaternion (w, x, y, z)."""
    w, x, y, z = quat
    return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)])


class Runner:
    """The runner for one robot: the observation history and the last action; step() every 20 ms. For the rig and the
    arbiter like falcon.py's Falcon (default: the legs' stance, kp / kd: the legs' PD, reset, targets, state)."""

    def __init__(self, weights=WEIGHTS, cap=None):
        z = np.load(weights)
        n = int(z["n_layers"])
        self.layers = [(z[f"w{k}"].astype(float), z[f"b{k}"].astype(float)) for k in range(n)]
        self.mean, self.std = z["obs_mean"].astype(float), z["obs_std"].astype(float)
        self.eps = float(z["obs_eps"])
        self.default_all = z["default_q"].astype(float)       # 29: the legs' stance, the waist and arms' rest
        self.default = self.default_all[:N_LEG].copy()         # the legs' stance (as WalkPolicy.default)
        self.kp, self.kd = z["kp"].astype(float), z["kd"].astype(float)     # the legs' PD (12)
        self.scale = float(z["action_scale"])
        self.history_len = int(z["history"])
        self.cmd_lo, self.cmd_hi = z["command_min"].astype(float), z["command_max"].astype(float)   # training
        self.terms = (3, 3, len(self.cmd_lo), N_JOINT, N_JOINT, N_LEG)    # one frame of each term (docstring)
        self.height_nominal = float(z["height_nominal"]) if "height_nominal" in z.files else None
        self.height = self.height_nominal
        self.fixture = (z["parity_obs"], z["parity_action"]) if "parity_obs" in z.files else None
        self.set_cap(cap)
        self.reset()

    def set_cap(self, cap=None):
        """The command cap (forward, backward, sideways, turn; m/s, m/s, m/s, rad/s), within the training range;
        None: the training range."""
        if cap is None:
            self.lo, self.hi = self.cmd_lo.copy(), self.cmd_hi.copy()
            return
        f, b, s, t = (float(x) for x in cap)
        self.lo, self.hi = self.cmd_lo.copy(), self.cmd_hi.copy()
        self.lo[:3] = np.maximum(self.cmd_lo[:3], [-b, -s, -t])
        self.hi[:3] = np.minimum(self.cmd_hi[:3], [f, s, t])

    def set_height(self, h: float) -> float:
        """The pelvis height command (m; HEIGHT_RANGE, held until changed): crouch for low balls (a planner on the
        platform reaches it as arb.rig.policy.set_height(h)). Keep it at or above height_floor(speed) while walking.
        Returns the height in force (clipped to the training range); a runner without a height input (v1) ignores it."""
        if self.height_nominal is None:
            return None
        self.height = float(np.clip(h, self.cmd_lo[3], self.cmd_hi[3]))
        return self.height

    def reset(self):
        self.action = np.zeros(N_LEG)
        self.hist = None                                       # the next frame fills it
        self.targets = self.default.copy()

    def command(self, cmd):
        """The command as the policy sees it: (vx, vy, wz) and, with a height input, the height (cmd's 4th value or
        Runner.height), clipped to the cap and the training range."""
        c = np.asarray(cmd, float)
        if len(self.lo) == 3:
            return np.clip(c[:3], self.lo, self.hi)
        h = c[3] if c.size > 3 else self.height
        return np.clip(np.r_[c[:3], h], self.lo, self.hi)

    def frame(self, quat, gyro, q, dq, cmd):
        return (np.asarray(gyro, float), gravity_in(quat), self.command(cmd),
                np.asarray(q, float) - self.default_all, np.asarray(dq, float), self.action.copy())

    def observation(self, f):
        """Append frame f (the oldest dropped; the first fills the history) and return the flat observation."""
        if self.hist is None:
            self.hist = [np.tile(x, (self.history_len, 1)) for x in f]
        else:
            self.hist = [np.vstack([h[1:], x]) for h, x in zip(self.hist, f)]
        return np.concatenate([h.ravel() for h in self.hist])

    def forward(self, obs):
        return mlp(self.layers, (obs - self.mean) / (self.std + self.eps))

    def step(self, quat, gyro, q, dq, cmd, arms=None, waist_yaw=None):
        """One policy tick. quat (w, x, y, z) and gyro (pelvis frame) of the pelvis; q, dq: the 29 joints in Unitree's
        motor order (legs, waist yaw / roll / pitch, left arm, right arm); cmd: vx, vy, wz (robot frame), optionally
        the height. arms, waist_yaw: not used. Returns the 12 leg targets."""
        obs = self.observation(self.frame(quat, gyro, q, dq, cmd))
        self.action = self.forward(obs)
        self.targets = self.default + self.scale * self.action
        return self.targets

    def wrist_torque(self, kp):
        """No arm residual (falcon.py's API): zeros."""
        return np.zeros(14)

    def state(self):
        """The policy's memory (last action, history): for hashing and copying."""
        h = np.zeros(self.history_len * sum(self.terms)) if self.hist is None else \
            np.concatenate([x.ravel() for x in self.hist])
        return np.r_[self.action, h, self.hist is None, self.height or 0.0]

    def parity(self):
        """max |this port - torch| over the fixture stored with the weights (train/export.py)."""
        obs, ref = self.fixture
        return float(max(np.max(np.abs(self.forward(o.astype(float)) - r)) for o, r in zip(obs, ref)))


def install(arb, policy: Runner, cap=None, accel=None):
    """Put the runner on the legs of an arbiter (bodies/control/arbiter.py Arbiter or opencontrol.py OpenArbiter) built
    on a G1 rig made with walker="falcon_legs": the rig's policy and leg gains, the arbiter's walking gains, rest
    stance and command limits (cap: forward, backward, sideways, turn; accel: the command's rate limit per second,
    vx, vy, wz). The library's walker list (body.py G1Body.walkers) does not know the runner yet: this is the
    stand-in until it does."""
    rig = arb.rig
    policy.set_cap(cap)
    rig.policy = policy
    rig.lkp, rig.lkd = policy.kp, policy.kd
    rig.leg_targets = policy.default.copy()
    rig.residual = False
    arb.walk_kp, arb.walk_kd = policy.kp, policy.kd
    arb.residual = False
    L = arb.GROUPS["legs"]
    arb.rest[L] = policy.default
    if cap is not None:
        f, b, s, t = cap
        arb.cmd_max = np.array([max(f, b), s, t], float)
    if accel is not None:
        arb.cmd_step = np.asarray(accel, float) * arb.dt
    arb.reset_state()
    return arb
