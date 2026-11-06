"""The beach volleyball runner: a legs-only walking-and-running policy for the G1 (29 DOF), pure numpy at run time,
with the walker API of bodies/unitree_g1/falcon.py and agile.py, so a rig or an arbiter can drive the legs with it:

    from sports.beachvolleyball.runner.runner import Runner, install
    pol = Runner()                                  # pp_runner_g1.npz beside this file
    install(arb, pol, cap=(2.0, 0.8, 0.5, 1.57), accel=(2.0, 2.0, 4.0))   # on an Arbiter / OpenArbiter (see install)
    targets = pol.step(quat, gyro, q, dq, cmd)      # every 20 ms: the 12 leg targets (Unitree's order); cmd (vx, vy, wz)

Trained in mjlab (MuJoCo Warp, PPO; the recipe and the numbers: README.md) on the match's robot model (train/prep_model.py):
the legs on PD at Unitree's deployment walking gains (body.toml [walk] kp / kd), every torque through Unitree's
torque-speed curves ([motors]) and the URDF effort, the waist and arms moved at random by a stand-in player
(swings, raised arms, sudden motions at the joint speed limits), impulses at the palms and pushes; then with the
legs' self-collision on (capsules around the thighs, shins and ankles) and penalised; last (2026-10-23) with the legs'
joints near their hard range stops and foot forces above 3 body weights penalised (it had leaned on the right
ankle-pitch stop); then (2026-10-31) running backwards up to 2.5 m/s (it had stopped at 1.2).

The observation is what the robot measures, the last 5 frames of each term (oldest first), terms in this order:
    pelvis angular velocity (rad/s, pelvis frame: the IMU gyro)      3
    gravity (0, 0, -1) in the pelvis frame                           3
    command (vx, vy m/s; wz rad/s; robot frame)                      3
    q - default (29 joints, Unitree's motor order)                   29
    joint speeds (rad/s)                                             29
    last action (12)                                                 12
normalised by the training's running mean and standard deviation ((x - mean) / (std + 0.01)), then an MLP
395 -> 512 -> 256 -> 128 (ELU) -> 12; leg targets = stance + 0.25 x action. The first frame after reset() fills the
history (as mjlab's history buffer after a reset). The waist and arm targets are not inputs (the policy reads the
measured joints); step() accepts falcon.py's arms / waist_yaw arguments and ignores them.

The command cap is a parameter (cap: forward, backward, sideways, turn): the command is clipped to it here; the world's
rate limit (accel) lives in the arbiter (install). The training range: forward 3.5 m/s, back 2.5, sideways 1.2,
turn 2.5 rad/s. Weights with a pelvis height input (a 4th command value; set_height) work too; these have none.
Deterministic: plain float64 numpy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "pp_runner_g1.npz"
N_LEG, N_JOINT = 12, 29
# The platform's use (world.py World.give: the scripted pair, the upper-bound receivers; never given to a player's
# robot: the reference player, a player program, brings its own copy: [modes.low] oracle_files, in its process): the
# command cap (forward, backward, sideways m/s, turn rad/s; no fall in 80 x 20 s of random commands inside it with the
# arms moving at random and 5 N s palm impulses: README) and its rate limit (vx, vy, wz per s); the navigator's model
# of the runner (navigate.py: its walking table and lags), calibrated in the match's world by navcal.py (README)
CAP = (3.0, 2.5, 1.0, 2.5)                          # validate.py's CONTROL envelope, back 2.5 (no fall in 60 x 20 s;
                                                    # 2026-10-31: at 2.5 it runs 2.2 m/s), the turn its training range's
ACCEL = (5.0, 5.0, 10.0)                            # (yaw_ff on top of the heading's 1.57); the navigator caps forward
                                                    # and backward apart (vx_back_max_m_s)
# The fixed v1 (iteration 8699) as B9 ran it at the 1.56 m net (113/300; dev/pingyue-bv-rx2 292198a87, 36134d81f):
# yaw_ff from its open-loop sweep in the match's world (it turns left as it runs, +0.17 rad/s at 1 m/s to +0.41 at 3,
# at wz 0; these wz cancel it), vy_gain and LAG from navcal.py fit; kept for the faster runner of 2026-10-31
# (iteration 10000; navcal.py: these lags reach the goal sooner than its fit's 0.4, 0.45, 0.25)
WALKING = {"vx_max_m_s": 3.0, "vx_back_max_m_s": 2.5, "vy_max_m_s": 1.0, "wz_max_rad_s": 1.57, "accel_m_s2": 5.0,
           "stand_trunk_m": 0.78, "vy_gain": 0.85, "min_speed_m_s": 0.3, "min_turn_rad_s": 0.9,
           "heading_gain_1_s": 3.0, "yaw_ff": ((0.0, 0.0), (1.0, -0.3), (1.5, -0.6), (2.0, -0.9), (2.5, -1.3),
                                                (3.0, -1.7))}
LAG = (0.3, 0.35, 0.2)                              # s: speeding up forwards, slowing down (or backwards), sideways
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


_LOADED: dict = {}


def _weights(path) -> dict:
    """The weights file's arrays, read once per process (a robot's legs are made afresh after every placement: 12 ms
    a read, task 61)."""
    key = str(path)
    if key not in _LOADED:
        with np.load(path) as z:
            _LOADED[key] = {k: z[k] for k in z.files}
    return _LOADED[key]


class Runner:
    """The runner for one robot: the observation history and the last action; step() every 20 ms. For the rig and the
    arbiter like falcon.py's Falcon (default: the legs' stance, kp / kd: the legs' PD, reset, targets, state)."""

    def __init__(self, weights=WEIGHTS, cap=None):
        z = _weights(weights)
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
        self.height_nominal = float(z["height_nominal"]) if "height_nominal" in z else None
        self.height = self.height_nominal
        self.fixture = (z["parity_obs"], z["parity_action"]) if "parity_obs" in z else None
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
