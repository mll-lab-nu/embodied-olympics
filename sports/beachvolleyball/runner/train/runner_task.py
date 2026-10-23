"""mjlab task "BV-Runner-G1-v2": the runner v2, a legs-only running policy with a height command for the beach
volleyball G1 (training side; needs mjlab 1.6.0, torch, a CUDA GPU). The deployed policy is pure numpy (../runner.py);
export.py turns a checkpoint into its npz.

What matches the match (sports/beachvolleyball: the robot library's G1 through bodies/control/arbiter.py):
  model      g1_runner_train.xml (prep_model.py): the match's robot without meshes (same bodies, inertias, joints,
             armature 0.01, frictionloss 0.3, foot spheres with friction 0.6, palms)
  motors     torque motors; the PD runs every physics step; every torque goes through Unitree's torque-speed curve
             (body.toml [motors], as bodies/servo.py Actuators) and the URDF effort
  legs       the policy's 12 targets = stance + 0.25 x action at the runner's PD gains (RUNNER_KP / KD: body.toml
             [walk] kp / kd, Unitree's deployment walking gains = the open-control platform's leg gains); 50 Hz
  upper body the waist and arms on the body's servo gains (body.toml [controller]) with targets moving at random
             (UpperBodyDisturbance: the player's swings, raised arms, sudden motions up to the joint speed limits)
  sensing    the actor sees only what the robot measures: pelvis gyro, gravity in the pelvis frame (IMU), the 29
             joint positions and speeds, its last action, the command (vx, vy, wz, pelvis height); 5 frames
  legs       the left and right legs touch each other (capsules around the thighs, shins, ankles; the feet), penalised
  power      the legs' positive mechanical power: its 10 ms mean and its 1 s mean penalised above 2.3 / 0.9 kW
Physics: 2 ms steps (the match: 1 ms), implicitfast, Newton, pyramidal cones; the sim-to-sim check (../validate.py)
runs the policy in the match's own stack.
"""
from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import torch

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg, pd_torque
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RingPatternCfg, TerrainHeightSensorCfg
from mjlab.envs.mdp import events as ev
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.utils.spec_config import CollisionCfg

import mujoco

HERE = Path(__file__).resolve().parent
BODY_TOML = HERE.parents[3] / "bodies" / "unitree_g1" / "body.toml"
DECL = tomllib.loads(BODY_TOML.read_text())
TASK_ID = "BV-Runner-G1-v2"

SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
LEGS = [f"{s}_{j}_joint" for s in SIDES for j in LEG]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARMS = [f"{s}_{a}_joint" for s in SIDES for a in ARM]
JOINTS = LEGS + WAIST + ARMS                         # Unitree's motor order = the model's joint order (29)

RUNNER_KP = [float(x) for x in DECL["walk"]["kp"]]  # the legs' PD (per side): hip pitch, roll, yaw, knee, ankle x 2
RUNNER_KD = [float(x) for x in DECL["walk"]["kd"]]
ACTION_SCALE = 0.25
STANCE = {"hip_pitch": -0.1, "knee": 0.3, "ankle_pitch": -0.2}   # body.toml [walk] default_angles (legs)
REST = dict(zip(WAIST, (0.0, 0.0, 0.0)))
REST.update(zip(ARMS, list(DECL["rest"]["other_arm"]) + list(DECL["rest"]["arm"])))
EFFORT = {"hip_pitch": 88, "hip_roll": 139, "hip_yaw": 88, "knee": 139, "ankle_pitch": 50, "ankle_roll": 50,
          "waist_yaw": 88, "waist_roll": 50, "waist_pitch": 50, "shoulder_pitch": 25, "shoulder_roll": 25,
          "shoulder_yaw": 25, "elbow": 25, "wrist_roll": 25, "wrist_pitch": 5, "wrist_yaw": 5}   # URDF (model.xml)


# ---------------------------------------------------------------------------------------------------- the motors
def _short(joint: str) -> str:
    j = joint.replace("_joint", "")
    return j.split("_", 1)[1] if j.startswith(("left_", "right_")) else j


@dataclass(kw_only=True)
class UnitreeMotorCfg(IdealPdActuatorCfg):
    """Explicit PD every physics step through Unitree's torque-speed curve (bodies/servo.py Actuators.limit): a torque
    along the motion at most y1 below x1 rad/s, falling linearly to 0 at x2; against the motion at most y2; both
    capped by the effort limit."""
    x1: float
    x2: float
    y1: float
    y2: float

    def build(self, entity, target_ids, target_names):
        return UnitreeMotor(self, entity, target_ids, target_names)


class UnitreeMotor(IdealPdActuator):
    param_names = (*IdealPdActuator.param_names, "x1", "x2", "y1", "y2")

    @staticmethod
    def control_law(params, cmd: ActuatorCmd) -> torch.Tensor:
        tau = pd_torque(params["stiffness"], params["damping"], cmd)
        a = cmd.vel.abs()
        fall = torch.clamp(1.0 - (a - params["x1"]) / (params["x2"] - params["x1"]), 0.0, 1.0)
        along = torch.minimum(params["y1"] * torch.where(a < params["x1"], torch.ones_like(a), fall), params["force_limit"])
        against = torch.minimum(params["y2"], params["force_limit"])
        lim = torch.where(tau * cmd.vel > 0, along, against)
        return torch.clamp(tau, -lim, lim)

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        n, k = data.nworld, len(self._target_names)
        for name in ("x1", "x2", "y1", "y2"):
            setattr(self, name, torch.full((n, k), float(getattr(self.cfg, name)), device=device))


def motor_groups() -> tuple:
    """One actuator config per (joint kind, gains): the legs at the runner's gains, the waist / arms at the servo's."""
    mot, assign = DECL["motors"], DECL["motors"]["assign"]
    C = DECL["controller"]
    gains = {}
    for i, j in enumerate(LEG):
        gains[j] = (RUNNER_KP[i], RUNNER_KD[i])
    for i, j in enumerate(("waist_yaw", "waist_roll", "waist_pitch")):
        gains[j] = (C["kp"]["waist"][i], C["kd"]["waist"][i])
    for i, j in enumerate(ARM):
        gains[j] = (C["kp"]["arm"][i], C["kd"]["arm"][i])
    out = []
    for kind, (kp, kd) in gains.items():
        c = mot[assign[kind]]
        names = (kind + "_joint",) if kind.startswith("waist") else (f".*_{kind}_joint",)
        out.append(UnitreeMotorCfg(target_names_expr=names, stiffness=float(kp), damping=float(kd),
                                   effort_limit=float(EFFORT[kind]), armature=0.01, frictionloss=0.3,
                                   x1=c["X1"], x2=c["X2"], y1=c["Y1"], y2=c["Y2"],
                                   delay_min_lag=0, delay_max_lag=3 if kind in LEG else 0))
    return tuple(out)


FEET = r"^(left|right)_foot[1-4]_collision$"
LEG_CAPS = r"^(left|right)_.*_leg_collision$"


def robot_cfg(leg_collision: bool = False) -> EntityCfg:
    """leg_collision: the left leg's capsules and feet touch the right leg's (bits 2 / 4; the feet also the
    ground, bit 1), as the match's self-collision pairs do; the capsules do not touch the ground."""
    init = {f".*_{k}_joint": v for k, v in STANCE.items()}
    init.update({k: v for k, v in REST.items()})
    col = CollisionCfg(geom_names_expr=(FEET,), contype=1, conaffinity=1, condim=3, priority=1, friction=(0.6,))
    if leg_collision:
        lf, rf, lc, rc = r"^left_foot.*", r"^right_foot.*", r"^left_.*_leg_collision$", r"^right_.*_leg_collision$"
        col = CollisionCfg(geom_names_expr=(FEET, LEG_CAPS), contype={lf: 3, rf: 5, lc: 2, rc: 4},
                           conaffinity={lf: 5, rf: 3, lc: 4, rc: 2}, condim={lf: 3, rf: 3, lc: 1, rc: 1},
                           priority={lf: 1, rf: 1, lc: 0, rc: 0}, friction={lf: (0.6,), rf: (0.6,)})
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.793), joint_pos=init, joint_vel={".*": 0.0}),
        collisions=(col,),
        spec_fn=lambda: mujoco.MjSpec.from_file(str(HERE / "g1_runner_train.xml")),
        articulation=EntityArticulationInfoCfg(actuators=motor_groups(), soft_joint_pos_limit_factor=0.95),
    )


# ---------------------------------------------------------------------------------------------------- upper body
@dataclass(kw_only=True)
class UpperBodyDisturbanceCfg(ActionTermCfg):
    """The waist and arms moved by a random 'player': a new goal pose every hold_s, reached at a random speed up to
    the joint speed limits (or the rest pose with p_rest); amplitude scales the goals' spread (curriculum)."""
    hold_s: tuple[float, float] = (0.25, 2.0)
    speed: tuple[float, float] = (1.0, 37.0)
    p_rest: float = 0.25
    p_fast: float = 0.3                       # a goal reached at the joint speed limits (sudden motions)
    amplitude: float = 1.0

    def build(self, env):
        return UpperBodyDisturbance(self, env)


# goal ranges (rad), sampled within, then blended toward rest by (1 - amplitude); legal ranges of the joints
UB_RANGE = {"waist_yaw_joint": (-0.8, 0.8), "waist_roll_joint": (-0.25, 0.25), "waist_pitch_joint": (-0.3, 0.45)}
for s, sign in (("left", 1.0), ("right", -1.0)):
    UB_RANGE[f"{s}_shoulder_pitch_joint"] = (-3.0, 1.2)
    UB_RANGE[f"{s}_shoulder_roll_joint"] = tuple(sorted((sign * -0.2, sign * 2.0)))
    UB_RANGE[f"{s}_shoulder_yaw_joint"] = (-1.4, 1.4)
    UB_RANGE[f"{s}_elbow_joint"] = (-0.9, 2.0)
    UB_RANGE[f"{s}_wrist_roll_joint"] = (-1.5, 1.5)
    UB_RANGE[f"{s}_wrist_pitch_joint"] = (-1.2, 1.2)
    UB_RANGE[f"{s}_wrist_yaw_joint"] = (-1.2, 1.2)
UB_SPEED = dict(zip(WAIST, DECL["limits"]["waist"]["speed_rad_s"]))
UB_SPEED.update({f"{s}_{a}_joint": v for s in SIDES for a, v in zip(ARM, DECL["limits"]["arm"]["speed_rad_s"])})


class UpperBodyDisturbance(ActionTerm):
    def __init__(self, cfg: UpperBodyDisturbanceCfg, env):
        super().__init__(cfg, env)
        ids, names = self._entity.find_joints(tuple(WAIST + ARMS), preserve_order=True)
        self.ids = torch.tensor(ids, device=self.device, dtype=torch.long)
        dev, n = self.device, self.num_envs
        t = lambda xs: torch.tensor(xs, device=dev, dtype=torch.float)
        self.lo, self.hi = t([UB_RANGE[j][0] for j in names]), t([UB_RANGE[j][1] for j in names])
        self.rest, self.vmax = t([REST[j] for j in names]), t([UB_SPEED[j] for j in names])
        self.cur = self.rest.repeat(n, 1)
        self.goal = self.cur.clone()
        self.speed = torch.ones(n, device=dev)
        self.timer = torch.zeros(n, device=dev)
        self.amplitude = float(cfg.amplitude)
        self.dt_phys = env.physics_dt
        self._raw = torch.zeros(n, 0, device=dev)

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def _new_goals(self, ids):
        k = len(ids)
        u = torch.rand(k, len(self.lo), device=self.device)
        g = self.lo + (self.hi - self.lo) * u
        g = self.rest + self.amplitude * (g - self.rest)
        rest = torch.rand(k, 1, device=self.device) < self.cfg.p_rest
        self.goal[ids] = torch.where(rest, self.rest.expand(k, -1), g)
        sp = torch.empty(k, device=self.device).uniform_(*self.cfg.speed)
        fast = torch.rand(k, device=self.device) < self.cfg.p_fast
        self.speed[ids] = torch.where(fast, torch.full_like(sp, 1e3), sp)
        self.timer[ids] = torch.empty(k, device=self.device).uniform_(*self.cfg.hold_s)

    def process_actions(self, actions):
        self.timer -= self._env.step_dt
        ids = (self.timer <= 0).nonzero().flatten()
        if len(ids):
            self._new_goals(ids)

    def apply_actions(self):
        step = torch.minimum(self.speed[:, None], self.vmax[None, :]) * self.dt_phys
        self.cur = self.cur + torch.clamp(self.goal - self.cur, -step, step)
        self._entity.set_joint_position_target(self.cur, joint_ids=self.ids)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self.cur[env_ids] = self.rest
        self.goal[env_ids] = self.rest
        self.timer[env_ids] = torch.empty_like(self.timer[env_ids]).uniform_(0.2, 1.5)


# ---------------------------------------------------------------------------------------------------- power
@dataclass(kw_only=True)
class PowerMeterCfg(ActionTermCfg):
    """The joints' positive mechanical power, sum over joints of max(tau qd, 0), every physics step: the legs' (what
    the policy drives) and the whole robot's; per policy step the peak of its 10 ms mean and its 1 s mean (EMA)."""
    window_s: float = 0.010
    tau_s: float = 1.0

    def build(self, env):
        return PowerMeter(self, env)


class PowerMeter(ActionTerm):
    def __init__(self, cfg: PowerMeterCfg, env):
        super().__init__(cfg, env)
        ids, _ = self._entity.find_joints(tuple(JOINTS), preserve_order=True)
        self.ids = torch.tensor(ids, device=self.device, dtype=torch.long)
        n, dev = self.num_envs, self.device
        self.dt = env.physics_dt
        self.w = max(1, int(round(cfg.window_s / self.dt)))
        self.ring = torch.zeros(n, self.w, device=dev)          # the legs' power, the last w physics steps
        self.k = 0
        self.peak10 = torch.zeros(n, device=dev)                # this policy step's peak 10 ms mean (legs)
        self.ema = torch.zeros(n, device=dev)                   # 1 s mean (legs)
        self.peak10_all = torch.zeros(n, device=dev)
        self.ring_all = torch.zeros(n, self.w, device=dev)
        self.ema_all = torch.zeros(n, device=dev)
        self._raw = torch.zeros(n, 0, device=dev)

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def process_actions(self, actions):
        self.peak10.zero_()
        self.peak10_all.zero_()

    def apply_actions(self):
        d = self._entity.data
        p = torch.relu(d.qfrc_actuator[:, self.ids] * d.joint_vel[:, self.ids])
        pl, pa = p[:, :12].sum(dim=1), p.sum(dim=1)
        i = self.k % self.w
        self.ring[:, i], self.ring_all[:, i] = pl, pa
        self.k += 1
        self.peak10 = torch.maximum(self.peak10, self.ring.mean(dim=1))
        self.peak10_all = torch.maximum(self.peak10_all, self.ring_all.mean(dim=1))
        a = self.dt / self.cfg.tau_s
        self.ema += a * (pl - self.ema)
        self.ema_all += a * (pa - self.ema_all)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        for t in (self.ring, self.ring_all):
            t[env_ids] = 0.0
        for t in (self.peak10, self.ema, self.peak10_all, self.ema_all):
            t[env_ids] = 0.0


# ---------------------------------------------------------------------------------------------------- commands
@dataclass(kw_only=True)
class RunnerCommandCfg(CommandTermCfg):
    """Body-frame (vx, vy, wz) commands: modes (stand, run forward, back, sideways, turn, mixed), applied as a step or
    ramped at a random rate (the world rate-limits its command); vx_max etc. grow with the curriculum."""
    entity_name: str = "robot"
    h_min: float = 0.70                           # the pelvis height command (m): [h_min, h_max]; at a speed above
    h_max: float = 0.80                           # 0.8 m/s at least h_min + 0.15 per m/s more, up to the nominal
                                                  # height; above 2 m/s the nominal height (no crouch at a run)
    h_nominal: float = 0.78                       # the walking height (the match's stand_trunk_m)
    p_height: float = 0.5                         # a height other than the nominal one
    h_rate: tuple[float, float] = (0.5, 3.0)      # m/s for a ramped height change (or a step, p_step)
    vx_max: float = 1.5
    vx_min: float = -0.8
    vy_max: float = 0.6
    wz_max: float = 1.5
    p_step: float = 0.5
    accel: tuple[float, float] = (2.5, 10.0)      # m/s^2 for a ramped change (yaw: x 2 rad/s^2)
    probs: tuple[float, ...] = (0.12, 0.28, 0.10, 0.13, 0.17, 0.08, 0.12)
    turn_in_place: float = 0.5
    # stand, forward, back, side, turn, mixed, diagonal: starts and stops from standing in every direction (the 12 x 6 m
    # court: 1-4 m dashes, acceleration and sideways speed decide the reach)

    def build(self, env):
        return RunnerCommand(self, env)


class RunnerCommand(CommandTerm):
    cfg: RunnerCommandCfg

    def __init__(self, cfg: RunnerCommandCfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.entity_name]
        n, dev = self.num_envs, self.device
        self.cmd = torch.zeros(n, 4, device=dev)
        self.cmd[:, 3] = cfg.h_nominal
        self.target = self.cmd.clone()
        self.rate = torch.zeros(n, device=dev)
        self.hrate = torch.zeros(n, device=dev)
        self.metrics["error_height"] = torch.zeros(n, device=dev)
        self.metrics["error_vel_xy"] = torch.zeros(n, device=dev)
        self.metrics["error_vel_yaw"] = torch.zeros(n, device=dev)
        self.metrics["cmd_speed"] = torch.zeros(n, device=dev)

    @property
    def command(self):
        return self.cmd

    def _update_metrics(self):
        steps = self.cfg.resampling_time_range[1] / self._env.step_dt
        v = quat_apply_inverse(yaw_quat(self.robot.data.root_link_quat_w), self.robot.data.root_link_lin_vel_w)
        self.metrics["error_vel_xy"] += torch.norm(self.cmd[:, :2] - v[:, :2], dim=-1) / steps
        self.metrics["error_vel_yaw"] += torch.abs(self.cmd[:, 2] - self.robot.data.root_link_ang_vel_w[:, 2]) / steps
        self.metrics["cmd_speed"] += torch.abs(self.cmd[:, 0]) / steps
        self.metrics["error_height"] += torch.abs(self.cmd[:, 3] - self.robot.data.root_link_pos_w[:, 2]) / steps

    def _resample_command(self, env_ids):
        c, k, dev = self.cfg, len(env_ids), self.device
        U = lambda a, b: torch.empty(k, device=dev).uniform_(a, b)
        mode = torch.multinomial(torch.tensor(c.probs, device=dev), k, replacement=True)
        t = torch.zeros(k, 3, device=dev)
        # forward: speeds biased up (sqrt of uniform), a little side and turn
        fwd = mode == 1
        t[fwd, 0] = c.vx_max * torch.sqrt(U(0.0, 1.0)[fwd])
        t[fwd, 1] = U(-0.3, 0.3)[fwd] * c.vy_max
        t[fwd, 2] = U(-0.5, 0.5)[fwd] * c.wz_max
        back = mode == 2
        t[back, 0] = U(c.vx_min, 0.0)[back]
        t[back, 1] = U(-0.3, 0.3)[back] * c.vy_max
        side = mode == 3
        t[side, 0] = U(-0.3, 0.5)[side]
        t[side, 1] = U(-c.vy_max, c.vy_max)[side]
        turn = mode == 4                                  # some of them on the spot
        t[turn, 0] = (U(-0.3, 1.0) * (torch.rand(k, device=dev) >= c.turn_in_place))[turn]
        t[turn, 2] = U(-c.wz_max, c.wz_max)[turn]
        mix = mode == 5
        t[mix, 0] = U(c.vx_min, c.vx_max)[mix]
        t[mix, 1] = U(-c.vy_max, c.vy_max)[mix]
        t[mix, 2] = U(-c.wz_max, c.wz_max)[mix]
        diag = mode == 6
        t[diag, 0] = U(c.vx_min, 0.7 * c.vx_max)[diag]
        t[diag, 1] = U(-c.vy_max, c.vy_max)[diag]
        speed = torch.norm(t[:, :2], dim=1)
        floor = torch.clamp(c.h_min + 0.15 * torch.relu(speed - 0.8), max=c.h_nominal)
        top = torch.where(speed > 2.0, torch.full_like(floor, c.h_nominal), torch.full_like(floor, c.h_max))
        low = torch.rand(k, device=dev) < c.p_height
        h = torch.where(low, floor + (top - floor) * U(0.0, 1.0), torch.full_like(floor, c.h_nominal))
        self.target[env_ids] = torch.cat([t, h[:, None]], dim=1)
        step = torch.rand(k, device=dev) < c.p_step
        self.rate[env_ids] = torch.where(step, torch.full((k,), 1e3, device=dev), U(*c.accel))
        hstep = torch.rand(k, device=dev) < c.p_step
        self.hrate[env_ids] = torch.where(hstep, torch.full((k,), 1e3, device=dev), U(*c.h_rate))

    def reset(self, env_ids):
        extras = super().reset(env_ids)
        self.cmd[env_ids, :3] = 0.0
        self.cmd[env_ids, 3] = self.cfg.h_nominal
        return extras

    def _update_command(self, env_ids):
        if env_ids is not None:
            return
        dt = self._env.step_dt
        d = torch.cat([(self.rate * dt)[:, None] * torch.tensor([1.0, 1.0, 2.0], device=self.device),
                       (self.hrate * dt)[:, None]], dim=1)
        self.cmd = self.cmd + torch.clamp(self.target - self.cmd, -d, d)


def command_stages(env, env_ids, command_name: str, stages: list):
    """Command ranges by training progress (common steps)."""
    term = env.command_manager.get_term(command_name)
    for st in stages:
        if env.common_step_counter >= st["step"]:
            for k, v in st.items():
                if k != "step":
                    setattr(term.cfg, k, v)
    return {"vx_max": term.cfg.vx_max, "h_min": term.cfg.h_min}


def disturbance_stages(env, env_ids, action_name: str, stages: list):
    term = env.action_manager.get_term(action_name)
    for st in stages:
        if env.common_step_counter >= st["step"]:
            term.amplitude = st["amplitude"]
    return {"amplitude": term.amplitude}


# ---------------------------------------------------------------------------------------------------- rewards
def track_lin_vel_yaw(env, command_name: str, std: float, std_per_mps: float = 0.0):
    """exp(-|v_cmd - v|^2 / s^2) in the heading frame (xy only; running bounces), s = std + std_per_mps |v_cmd|."""
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    v = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), robot.data.root_link_lin_vel_w)
    s = std + std_per_mps * torch.norm(cmd[:, :2], dim=1)
    return torch.exp(-torch.sum(torch.square(cmd[:, :2] - v[:, :2]), dim=1) / s**2)


def stand_still(env, command_name: str):
    """With a zero command: the pelvis's horizontal speed and yaw rate (stop still where sent: then it hits)."""
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    still = (torch.norm(cmd[:, :3], dim=1) < 0.05).float()
    v = robot.data.root_link_lin_vel_w
    return still * (torch.norm(v[:, :2], dim=1) + 0.2 * torch.abs(robot.data.root_link_ang_vel_w[:, 2]))


def track_yaw_rate(env, command_name: str, std: float):
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    return torch.exp(-torch.square(cmd[:, 2] - robot.data.root_link_ang_vel_w[:, 2]) / std**2)


def leg_crossing(env, min_dist: float = 0.12):
    """How far the feet and knees come inside min_dist of each other sideways (heading frame): legs must not cross
    (the match's legs collide; training has no self-collision)."""
    robot = env.scene["robot"]
    ids, _ = robot.find_bodies(("left_ankle_roll_link", "right_ankle_roll_link", "left_knee_link", "right_knee_link"),
                               preserve_order=True)
    p = robot.data.body_link_pos_w[:, ids, :] - robot.data.root_link_pos_w[:, None, :]
    q = yaw_quat(robot.data.root_link_quat_w)[:, None, :].expand(-1, 4, -1)
    pb = quat_apply_inverse(q.reshape(-1, 4), p.reshape(-1, 3)).reshape(-1, 4, 3)
    dfoot = pb[:, 0, 1] - pb[:, 1, 1]
    dknee = pb[:, 2, 1] - pb[:, 3, 1]
    return torch.relu(min_dist - dfoot) + torch.relu(min_dist - dknee)


def leg_contact(env, sensor_name: str):
    """Contacts between the legs over the last policy step: the peak force / 100 N (capped at 20) plus half the
    number of physics steps in contact."""
    data = env.scene[sensor_name].data
    f = torch.norm(data.force_history, dim=-1).amax(dim=1)          # [B, H]
    return torch.clamp(f.amax(dim=1) / 100.0, max=20.0) + 0.5 * (f > 1.0).float().sum(dim=1)


def pelvis_upright(env, std: float):
    robot = env.scene["robot"]
    g = robot.data.projected_gravity_b
    return torch.exp(-torch.sum(torch.square(g[:, :2]), dim=1) / std**2)


def leg_torques_l2(env):
    robot = env.scene["robot"]
    ids, _ = robot.find_joints(tuple(LEGS), preserve_order=True)
    return torch.sum(torch.square(robot.data.qfrc_actuator[:, ids]), dim=1)


def track_height(env, command_name: str, std: float, std_per_mps: float = 0.06):
    """exp(-(h_cmd - pelvis height)^2 / s^2) (flat ground at z = 0), s = std + std_per_mps |v_cmd above 0.5 m/s|: a
    running pelvis bobs and sinks (a strict height at a run made the policy stop running: iteration 4200)."""
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    s = std + std_per_mps * torch.relu(torch.norm(cmd[:, :2], dim=1) - 0.5)
    return torch.exp(-torch.square(cmd[:, 3] - robot.data.root_link_pos_w[:, 2]) / s**2)


def power_over(env, action_name: str, which: str, limit_w: float):
    """How far the legs' power is above limit_w (kW): which = "peak10" (this step's peak 10 ms mean) or "ema" (1 s)."""
    term = env.action_manager.get_term(action_name)
    env.extras["log"]["Metrics/power_peak10_kw"] = term.peak10.mean() / 1000.0
    env.extras["log"]["Metrics/power_ema_kw"] = term.ema.mean() / 1000.0
    return torch.relu(getattr(term, which) - limit_w) / 1000.0


def power_mean(env, action_name: str):
    """The legs' power, 1 s mean (kW): a small energy cost."""
    return env.action_manager.get_term(action_name).ema / 1000.0


# ---------------------------------------------------------------------------------------------------- the env
def runner_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """From scratch: the legs' self-collision and the power terms from the start; the command ranges, the height range
    and the upper body's disturbance grow with the curriculum; from iteration 2000 the commands switch to starts and
    stops from standing in every direction (shorter, more steps, turns on the spot, diagonals)."""
    cfg = make_velocity_env_cfg()
    cfg.scene.entities = {"robot": robot_cfg(leg_collision=True)}
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.sensors = tuple(s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan")
    for s in cfg.scene.sensors:
        if s.name == "foot_height_scan":
            s.frame = tuple(ObjRef(type="site", name=n, entity="robot") for n in ("left_foot", "right_foot"))
            s.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)
    feet = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="subtree", pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"), fields=("found", "force"), reduce="netforce",
        num_slots=1, track_air_time=True)
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (feet,)
    cfg.scene.sensors += (                               # contacts between the legs, every physics step
        ContactSensorCfg(
            name="leg_leg", primary=ContactMatch(mode="subtree", pattern=r"^left_hip_yaw_link$", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="right_hip_yaw_link", entity="robot"),
            fields=("found", "force"), reduce="netforce", num_slots=1, history_length=10),)

    cfg.sim.mujoco.timestep = 0.002
    cfg.decimation = 10                                  # 50 Hz policy
    cfg.sim.mujoco.iterations = 10
    cfg.sim.mujoco.ls_iterations = 20
    cfg.sim.njmax = 160
    cfg.sim.nconmax = 32
    cfg.sim.contact_sensor_maxmatch = 64
    cfg.episode_length_s = 20.0

    # actions: the legs (policy) and the upper body (the random player)
    cfg.actions = {
        "legs": JointPositionActionCfg(entity_name="robot", actuator_names=tuple(LEGS), scale=ACTION_SCALE,
                                       use_default_offset=True, preserve_order=True),
        "upper": UpperBodyDisturbanceCfg(entity_name="robot", amplitude=0.3),
        "power": PowerMeterCfg(entity_name="robot"),
    }
    long_cmds = dict(resampling_time_range=(1.0, 5.0), p_step=0.35, accel=(1.5, 8.0),
                     probs=(0.10, 0.40, 0.12, 0.13, 0.10, 0.15, 0.0), turn_in_place=0.0)
    start_stop = dict(resampling_time_range=(0.5, 4.0), p_step=0.5, accel=(2.5, 10.0),
                      probs=(0.12, 0.22, 0.13, 0.18, 0.17, 0.06, 0.12), turn_in_place=0.5)
    cfg.commands = {"twist": RunnerCommandCfg(debug_vis=False, **(start_stop if play else long_cmds))}

    # observations: the actor's are what runner.py builds (5 frames, term-major, oldest first)
    H = 5
    actor = {
        "base_ang_vel": ObservationTermCfg(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2), history_length=H),
        "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05),
                                                history_length=H),
        "command": ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "twist"}, history_length=H),
        "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel, params={"biased": True},
                                        noise=Unoise(n_min=-0.01, n_max=0.01), history_length=H),
        "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5), history_length=H),
        "actions": ObservationTermCfg(func=mdp.last_action, params={"action_name": "legs"}, history_length=H),
    }
    critic = {k: ObservationTermCfg(func=v.func, params=dict(v.params)) for k, v in actor.items()}
    critic["joint_pos"] = ObservationTermCfg(func=mdp.joint_pos_rel)
    critic["base_lin_vel"] = ObservationTermCfg(func=mdp.base_lin_vel)
    critic["foot_height"] = ObservationTermCfg(func=mdp.foot_height, params={"sensor_name": "foot_height_scan"})
    critic["foot_air_time"] = ObservationTermCfg(func=mdp.foot_air_time, params={"sensor_name": "feet_ground_contact"})
    critic["foot_contact"] = ObservationTermCfg(func=mdp.foot_contact, params={"sensor_name": "feet_ground_contact"})
    critic["foot_contact_forces"] = ObservationTermCfg(func=mdp.foot_contact_forces,
                                                       params={"sensor_name": "feet_ground_contact"})
    cfg.observations = {"actor": ObservationGroupCfg(terms=actor, concatenate_terms=True, enable_corruption=not play),
                        "critic": ObservationGroupCfg(terms=critic, concatenate_terms=True, enable_corruption=False)}

    # rewards
    legs = SceneEntityCfg("robot", joint_names=tuple(LEGS))
    side_joints = SceneEntityCfg("robot", joint_names=tuple(f"{s}_{j}_joint" for s in SIDES
                                                            for j in ("hip_roll", "hip_yaw", "ankle_roll")))
    sites = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))
    std_stand = {".*": 0.05}                             # the pose term: the sideways joints only (the pitch joints
    std_walk = {r".*hip_roll.*": 0.15, r".*hip_yaw.*": 0.3, r".*ankle_roll.*": 0.1}       # bend for the height)
    std_run = {r".*hip_roll.*": 0.2, r".*hip_yaw.*": 0.35, r".*ankle_roll.*": 0.15}
    cfg.rewards = {
        "track_lin_vel": RewardTermCfg(func=track_lin_vel_yaw, weight=3.0,
                                       params={"command_name": "twist", "std": 0.4, "std_per_mps": 0.1}),
        "track_lin_vel_coarse": RewardTermCfg(func=track_lin_vel_yaw, weight=1.0,
                                              params={"command_name": "twist", "std": 1.0, "std_per_mps": 0.2}),
        "stand_still": RewardTermCfg(func=stand_still, weight=-0.5, params={"command_name": "twist"}),
        "track_yaw_rate": RewardTermCfg(func=track_yaw_rate, weight=3.0, params={"command_name": "twist", "std": 0.5}),
        "track_yaw_coarse": RewardTermCfg(func=track_yaw_rate, weight=1.0, params={"command_name": "twist", "std": 1.5}),
        "upright": RewardTermCfg(func=pelvis_upright, weight=0.5, params={"std": math.sqrt(0.3)}),
        "pose": RewardTermCfg(func=mdp.variable_posture, weight=0.5,
                              params={"asset_cfg": side_joints, "command_name": "twist", "std_standing": std_stand,
                                      "std_walking": std_walk, "std_running": std_run, "walking_threshold": 0.1,
                                      "running_threshold": 1.5}),
        "body_ang_vel": RewardTermCfg(func=mdp.body_angular_velocity_penalty, weight=-0.05,
                                      params={"asset_cfg": SceneEntityCfg("robot", body_names=("pelvis",))}),
        "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": legs}),
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
        "leg_torques": RewardTermCfg(func=leg_torques_l2, weight=-2e-5),
        "leg_crossing": RewardTermCfg(func=leg_crossing, weight=-20.0, params={"min_dist": 0.12}),
        "foot_clearance": RewardTermCfg(func=mdp.feet_clearance, weight=-1.0,
                                        params={"target_height": 0.1, "height_sensor_name": "foot_height_scan",
                                                "command_name": "twist", "command_threshold": 0.1,
                                                "asset_cfg": sites}),
        "foot_swing_height": RewardTermCfg(func=mdp.feet_swing_height, weight=-0.25,
                                           params={"sensor_name": "feet_ground_contact",
                                                   "height_sensor_name": "foot_height_scan", "target_height": 0.1,
                                                   "command_name": "twist", "command_threshold": 0.1}),
        "foot_slip": RewardTermCfg(func=mdp.feet_slip, weight=-0.2,
                                   params={"sensor_name": "feet_ground_contact", "command_name": "twist",
                                           "command_threshold": 0.0, "asset_cfg": sites}),
        "soft_landing": RewardTermCfg(func=mdp.soft_landing, weight=-1e-5,
                                      params={"sensor_name": "feet_ground_contact", "command_name": "twist",
                                              "command_threshold": 0.05}),
        "terminated": RewardTermCfg(func=mdp.is_terminated, weight=-50.0),
        "leg_contact": RewardTermCfg(func=leg_contact, weight=-1.0, params={"sensor_name": "leg_leg"}),
        "track_height": RewardTermCfg(func=track_height, weight=2.0, params={"command_name": "twist", "std": 0.05}),
        "track_height_coarse": RewardTermCfg(func=track_height, weight=0.5, params={"command_name": "twist",
                                                                                     "std": 0.15}),
        "power_peak": RewardTermCfg(func=power_over, weight=-6.0, params={"action_name": "power", "which": "peak10",
                                                                         "limit_w": 2300.0}),
        "power_avg": RewardTermCfg(func=power_over, weight=-5.0, params={"action_name": "power", "which": "ema",
                                                                        "limit_w": 900.0}),
        "power_mean": RewardTermCfg(func=power_mean, weight=-0.1, params={"action_name": "power"}),
    }

    # events / domain randomisation
    cfg.events = {
        "reset_base": EventTermCfg(func=mdp.reset_root_state_uniform, mode="reset",
                                   params={"pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.0, 0.02),
                                                          "yaw": (-3.14, 3.14)}, "velocity_range": {}}),
        "reset_robot_joints": EventTermCfg(func=mdp.reset_joints_by_offset, mode="reset",
                                           params={"position_range": (-0.05, 0.05), "velocity_range": (0.0, 0.0),
                                                   "asset_cfg": SceneEntityCfg("robot", joint_names=tuple(LEGS))}),
        "push_robot": EventTermCfg(func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(1.5, 4.0),
                                   params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.3, 0.3),
                                                              "roll": (-0.4, 0.4), "pitch": (-0.4, 0.4),
                                                              "yaw": (-0.6, 0.6)}}),
        "palm_impulse": EventTermCfg(func=ev.apply_body_impulse, mode="step",
                                     params={"asset_cfg": SceneEntityCfg("robot", body_names=(
                                         "left_wrist_yaw_link", "right_wrist_yaw_link")),
                                         "force_range": (-200.0, 200.0), "torque_range": (0.0, 0.0),
                                         "duration_s": (0.01, 0.03), "cooldown_s": (0.5, 3.0)}),
        "foot_friction": EventTermCfg(mode="startup", func=dr.geom_friction,
                                      params={"asset_cfg": SceneEntityCfg("robot", geom_names=tuple(
                                          f"{s}_foot{i}_collision" for s in SIDES for i in range(1, 5))),
                                          "operation": "abs", "ranges": (0.4, 1.0), "shared_random": True}),
        "encoder_bias": EventTermCfg(mode="startup", func=dr.encoder_bias,
                                     params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.01, 0.01)}),
        "base_com": EventTermCfg(mode="startup", func=dr.body_com_offset,
                                 params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
                                         "operation": "add",
                                         "ranges": {0: (-0.03, 0.03), 1: (-0.02, 0.02), 2: (-0.03, 0.03)}}),
        "leg_gains": EventTermCfg(mode="startup", func=dr.pd_gains,
                                  params={"asset_cfg": SceneEntityCfg("robot", actuator_names=[
                                      f".*_{j}_joint" for j in LEG]), "kp_range": (0.9, 1.1),
                                      "kd_range": (0.85, 1.15), "operation": "scale"}),
    }
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "fell_over": TerminationTermCfg(func=mdp.bad_orientation, params={"limit_angle": math.radians(60.0)}),
        "low_pelvis": TerminationTermCfg(func=mdp.root_height_below_minimum, params={"minimum_height": 0.40}),
    }
    it = 24                                              # env steps per iteration
    cfg.curriculum = {
        "command_vel": CurriculumTermCfg(func=command_stages, params={"command_name": "twist", "stages": [
            {"step": 0, "vx_max": 1.5, "vx_min": -0.8, "vy_max": 0.6, "wz_max": 1.5, "h_min": 0.70},
            {"step": 1000 * it, "vx_max": 2.2, "vx_min": -1.1, "vy_max": 0.9, "wz_max": 2.0, "h_min": 0.63},
            {"step": 2000 * it, "vx_max": 2.8, "vx_min": -1.4, "vy_max": 1.2, "wz_max": 2.5, "h_min": 0.55,
             **start_stop},
            {"step": 3000 * it, "vx_max": 3.3, "vx_min": -1.6, "vy_max": 1.4, "wz_max": 2.5, "h_min": 0.55},
        ]}),
        "disturbance": CurriculumTermCfg(func=disturbance_stages, params={"action_name": "upper", "stages": [
            {"step": 0, "amplitude": 0.3}, {"step": 800 * it, "amplitude": 0.6}, {"step": 1600 * it, "amplitude": 1.0},
        ]}),
    }
    cfg.metrics = {}
    cfg.viewer.body_name = "torso_link"
    if play:
        cfg.episode_length_s = int(1e9)
        cfg.curriculum = {}
        cfg.events.pop("push_robot", None)
    return cfg


# ---------------------------------------------------------------------------------------------------- symmetry
LEG_SIGN = [1.0, -1.0, -1.0, 1.0, 1.0, -1.0]          # pitch +, roll -, yaw -, knee +, ankle pitch +, ankle roll -
ARM_SIGN = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
J_PERM = list(range(6, 12)) + list(range(6)) + [12, 13, 14] + list(range(22, 29)) + list(range(15, 22))
J_SIGN = LEG_SIGN * 2 + [-1.0, -1.0, 1.0] + ARM_SIGN * 2
MIRROR = {"base_ang_vel": ([0, 1, 2], [-1, 1, -1]), "projected_gravity": ([0, 1, 2], [1, -1, 1]),
          "command": ([0, 1, 2, 3], [1, -1, -1, 1]), "base_lin_vel": ([0, 1, 2], [1, -1, 1]),
          "joint_pos": (J_PERM, J_SIGN), "joint_vel": (J_PERM, J_SIGN), "actions": (J_PERM[:12], J_SIGN[:12]),
          "foot_height": ([1, 0], [1, 1]), "foot_air_time": ([1, 0], [1, 1]), "foot_contact": ([1, 0], [1, 1]),
          "foot_contact_forces": ([3, 4, 5, 0, 1, 2], [1, -1, 1, 1, -1, 1])}
_MIRROR_CACHE = {}


def _group_mirror(env, group, device):
    """(index, sign) over a group's flat observation: each term's frames (term-major, oldest first) mirrored left-right
    (the robot's sagittal plane)."""
    key = (group, str(device))
    if key not in _MIRROR_CACHE:
        om = env.unwrapped.observation_manager
        idx, sgn, o = [], [], 0
        for name, dims, tc in zip(om._group_obs_term_names[group], om._group_obs_term_dim[group],
                                  om._group_obs_term_cfgs[group]):
            n = int(torch.tensor(dims).prod())
            perm, sign = MIRROR[name]
            h = max(1, int(tc.history_length))
            d = n // h
            assert d == len(perm), (name, n, h, len(perm))
            for f in range(h):
                idx += [o + f * d + p for p in perm]
                sgn += sign
            o += n
        _MIRROR_CACHE[key] = (torch.tensor(idx, device=device), torch.tensor(sgn, device=device, dtype=torch.float))
    return _MIRROR_CACHE[key]


def mirror(env, obs=None, actions=None):
    """rsl_rl symmetry augmentation: the batch followed by its left-right mirror (observations of every group, leg
    actions)."""
    out_obs = out_act = None
    if obs is not None:
        m = obs.clone()
        for g in obs.keys():
            i, sg = _group_mirror(env, g, obs[g].device)
            m[g] = obs[g][:, i] * sg
        out_obs = torch.cat([obs, m], dim=0)
    if actions is not None:
        i = torch.tensor(J_PERM[:12], device=actions.device)
        sg = torch.tensor(J_SIGN[:12], device=actions.device, dtype=actions.dtype)
        out_act = torch.cat([actions, actions[:, i] * sg], dim=0)
    return out_obs, out_act


@dataclass(kw_only=True)
class RunnerPpoCfg(RslRlPpoAlgorithmCfg):
    symmetry_cfg: dict | None = None             # rsl_rl's symmetry extension (train.py --symmetry)


def runner_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0,
                                              "std_type": "scalar"}),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
        algorithm=RunnerPpoCfg(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
                                       entropy_coef=0.01, num_learning_epochs=5, num_mini_batches=4,
                                       learning_rate=1.0e-3, schedule="adaptive", gamma=0.99, lam=0.95,
                                       desired_kl=0.01, max_grad_norm=1.0),
        experiment_name="bv_runner_g1", logger="tensorboard", save_interval=100, num_steps_per_env=24,
        max_iterations=8000,
    )


register_mjlab_task(task_id=TASK_ID, env_cfg=runner_env_cfg(), play_env_cfg=runner_env_cfg(play=True),
                    rl_cfg=runner_ppo_cfg(), runner_cls=None)
