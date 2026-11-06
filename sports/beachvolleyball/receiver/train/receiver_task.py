"""mjlab task "BV-Receiver-G1": the beach volleyball receiver, a 50 Hz policy that receives a service (training side;
needs mjlab 1.6.0, torch, a CUDA GPU). The deployed policy is pure numpy (../receiver.py); export.py turns a checkpoint
into its npz.

The policy's 20 outputs every 20 ms: the walking command of the platform's running policy (vx, vy, wz; the runner
drives the 12 leg joints, frozen: ../../runner/runner_g1.npz, its observation built here as runner.py builds it) and
17 joint targets of the waist and the arms (two 10 ms rows, as a plan of the match: inside the joint ranges and speed
limits). What matches the match (sports/beachvolleyball):
  robot     the runner's training model (g1_runner_train.xml: the match's bodies, joints, inertias, armature, foot
            spheres, palms; no meshes), Unitree's torque-speed curves on every motor, the legs at the runner's gains,
            the waist and arms at the body's servo gains (body.toml [controller]), 2 ms physics, elliptic cones
  walking   the arbiter's command path: the command rate-limited at runner.ACCEL per s and capped at runner.CAP
  ball      court.Ball's flight in 1 ms steps (gravity, drag on the velocity relative to the wind), the impulse law of
            impact.py against the two palm boxes (restitution_hand) and an oriented box around every other part's
            collision hull (restitution_body; body_boxes.json from the match's model): the robot's effective mass at
            the contact point from MuJoCo Warp's joint-space inertia and the point's Jacobian, the joints on their
            stops locked; the robot gets the opposite impulse
  services  b9.services' distribution (serves.npz, make_assets.py: any depth, apex and wind; the bench's seeds 41
            and 43 left out), into the half x > 0 (the receiver's half; the match's other half is turned 180 deg)
  judging   b9.judge 50 ms after the first touch: the ball rises at least 0.5 m above where it is then and comes
            down in the court (on its half: a pass; across the net inside the crossing space: a return)
Episode: the receiver stands where a pair waits (any spot of the half's waiting area, facing the net) or, on the
curriculum, part of the way from there to where it should stand for the service (start_curriculum: a fraction f of
the way from that stance back to the waiting spot, f up to f_max, which grows as it receives; some episodes at any f
in 0-1); 0.1-0.6 s later the service is in flight; the episode ends 1 s after the judging (a fall then spoils it), at the landing of a
ball not touched, at a fall, or after 6 s.
"""
from __future__ import annotations

import math
import os
import sys
import tomllib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import mujoco
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg, pd_torque
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.envs import mdp as base_mdp
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.spec_config import CollisionCfg

HERE = Path(__file__).resolve().parent
SPORT = HERE.parents[1]
sys.path.insert(0, str(SPORT))
import court  # noqa: E402  (the court's constants; imports impact.py: mujoco)
from ballsim import Ball, bounce, effective_mass, sphere_box  # noqa: E402

TASK_ID = "BV-Receiver-G1"
DECL = tomllib.loads((SPORT.parents[1] / "bodies" / "unitree_g1" / "body.toml").read_text())
SPEC = tomllib.loads((SPORT / "sport.toml").read_text())["spec"]
RUNNER = {k: v for k, v in np.load(SPORT / "runner" / "runner_g1.npz").items()}
MODEL_XML = SPORT / "runner" / "train" / "g1_runner_train.xml"
BOXES = json.loads((HERE / "body_boxes.json").read_text())
SERVES = Path(os.environ.get("RX_SERVES", HERE / "serves.npz"))

SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
LEGS = [f"{s}_{j}_joint" for s in SIDES for j in LEG]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARMS = [f"{s}_{a}_joint" for s in SIDES for a in ARM]
JOINTS = LEGS + WAIST + ARMS                              # Unitree's motor order = the model's joint order (29)
UPPER = WAIST + ARMS                                      # the policy's 17 joint targets
DEFAULT_Q = RUNNER["default_q"].astype(float)             # the legs' stance, the waist and arms at rest
STANCE = {"hip_pitch": -0.1, "knee": 0.3, "ankle_pitch": -0.2}
EFFORT = {"hip_pitch": 88, "hip_roll": 139, "hip_yaw": 88, "knee": 139, "ankle_pitch": 50, "ankle_roll": 50,
          "waist_yaw": 88, "waist_roll": 50, "waist_pitch": 50, "shoulder_pitch": 25, "shoulder_roll": 25,
          "shoulder_yaw": 25, "elbow": 25, "wrist_roll": 25, "wrist_pitch": 5, "wrist_yaw": 5}   # URDF
UB_SPEED = list(DECL["limits"]["waist"]["speed_rad_s"]) + list(DECL["limits"]["arm"]["speed_rad_s"]) * 2
UB_SCALE = [1.0, 0.3, 0.3] + [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] * 2     # rad per unit action (waist roll, pitch less)
CAP = (3.0, 2.5, 1.0, 2.5)                                # runner.py CAP (forward, back, side m/s, turn rad/s)
ACCEL = (5.0, 5.0, 10.0)                                  # runner.py ACCEL (the arbiter's rate limit per s)
POLICY_DT, PHYSICS_DT, BALL_DT = 0.02, 0.002, 0.001
DECIMATION = 10
JUDGE_AFTER, AFTER = 0.05, 1.0                           # s: b9 judges 5 control steps after the touch; a fall within
RISE = 0.5                                               # AFTER spoils the receive (b9.AFTER); b9.RISE
NEAR = 1.8                                               # m: the ball is checked against the robot this close (world.NEAR)
# where the receiver waits (the receiving half x > 0): any of the pairs' spots (scripted READY 2.8, READY_NEAR 2.38,
# READY_STAGGER 1.47 / 2.94 m off the net, 0.91 m off the middle; RECEIVERS 2.52, 1.05) and around them
WAIT_X, WAIT_Y = (1.3, 3.2), (0.5, 1.4)
TRUNK = ("pelvis", "torso_link", "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
         "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link")
TARGET = (1.8, 0.0, 4.5)
LAND_STD = 1.0                                           # m: the landing shaping's scale (outside the court)
INTERCEPT_Z, REACH_BACK = 0.95, 0.3                      # m: the shaping's stance: the pelvis REACH_BACK behind where
                                                         # the ball comes down through INTERCEPT_Z (the palms' height)                                 # the shaping's pass: towards (x, y) on its half, rising at vz


# ---------------------------------------------------------------------------------------------------- the motors
@dataclass(kw_only=True)
class UnitreeMotorCfg(IdealPdActuatorCfg):
    """runner_task.py's: explicit PD every physics step through Unitree's torque-speed curve."""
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
    """The legs at the runner's gains (its npz), the waist and arms at the body's servo gains; every motor's armature
    the body's ([motors] armature: the match model's, bodies/realism.py set_armature; the runner trained on 0.01)."""
    mot, assign, C = DECL["motors"], DECL["motors"]["assign"], DECL["controller"]
    gains = {j: (float(RUNNER["kp"][i]), float(RUNNER["kd"][i])) for i, j in enumerate(LEG)}
    for i, j in enumerate(("waist_yaw", "waist_roll", "waist_pitch")):
        gains[j] = (C["kp"]["waist"][i], C["kd"]["waist"][i])
    for i, j in enumerate(ARM):
        gains[j] = (C["kp"]["arm"][i], C["kd"]["arm"][i])
    out = []
    for kind, (kp, kd) in gains.items():
        c = mot[assign[kind]]
        names = (kind + "_joint",) if kind.startswith("waist") else (f".*_{kind}_joint",)
        out.append(UnitreeMotorCfg(target_names_expr=names, stiffness=float(kp), damping=float(kd),
                                   effort_limit=float(EFFORT[kind]), armature=float(c["armature"]), frictionloss=0.3,
                                   x1=c["X1"], x2=c["X2"], y1=c["Y1"], y2=c["Y2"],
                                   delay_min_lag=0, delay_max_lag=3 if kind in LEG else 0))
    return tuple(out)


FEET = r"^(left|right)_foot[1-4]_collision$"
LEG_CAPS = r"^(left|right)_.*_leg_collision$"


def robot_cfg() -> EntityCfg:
    """runner_task.robot_cfg(leg_collision=True): the feet on the ground, the legs' capsules against each other."""
    init = {f".*_{k}_joint": v for k, v in STANCE.items()}
    init.update({j: float(DEFAULT_Q[12 + i]) for i, j in enumerate(UPPER)})
    lf, rf, lc, rc = r"^left_foot.*", r"^right_foot.*", r"^left_.*_leg_collision$", r"^right_.*_leg_collision$"
    col = CollisionCfg(geom_names_expr=(FEET, LEG_CAPS), contype={lf: 3, rf: 5, lc: 2, rc: 4},
                       conaffinity={lf: 5, rf: 3, lc: 4, rc: 2}, condim={lf: 3, rf: 3, lc: 1, rc: 1},
                       priority={lf: 1, rf: 1, lc: 0, rc: 0}, friction={lf: (0.6,), rf: (0.6,)})
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.793), joint_pos=init, joint_vel={".*": 0.0}),
        collisions=(col,),
        spec_fn=lambda: mujoco.MjSpec.from_file(str(MODEL_XML)),
        articulation=EntityArticulationInfoCfg(actuators=motor_groups(), soft_joint_pos_limit_factor=0.95),
    )


# ---------------------------------------------------------------------------------------------------- the runner
class TorchRunner:
    """runner.py Runner for a batch: the observation history (5 frames, term-major, oldest first) and the MLP."""

    def __init__(self, n: int, device):
        z, f = RUNNER, lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=device)
        self.layers = [(f(z[f"w{k}"]), f(z[f"b{k}"])) for k in range(int(z["n_layers"]))]
        self.mean, self.std, self.eps = f(z["obs_mean"]), f(z["obs_std"]), float(z["obs_eps"])
        self.default = f(z["default_q"])
        self.scale, self.H = float(z["action_scale"]), int(z["history"])
        lo, hi = np.asarray(z["command_min"], float), np.asarray(z["command_max"], float)
        self.lo = f(np.maximum(lo, [-CAP[1], -CAP[2], -CAP[3]]))
        self.hi = f(np.minimum(hi, [CAP[0], CAP[2], CAP[3]]))
        self.terms = (3, 3, 3, 29, 29, 12)
        F = sum(self.terms)
        idx, o = [], 0
        for t in self.terms:                              # frame-major [H, F] -> term-major
            for h in range(self.H):
                idx += [h * F + o + j for j in range(t)]
            o += t
        self.perm = torch.tensor(idx, device=device)
        self.hist = torch.zeros(n, self.H, F, device=device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=device)
        self.action = torch.zeros(n, 12, device=device)

    def reset(self, ids):
        self.fresh[ids] = True
        self.action[ids] = 0.0

    @torch.no_grad()
    def step(self, gyro, grav, cmd, q, dq):
        frame = torch.cat([gyro, grav, torch.clamp(cmd, self.lo, self.hi), q - self.default, dq, self.action], -1)
        self.hist = torch.where(self.fresh[:, None, None], frame[:, None, :].expand_as(self.hist),
                                torch.cat([self.hist[:, 1:], frame[:, None, :]], 1))
        self.fresh[:] = False
        x = (self.hist.reshape(len(frame), -1)[:, self.perm] - self.mean) / (self.std + self.eps)
        for k, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if k < len(self.layers) - 1:
                x = torch.nn.functional.elu(x)
        self.action = x
        return self.default[:12] + self.scale * x


# ---------------------------------------------------------------------------------------------------- the receiver
@dataclass(kw_only=True)
class ReceiverActionCfg(ActionTermCfg):
    """The receiver's 20 outputs and the world around it (the runner, the ball). Domain randomisation of the ball's
    sight: its position and velocity off by a bias that fades as the ball flies (the levels' fitted flights get
    better as they see more of it), white noise, the first look late, the whole observation 0-2 policy steps old."""
    side_overlap: float = 0.3                 # m: a service is this receiver's if its landing is nearer its spot
    pre_serve: tuple[float, float] = (0.1, 0.6)
    seen_after: tuple[float, float] = (0.02, 0.40)          # s (to 0.40: L1-L3 eyes 0.25 first give the ball 22-38 control steps after the service)
    bias_p: float = 0.12                      # m: the largest initial position bias of the ball's sight
    bias_v: float = 0.5                       # m/s
    fade_s: float = 0.4
    white_p: float = 0.01
    white_v: float = 0.05
    delay_p: tuple[float, float, float] = (0.2, 0.5, 0.3)    # observation 0, 1, 2 policy steps old
    act_late_p: float = 0.5                   # this share of the episodes: the outputs act one control step (10 ms)
                                              # late (the match at x1: a command computed after a step's observation
                                              # acts from the step after next; the arms' rows shifted by a row, the
                                              # runner on the previous walking command)
    e_jitter: float = 0.03                    # the palms' restitution 0.6 +- this (and the body's)
    f_start: float = float(os.environ.get("RX_F_START", 0.25))   # the start curriculum's first f_max (a run resumed
                                              # after the curriculum: 1)
    f_step: float = 0.1                       # f_max grows this much once the receive rate (EMA) reaches f_up
    f_up: float = 0.3
    f_any: float = 0.2                        # this share of the episodes starts at any f in 0-1
    f_one: float = 0.5                        # once f_max is 1: this share of the curriculum's starts at the waiting
                                              # spot itself (f = 1: where the match starts)
    f_fixed: float = -1.0                     # >= 0: every episode starts at this f (evaluation)

    def build(self, env):
        return ReceiverAction(self, env)


class ReceiverAction(ActionTerm):
    def __init__(self, cfg: ReceiverActionCfg, env):
        super().__init__(cfg, env)
        dev, n = self.device, self.num_envs
        self.n = n
        R = self._entity
        self.robot = R
        self.jids = torch.tensor(R.find_joints(tuple(JOINTS), preserve_order=True)[0], device=dev)
        mjm = env.sim.mj_model
        self.mjm = mjm
        pre = "robot/" if _has(mjm, "body", "robot/pelvis") else ""
        self.pre = pre
        bid = lambda name: mjm.body(pre + name).id
        self.pelvis_id, self.torso_id = bid("pelvis"), bid("torso_link")
        self.palm_g = torch.tensor([mjm.geom(pre + f"{s}_palm").id for s in SIDES], device=dev)
        self.palm_b = [int(mjm.geom_bodyid[mjm.geom(pre + f"{s}_palm").id]) for s in SIDES]
        bx = BOXES["boxes"]
        self.box_b = [bid(b["body"]) for b in bx]
        t = lambda x: torch.tensor(np.asarray(x, float), dtype=torch.float32, device=dev)
        self.box_c, self.box_R, self.box_h = t([b["centre"] for b in bx]), t([b["rot"] for b in bx]), \
            t([b["half"] for b in bx])
        self.box_bt = torch.tensor(self.box_b, device=dev)
        trunk = [k for k, b in enumerate(bx) if b["body"] in TRUNK]          # (r_arm_in_body)
        self.trunk_bt = self.box_bt[trunk]
        self.trunk_c, self.trunk_R, self.trunk_h = self.box_c[trunk], self.box_R[trunk], self.box_h[trunk]
        self.elbows = torch.tensor([bid(f"{s}_elbow_link") for s in SIDES], device=dev)
        self.palm_h = t(mjm.geom_size[self.palm_g.cpu().numpy()])
        # the dofs that move each body that the ball may touch (its ancestors' and its own)
        self.nv = mjm.nv
        bodies = sorted(set(self.box_b + self.palm_b))
        self.chain = torch.zeros(mjm.nbody, mjm.nv, dtype=torch.bool, device=dev)
        for b in bodies:
            anc, x = set(), b
            while x > 0:
                anc.add(x)
                x = int(mjm.body_parentid[x])
            for d in range(mjm.nv):
                if int(mjm.dof_bodyid[d]) in anc:
                    self.chain[b, d] = True
        self.root_of = torch.tensor(mjm.body_rootid, device=dev)
        hinge = [j for j in range(mjm.njnt) if mjm.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and mjm.jnt_limited[j]]
        self.stops = (torch.tensor([int(mjm.jnt_dofadr[j]) for j in hinge], device=dev),
                      torch.tensor([int(mjm.jnt_qposadr[j]) for j in hinge], device=dev),
                      t([mjm.jnt_range[j][0] for j in hinge]), t([mjm.jnt_range[j][1] for j in hinge]))
        self.free = torch.ones(1, mjm.nv, dtype=torch.bool, device=dev)
        rows = np.repeat(np.arange(mjm.nv), mjm.M_rownnz)          # the joint-space inertia's CSR (MjData.M: the
        self.M_rc = (torch.tensor(rows, device=dev), torch.tensor(mjm.M_colind, device=dev))   # lower triangle)
        # the joints: ranges for the targets (a margin inside the stops), speeds
        rng = np.array([mjm.jnt_range[mjm.joint(pre + j).id] for j in UPPER])
        self.ub_lo, self.ub_hi = t(rng[:, 0] + 0.01), t(rng[:, 1] - 0.01)
        self.ub_rest = t(DEFAULT_Q[12:])
        self.ub_scale, self.ub_step = t(UB_SCALE), t(UB_SPEED) * 0.01 * (1 - 1e-4)   # per 10 ms row
        self.runner = TorchRunner(n, dev)
        self.cmd = torch.zeros(n, 3, device=dev)
        self.cmd_step = t(ACCEL) * POLICY_DT
        self.cmd_max = t((max(CAP[0], CAP[1]), CAP[2], CAP[3]))
        self.cmd_lo, self.cmd_hi = t((-CAP[1], -CAP[2], -CAP[3])), t((CAP[0], CAP[2], CAP[3]))
        self.leg_t = self.runner.default[:12].expand(n, -1).clone()
        self.ub_prev = self.ub_rest.expand(n, -1).clone()
        self.ub_mid, self.ub_new = self.ub_prev.clone(), self.ub_prev.clone()
        self._raw = torch.zeros(n, 20, device=dev)
        self.sub = 0
        # the ball and the services
        self.ball = Ball(SPEC, court)
        z = np.load(SERVES)
        self.sv_p0, self.sv_v0, self.sv_w = t(z["p0"]), t(z["v0"]), t(z["wind"])
        self.PT = 260                                         # the services' paths every 10 ms (2.6 s)
        P, V = self.ball.paths(self.sv_p0, self.sv_v0, self.sv_w, 0.01, self.PT - 1)
        self.sv_P, self.sv_V = P, V                           # [N, PT, 3]
        below = P[:, :, 2] < self.ball.r
        k_land = torch.where(below.any(1), below.float().argmax(1), torch.full_like(below[:, 0], self.PT - 1,
                                                                                   dtype=torch.long))
        self.sv_land = P[torch.arange(len(P), device=dev), k_land, :2]
        self.sv_valid = torch.arange(self.PT, device=dev)[None, :] <= k_land[:, None]
        # where the receiver should stand: the ball coming down through INTERCEPT_Z, the pelvis REACH_BACK behind it
        dn = (P[:, 1:, 2] < INTERCEPT_Z) & (V[:, 1:, 2] < 0)
        k_i = torch.where(dn.any(1), dn.float().argmax(1) + 1, k_land)
        ar = torch.arange(len(P), device=dev)
        dir_h = torch.nn.functional.normalize(V[ar, k_i, :2], dim=-1)
        self.sv_stand = P[ar, k_i, :2] + REACH_BACK * dir_h
        self.sv_n = len(P)
        f0 = lambda *s: torch.zeros(n, *s, device=dev)
        b0 = lambda: torch.zeros(n, dtype=torch.bool, device=dev)
        self.t, self.t_serve, self.t_seen, self.t_touch = f0(), f0(), f0(), f0()
        self.p, self.v, self.wind = f0(3), f0(3), f0(3)
        self.sv = torch.zeros(n, dtype=torch.long, device=dev)
        self.served, self.touched, self.judged, self.finished, self.done = b0(), b0(), b0(), b0(), b0()
        self.palm_first, self.body_hit, self.good, self.landed = b0(), b0(), b0(), b0()
        self.rise = f0()
        self.spot = f0(2)
        self.d_prev = f0()                                    # the pelvis's distance to the stance at the last step
        self.f_max, self.f_ema = self.cfg.f_start, 0.0        # the start curriculum
        self.on_curr = b0()                                   # the episode's start drawn from 0-f_max
        self.e_hand, self.e_body = f0(), f0()
        # events of the step (the rewards read them; cleared at the next step)
        self.ev_touch, self.ev_body, self.ev_judge, self.ev_good, self.ev_rise = f0(), f0(), f0(), f0(), f0()
        self.ev_land = f0()
        # the ball's sight
        self.bias_p, self.bias_v, self.delay = f0(3), f0(3), torch.zeros(n, dtype=torch.long, device=dev)
        self.late, self.cmd_prev = b0(), f0(3)                # the outputs one control step late; the last command
        self.obs_buf = None
        self.obs_step = -1

    # -------------------------------------------------------------- the action term's API
    @property
    def action_dim(self) -> int:
        return 20

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def process_actions(self, actions):
        self._raw[:] = actions
        a = actions
        for e in (self.ev_touch, self.ev_body, self.ev_judge, self.ev_good, self.ev_rise, self.ev_land):
            e.zero_()
        req = torch.stack([a[:, 0] * 2.75 + 0.25, a[:, 1], a[:, 2] * 2.5], -1)
        req = torch.clamp(req, self.cmd_lo, self.cmd_hi)
        self.cmd = torch.clamp(self.cmd + torch.clamp(req - self.cmd, -self.cmd_step, self.cmd_step),
                               -self.cmd_max, self.cmd_max)
        R = self.robot.data
        q, dq = R.joint_pos[:, self.jids], R.joint_vel[:, self.jids]
        walk = torch.where(self.late[:, None], self.cmd_prev, self.cmd)
        self.cmd_prev = self.cmd.clone()
        self.leg_t = self.runner.step(R.root_link_ang_vel_b + _unoise(R.root_link_ang_vel_b, 0.2),
                                      R.projected_gravity_b + _unoise(R.projected_gravity_b, 0.05), walk,
                                      q + _unoise(q, 0.01), dq + _unoise(dq, 1.5))
        goal = torch.clamp(self.ub_rest + self.ub_scale * a[:, 3:], self.ub_lo, self.ub_hi)
        self.ub_prev = self.ub_new
        self.ub_mid = self.ub_prev + torch.clamp(goal - self.ub_prev, -self.ub_step, self.ub_step)
        self.ub_new = self.ub_mid + torch.clamp(goal - self.ub_mid, -self.ub_step, self.ub_step)
        self.sub = 0

    def apply_actions(self):
        first = self.sub < DECIMATION // 2
        ub = torch.where(self.late[:, None], self.ub_prev if first else self.ub_mid, self.ub_mid if first else self.ub_new)
        self.robot.set_joint_position_target(torch.cat([self.leg_t, ub], -1), joint_ids=self.jids)
        for _ in range(int(round(PHYSICS_DT / BALL_DT))):
            self.ball_substep()
        self.sub += 1

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.n, device=self.device)
        elif isinstance(env_ids, slice):
            env_ids = torch.arange(self.n, device=self.device)[env_ids]
        k, dev, c = len(env_ids), self.device, self.cfg
        if k == 0:
            return
        U = lambda a, b, *s: torch.empty(k, *s, device=dev).uniform_(a, b)
        side = torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0)
        x, y = U(*WAIT_X), side * U(*WAIT_Y)
        yaw = math.pi + U(-0.3, 0.3)
        spot = torch.stack([x, y], -1)
        mate = torch.stack([U(*WAIT_X), -side * U(*WAIT_Y)], -1)      # the partner's spot (where it would wait)
        # a service whose landing is this receiver's (nearer its spot than its partner's, with an overlap)
        cand = torch.randint(0, self.sv_n, (k, 16), device=dev)
        land = self.sv_land[cand]
        mine = (land - spot[:, None]).norm(dim=-1) <= (land - mate[:, None]).norm(dim=-1) + c.side_overlap
        pick = torch.where(mine.any(1), mine.float().argmax(1), torch.zeros(k, dtype=torch.long, device=dev))
        self.sv[env_ids] = cand[torch.arange(k, device=dev), pick]
        # the start: a fraction f of the way from the stance for the service back to the waiting spot
        stand = self.sv_stand[self.sv[env_ids]]
        curr = torch.rand(k, device=dev) >= c.f_any
        f = torch.where(curr, U(0.0, self.f_max), U(0.0, 1.0))
        if self.f_max >= 1.0:
            f = torch.where(curr & (torch.rand(k, device=dev) < c.f_one), torch.ones_like(f), f)
        if c.f_fixed >= 0:
            f = torch.full_like(f, c.f_fixed)
        start = stand + f[:, None] * (spot - stand)
        x, y = start[:, 0], start[:, 1]
        self.on_curr[env_ids] = curr
        self.d_prev[env_ids] = (start - stand).norm(dim=-1)
        origin = self._env.scene.env_origins[env_ids]
        root = torch.zeros(k, 13, device=dev)
        root[:, 0], root[:, 1], root[:, 2] = x + origin[:, 0], y + origin[:, 1], 0.793
        root[:, 3], root[:, 6] = torch.cos(yaw / 2), torch.sin(yaw / 2)
        self.robot.write_root_state_to_sim(root, env_ids)
        q0 = torch.tensor(DEFAULT_Q, dtype=torch.float32, device=dev).expand(k, -1).clone()
        q0[:, :12] += U(-0.05, 0.05, 12)
        self.robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), joint_ids=self.jids, env_ids=env_ids)
        self.spot[env_ids] = spot
        self.runner.reset(env_ids)
        self.cmd[env_ids] = 0.0
        for b in (self.ub_prev, self.ub_mid, self.ub_new):
            b[env_ids] = self.ub_rest
        self.leg_t[env_ids] = self.runner.default[:12]
        self._raw[env_ids] = 0.0
        s = self.sv[env_ids]
        self.t[env_ids] = 0.0
        self.t_serve[env_ids] = U(*c.pre_serve)
        self.t_seen[env_ids] = self.t_serve[env_ids] + U(*c.seen_after)
        self.p[env_ids], self.v[env_ids], self.wind[env_ids] = self.sv_p0[s], 0.0, self.sv_w[s]
        for b in (self.served, self.touched, self.judged, self.finished, self.done, self.palm_first, self.body_hit,
                  self.good, self.landed):
            b[env_ids] = False
        self.rise[env_ids] = 0.0
        self.e_hand[env_ids] = self.ball.e_hand + U(-c.e_jitter, c.e_jitter)
        self.e_body[env_ids] = self.ball.e_body + U(-c.e_jitter, c.e_jitter)
        unit = lambda: torch.nn.functional.normalize(torch.randn(k, 3, device=dev), dim=-1)
        self.bias_p[env_ids] = unit() * U(0.0, c.bias_p)[:, None]
        self.bias_v[env_ids] = unit() * U(0.0, c.bias_v)[:, None]
        self.delay[env_ids] = torch.multinomial(torch.tensor(c.delay_p, device=dev), k, replacement=True)
        self.late[env_ids] = torch.rand(k, device=dev) < c.act_late_p
        self.cmd_prev[env_ids] = 0.0
        if self.obs_buf is not None:
            self.obs_buf[env_ids] = 0.0
            self.obs_fresh[env_ids] = True

    # -------------------------------------------------------------- the ball
    def ball_substep(self):
        d, b = self._env.sim.data, self.ball
        self.t += BALL_DT
        start = ~self.served & (self.t >= self.t_serve)
        if start.any():
            s = self.sv[start]
            self.p[start], self.v[start] = self.sv_p0[s], self.sv_v0[s]
            self.served |= start
        fly = self.served & ~self.finished
        if not fly.any():
            return
        p1, v1 = b.fly(self.p, self.v, self.wind, BALL_DT)
        m = fly.unsqueeze(-1)
        self.p, self.v = torch.where(m, p1, self.p), torch.where(m, v1, self.v)
        origin = self._env.scene.env_origins
        pel = d.xpos[:, self.pelvis_id] - origin
        near = fly & ((self.p - pel).norm(dim=-1) < NEAR)
        if near.any():
            self.contacts(near.nonzero().squeeze(-1), origin)
        # judging: JUDGE_AFTER s after the first touch
        due = self.touched & ~self.judged & (self.t >= self.t_touch + JUDGE_AFTER)
        landed = fly & (self.p[:, 2] < b.r)
        due |= self.touched & ~self.judged & landed
        if due.any():
            ids = due.nonzero().squeeze(-1)
            good, risen, end, _ = b.judge(self.p[ids], self.v[ids], self.wind[ids], RISE)
            self.good[ids], self.rise[ids] = good, risen
            self.judged[ids] = True
            self.finished[ids] = True
            self.ev_judge[ids] = 1.0
            self.ev_good[ids] = good.float()
            self.ev_rise[ids] = torch.clamp(risen / RISE, 0.0, 1.0)
            out = torch.stack([(end[:, 0].abs() - b.half_l).clamp_min(0.0), (end[:, 1].abs() - b.half_w).clamp_min(0.0)],
                              -1).norm(dim=-1)              # how far outside the court it comes down
            self.ev_land[ids] = torch.exp(-torch.square(out / LAND_STD)) * self.ev_rise[ids]
            self.t_touch[ids] = self.t[ids]                  # (from now: the AFTER window)
        miss = landed & ~self.touched
        if miss.any():
            self.landed |= miss
            self.finished |= miss
        self.done |= (self.judged & (self.t >= self.t_touch + AFTER)) | (self.landed & (self.t >= self.t_serve))

    def contacts(self, ids, origin):
        """The ball of environments ids against the palms, then the other parts (the first box it meets): the
        impulse law with the robot's effective mass at the point, the robot getting the opposite impulse."""
        d, b = self._env.sim.data, self.ball
        o = origin[ids].unsqueeze(1)
        c = self.p[ids]
        gp = d.geom_xpos[ids][:, self.palm_g] - o
        gR = d.geom_xmat[ids][:, self.palm_g].reshape(len(ids), 2, 3, 3)
        hit_p, dep_p, n_p, pt_p = sphere_box(c, b.r, gp, gR, self.palm_h)
        xb = d.xpos[ids][:, self.box_bt] - o
        xR = d.xmat[ids][:, self.box_bt].reshape(len(ids), -1, 3, 3)
        bpos = xb + torch.einsum("bkij,kj->bki", xR, self.box_c)
        bR = torch.einsum("bkij,kjl->bkil", xR, self.box_R)
        hit_b, dep_b, n_b, pt_b = sphere_box(c, b.r, bpos, bR, self.box_h)
        hit = torch.cat([hit_p, hit_b], 1)
        anyhit = hit.any(1)
        if not anyhit.any():
            return
        first = hit.float().argmax(1)                         # palms first, then the parts in order
        sel = anyhit.nonzero().squeeze(-1)
        e_ids, k = ids[sel], first[sel]
        dep = torch.cat([dep_p, dep_b], 1)[sel, k]
        n = torch.cat([n_p, n_b], 1)[sel, k]
        pt = torch.cat([pt_p, pt_b], 1)[sel, k] + origin[e_ids]
        body = torch.tensor(self.palm_b + self.box_b, device=self.device)[k]
        palm = k < 2
        # the contact point's Jacobian (mj_jac from cdof) and the robot's inertia
        cdof = d.cdof[e_ids]                                  # [K, nv, 6]: (angular, linear) per dof
        com = d.subtree_com[e_ids, self.root_of[body]]        # [K, 3]
        arm = (pt - com).unsqueeze(1)
        jp = (cdof[..., 3:] + torch.cross(cdof[..., :3], arm.expand_as(cdof[..., :3]), dim=-1)) * \
            self.chain[body].unsqueeze(-1)
        jp = jp.transpose(1, 2)                               # [K, 3, nv]
        M = self.dense_M(e_ids)
        m_eff, per = effective_mass(M, jp, n, self.free.expand(len(e_ids), -1), self.stops, d.qpos[e_ids])
        qv = d.qvel[e_ids]
        v_s = torch.einsum("bin,bn->bi", jp, qv)
        e = torch.where(palm, self.e_hand[e_ids], self.e_body[e_ids])
        v_new, P = bounce(self.v[e_ids], n, v_s, e, b.m, m_eff)
        self.v[e_ids] = v_new
        self.p[e_ids] = self.p[e_ids] + n * dep.unsqueeze(-1)
        d.qvel[e_ids] = qv - P.unsqueeze(-1) * per
        pushed = P > 0
        new = pushed & ~self.touched[e_ids]
        if new.any():
            w = e_ids[new]
            self.touched[w] = True
            self.t_touch[w] = self.t[w]
            self.palm_first[w] = palm[new]
            self.ev_touch[w] = palm[new].float()
        if (pushed & ~palm).any():
            w = e_ids[pushed & ~palm]
            self.body_hit[w] = True
            self.ev_body[w] = 1.0

    def dense_M(self, ids):
        """The joint-space inertia of environments ids as dense matrices [K, nv, nv] (from MuJoCo Warp's CSR)."""
        Mc = self._env.sim.data.M[ids]
        r, c = self.M_rc
        M = torch.zeros(len(ids), self.nv, self.nv, device=self.device, dtype=Mc.dtype)
        M[:, r, c] = Mc
        M[:, c, r] = Mc
        return M

    # -------------------------------------------------------------- what the policy sees
    def frame_h(self):
        """The robot's pose in its half (x, y, yaw of the pelvis) and the heading rotation (cos, sin)."""
        R = self.robot.data
        pos = R.root_link_pos_w - self._env.scene.env_origins
        qw, qx, qy, qz = R.root_link_quat_w.unbind(-1)
        yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return pos, yaw, torch.cos(yaw), torch.sin(yaw)

    @staticmethod
    def to_h(vec, c, s):
        return torch.stack([c * vec[:, 0] + s * vec[:, 1], -s * vec[:, 0] + c * vec[:, 1], vec[:, 2]], -1)

    def seen_ball(self):
        """The ball as the receiver sees it: position and velocity with the sight's bias (fading) and noise; zero
        before the first look."""
        seen = (self.t >= self.t_seen) & ~self.finished
        age = (self.t - self.t_seen).clamp_min(0.0)
        fade = torch.exp(-age / self.cfg.fade_s).unsqueeze(-1)
        p = self.p + self.bias_p * fade + torch.randn_like(self.p) * self.cfg.white_p
        v = self.v + self.bias_v * fade + torch.randn_like(self.v) * self.cfg.white_v
        m = seen.unsqueeze(-1)
        return seen, torch.where(m, p, 0.0), torch.where(m, v, 0.0)

    def actor_now(self, noisy=True):
        R = self.robot.data
        pos, yaw, c, s = self.frame_h()
        q, dq = R.joint_pos[:, self.jids], R.joint_vel[:, self.jids]
        vel = self.to_h(R.root_link_lin_vel_w, c, s)
        gyro, grav = R.root_link_ang_vel_b, R.projected_gravity_b
        if noisy:
            seen, bp, bv = self.seen_ball()
            gyro, grav = gyro + _unoise(gyro, 0.2), grav + _unoise(grav, 0.05)
            q, dq = q + _unoise(q, 0.01), dq + _unoise(dq, 1.5)
            vel = vel + _unoise(vel, 0.1)
        else:
            seen = (self.t >= self.t_seen) & ~self.finished
            m = seen.unsqueeze(-1)
            bp, bv = torch.where(m, self.p, 0.0), torch.where(m, self.v, 0.0)
        rel = self.to_h(bp - pos, c, s) * seen.unsqueeze(-1)
        bvh = self.to_h(bv, c, s)
        return torch.cat([gyro * 0.25, grav, q - self._default(), dq * 0.05, self._raw, self.cmd / self.cmd_max,
                          pos[:, :2] / 4.0, c[:, None], s[:, None], vel[:, :2] / 3.0, R.root_link_ang_vel_w[:, 2:3] / 3.0,
                          seen.float()[:, None], rel / 4.0, bvh / 10.0, bp[:, 2:3] / 4.0, bp[:, :2] / 4.0], -1)

    def _default(self):
        return self.runner.default

    def actor_obs(self):
        """The actor's observation, 0-2 policy steps old (per environment)."""
        step = int(self._env.common_step_counter)
        now = self.actor_now(noisy=True)
        if self.obs_buf is None:
            self.obs_buf = now[:, None].repeat(1, 3, 1)
            self.obs_fresh = torch.zeros(self.n, dtype=torch.bool, device=self.device)
            self.obs_step = step
        elif step != self.obs_step:
            self.obs_buf = torch.cat([now[:, None], self.obs_buf[:, :-1]], 1)
            self.obs_step = step
        else:
            self.obs_buf[:, 0] = now
        f = self.obs_fresh
        if f.any():
            self.obs_buf[f] = now[f, None].expand(-1, 3, -1)
            self.obs_fresh[:] = False
        return self.obs_buf[torch.arange(self.n, device=self.device), self.delay]

    def palm_path(self, cache: bool = False):
        """(distance of the nearer palm to the service's path still ahead [B], the palm's face alignment with the
        shaping's pass normal there [B]); zero before the service and after the touch."""
        step = int(self._env.common_step_counter)
        if cache and getattr(self, "_pp_step", None) == step:
            return self._pp
        d = self._env.sim.data
        o = self._env.scene.env_origins.unsqueeze(1)
        palms = d.geom_xpos[:, self.palm_g] - o                    # [B, 2, 3]
        tau = (self.t - self.t_serve).clamp_min(0.0)
        i0 = torch.clamp((tau / 0.01).ceil().long(), max=self.PT - 1)
        idx = (i0[:, None] + torch.arange(0, 120, 2, device=self.device)[None]).clamp(max=self.PT - 1)   # 1.2 s ahead
        P = self.sv_P[self.sv[:, None], idx]                         # [B, K, 3]
        V = self.sv_V[self.sv[:, None], idx]
        ok = self.sv_valid[self.sv[:, None], idx]
        dist = (palms[:, :, None] - P[:, None]).norm(dim=-1) + (~ok[:, None]).float() * 10.0   # [B, 2, K]
        dmin, kmin = dist.reshape(self.n, -1).min(-1)
        palm, kk = kmin // P.shape[1], kmin % P.shape[1]
        ar = torch.arange(self.n, device=self.device)
        pt, vin = P[ar, kk], V[ar, kk]
        tx, ty, vz = TARGET
        v_out = torch.stack([(tx - pt[:, 0]), (ty - pt[:, 1]), torch.full_like(pt[:, 0], vz)], -1)
        n_des = torch.nn.functional.normalize(v_out - vin, dim=-1)
        y = d.geom_xmat[:, self.palm_g].reshape(self.n, 2, 3, 3)[ar, palm, :, 1]
        face = y * torch.where((y * vin).sum(-1, keepdim=True) > 0, -1.0, 1.0)
        align = (face * n_des).sum(-1).clamp_min(0.0)
        live = self.served & ~self.touched & ~self.finished
        out = torch.where(live, dmin, torch.full_like(dmin, 10.0)), torch.where(live, align, 0.0)
        if cache:
            self._pp_step, self._pp = step, out
        return out


def _has(m, kind, name) -> bool:
    try:
        getattr(m, kind)(name)
        return True
    except KeyError:
        return False


def _unoise(x, a):
    return torch.empty_like(x).uniform_(-a, a)


def _term(env) -> ReceiverAction:
    return env.action_manager.get_term("rx")


# ---------------------------------------------------------------------------------------------------- observations
def obs_actor(env):
    return _term(env).actor_obs()


def obs_critic(env):
    T = _term(env)
    d = env.sim.data
    pos, yaw, c, s = T.frame_h()
    o = env.scene.env_origins
    palms = d.geom_xpos[:, T.palm_g] - o.unsqueeze(1)
    rel_p = (palms - T.p.unsqueeze(1)).reshape(T.n, 6)
    live = (T.served & ~T.finished).float()[:, None]
    phase = torch.stack([~T.served, T.served & ~T.touched, T.touched & ~T.judged, T.judged], -1).float()
    dist, align = T.palm_path()
    return torch.cat([T.actor_now(noisy=False), T.wind[:, :2] / 5.0, T.to_h(T.p - pos, c, s) / 4.0 * live,
                      T.to_h(T.v, c, s) / 10.0 * live, rel_p * live, phase, pos[:, 2:3],
                      T.robot.data.root_link_lin_vel_w[:, 2:3], ((T.t - T.t_serve) / 2.0)[:, None],
                      dist.clamp(max=3.0)[:, None], align[:, None]], -1)


# ---------------------------------------------------------------------------------------------------- rewards
def r_good(env):
    return _term(env).ev_good / POLICY_DT


def r_rise(env):
    return _term(env).ev_rise / POLICY_DT


def r_land(env):
    """At the judging: the ball risen (up to RISE) and coming down near or in the court (the shaping of r_good)."""
    return _term(env).ev_land / POLICY_DT


def r_palm_touch(env):
    return _term(env).ev_touch / POLICY_DT


def r_body_touch(env):
    return _term(env).ev_body / POLICY_DT


def r_reach(env, std: float):
    """The pelvis near where it should stand for the service (sv_stand) while the ball is in flight, untouched."""
    T = _term(env)
    pos = T.robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    d = (pos - T.sv_stand[T.sv]).norm(dim=-1)
    live = T.served & ~T.touched & ~T.finished
    return torch.where(live, torch.exp(-torch.square(d / std)), torch.zeros_like(d))


def r_progress(env):
    """How much nearer the stance (sv_stand) the pelvis came this step, per s, while the ball is seen and untouched
    (potential-based: an episode's sum is the distance it closed)."""
    T = _term(env)
    pos = T.robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    d = (pos - T.sv_stand[T.sv]).norm(dim=-1)
    gain = (T.d_prev - d) / POLICY_DT
    T.d_prev = d
    live = T.served & ~T.touched & ~T.finished & (T.t >= T.t_seen)
    return torch.where(live, gain.clamp(-3.0, 3.0), torch.zeros_like(d))


def r_path(env, std: float):
    d, _ = _term(env).palm_path(cache=True)
    return torch.exp(-torch.square(d / std))


def r_face(env, std: float):
    d, align = _term(env).palm_path(cache=True)
    return torch.square(align) * torch.exp(-torch.square(d / std))


def r_upright(env, std: float):
    g = env.scene["robot"].data.projected_gravity_b
    return torch.exp(-torch.sum(torch.square(g[:, :2]), dim=1) / std ** 2)


def r_fell(env):
    return fell(env).float() / POLICY_DT


def r_upper_limits(env, margin: float = 0.05):
    """The waist's and arms' joints near their stops (the wrists' yaw left out: the block's heel puts it there)."""
    T = _term(env)
    q = T.robot.data.joint_pos[:, T.jids[12:]]
    d = torch.minimum(q - (T.ub_lo - 0.01), (T.ub_hi + 0.01) - q)
    pen = torch.square(torch.relu(margin - d) / margin)
    pen[:, [9, 16]] = 0.0                                   # left / right wrist yaw (UPPER's order)
    return pen.sum(-1)


def r_overspeed(env):
    T = _term(env)
    dq = T.robot.data.joint_vel[:, T.jids[12:]].abs()
    return torch.relu(dq - torch.tensor(UB_SPEED, device=dq.device)).sum(-1)


def r_power(env, limit_w: float = 2500.0):
    """Positive mechanical power of all the joints above limit_w (kW)."""
    d = env.sim.data
    p = torch.relu(d.qfrc_actuator[:, 6:] * d.qvel[:, 6:]).sum(-1)
    return torch.relu(p - limit_w) / 1000.0


def r_action_rate(env):
    am = env.action_manager
    return torch.sum(torch.square(am.action - am.prev_action), dim=1)


def r_arm_in_body(env, margin: float = 0.02):
    """The palms' centres and the elbows inside the trunk's, pelvis' and thighs' boxes (the match's arms collide
    with the body): the depth (m) summed."""
    T = _term(env)
    d = env.sim.data
    o = env.scene.env_origins.unsqueeze(1)
    pts = torch.cat([d.geom_xpos[:, T.palm_g], d.xpos[:, T.elbows]], 1) - o            # [B, 4, 3]
    xb = d.xpos[:, T.trunk_bt] - o
    xR = d.xmat[:, T.trunk_bt].reshape(T.n, -1, 3, 3)
    bpos = xb + torch.einsum("bkij,kj->bki", xR, T.trunk_c)
    bR = torch.einsum("bkij,kjl->bkil", xR, T.trunk_R)
    rel = pts[:, :, None] - bpos[:, None]                                               # [B, 4, K, 3]
    local = torch.einsum("bkji,bpkj->bpki", bR, rel)
    inside = (T.trunk_h + margin - local.abs()).amin(-1)
    return torch.relu(inside).sum((1, 2))


# ---------------------------------------------------------------------------------------------------- terminations
def fell(env):
    R = env.scene["robot"].data
    return (R.root_link_pos_w[:, 2] < 0.45) | (R.projected_gravity_b[:, 2] > -math.cos(math.radians(60.0)))


def rx_done(env):
    return _term(env).done


# ---------------------------------------------------------------------------------------------------- the env
def start_curriculum(env, env_ids):
    """The start curriculum (run before the ended episodes reset): the receive rate of the ended curriculum episodes
    that saw a service, as an EMA; f_max grows by f_step once it reaches f_up (the EMA then starts again 0.1 lower)."""
    T = _term(env)
    if isinstance(env_ids, slice):
        env_ids = torch.arange(T.n, device=T.device)[env_ids]
    sel = env_ids[T.on_curr[env_ids] & T.served[env_ids]]
    if len(sel):
        w = min(1.0, len(sel) / 2000.0)
        T.f_ema = (1 - w) * T.f_ema + w * float(T.good[sel].float().mean())
        if T.f_ema >= T.cfg.f_up and T.f_max < 1.0:
            T.f_max, T.f_ema = min(1.0, T.f_max + T.cfg.f_step), T.cfg.f_up - 0.1
    return {"f_max": T.f_max, "rate": T.f_ema}


def receiver_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_velocity_env_cfg()
    cfg.scene.entities = {"robot": robot_cfg()}
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.sensors = ()
    cfg.scene.env_spacing = 8.0
    cfg.sim.mujoco.timestep = PHYSICS_DT
    cfg.sim.mujoco.iterations = 10
    cfg.sim.mujoco.ls_iterations = 20
    cfg.sim.mujoco.cone = "elliptic"                     # the match's (revision 22)
    cfg.sim.njmax = 200
    cfg.sim.nconmax = 40
    cfg.decimation = DECIMATION
    cfg.episode_length_s = 6.0
    cfg.commands = {}
    cfg.curriculum = {"start": CurriculumTermCfg(func=start_curriculum)}
    cfg.metrics = {}
    cfg.actions = {"rx": ReceiverActionCfg(entity_name="robot")}
    cfg.observations = {
        "actor": ObservationGroupCfg(terms={"rx": ObservationTermCfg(func=obs_actor)}, concatenate_terms=True,
                                     enable_corruption=False),
        "critic": ObservationGroupCfg(terms={"rx": ObservationTermCfg(func=obs_critic)}, concatenate_terms=True,
                                      enable_corruption=False)}
    cfg.rewards = {
        "good": RewardTermCfg(func=r_good, weight=10.0),
        "rise": RewardTermCfg(func=r_rise, weight=3.0),
        "land": RewardTermCfg(func=r_land, weight=3.0),
        "palm_touch": RewardTermCfg(func=r_palm_touch, weight=1.0),
        "body_touch": RewardTermCfg(func=r_body_touch, weight=-3.0),
        "reach": RewardTermCfg(func=r_reach, weight=1.0, params={"std": 0.8}),
        "progress": RewardTermCfg(func=r_progress, weight=1.0),
        "path": RewardTermCfg(func=r_path, weight=2.0, params={"std": 0.4}),
        "face": RewardTermCfg(func=r_face, weight=1.0, params={"std": 0.2}),
        "upright": RewardTermCfg(func=r_upright, weight=0.5, params={"std": math.sqrt(0.1)}),
        "fell": RewardTermCfg(func=r_fell, weight=-20.0),
        "upper_limits": RewardTermCfg(func=r_upper_limits, weight=-1.0),
        "overspeed": RewardTermCfg(func=r_overspeed, weight=-0.1),
        "power": RewardTermCfg(func=r_power, weight=-1.0),
        "action_rate": RewardTermCfg(func=r_action_rate, weight=-0.02),
        "arm_in_body": RewardTermCfg(func=r_arm_in_body, weight=-50.0),
    }
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
        "fell": TerminationTermCfg(func=fell),
        "done": TerminationTermCfg(func=rx_done),
    }
    feet = SceneEntityCfg("robot", geom_names=tuple(f"{s}_foot{i}_collision" for s in SIDES for i in range(1, 5)))
    cfg.events = {
        "foot_friction": EventTermCfg(mode="startup", func=dr.geom_friction,
                                      params={"asset_cfg": feet, "operation": "abs", "ranges": (0.4, 1.0),
                                              "shared_random": True}),
        "base_com": EventTermCfg(mode="startup", func=dr.body_com_offset,
                                 params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
                                         "operation": "add",
                                         "ranges": {0: (-0.03, 0.03), 1: (-0.02, 0.02), 2: (-0.03, 0.03)}}),
        "leg_gains": EventTermCfg(mode="startup", func=dr.pd_gains,
                                  params={"asset_cfg": SceneEntityCfg("robot", actuator_names=[
                                      f".*_{j}_joint" for j in LEG]), "kp_range": (0.9, 1.1),
                                      "kd_range": (0.85, 1.15), "operation": "scale"}),
    }
    cfg.viewer.body_name = "torso_link"
    return cfg


def receiver_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.6,
                                              "std_type": "scalar"}),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
                                       entropy_coef=0.001, num_learning_epochs=5, num_mini_batches=4,
                                       learning_rate=1.0e-3, schedule="adaptive", gamma=0.99, lam=0.95,
                                       desired_kl=0.01, max_grad_norm=1.0),
        experiment_name="bv_receiver_g1", logger="tensorboard", save_interval=100, num_steps_per_env=24,
        max_iterations=5000,
    )


register_mjlab_task(task_id=TASK_ID, env_cfg=receiver_env_cfg(), play_env_cfg=receiver_env_cfg(play=True),
                    rl_cfg=receiver_ppo_cfg(), runner_cls=None)
