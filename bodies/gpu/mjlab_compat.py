"""The official twin for mjlab (1.6): the match's execution chain (bodies/gpu/chain.py) as an mjlab actuator, and the
match robot as an mjlab entity, so a seat can build its own mjlab ManagerBasedRlEnv (observations, rewards, terrain,
commands, curriculum) and train it with rsl_rl, with the robot executing rows exactly as bodies/gpu/twin.py (and the
match) do.

    from bodies.gpu import mjlab_compat as MC
    robot = MC.entity_cfg("/opt/robot/booster_t1_23dof_robot_only.xml", "/opt/robot/booster_t1_23dof_chain.json")
    sim = MC.sim_cfg("/opt/robot/booster_t1_23dof_robot_only.xml")          # the match model's <option>
    floor = MC.floor_spec_fn("/opt/robot/booster_t1_23dof_robot_only.xml")   # the match floor (friction, solref)
    # in your ManagerBasedRlEnvCfg: scene=SceneCfg(num_envs=..., entities={"robot": robot}, spec_fn=floor),
    # sim=sim, decimation=MC.decimation(chain) (one action = one row = one control step); a JointPositionAction
    # with use_default_offset and scale of your choice writes the rows (joint_pos_target), ChainActuator executes them

ChainActuator (ChainActuatorCfg): at the first physics substep of each control step it takes the new targets
through the row limiter (ranges, rate limit), then every substep it runs the latency queue, the PD on the (sensed)
joint state, and the motors (torque-speed envelope, torque limit) - the same code as the twin (twin.motor_output).
It drives the model's own torque motors (m_<joint>, created when missing). Velocity and effort targets are used
only where the chain allows them (velocity_targets, feedforward); kp / kd stay the chain's. A chain with implicit
damping (chain.damping "implicit", chain step 5) needs the actuators' bias per world: after building the env call
env.sim.expand_model_fields(("actuator_biasprm",)) (ChainActuator raises a RuntimeError saying so otherwise).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from . import _imports  # noqa: F401  (torch before warp / mjlab)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mjlab.actuator.actuator import Actuator, ActuatorCfg, ActuatorCmd  # noqa: E402
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg  # noqa: E402
from mjlab.sim import MujocoCfg, SimulationCfg  # noqa: E402
from mjlab.utils.spec import create_motor_actuator  # noqa: E402

from .chain import Chain  # noqa: E402
from .twin import implicit_gain, motor_output  # noqa: E402

_CONE = {int(mujoco.mjtCone.mjCONE_ELLIPTIC): "elliptic", int(mujoco.mjtCone.mjCONE_PYRAMIDAL): "pyramidal"}
_SOLVER = {int(mujoco.mjtSolver.mjSOL_NEWTON): "newton", int(mujoco.mjtSolver.mjSOL_CG): "cg",
           int(mujoco.mjtSolver.mjSOL_PGS): "pgs"}


def _chain(c) -> Chain:
    return c if isinstance(c, Chain) else Chain.from_json(c)


def decimation(chain) -> int:
    """Physics steps per control step (mjlab's env decimation for one row per action)."""
    return _chain(chain).substeps


def sim_cfg(model_xml: str, nconmax: int | None = None, njmax: int | None = None) -> SimulationCfg:
    """mjlab's SimulationCfg with the match model's <option> (timestep, integrator, cone, impratio, solver settings,
    gravity)."""
    m = mujoco.MjModel.from_xml_path(model_xml)
    o = m.opt
    if int(o.integrator) != int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST) and \
            int(o.integrator) != int(mujoco.mjtIntegrator.mjINT_EULER):
        raise ValueError("mjlab supports the euler and implicitfast integrators")
    integ = "implicitfast" if int(o.integrator) == int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST) else "euler"
    return SimulationCfg(nconmax=nconmax, njmax=njmax, mujoco=MujocoCfg(
        timestep=float(o.timestep), integrator=integ, impratio=float(o.impratio), cone=_CONE[int(o.cone)],
        solver=_SOLVER[int(o.solver)], iterations=int(o.iterations), tolerance=float(o.tolerance),
        ls_iterations=int(o.ls_iterations), ls_tolerance=float(o.ls_tolerance),
        gravity=tuple(float(g) for g in o.gravity)))


def _robot_xml(model_xml: str) -> str:
    """The model without its world geoms (the floor goes to the scene: floor_spec_fn)."""
    root = ET.parse(model_xml).getroot()
    wb = root.find("worldbody")
    for g in list(wb.findall("geom")):
        wb.remove(g)
    opt = root.find("option")
    if opt is not None:
        root.remove(opt)
    return ET.tostring(root, encoding="unicode")


def floor_spec_fn(model_xml: str):
    """A SceneCfg.spec_fn adding the match model's world geoms (its floor, with the match's friction and contact
    parameters) to the mjlab scene."""
    root = ET.parse(model_xml).getroot()
    geoms = [dict(g.attrib) for g in root.find("worldbody").findall("geom")]

    def fn(spec: mujoco.MjSpec):
        for a in geoms:
            xml = "<mujoco><worldbody><geom " + " ".join(f'{k}="{v}"' for k, v in a.items()) + "/></worldbody></mujoco>"
            s = mujoco.MjSpec.from_string(xml)
            g = s.worldbody.geoms[0]
            ng = spec.worldbody.add_geom()
            for f in ("name", "type", "size", "pos", "quat", "contype", "conaffinity", "condim", "friction", "solref",
                      "solimp", "margin", "gap", "priority", "rgba"):
                setattr(ng, f, getattr(g, f))
    return fn


def entity_cfg(model_xml: str, chain, init_q=None) -> EntityCfg:
    """The match robot as an mjlab EntityCfg: the robot of the model (no floor, no <option>), the chain's rest pose
    and stand height, one ChainActuatorCfg for every chain joint."""
    c = _chain(chain)
    xml = _robot_xml(model_xml)
    q = c.rest_q if init_q is None else np.asarray(init_q, float)
    return EntityCfg(
        spec_fn=lambda: mujoco.MjSpec.from_string(xml),
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, float(c.base_z or 0.0)),
                                             joint_pos={c.prefix + j: float(v) for j, v in zip(c.joints, q)}),
        articulation=EntityArticulationInfoCfg(actuators=(ChainActuatorCfg(target_names_expr=tuple(c.prefix + j
                                                                                                   for j in c.joints),
                                                                           chain=c),)))


@dataclass(kw_only=True)
class ChainActuatorCfg(ActuatorCfg):
    chain: Chain = field(default=None)          # bodies/gpu/chain.py Chain (or its JSON path)
    seed: int = 0                               # the sensing noise (when the chain has sensing)

    def build(self, entity, target_ids, target_names):
        return ChainActuator(self, entity, target_ids, target_names)


class ChainActuator(Actuator):
    """mjlab actuator applying a Chain (module docstring)."""

    def __init__(self, cfg: ChainActuatorCfg, entity, target_ids, target_names):
        super().__init__(cfg, entity, target_ids, target_names)
        self.c = _chain(cfg.chain)
        idx = {self.c.prefix + j: i for i, j in enumerate(self.c.joints)}
        missing = [n for n in target_names if n not in idx]
        if missing:
            raise ValueError(f"targets not in the chain: {missing}")
        self.cix = np.array([idx[n] for n in target_names])

    def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
        by_target = {a.target: a for a in spec.actuators}
        for name in target_names:
            a = by_target.get(name)
            if a is None:
                j = name.split("/")[-1][len(self.c.prefix):]
                a = create_motor_actuator(spec, name, effort_limit=float(self.c.tau_max[self.c.joints.index(j)]))
            if self.c.damping == "implicit":     # an affine-bias motor without the ctrl clamp (bodies/servo.py)
                a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
                a.biasprm = np.zeros(len(a.biasprm))
                a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
            self._mjs_actuators.append(a)

    def initialize(self, mj_model, model, data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        c, ix, dev = self.c, self.cix, torch.device(device)
        f = lambda x: torch.as_tensor(np.asarray(x, float)[ix], dtype=torch.float32, device=dev)  # noqa: E731
        N, n = data.nworld, len(ix)
        self.n_envs, self.dev = N, dev
        self.lo, self.hi = f(c.lo), f(c.hi)
        ag = np.asarray(c.agent, bool)[ix]
        self.agent = torch.as_tensor(ag, device=dev)
        self.kp = f(np.where(c.agent, c.kp, c.hold_kp if c.hold_kp is not None else c.kp))
        self.kd = f(np.where(c.agent, c.kd, c.hold_kd if c.hold_kd is not None else c.kd))
        self.hold_q = None if c.hold_q is None else f(c.hold_q)
        self.rate = None if c.rate_limit_rad_s is None else f(c.rate_limit_rad_s)
        self.tau_max = f(c.tau_max)
        self.env = None if c.envelope is None else tuple(f(c.envelope[k]) for k in ("X1", "X2", "Y1", "Y2"))
        self.step_max = None if c.torque_rate_nm_s is None else f(c.torque_rate_nm_s) * c.physics_dt
        self.sense = None if c.sensing is None else {k: f(v) for k, v in c.sensing.items()}
        self.inertia = None if c.inertia is None else f(c.inertia)
        self._wm, self._bias = model, None          # the implicit damping's per-world actuator bias
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(int(self.cfg.seed))
        self.sub, self.lat = c.substeps, int(c.latency_physics_steps)
        z = lambda: torch.zeros(N, n, device=dev)  # noqa: E731
        self.row, self.qd_row, self.ff_row, self.tau = z(), z(), z(), z()
        self.ring = torch.zeros(max(self.lat, 1), N, n, 3, device=dev)
        self.ring_i = 0
        self.phase = torch.zeros(N, dtype=torch.long, device=dev)
        self.fresh = torch.ones(N, dtype=torch.bool, device=dev)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self.phase[env_ids] = 0
        self.fresh[env_ids] = True

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        c, ag = self.c, self.agent
        if bool(self.fresh.any()):                      # a reset world: rows and queue from where the joints are
            ids = self.fresh
            q0 = cmd.pos if self.hold_q is None else torch.where(ag, cmd.pos, self.hold_q)
            self.row = torch.where(ids[:, None], q0, self.row)
            pk = torch.stack([q0, torch.zeros_like(q0), torch.zeros_like(q0)], -1)
            self.ring[:, ids] = pk[ids]
            self.tau = torch.where(ids[:, None], torch.zeros_like(self.tau), self.tau)
            self.fresh[:] = False
        new = self.phase == 0                           # the first substep of a control step: a new row
        if bool(new.any()):
            r = torch.where(torch.isfinite(cmd.position_target), cmd.position_target, self.row)
            r1 = torch.minimum(torch.maximum(r, self.lo), self.hi)
            if self.rate is not None:
                st = self.rate * c.control_dt
                r1 = torch.minimum(torch.maximum(r1, self.row - st), self.row + st)
            r1 = torch.where(ag, r1, self.row)
            self.row = torch.where(new[:, None], r1, self.row)
            lim = self.rate if self.rate is not None else torch.full_like(self.tau_max, float("inf"))
            qd = torch.maximum(torch.minimum(cmd.velocity_target, lim), -lim) if c.velocity_targets else \
                torch.zeros_like(self.row)
            ff = torch.maximum(torch.minimum(cmd.effort_target, self.tau_max), -self.tau_max) if c.feedforward else \
                torch.zeros_like(self.row)
            self.qd_row = torch.where(new[:, None] & ag, qd, torch.where(new[:, None], 0.0, self.qd_row))
            self.ff_row = torch.where(new[:, None] & ag, ff, torch.where(new[:, None], 0.0, self.ff_row))
        pack = torch.stack([self.row, self.qd_row, self.ff_row], -1)
        if self.lat:
            cur = self.ring[self.ring_i].clone()
            self.ring[self.ring_i] = pack
            self.ring_i = (self.ring_i + 1) % self.lat
        else:
            cur = pack
        q, v = cmd.pos, cmd.vel
        if self.sense is not None:
            s = self.sense
            z = torch.randn((self.n_envs, 2 * q.shape[1]), generator=self.gen, device=self.dev)
            n = q.shape[1]
            qm = q + (s["q_std"] + s["q_std_v"] * v.abs()) * z[:, :n]
            qz = s["quantum"] > 0
            q = torch.where(qz, torch.round(qm / torch.where(qz, s["quantum"], 1.0)) * s["quantum"], qm)
            v = v + s["qd_std"] * z[:, n:]
        t = self.kp * (cur[..., 0] - q) + self.kd * (cur[..., 1] - v) + cur[..., 2]
        self.tau = motor_output(t, cmd.vel, self.tau_max, self.env, self.tau, self.step_max)
        self.phase = (self.phase + 1) % self.sub
        if c.damping != "implicit":
            return self.tau
        k = implicit_gain(t, self.tau, cmd.vel, self.kd.expand_as(t), self.inertia, c.physics_dt)
        bp = self._wm.actuator_biasprm
        if bp.shape[0] != self.n_envs:
            raise RuntimeError('implicit PD damping: call env.sim.expand_model_fields(("actuator_biasprm",)) after '
                               "building the env (the damping is per world)")
        if self._bias is None or self._bias[0] is not bp:
            import warp as wp
            self._bias = (bp, wp.to_torch(bp))
        self._bias[1][:, self.global_ctrl_ids, 2] = (-k).to(self._bias[1].dtype)
        return self.tau + k * cmd.vel
