"""The official GPU twin of a match robot: thousands of copies of the robot alone in its match model, batched on a
GPU with MuJoCo Warp, each driven through the match's own execution chain (bodies/gpu/chain.py: the row limiter, the
action latency, the platform's PD at the body's rate with its damping integrated as the match integrates it (implicit:
the actuators' velocity bias per world, MuJoCo Warp's implicitfast), the vendor's torque-speed curves and torque
limits, the gains' numerical-stability bound (bodies/gainbound.py; no sourced caps), feed-forward and joint sensing
where the body has them). Optional: a seat may train however it likes.

Run it with the kit's Python (/opt/train/bin/python: PyTorch, NVIDIA Warp, MuJoCo Warp, mjlab, rsl_rl):

    from bodies.gpu import twin as T                  # imports torch first (the kit's import-order rule)
    chain = T.Chain.from_json("/opt/robot/booster_t1_23dof_chain.json")
    tw = T.GpuTwin("/opt/robot/booster_t1_23dof_robot_only.xml", chain, num_envs=4096)   # cuda:0 by default
    st = tw.reset()                                   # every robot at the chain's rest pose and stand height
    st = tw.step(rows)                                # rows (num_envs, n_joints): one control step -> the state
    tw.reset(env_ids=torch.tensor([3, 7]), q=..., pos=..., yaw=..., hold_root_s=1.0)

state(): torch tensors with num_envs first: joint_pos, joint_vel (exact), measured_pos / measured_vel (what the
sensors reported, when the chain has sensing), root_pos, root_quat (wxyz), root_lin_vel (world), root_ang_vel (the
root body's frame), row (the limited row in force), tau (the motor torques of the last physics step), held,
saturated (a row was saturated this step), step. sensor(name) / site_pos(name) / body_pos(name) read any sensor,
site or body of the model.

What is not the match (measure it with bodies/gpu/parity.py before you trust a result):
  * float32 and MuJoCo Warp instead of float64 MuJoCo C: open-loop rollouts agree closely for seconds; after impacts
    single trajectories drift apart (contact is chaotic) while their statistics agree; not bit-reproducible;
  * the kit's MuJoCo may be newer than the match's (bodies/gpu/__init__.py VERSIONS): the parity test is the gate;
  * the robot alone: nothing of the world but what the model holds (a sport adds its objects to its twin model);
  * sensing noise is drawn from torch's generator: the same distribution as the match, not the same numbers.
"""
from __future__ import annotations

import math
import os

from . import _imports  # noqa: F401  (torch before warp: keep this first)

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

from .chain import Chain  # noqa: E402,F401  (re-exported: T.Chain)


def load_model(model) -> mujoco.MjModel:
    """An MjModel from a model, an MJCF path or an MJCF string."""
    if isinstance(model, mujoco.MjModel):
        return model
    s = str(model)
    if s.lstrip().startswith("<"):
        return mujoco.MjModel.from_xml_string(s)
    return mujoco.MjModel.from_xml_path(os.fspath(model))


def yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], -1)


def motor_output(tau, qd, tau_max, env=None, prev=None, step_max=None):
    """bodies/servo.py Actuators.write on tensors: the torque-rate limit (step_max per physics step, from the previous
    torque), the torque-speed envelope (X1, X2, Y1, Y2: along the motion Y1 below X1, falling linearly to 0 at X2;
    against it Y2), the torque limit."""
    t = tau
    if step_max is not None and prev is not None:
        t = torch.maximum(torch.minimum(t, prev + step_max), prev - step_max)
    if env is not None:
        X1, X2, Y1, Y2 = env
        a = qd.abs()
        fall = torch.clamp(1.0 - (a - X1) / torch.clamp(X2 - X1, min=1e-9), 0.0, 1.0)
        k = torch.where(a < X1, torch.ones_like(fall), fall)
        along = torch.minimum(Y1 * k, tau_max)
        against = torch.minimum(Y2, tau_max).expand_as(along)
        lim = torch.where(t * qd > 0, along, against)
        t = torch.maximum(torch.minimum(t, lim), -lim)
    return torch.maximum(torch.minimum(t, tau_max), -tau_max)


def implicit_gain(tau_in, tau, qd, kd, inertia=None, h: float = 0.0):
    """bodies/servo.py Actuators.write's implicit damping on tensors: kd where the output stage left the torque
    unchanged, or where the clipped torque brakes the joint to a stop within the step (|qd| inertia < h |tau|), else
    0 (the clipped torque, explicit)."""
    free = tau == tau_in
    if inertia is not None:
        free = free | ((tau * qd < 0) & (qd.abs() * inertia < h * tau.abs()))
    return torch.where(free, kd, torch.zeros_like(kd))


class GpuTwin:
    """num_envs copies of a robot under its chain (module docstring). model: an MjModel, MJCF path or string (the
    sport's robot-only model, the match robot with the match's contact parameters); chain: bodies/gpu/chain.py Chain
    (or a path to its JSON); prefix: the robot's name prefix in the model (default the chain's); nconmax / njmax: MuJoCo Warp's contact and
    constraint buffers per world (default: from the model's contacts at rest, generous); seed: the sensing noise."""

    def __init__(self, model, chain, num_envs: int = 1024, device: str = "cuda:0", prefix: str | None = None,
                 nconmax: int | None = None, njmax: int | None = None, seed: int = 0, graph: bool = True):
        self.m = m = load_model(model)
        self.c = c = chain if isinstance(chain, Chain) else Chain.from_json(chain)
        prefix = c.prefix if prefix is None else prefix
        self.implicit = c.damping == "implicit"
        aid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + a) for a in c.actuators]
        if min(aid) < 0:
            raise ValueError("chain actuators missing from the model")
        if self.implicit:                  # the chain's motors as affine-bias motors without MuJoCo's ctrl clamp
            from ..servo import implicit_actuators
            implicit_actuators(m, aid)     # (bodies/servo.py: the same as the match's output stage)
        if abs(float(m.opt.timestep) - c.physics_dt) > 1e-12:
            raise ValueError(f"the model's timestep {m.opt.timestep} is not the chain's physics_dt {c.physics_dt}")
        self.n_envs, self.device, self.prefix = int(num_envs), torch.device(device), prefix
        self.dev = dev = self.device
        self.wp_device = wp.get_device(str(device))
        d0 = mujoco.MjData(m)
        mujoco.mj_forward(m, d0)
        if nconmax is None:
            nconmax = max(64, 4 * m.ngeom)
        if njmax is None:
            njmax = max(256, 6 * nconmax)
        with wp.ScopedDevice(self.wp_device):
            self.wm = mjw.put_model(m)
            if self.implicit:              # the damping per world: actuator_biasprm batched (nworld, nu)
                bp = np.tile(m.actuator_biasprm[None].astype(np.float32), (self.n_envs, 1, 1))
                self.wm.actuator_biasprm = wp.array(bp, dtype=self.wm.actuator_biasprm.dtype)
            self.wd = mjw.put_data(m, d0, nworld=self.n_envs, nconmax=int(nconmax), njmax=int(njmax))
            self._stream = wp.get_stream(self.wp_device) if self.wp_device.is_cuda else None
        self.ts = torch.cuda.ExternalStream(self._stream.cuda_stream) if self._stream is not None else None
        t = lambda a: wp.to_torch(a)  # noqa: E731
        d = self.wd
        self.qpos, self.qvel, self.ctrl = t(d.qpos), t(d.qvel), t(d.ctrl)
        self.qfrc_bias, self.sensordata = t(d.qfrc_bias), t(d.sensordata)
        self.site_xpos, self.xpos = t(d.site_xpos), t(d.xpos)
        self.qacc_warmstart = t(d.qacc_warmstart)
        # indices
        n = c.n
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, prefix + j) for j in c.joints]
        if min(jid) < 0:
            raise ValueError("chain joints missing from the model")
        L = torch.long
        self.jq = torch.tensor([int(m.jnt_qposadr[j]) for j in jid], device=dev, dtype=L)
        self.jv = torch.tensor([int(m.jnt_dofadr[j]) for j in jid], device=dev, dtype=L)
        self.act = torch.tensor(aid, device=dev, dtype=L)
        self.biasprm = t(self.wm.actuator_biasprm) if self.implicit else None    # (nworld, nu, 10)
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.has_root = bool(free)
        if free:
            self.rq7 = int(m.jnt_qposadr[free[0]]) + torch.arange(7, device=dev)
            self.rv6 = int(m.jnt_dofadr[free[0]]) + torch.arange(6, device=dev)
        f32 = torch.float32
        tt = lambda x: torch.as_tensor(np.asarray(x, float), dtype=f32, device=dev)  # noqa: E731
        self.lo, self.hi = tt(c.lo), tt(c.hi)
        ag = np.asarray(c.agent, bool)
        self.agent = torch.as_tensor(ag, device=dev)
        self.agent_idx = torch.as_tensor(np.flatnonzero(ag), device=dev, dtype=L)
        self.kp0 = tt(np.where(ag, c.kp, c.hold_kp if c.hold_kp is not None else c.kp))
        self.kd0 = tt(np.where(ag, c.kd, c.hold_kd if c.hold_kd is not None else c.kd))
        self.hold_q = tt(c.hold_q) if c.hold_q is not None else None
        self.rate = None if c.rate_limit_rad_s is None else tt(c.rate_limit_rad_s)
        self.qd_lim = self.rate if self.rate is not None else torch.full((n,), float("inf"), device=dev)
        self.kp_max = None if c.kp_max is None else tt(c.kp_max)
        self.kd_max = None if c.kd_max is None else tt(c.kd_max)
        self.tau_max = torch.minimum(tt(c.tau_max), tt(m.actuator_ctrlrange[aid, 1]))
        self.env = None if c.envelope is None else tuple(tt(c.envelope[f]) for f in ("X1", "X2", "Y1", "Y2"))
        self.step_max = None if c.torque_rate_nm_s is None else tt(c.torque_rate_nm_s) * c.physics_dt
        self.inertia = None if c.inertia is None else tt(c.inertia)
        self.grav = torch.as_tensor(np.asarray(c.gravity_comp, bool), device=dev)
        self.any_grav = bool(np.any(c.gravity_comp))
        self.sense = None if c.sensing is None else {k: tt(v) for k, v in c.sensing.items()}
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(int(seed))
        self.rest = tt(c.rest_q if c.rest_q is not None else np.zeros(n))
        self.base_z = c.base_z
        self.qpos0 = torch.as_tensor(m.qpos0, dtype=self.qpos.dtype, device=dev)
        self.sub = c.substeps
        self.lat = int(c.latency_physics_steps)
        N = self.n_envs
        z = lambda: torch.zeros(N, n, dtype=f32, device=dev)  # noqa: E731
        self.row, self.qd_row, self.ff_row = z(), z(), z()
        self.kp_row, self.kd_row = self.kp0.repeat(N, 1), self.kd0.repeat(N, 1)
        self.ring = torch.zeros(max(self.lat, 1), N, n, 5, dtype=f32, device=dev)
        self.ring_i = 0
        self.tau = z()
        self.meas_q, self.meas_qd = z(), z()
        self.k = torch.zeros(N, dtype=L, device=dev)
        self.held_until = torch.zeros(N, dtype=L, device=dev)
        self.held_pose = torch.zeros(N, 7, dtype=self.qpos.dtype, device=dev)
        self.saturated = torch.zeros(N, dtype=torch.bool, device=dev)
        self.graph = None
        if graph and self.wp_device.is_cuda and wp.is_mempool_enabled(self.wp_device):
            import gc
            was = gc.isenabled()
            gc.disable()
            try:
                with wp.ScopedDevice(self.wp_device):
                    mjw.step(self.wm, self.wd)          # compile the kernels before the capture
                    with wp.ScopedCapture() as cap:
                        mjw.step(self.wm, self.wd)
                    self.graph = cap.graph
            finally:
                if was:
                    gc.enable()
        self.reset()

    # ------------------------------------------------------------------ helpers
    def _in(self):
        """Run torch on Warp's stream (the two must not race)."""
        if self.ts is None:
            return _Null()
        self.ts.wait_stream(torch.cuda.current_stream(self.dev))
        return torch.cuda.stream(self.ts)

    def _out(self):
        if self.ts is not None:
            torch.cuda.current_stream(self.dev).wait_stream(self.ts)

    def _phys(self):
        with wp.ScopedDevice(self.wp_device):
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                mjw.step(self.wm, self.wd)

    def _full(self, x, fill_from: torch.Tensor):
        """Rows of the commanded joints or of all joints -> all joints (the held ones from fill_from)."""
        x = torch.as_tensor(x, dtype=torch.float32, device=self.dev)
        if x.dim() == 1:
            x = x.expand(self.n_envs, -1)
        if x.shape[-1] == self.c.n:
            return x
        if x.shape[-1] != len(self.agent_idx):
            raise ValueError(f"rows need {self.c.n} (all) or {len(self.agent_idx)} (the commanded) columns")
        out = fill_from.clone()
        out[:, self.agent_idx] = x
        return out

    def _pack(self):
        return torch.stack([self.row, self.qd_row, self.ff_row, self.kp_row, self.kd_row], -1)

    # ------------------------------------------------------------------ the chain
    def limit(self, rows, qd=None, tau=None, kp=None, kd=None):
        """The row limiter (bodies/gpu/chain.py step 1): sets the rows in force for every world."""
        c, ag = self.c, self.agent
        r = self._full(rows, self.row)
        r = torch.where(torch.isfinite(r), r, self.row)
        r1 = torch.minimum(torch.maximum(r, self.lo), self.hi)
        if self.rate is not None:
            st = self.rate * c.control_dt
            r2 = torch.minimum(torch.maximum(r1, self.row - st), self.row + st)
        else:
            r2 = r1
        self.saturated = ((r2 != r) & ag).any(-1)
        self.row = torch.where(ag, r2, self.row)
        if qd is not None and c.velocity_targets:
            v = self._full(qd, torch.zeros_like(self.row))
            self.qd_row = torch.where(ag, torch.maximum(torch.minimum(v, self.qd_lim), -self.qd_lim), 0.0)
        else:
            self.qd_row = torch.zeros_like(self.row)
        if tau is not None and c.feedforward:
            f = self._full(tau, torch.zeros_like(self.row))
            self.ff_row = torch.where(ag, torch.maximum(torch.minimum(f, self.tau_max), -self.tau_max), 0.0)
        else:
            self.ff_row = torch.zeros_like(self.row)
        if c.gains == "capped":
            if kp is not None:
                self.kp_row = torch.where(ag, torch.clamp(self._full(kp, self.kp_row), min=0.0).minimum(self.kp_max),
                                          self.kp_row)
            if kd is not None:
                self.kd_row = torch.where(ag, torch.clamp(self._full(kd, self.kd_row), min=0.0).minimum(self.kd_max),
                                          self.kd_row)

    def _measure(self, q, qd):
        s = self.sense
        if s is None:
            return q, qd
        z = torch.randn((self.n_envs, 2 * self.c.n), generator=self.gen, device=self.dev)
        n = self.c.n
        qm = q + (s["q_std"] + s["q_std_v"] * qd.abs()) * z[:, :n]
        qz = s["quantum"] > 0
        qm = torch.where(qz, torch.round(qm / torch.where(qz, s["quantum"], 1.0)) * s["quantum"], qm)
        qdm = qd + s["qd_std"] * z[:, n:]
        self.meas_q, self.meas_qd = qm, qdm
        return qm, qdm

    def step(self, rows, n: int = 1, qd=None, tau=None, kp=None, kd=None) -> dict:
        """n control steps with the same rows (num_envs, n_joints or the commanded joints); optional velocity
        targets, feed-forward torques and gains (only where the chain allows them). Returns the state."""
        with self._in():
            for _ in range(int(n)):
                self.limit(rows, qd, tau, kp, kd)
                pack = self._pack()
                held = self.k < self.held_until
                any_held = bool(held.any()) if self.has_root else False
                for _ in range(self.sub):
                    if self.lat:
                        cur = self.ring[self.ring_i].clone()
                        self.ring[self.ring_i] = pack
                        self.ring_i = (self.ring_i + 1) % self.lat
                    else:
                        cur = pack
                    q = self.qpos[:, self.jq].float()
                    v = self.qvel[:, self.jv].float()
                    q, v = self._measure(q, v)
                    t = cur[..., 3] * (cur[..., 0] - q) + cur[..., 4] * (cur[..., 1] - v) + cur[..., 2]
                    if self.any_grav:
                        t = t + torch.where(self.grav, self.qfrc_bias[:, self.jv].float(), 0.0)
                    vel = self.qvel[:, self.jv].float()
                    self.tau = motor_output(t, vel, self.tau_max, self.env, self.tau, self.step_max)
                    if self.implicit:      # chain step 5: the damping on the actuator where the stage left it free
                        k = implicit_gain(t, self.tau, vel, cur[..., 4], self.inertia, self.c.physics_dt)
                        self.biasprm[:, self.act, 2] = (-k).to(self.biasprm.dtype)
                        self.ctrl[:, self.act] = (self.tau + k * vel).to(self.ctrl.dtype)
                    else:
                        self.ctrl[:, self.act] = self.tau.to(self.ctrl.dtype)
                    self._phys()
                    if any_held:
                        self.qpos[:, self.rq7] = torch.where(held[:, None], self.held_pose, self.qpos[:, self.rq7])
                        self.qvel[:, self.rv6] = torch.where(held[:, None], torch.zeros_like(self.qvel[:, self.rv6]),
                                                             self.qvel[:, self.rv6])
                self.k = self.k + 1
            st = self.state()
        self._out()
        return st

    def reset(self, env_ids=None, q=None, pos=None, yaw=None, quat=None, hold_root_s: float = 0.0) -> dict:
        """Place worlds env_ids (default all): joints at q ((k, n) or (n,); default the chain's rest pose), the free
        root at pos ((k, 3) or (3,); default x = y = 0 at the chain's stand height) facing yaw (or quat wxyz), at
        rest; the root held hold_s seconds (the referee's hold); the latency queue filled with the new pose."""
        dev = self.dev
        with self._in():
            ids = torch.arange(self.n_envs, device=dev) if env_ids is None else \
                torch.as_tensor(env_ids, device=dev).long().reshape(-1)
            k = len(ids)
            qp = self.qpos0.expand(k, -1).clone()
            qj = (self.rest.expand(k, -1) if q is None
                  else torch.as_tensor(q, dtype=torch.float32, device=dev).expand(k, self.c.n))
            qp[:, self.jq] = qj.to(qp.dtype)
            if self.has_root:
                p = torch.zeros(k, 3, device=dev)
                p[:, 2] = self.base_z if self.base_z is not None else float(self.m.qpos0[int(self.rq7[2])])
                if pos is not None:
                    p = torch.as_tensor(pos, dtype=torch.float32, device=dev).expand(k, 3).clone()
                if quat is not None:
                    qu = torch.as_tensor(quat, dtype=torch.float32, device=dev).expand(k, 4)
                else:
                    qu = yaw_quat(torch.as_tensor(0.0 if yaw is None else yaw, dtype=torch.float32,
                                                  device=dev).expand(k))
                pose = torch.cat([p, qu], -1).to(qp.dtype)
                qp[:, self.rq7] = pose
                self.held_pose[ids] = pose
            self.qpos[ids] = qp
            self.qvel[ids] = 0.0
            self.qacc_warmstart[ids] = 0.0
            self.ctrl[ids] = 0.0
            if self.hold_q is not None:
                qj = torch.where(self.agent, qj, self.hold_q)
            self.row[ids] = qj.float()
            self.qd_row[ids] = 0.0
            self.ff_row[ids] = 0.0
            self.kp_row[ids] = self.kp0
            self.kd_row[ids] = self.kd0
            self.ring[:, ids] = self._pack()[ids]
            self.tau[ids] = 0.0
            self.meas_q[ids] = qj.float()
            self.meas_qd[ids] = 0.0
            self.held_until[ids] = self.k[ids] + int(round(hold_root_s / self.c.control_dt))
            with wp.ScopedDevice(self.wp_device):
                mjw.forward(self.wm, self.wd)
            st = self.state()
        self._out()
        return st

    # ------------------------------------------------------------------ reading the worlds
    def state(self) -> dict:
        out = dict(joint_pos=self.qpos[:, self.jq].float(), joint_vel=self.qvel[:, self.jv].float(), row=self.row,
                   tau=self.tau, step=self.k, saturated=self.saturated, held=self.k < self.held_until)
        if self.sense is not None:
            out.update(measured_pos=self.meas_q, measured_vel=self.meas_qd)
        if self.has_root:
            out.update(root_pos=self.qpos[:, self.rq7[:3]].float(), root_quat=self.qpos[:, self.rq7[3:]].float(),
                       root_lin_vel=self.qvel[:, self.rv6[:3]].float(), root_ang_vel=self.qvel[:, self.rv6[3:]].float())
        return out

    def sensor(self, name: str) -> torch.Tensor:
        i = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SENSOR, self.prefix + name)
        if i < 0:
            raise KeyError(name)
        a, n = int(self.m.sensor_adr[i]), int(self.m.sensor_dim[i])
        return self.sensordata[:, a:a + n]

    def site_pos(self, name: str) -> torch.Tensor:
        i = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, self.prefix + name)
        if i < 0:
            raise KeyError(name)
        return self.site_xpos[:, i]

    def body_pos(self, name: str) -> torch.Tensor:
        i = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, self.prefix + name)
        if i < 0:
            raise KeyError(name)
        return self.xpos[:, i]

    def tilt_deg(self) -> torch.Tensor:
        """The root's tilt from upright (degrees), per world."""
        q = self.qpos[:, self.rq7[3:]].float()
        up = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)
        return torch.rad2deg(torch.arccos(torch.clamp(up, -1.0, 1.0)))

    def info(self) -> dict:
        return {"num_envs": self.n_envs, "device": str(self.dev), "graph": self.graph is not None,
                "mujoco": mujoco.__version__, "mujoco_warp": getattr(mjw, "__version__", "?"),
                "warp": wp.config.version, "torch": torch.__version__, "chain": self.c.summary()}


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def throughput(tw: GpuTwin, seconds: float = 5.0, rows=None) -> dict:
    """Control steps per second x worlds (robot steps / s) and physics steps / s of a twin, holding rows (default:
    the rows in force)."""
    import time
    r = tw.row.clone() if rows is None else rows
    tw.step(r)
    torch.cuda.synchronize(tw.dev) if tw.dev.type == "cuda" else None
    n, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        tw.step(r, n=10)
        n += 10
    torch.cuda.synchronize(tw.dev) if tw.dev.type == "cuda" else None
    dt = time.time() - t0
    return {"num_envs": tw.n_envs, "control_steps_per_s": n / dt, "robot_steps_per_s": n * tw.n_envs / dt,
            "physics_steps_per_s": n * tw.sub * tw.n_envs / dt, "seconds": round(dt, 2),
            "sim_seconds_per_s": n * tw.c.control_dt * tw.n_envs / dt}


__all__ = ["GpuTwin", "Chain", "load_model", "motor_output", "implicit_gain", "throughput", "yaw_quat", "math"]
