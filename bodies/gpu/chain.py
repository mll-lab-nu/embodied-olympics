"""The execution chain of a match robot as data (numpy only): what happens to a row of joint targets between the seat
and the motors, read out of the robot library's own controller objects, so a batched GPU twin (bodies/gpu/twin.py)
or a CPU copy (CpuChain below) can apply exactly the same chain.

    from bodies.gpu import chain as CH
    c = CH.from_joint_pd(pd, model, joints)          # a vendor model entry's platform PD (bodies/vendor_body.py JointPD)
    c = CH.from_arbiter(arb, groups=("waist", "arms"), delay_control_steps=2)   # a legged rig's arbiter
                                                     # (bodies/control/arbiter.py: plan rows for those groups)
    c.to_json(path); c = CH.Chain.from_json(path)    # the seat's copy (a sport ships <name>_chain.json with its
                                                     # robot-only MJCF; tests compare it with the library's)
    sim = CH.CpuChain(model, c)                      # the same chain on MuJoCo C (float64), one robot: reset / step

The chain, per control step (control_dt; the rows of a seat), for the joints the rows command (`agent`):
  1. row limiter: a non-finite value keeps the previous row's; then the joint ranges; then (rate_limit_rad_s, where
     the body has one) at most rate x control_dt from the previous row (saturated, counted, never refused);
     velocity targets clipped to the rate, feed-forward torques to tau_max, gains to [0, kp_max] / [0, kd_max];
  2. the action latency: the row acts latency_physics_steps physics steps after it was given (a queue);
  3. every physics step the platform's PD: tau = kp (q_t - q) + kd (qd_t - qd) + tau_ff (+ the gravity bias on held
     joints that the body compensates: `gravity_comp`), on the joint state the sensors report when `sensing` is set
     (encoder quantum, Gaussian noise: bodies/sensing.py's model);
  4. the motors (bodies/servo.py Actuators.write): the torque-rate limit where declared, the vendor's torque-speed
     envelope (X1, X2, Y1, Y2: full torque below X1 rad/s, falling to 0 at X2 along the motion, Y2 braking), the
     torque limit -> the actuators;
  5. the PD's damping (`damping`): "implicit" (the bodies' [controller] pd_damping): on every motor left unclipped by
     step 4, and on a clipped one whose torque brakes the joint to a stop within the step (|qd| inertia < h |tau|),
     the actuator carries -kd qd as its velocity bias (ctrl = tau + kd qd, biasprm[2] = -kd) and MuJoCo's
     implicitfast integrator treats it implicitly; the other clipped motors get the clipped torque (bias 0);
     "explicit": the torque, held over the physics step.
Joints the rows do not command are held: their target `hold_q` at `hold_kp` / `hold_kd` (e.g. a walking policy's
stance), through the same motors.

A chain never changes physics: model, contacts and integrator are the MJCF's.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SCHEMA = "eo-gpu-chain/1"
ARRAYS = ("lo", "hi", "kp", "kd", "tau_max", "rate_limit_rad_s", "kp_max", "kd_max", "hold_q", "hold_kp", "hold_kd",
          "torque_rate_nm_s", "rest_q", "inertia")


@dataclass
class Chain:
    body: str                                   # the robot library entry (bodies/<body>)
    revision: str                               # its body.toml revision
    joints: list                                # MJCF joint names (no prefix), the row order
    actuators: list                             # the torque motor of each joint (MJCF actuator names, no prefix)
    control_dt: float                           # one row per control step
    physics_dt: float                           # the PD rate (the model's timestep)
    latency_physics_steps: int                  # the action latency in physics steps (a row acts this much later)
    lo: np.ndarray                              # the joint ranges (the row limiter's)
    hi: np.ndarray
    kp: np.ndarray                              # the platform's gains for the commanded joints
    kd: np.ndarray
    tau_max: np.ndarray                         # the motors' torque limit
    envelope: dict | None = None                # {"X1", "X2", "Y1", "Y2"} per joint (inf = no curve), or None
    agent: list = field(default_factory=list)   # True: the rows command this joint; False: held (hold_*)
    rate_limit_rad_s: np.ndarray | None = None  # row-to-row speed limit (saturation), None = none
    gains: str = "fixed"                        # "fixed" (the platform's) or "capped" (rows may carry kp / kd, clipped
                                                # only at kp_max / kd_max: the simulator's stability bound, #417 4′)
    kp_max: np.ndarray | None = None
    kd_max: np.ndarray | None = None
    feedforward: bool = False                   # rows may carry feed-forward torques
    velocity_targets: bool = False              # rows may carry velocity targets
    gravity_comp: list = field(default_factory=list)   # True: the gravity / Coriolis bias is added (held groups)
    hold_q: np.ndarray | None = None            # held joints' targets, gains (ignored where agent is True)
    hold_kp: np.ndarray | None = None
    hold_kd: np.ndarray | None = None
    torque_rate_nm_s: np.ndarray | None = None  # Actuators' torque-rate limit where declared, else None
    sensing: dict | None = None                 # {"quantum", "q_std", "q_std_v", "qd_std"} per joint, or None
    rest_q: np.ndarray | None = None            # the entry's rest pose (a reset's default)
    base_z: float | None = None                 # the stand height of the free root at the rest pose
    damping: str = "explicit"                   # the PD's damping: "implicit" (step 5) or "explicit"
    inertia: np.ndarray | None = None           # the joints' lowest effective inertia (kg m^2; step 5's braking test)
    source: str = ""                            # where the numbers came from (the library objects)
    prefix: str = ""                            # the robot's name prefix in the model the chain was read from

    def __post_init__(self):
        n = len(self.joints)
        for k in ARRAYS:
            v = getattr(self, k)
            if v is not None:
                v = np.asarray(v, float).reshape(-1)
                if len(v) != n:
                    raise ValueError(f"chain {k}: {len(v)} values for {n} joints")
                setattr(self, k, v)
        if self.envelope is not None:
            self.envelope = {f: np.asarray(self.envelope[f], float).reshape(n) for f in ("X1", "X2", "Y1", "Y2")}
        if self.sensing is not None:
            self.sensing = {f: np.asarray(self.sensing[f], float).reshape(n) for f in ("quantum", "q_std", "q_std_v",
                                                                                       "qd_std")}
        self.agent = [bool(x) for x in (self.agent or [True] * n)]
        self.gravity_comp = [bool(x) for x in (self.gravity_comp or [False] * n)]
        if self.damping not in ("explicit", "implicit"):
            raise ValueError('damping must be "explicit" or "implicit"')
        if self.gains not in ("fixed", "capped"):
            raise ValueError('gains must be "fixed" or "capped"')
        if self.gains == "capped" and (self.kp_max is None or self.kd_max is None):
            raise ValueError("capped gains need kp_max and kd_max")
        if not all(self.agent) and (self.hold_q is None or self.hold_kp is None or self.hold_kd is None):
            raise ValueError("held joints need hold_q, hold_kp, hold_kd")
        if self.substeps * self.physics_dt - self.control_dt > 1e-9:
            raise ValueError("control_dt must be a whole number of physics steps")

    # ------------------------------------------------------------------ derived
    @property
    def n(self) -> int:
        return len(self.joints)

    @property
    def substeps(self) -> int:
        return int(round(self.control_dt / self.physics_dt))

    @property
    def agent_index(self) -> np.ndarray:
        return np.flatnonzero(self.agent)

    def latency_s(self) -> float:
        return self.latency_physics_steps * self.physics_dt

    def summary(self) -> dict:
        """The chain's headline numbers (for a seat's /spec, a report)."""
        return {"body": self.body, "revision": self.revision, "joints": self.n, "agent_joints": int(sum(self.agent)),
                "control_dt_s": self.control_dt, "physics_dt_s": self.physics_dt, "latency_s": round(self.latency_s(), 6),
                "rate_limit": self.rate_limit_rad_s is not None, "gains": self.gains, "feedforward": self.feedforward,
                "velocity_targets": self.velocity_targets, "envelope": self.envelope is not None,
                "torque_rate_limit": self.torque_rate_nm_s is not None, "sensing": self.sensing is not None,
                "gravity_comp_joints": int(sum(self.gravity_comp)), "damping": self.damping, "source": self.source}

    # ------------------------------------------------------------------ JSON (the seat's copy)
    def to_dict(self) -> dict:
        out = {"schema": SCHEMA}
        for k, v in asdict(self).items():
            if isinstance(v, np.ndarray):
                v = [_num(x) for x in v]
            elif isinstance(v, dict):
                v = {a: [_num(x) for x in np.asarray(b).reshape(-1)] for a, b in v.items()}
            out[k] = v
        return out

    def to_json(self, path=None) -> str:
        s = json.dumps(self.to_dict(), indent=1) + "\n"
        if path is not None:
            Path(path).write_text(s)
        return s

    @classmethod
    def from_dict(cls, d: dict) -> "Chain":
        if d.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} chain: {d.get('schema')!r}")
        kw = {k: v for k, v in d.items() if k != "schema"}
        for k in ARRAYS:
            if kw.get(k) is not None:
                kw[k] = np.array([_unnum(x) for x in kw[k]], float)
        for k in ("envelope", "sensing"):
            if kw.get(k) is not None:
                kw[k] = {a: np.array([_unnum(x) for x in b], float) for a, b in kw[k].items()}
        return cls(**kw)

    @classmethod
    def from_json(cls, path_or_text) -> "Chain":
        p = Path(str(path_or_text))
        text = p.read_text() if len(str(path_or_text)) < 4096 and p.is_file() else str(path_or_text)
        return cls.from_dict(json.loads(text))

    def same_as(self, other: "Chain", rtol: float = 1e-12) -> list[str]:
        """The fields where two chains differ ([] = the same chain): a sport's shipped JSON against the library."""
        a, b, out = self.to_dict(), other.to_dict(), []
        for k in sorted(set(a) | set(b)):
            if k == "source":
                continue
            x, y = a.get(k), b.get(k)
            if isinstance(x, list) and isinstance(y, list) and x and isinstance(x[0], (int, float, str)):
                if len(x) != len(y) or any(_differ(u, v, rtol) for u, v in zip(x, y)):
                    out.append(k)
            elif isinstance(x, dict) and isinstance(y, dict):
                if set(x) != set(y) or any(len(x[f]) != len(y[f]) or any(_differ(u, v, rtol) for u, v in zip(x[f], y[f]))
                                           for f in x):
                    out.append(k)
            elif x != y and not (isinstance(x, float) and isinstance(y, float) and not _differ(x, y, rtol)):
                out.append(k)
        return out


def _num(x):
    x = float(x)
    return x if math.isfinite(x) else ("inf" if x > 0 else "-inf" if x < 0 else "nan")


def _unnum(x):
    return float(x) if not isinstance(x, str) else float(x)


def _differ(u, v, rtol):
    if isinstance(u, str) or isinstance(v, str):
        return str(u) != str(v)
    u, v = float(u), float(v)
    if math.isinf(u) or math.isinf(v):
        return u != v
    return abs(u - v) > rtol * max(1.0, abs(u), abs(v))


# ------------------------------------------------------------------------------------------------ builders
def _joint_arrays(model, prefix, joints):
    import mujoco
    jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + j) for j in joints]
    if min(jid) < 0:
        raise ValueError(f"joints not in the model: {[j for j, i in zip(joints, jid) if i < 0]}")
    return np.array(jid), model.jnt_range[jid, 0].copy(), model.jnt_range[jid, 1].copy()


def _envelope(act):
    env = getattr(act, "env", None)
    if env is None:
        return None
    return {f: np.asarray(e, float).copy() for f, e in zip(("X1", "X2", "Y1", "Y2"), env)}


def _sensing(sense):
    """A bodies/sensing.py JointSensing's numbers (None when off)."""
    if sense is None:
        return None
    return {"quantum": np.asarray(sense.quantum, float).copy(), "q_std": np.asarray(sense.q_std, float).copy(),
            "q_std_v": np.asarray(sense.q_std_v, float).copy(), "qd_std": np.asarray(sense.qd_std, float).copy()}


def _damping(act) -> dict:
    """The output stage's PD damping (bodies/servo.py Actuators: implicit or explicit) and its inertia."""
    imp = bool(getattr(act, "implicit", False))
    inertia = getattr(act, "inertia", None)
    return {"damping": "implicit" if imp else "explicit",
            "inertia": None if inertia is None else np.asarray(inertia, float).copy()}


def _torque_rate(act):
    sm = getattr(act, "step_max", None)
    return None if sm is None else np.asarray(sm, float) / float(act.dt)


def from_joint_pd(pd, model, joints, body=None, prefix: str = "", control_dt: float | None = None,
                  rate_limit_rad_s=None) -> Chain:
    """The chain of a vendor model entry's platform PD (bodies/vendor_body.py JointPD; any revision: the gains'
    stability bound (bodies/gainbound.py), feed-forward and sensing of the body-realism layer B are read where the
    object has them). The row limiter is the joint ranges (rate_limit_rad_s: a sport's own row-to-row limit, default
    none). body: the VendorBody (rest pose, names, rates)."""
    jid, lo, hi = _joint_arrays(model, prefix, joints)
    act = pd.act
    gains = getattr(pd, "gains", "fixed")
    dt = float(act.dt)
    cdt = float(control_dt if control_dt is not None else getattr(body, "policy_dt", 0.02))
    rest = None
    base_z = None
    if body is not None:
        R = body.decl.get("rest") or {}
        rest = np.array([float((R.get("joints") or {}).get(j, 0.0)) for j in joints])
        base_z = float(R["base_z_m"]) if "base_z_m" in R else None
    return Chain(
        body=getattr(body, "name", "") or "", revision=getattr(body, "revision", "") or "",
        joints=list(joints), actuators=[f"m_{j}" for j in joints], control_dt=cdt, physics_dt=dt,
        latency_physics_steps=int(pd.delay), lo=lo, hi=hi, kp=np.asarray(pd.kp, float), kd=np.asarray(pd.kd, float),
        tau_max=np.asarray(act.tau_max, float), envelope=_envelope(act), rate_limit_rad_s=rate_limit_rad_s, prefix=prefix,
        gains=gains, kp_max=getattr(pd, "kp_max", None) if gains == "capped" else None,
        kd_max=getattr(pd, "kd_max", None) if gains == "capped" else None,
        feedforward=bool(getattr(pd, "feedforward", False)), velocity_targets=True,
        torque_rate_nm_s=_torque_rate(act), sensing=_sensing(getattr(pd, "sense", None)), rest_q=rest, base_z=base_z,
        **_damping(act),
        source="bodies/vendor_body.py JointPD (gains from the armature, the action latency queue) + bodies/servo.py "
               "Actuators (torque-speed envelope, torque limit, the PD's damping)")


def from_arbiter(arb, groups=("legs", "waist", "arms"), delay_control_steps: int = 0, hold_legs=None,
                 base_z: float | None = None) -> Chain:
    """The chain of a legged rig's joint-group arbiter (bodies/control/arbiter.py Arbiter or opencontrol.py OpenArbiter)
    for plan rows of `groups`: rows held over the control step (zero-order hold), saturated at the joint ranges and
    speed limits (the arbiter refuses what the twin saturates and counts), the plan's gains (the walker's for the legs,
    the body's default for waist and arms, [lowlevel.default]; agent gains up to the simulator's stability bound (kp_max / kd_max,
    bodies/gainbound.py; no sourced caps) and feed-forward torques where the arbiter takes them: the plain arbiter's
    plan always, open control as the sport set it), the motors through bodies/servo.py Actuators. Groups not in `groups`
    are held: the legs at the walking policy's stance and gains (hold_legs: other leg targets), waist and arms at their
    current target with the servo gains and gravity compensation (the arbiter's "hold"). delay_control_steps: the
    sport's action latency (D) in control steps."""
    m = arb.m
    G = arb.GROUPS
    n = arb.n
    agent = np.zeros(n, bool)
    for g in groups:
        agent[G[g]] = True
    open_kp = getattr(arb, "open_kp", None)
    nl = len(G["legs"])                   # a plan without gains: the walker's on the legs, [lowlevel.default] above
    plan_kp = np.r_[arb.walk_kp, arb.default_kp[nl:]] if open_kp is None else open_kp
    plan_kd = np.r_[arb.walk_kd, arb.default_kd[nl:]] if open_kp is None else arb.open_kd
    hold_q = arb.rest.copy()
    if hold_legs is not None:
        hold_q[G["legs"]] = np.asarray(hold_legs, float)
    hold_kp = np.r_[arb.walk_kp, arb.servo_kp[len(G["legs"]):]]
    hold_kd = np.r_[arb.walk_kd, arb.servo_kd[len(G["legs"]):]]
    grav = np.zeros(n, bool)
    grav[len(G["legs"]):] = ~agent[len(G["legs"]):]          # held waist / arms: servo + gravity compensation
    gains = getattr(arb, "gains_mode", "capped")    # the plain arbiter's plan takes gains up to the stability bound and TAU;
    ff = bool(getattr(arb, "feedforward", True))   # open control only where the sport enables them
    pre = arb.rig.prefix
    joints = list(arb.JOINTS)
    acts = []
    import mujoco
    for a in arb.aid:
        acts.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, int(a))[len(pre):])
    sub = int(arb.substeps)
    return Chain(
        body=arb.rig.B.name, revision=str(arb.rig.B.decl["body"].get("revision", "")), joints=joints, actuators=acts,
        control_dt=float(arb.dt), physics_dt=float(arb.dt) / sub, latency_physics_steps=int(delay_control_steps) * sub,
        lo=arb.lo, hi=arb.hi, kp=plan_kp, kd=plan_kd, tau_max=np.asarray(arb.act.tau_max, float),
        envelope=_envelope(arb.act), agent=list(agent), rate_limit_rad_s=np.asarray(arb.speed, float), gains=gains,
        kp_max=arb.kp_max if gains == "capped" else None, kd_max=arb.kd_max if gains == "capped" else None,
        feedforward=ff, velocity_targets=True, gravity_comp=list(grav),
        hold_q=hold_q, hold_kp=hold_kp, hold_kd=hold_kd, torque_rate_nm_s=_torque_rate(arb.act),
        sensing=_sensing(getattr(arb, "sense", None)), rest_q=arb.rest.copy(), base_z=base_z, prefix=pre,
        **_damping(arb.act),
        source="bodies/control/arbiter.py (plan rows, zero-order hold, the plan / hold gains, hold with gravity "
               "compensation) + bodies/servo.py Actuators (torque-speed envelope, URDF effort, the PD's damping)")


# ------------------------------------------------------------------------------------------------ the CPU copy
class CpuChain:
    """The chain on MuJoCo C (float64) for one robot of a model: the reference the GPU twin is held to in unit
    tests, and a CPU fallback with the twin's interface (reset / step / state, one robot).

    The motors go through bodies/servo.py Actuators (the library's only writer of a robot's motors)."""

    def __init__(self, model, chain: Chain, prefix: str | None = None, seed: int = 0):
        import mujoco
        from .. import servo as SV
        prefix = chain.prefix if prefix is None else prefix
        self.mj, self.m, self.c, self.pre = mujoco, model, chain, prefix
        self.d = mujoco.MjData(model)
        jid, _, _ = _joint_arrays(model, prefix, chain.joints)
        self.qadr = np.array([model.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([model.jnt_dofadr[j] for j in jid])
        self.aid = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + a) for a in chain.actuators])
        if abs(float(model.opt.timestep) - chain.physics_dt) > 1e-12:
            raise ValueError(f"the model's timestep {model.opt.timestep} is not the chain's physics_dt {chain.physics_dt}")
        env = None if chain.envelope is None else tuple(chain.envelope[f] for f in ("X1", "X2", "Y1", "Y2"))
        dtau = chain.torque_rate_nm_s
        self.act = SV.Actuators(model, self.aid, self.vadr, chain.tau_max, chain.physics_dt, dtau=dtau, envelope=env,
                                implicit=chain.damping == "implicit", inertia=chain.inertia)
        root = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.rq = int(model.jnt_qposadr[root[0]]) if root else None
        self.rv = int(model.jnt_dofadr[root[0]]) if root else None
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, q=None, root_pose=None, hold_root_s: float = 0.0, lift: float = 0.0):
        m, d, c = self.m, self.d, self.c
        self.mj.mj_resetData(m, d)
        q = np.asarray(c.rest_q if q is None else q, float)
        d.qpos[self.qadr] = q
        if self.rq is not None:
            if root_pose is not None:
                d.qpos[self.rq:self.rq + 7] = root_pose
            elif c.base_z is not None:
                d.qpos[self.rq + 2] = c.base_z + lift
        self.row = np.where(c.agent, q, c.hold_q if c.hold_q is not None else q)
        self.qd_row = np.zeros(c.n)
        self.ff_row = np.zeros(c.n)
        self.kp_row, self.kd_row = self._base_gains()
        self.queue = [self._pack() for _ in range(c.latency_physics_steps)]
        self.act.reset()
        self.k = 0
        self.held_steps = int(round(hold_root_s / c.control_dt))
        self.held_pose = None if self.rq is None else d.qpos[self.rq:self.rq + 7].copy()
        self.last_meas = None
        self.saturations = 0
        self.mj.mj_forward(m, d)
        return self.state()

    def _base_gains(self):
        c = self.c
        ag = np.asarray(c.agent)
        kp = np.where(ag, c.kp, c.hold_kp if c.hold_kp is not None else c.kp)
        kd = np.where(ag, c.kd, c.hold_kd if c.hold_kd is not None else c.kd)
        return kp, kd

    def _pack(self):
        return (self.row.copy(), self.qd_row.copy(), self.ff_row.copy(), self.kp_row.copy(), self.kd_row.copy())

    def limit(self, row, qd=None, tau=None, kp=None, kd=None):
        """The row limiter (module docstring, step 1) for the commanded joints; returns the full rows."""
        c = self.c
        ag = np.asarray(c.agent)
        r = np.asarray(row, float)
        if r.shape[0] != c.n:
            full = self.row.copy()
            full[ag] = r
            r = full
        r = np.where(np.isfinite(r), r, self.row)
        r1 = np.clip(r, c.lo, c.hi)
        if c.rate_limit_rad_s is not None:
            step = c.rate_limit_rad_s * c.control_dt
            r2 = np.clip(r1, self.row - step, self.row + step)
        else:
            r2 = r1
        self.saturations += int(np.any((r2 != r)[ag]))
        new = np.where(ag, r2, self.row)
        qdr = np.zeros(c.n)
        if qd is not None and c.velocity_targets:
            lim = c.rate_limit_rad_s if c.rate_limit_rad_s is not None else np.full(c.n, np.inf)
            qdr = np.where(ag, np.clip(_full(qd, c, 0.0), -lim, lim), 0.0)
        ffr = np.zeros(c.n)
        if tau is not None and c.feedforward:
            ffr = np.where(ag, np.clip(_full(tau, c, 0.0), -c.tau_max, c.tau_max), 0.0)
        kpr, kdr = self._base_gains()
        if c.gains == "capped":
            if kp is not None:
                kpr = np.where(ag, np.clip(_full(kp, c, 0.0), 0.0, c.kp_max), kpr)
            if kd is not None:
                kdr = np.where(ag, np.clip(_full(kd, c, 0.0), 0.0, c.kd_max), kdr)
        return new, qdr, ffr, kpr, kdr

    def measure(self, q, qd):
        s = self.c.sensing
        if s is None:
            return q, qd
        z = self.rng.standard_normal(2 * self.c.n)
        qm = q + (s["q_std"] + s["q_std_v"] * np.abs(qd)) * z[:self.c.n]
        qz = s["quantum"] > 0
        qm = np.where(qz, np.round(qm / np.where(qz, s["quantum"], 1.0)) * s["quantum"], qm)
        qdm = qd + s["qd_std"] * z[self.c.n:]
        self.last_meas = (qm, qdm)
        return qm, qdm

    def step(self, row, n: int = 1, qd=None, tau=None, kp=None, kd=None):
        m, d, c = self.m, self.d, self.c
        grav = np.asarray(c.gravity_comp)
        for _ in range(int(n)):
            self.row, self.qd_row, self.ff_row, self.kp_row, self.kd_row = self.limit(row, qd, tau, kp, kd)
            for _ in range(c.substeps):
                self.queue.append(self._pack())
                tq, tqd, tff, tkp, tkd = self.queue.pop(0)
                q, v = self.measure(d.qpos[self.qadr].copy(), d.qvel[self.vadr].copy())
                t = tkp * (tq - q) + tkd * (tqd - v) + tff
                if grav.any():
                    t = t + np.where(grav, d.qfrc_bias[self.vadr], 0.0)
                self.act.write(d, t, tkd)
                self.mj.mj_step(m, d)
                if self.held_pose is not None and self.k < self.held_steps:
                    d.qpos[self.rq:self.rq + 7] = self.held_pose
                    d.qvel[self.rv:self.rv + 6] = 0.0
            self.k += 1
        return self.state()

    def state(self) -> dict:
        d = self.d
        out = {"joint_pos": d.qpos[self.qadr].copy(), "joint_vel": d.qvel[self.vadr].copy(), "row": self.row.copy(),
               "tau": self.act.tau.copy(), "step": self.k}
        if self.rq is not None:
            out["root_pos"] = d.qpos[self.rq:self.rq + 3].copy()
            out["root_quat"] = d.qpos[self.rq + 3:self.rq + 7].copy()
        return out


def _full(x, c: Chain, fill: float) -> np.ndarray:
    a = np.asarray(x, float).reshape(-1)
    if len(a) == c.n:
        return a
    out = np.full(c.n, fill)
    out[c.agent_index] = a
    return out
