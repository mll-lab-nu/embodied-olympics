"""The players' control: the robot library's Unitree G1s (robots.py), each driven only through its joint-group arbiter
(bodies/control/arbiter.py: a walking policy walks the legs, robots.WALKER = FALCON on the plain arbiter's legs, the
scripted team's the platform's runner put in the same rig slot; a low-level player's robot has none: OwnLegs, set_control; every motor torque goes through the
library's servo, bodies/servo.py). The G1 part of the world (world.py owns one Players); as
field hockey's g1team.py but for the implements (here the bat and the gloves) and the rows (the whole upper body).

A player follows its low-level commands: walk, plan, release (to its arbiter as they are) and walk_plan
(walkplan.py: walking by the walking policy towards a goal or at a command, and a plan of the waist and arms; this
file runs it each control step); under open robot control (set_control: a low-level player's robot) its arbiter is the
library's OpenArbiter (bodies/control/opencontrol.py: the player's gains within body.toml [lowlevel] caps and
feed-forward torques, gains="capped", feedforward=True; the walker an optional service) and it also takes joints
(OpenArbiter.command, passed unchanged). The high level and the scripted
team lower each intent to one walk_plan (Players.lower: the rows joined from where the targets are, their speeds and the upper body's gravity and velocity
torques with the implement fed forward). Placing a robot stands it in its role's stance (robots.STANDS: the batter,
the pitcher, the catcher; their legs held there, stance_hold) or in its walking policy's own (the others: the walker
stands it), its upper body at its role's ready pose, and clears its plans. A parked robot (park: an
offence slot not in the game now) stands frozen under the ground off the field: no arbiter, no walking policy, no motor
torque, its joints and free joint held where they were put (freeze, after every physics step; no contacts: world.py).
"""
from __future__ import annotations

import copy
import math
import weakref

import mujoco
import numpy as np
from bodies import selfcollision as SC
from bodies.control.arbiter import Arbiter as LibArbiter
from bodies.control.opencontrol import OpenArbiter as LibOpenArbiter
from bodies.unitree_g1 import body as G1B
from bodies.unitree_g1.body import STAND_Z, quat_z

import avoid
import robots as R
import simplify
from waiting import Waiting
from walkplan import WalkPlan
from bodies import servo as SV


def _actuators_setstate(self, state):
    """#514's bodies/servo.py Actuators.__setstate__ (fix/servo-implicit-copy) for a library without it: a copied
    world (World.copy, the catch planner's copy, the tests' deepcopy) or an unpickled one rebuilds its damping view on
    its own model's actuator_biasprm. A copied view is an array of its own: the damping it writes never reaches the
    model, and the robots' power runs over the cap at the first step. The library's own is kept once #514 is on main."""
    self.__dict__.update(state)
    if self.implicit:
        self._bias = (self.m.actuator_biasprm.reshape(-1), self.aid * self.m.actuator_biasprm.shape[1] + 2)


if "__setstate__" not in SV.Actuators.__dict__:
    SV.Actuators.__setstate__ = _actuators_setstate

WAIST, ARMS, UPPER = slice(12, 15), slice(15, 29), slice(12, 29)    # the arbiter's joint order
UPPER_KP = [500.0] * 3 + [400.0] * 14              # the high level's waist and arm gains: the arbiter's caps
UPPER_KD = [15.0] * 3 + [10.0] * 14
LEGS_KP, LEGS_KD = [1000.0] * 12, [20.0] * 12        # legs held where they are (a throw's stance): the arbiter's caps
JOIN = 0.8                                           # rows joining a plan to the targets: this share of the speed limit
HANDOFF_TILT = 0.30                                  # rad: a platform team's robot (held_plain) gives its legs to its
HANDOFF_OMEGA = 1.0                                  # walker (the open-control arbiter's walk: at once, no blend and no
HANDOFF_STEPS = max(1, int(round(0.03 / simplify.CTRL_S)))   # gate, as a player's) once its pelvis tilts less than
HANDOFF_TIMEOUT = int(round(1.0 / simplify.CTRL_S))  # this and turns slower (rad/s) for 30 ms running, or
                                                     # this many steps after it asked (the runner v2's own standing:
                                                     # tilt p95 0.27 rad, turn p99 0.79 rad/s; screen/handoff.py)
ARBITER_STATE = ("owner", "plans", "q_a", "q_b", "qd_des", "ff", "wrist_ff", "kp", "kd", "bias_mask", "cmd", "cmd_req",
                 "kicker", "k_walk", "step_i", "ho", "settle", "last_plan_step")    # what an arbiter carries on
POLICY_STATE = {"Falcon": ("action", "history", "heading", "targets"),
                "Runner": ("action", "hist", "targets", "height")}   # and the walking policy's (by its class; v2 the height)
KINEMATICS = {"body": ("xpos", "xquat", "xmat", "xipos", "ximat", "subtree_com", "cinert", "cvel"),
              "geom": ("geom_xpos", "geom_xmat"), "site": ("site_xpos", "site_xmat"),
              "dof": ("cdof", "cdof_dot", "qfrc_bias")}   # the last step's poses and bias: what the navigator, the
                                                          # arbiter, the walker and the world read before the next step


def yaw_of(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rounded(Q, now, arb) -> np.ndarray:
    """Rows of joint targets (the arbiter's waist and arms) to 0.1 mrad as a command sends them, kept within the
    joints' ranges and one step's move of the speed limits from `now` and row to row."""
    S = slice(12, 29)
    lim = np.floor(arb.speed[S] * arb.dt * 1e4) / 1e4 - 1e-4
    lo, hi = np.ceil(arb.lo[S] * 1e4) / 1e4, np.floor(arb.hi[S] * 1e4) / 1e4
    out, prev = np.empty_like(Q), now
    for r, q in enumerate(Q):
        prev = out[r] = np.clip(np.round(prev + np.clip(q - prev, -lim, lim), 4), lo, hi)
    return out


def lead_in(arb, now, rows, seconds: float | None = None) -> tuple[np.ndarray, int]:
    """Rows starting exactly where the targets are (`now`, so Players.lower adds none) and joining `rows` from there
    (Players._joined, as fast as JOIN allows; or a minimum-jerk move over `seconds`, which a held ball survives): all
    the rows and how many come before `rows`."""
    rows, now = np.asarray(rows, float), np.asarray(now, float)
    if seconds is None:
        Q = np.vstack([now, Players._joined(arb, now, rows)])
    else:
        n = max(1, int(round(seconds / arb.dt)))
        s = np.arange(1, n + 1) / n
        s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        Q = np.vstack([now, now + (rows[0] - now) * s[:, None], rows[1:]])
    return Q, len(Q) - len(rows)


def motion_end(team, i) -> tuple[int, np.ndarray] | None:
    """The control step robot i's planned upper-body motion under way (a swing's, a pitch's, a throw's, a reach's)
    ends and its 17 waist and arm targets then, or None."""
    arb = team.arbs[i]
    plans = {g: arb.plans.get(g) for g in ("waist", "arms") if arb.owner[g] == "plan"}
    left = max((len(P["Q"]) - P["i"] for P in plans.values() if P is not None), default=0)
    if left <= 0:
        return None
    q = arb.target()[12:29].copy()
    for g, P in plans.items():
        if P is not None:
            q[np.asarray(arb.GROUPS[g]) - 12] = P["Q"][-1]
    return team.k + left, q


class Gravity:
    """The gravity and velocity torques of a player's waist and arms with its implement (the batter's bat) on the
    planner's model (robots.arm_model_xml: the pelvis upright and fixed), for a walk plan's rows and their speeds: what
    the robot's own arm controller feeds forward."""

    def __init__(self, role: int):
        self.m = mujoco.MjModel.from_xml_string(R.arm_model_xml(role))
        self.d = mujoco.MjData(self.m)
        names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(self.m.njnt)]
        cols = R.JOINTS[UPPER]
        self.qa = np.array([self.m.jnt_qposadr[names.index(n)] for n in cols])
        self.da = np.array([self.m.jnt_dofadr[names.index(n)] for n in cols])

    def __call__(self, Q, QD=None) -> np.ndarray:
        out = np.empty_like(Q)
        for r, q in enumerate(Q):
            self.d.qpos[self.qa] = q
            self.d.qvel[self.da] = 0.0 if QD is None else QD[r]
            mujoco.mj_forward(self.m, self.d)
            out[r] = self.d.qfrc_bias[self.da]
        return out


# ------------------------------------------------------------------ the batched drive (bit for bit)
# Every physics step Players.drive runs each robot's self-collision monitors (bodies/selfcollision.py Monitor.update)
# and its arbiter's PD and output stage (bodies/control/arbiter.py Arbiter.apply -> bodies/servo.py Actuators.write,
# the joint sensors bodies/sensing.py JointSensing.measure). Called robot by robot their small numpy calls cost about
# 6 of a 10 ms control step with nine G1s at x1. Here the contacts' pair keys are found once for every monitor, and the
# PD and the stage run once on the rows of all the robots: the same elementwise operations on the same numbers, so the
# same bits (checked: the per-step state hashes of a duel and a single match against the per-robot code). The library
# files stay untouched (they are the seats' toolkit, sha256-pinned); the batch runs only while the three functions are
# the code it reproduces (BATCHED: their source's sha256), else each robot's own apply.
BATCHED = "38cbb6ac59583e7a"


def _source_hash() -> str | None:
    import hashlib
    import inspect
    try:
        from bodies import sensing as SN
        fns = (Arbiter.apply, SV.Actuators.write, SV.Actuators.limit, SN.JointSensing.measure)
        return hashlib.sha256("".join(inspect.getsource(f) for f in fns).encode()).hexdigest()[:16]
    except (ImportError, OSError, TypeError):
        return None


_BATCH_OK: list = []                                  # [bool], decided once per process
_CONSTS: dict = {}                                    # stacked constants of a batch, by the identities they came from


def _consts(objs, build):
    """build() once per tuple of objects (by identity): the stacked constants of a batch (joint addresses, limits,
    sensor parameters), never changed in place. The entry goes when any of its objects is freed (weakref.finalize),
    so an id is never reused under it and a copied world's robots are not kept alive by it (they were: about 80 MB
    per World.copy() that stepped); an object with no weak reference is kept alive instead, as before."""
    key = tuple(map(id, objs))
    hit = _CONSTS.get(key)
    if hit is None:
        if len(_CONSTS) > 256:
            _CONSTS.clear()
        keep = []
        for o in objs:
            if o is None:
                continue
            try:
                weakref.finalize(o, _CONSTS.pop, key, None)
            except TypeError:
                keep.append(o)
        hit = _CONSTS[key] = (keep, build())
    return hit[1]


def update_monitors(mons, d):
    """Monitor.update(d) of every monitor, bit for bit: a monitor none of whose pairs is among this step's contacts
    and with no contact event open only counts the step (what its update does then); the others run their own."""
    keys, own = _consts(mons, lambda: _key_table(mons))
    n = d.ncon
    hit = set()
    if keys is None:                                  # monitors sharing a pair or a model: each its own update
        hit = set(range(len(mons)))
    elif n and keys.size:
        g = d.contact.geom[:n]
        k = np.minimum(g[:, 0], g[:, 1]).astype(np.int64) * mons[0].m.ngeom + np.maximum(g[:, 0], g[:, 1])
        pos = np.minimum(np.searchsorted(keys, k), keys.size - 1)
        hit = set(own[pos[keys[pos] == k]].tolist())
    for j, m in enumerate(mons):
        if j in hit or m.open:
            m.update(d)
        else:
            m.t += 1


def _key_table(mons):
    """Every monitor's pair keys (Monitor.keys: min geom * ngeom + max geom), sorted, and whose they are; (None, None)
    when two monitors share a key or are of different models."""
    if not mons:
        return np.zeros(0, np.int64), np.zeros(0, int)
    keys = np.concatenate([m.keys for m in mons])
    own = np.concatenate([np.full(m.keys.size, j) for j, m in enumerate(mons)])
    if len({id(m.m) for m in mons}) > 1 or np.unique(keys).size != keys.size:
        return None, None
    o = np.argsort(keys, kind="stable")
    return keys[o], own[o]


def apply_all(arbs, d, j):
    """arb.apply(d, j) of every arbiter, bit for bit; the ones of the batch's kind (the plain apply, the implicit
    stage with the envelope, no rate limit, thermal model or power cap) in batches of one size, substeps and sensing,
    the others alone. Each robot's motors and sensor stream are its own: the order across robots does not matter."""
    apply_plan(plan_apply(arbs), d, j)


def plan_apply(arbs) -> tuple:
    """apply_all's work for a control step: the arbiters applied alone, and each batch's stacked inputs (_batch: what
    the arbiters hold for the step; built again whenever a command may have changed them: Players.drive)."""
    if not _BATCH_OK:
        _BATCH_OK.append(_source_hash() == BATCHED)
    alone, groups = [], {}
    for a in arbs:
        act = a.act
        act.env = a._env if a.use_envelope else None
        if (_BATCH_OK[0] and type(a).apply is Arbiter.apply and act.implicit and act.env is not None
                and act.inertia is not None and act.step_max is None and act.thermal is None and act.power is None):
            groups.setdefault((a.n, a.substeps, a.sense is None), []).append(a)
        else:
            alone.append(a)
    alone += [b[0] for b in groups.values() if len(b) == 1]
    return alone, [_batch(b) for b in groups.values() if len(b) > 1]


def apply_plan(plan, d, j):
    """One physics step's apply of plan_apply's work (j: the substep)."""
    alone, batches = plan
    for a in alone:
        a.apply(d, j)
    for B in batches:
        _apply_batch(B, d, j)


def _batch(arbs) -> dict:
    """A batch's constants (_consts) and its arbiters' targets, gains and feed-forward torques for the step, stacked."""
    acts = [a.act for a in arbs]
    for a in acts:
        if a._nt[0] is not a.tau_max:
            a._nt = (a.tau_max, -a.tau_max)

    def build():
        curves = [a._curve() for a in acts]
        out = {"qadr": np.stack([a.qadr for a in arbs]), "vadr": np.stack([a.vadr for a in arbs]),
               "tm": np.stack([a.tau_max for a in acts]), "nt": np.stack([a._nt[1] for a in acts]),
               "inertia": np.stack([a.inertia for a in acts]), "dt": np.array([[a.dt] for a in acts]),
               "bias": np.concatenate([a._bias[1] for a in acts]), "aid": np.concatenate([a.aid for a in acts])}
        out.update(zip(("X1", "X1s", "D", "Y1", "Y2m"), (np.stack([c[i] for c in curves]) for i in range(5))))
        if arbs[0].sense is not None:
            out.update({f: np.stack([getattr(a.sense, f) for a in arbs]) for f in ("quantum", "q_std", "q_std_v",
                                                                                   "qd_std")})
        return out
    objs = [x for a in arbs for x in (a, a.qadr, a.vadr, a.act, a.act.env, a.act.tau_max, a.act._nt[1], a.act.inertia,
                                      a.act.aid, a.act._bias[1], a.sense)]
    qa, C = np.stack([a.q_a for a in arbs]), _consts(objs, build)
    quantized = C["quantum"] > 0 if "quantum" in C else None
    return {"arbs": arbs, "acts": acts, "C": C, "qa": qa, "quantized": quantized,
            "quantum_div": None if quantized is None else np.where(quantized, C["quantum"], 1.0),
            "dq": np.stack([a.q_b for a in arbs]) - qa, "kd": np.stack([a.kd for a in arbs]),
            "kp": np.stack([a.kp for a in arbs]), "qd_des": np.stack([a.qd_des for a in arbs]),
            "ff": np.stack([a.ff for a in arbs]), "wrist_ff": np.stack([a.wrist_ff for a in arbs]),
            "bias_mask": np.stack([a.bias_mask for a in arbs])}


def _apply_batch(B, d, j):
    """Arbiter.apply + Actuators.write (+ JointSensing.measure) on the rows of a batch (_batch): the same expressions,
    row-wise."""
    arbs, acts, C = B["arbs"], B["acts"], B["C"]
    for a in acts:
        a.stats["steps"] += 1
    q, qd = d.qpos[C["qadr"]], d.qvel[C["vadr"]]
    if arbs[0].sense is not None:                     # JointSensing.measure, each sensor drawing from its own stream
        n = arbs[0].sense.n
        z = np.stack([a.sense.rng.standard_normal(2 * a.sense.n) for a in arbs])
        qm = q + (C["q_std"] + C["q_std_v"] * np.abs(qd)) * z[:, :n]
        quantum = C["quantum"]
        q = np.where(B["quantized"], np.round(qm / B["quantum_div"]) * quantum, qm)
        qd = qd + C["qd_std"] * z[:, n:]
        for r, a in enumerate(arbs):
            a.sense.last = (q[r], qd[r])
            a.sense.samples += 1
    s = j / arbs[0].substeps                          # Arbiter.apply
    q_des = B["qa"] + B["dq"] * s
    kd = B["kd"]
    tau = B["kp"] * (q_des - q) + kd * (B["qd_des"] - qd) + B["ff"] + B["wrist_ff"]
    tau = tau + np.where(B["bias_mask"], d.qfrc_bias[C["vadr"]], 0.0)
    t_in = t = tau                                    # Actuators.write: the envelope (limit), the torque limit,
    v = d.qvel[C["vadr"]]                             # the implicit damping
    a_ = np.abs(v)
    fall = np.minimum(np.maximum(1.0 - (a_ - C["X1s"]) / C["D"], 0.0), 1.0)
    along = np.minimum(C["Y1"] * np.where(a_ < C["X1"], 1.0, fall), C["tm"])
    lim = np.where(t * v > 0, along, C["Y2m"])
    c = np.minimum(np.maximum(t, -lim), lim)
    env = ((np.abs(c) < np.abs(t) - 1e-12) & (lim < C["tm"])).any(axis=1)
    t = c
    c = np.minimum(np.maximum(t, C["nt"]), C["tm"])
    clipped = (c != t).any(axis=1)
    t = c
    free = t == t_in                                  # (with the inertia set: free.all() or not, the same result)
    free |= (t * v < 0) & (a_ * C["inertia"] < C["dt"] * np.abs(t))
    k = np.where(free, kd, 0.0)
    for a, e, c, tr in zip(acts, env.tolist(), clipped.tolist(), t):
        a.stats["envelope_clipped"] += int(e)
        a.stats["torque_clipped"] += int(c)
        a.tau = tr
    acts[0]._bias[0][C["bias"]] = -k.reshape(-1)
    d.ctrl[C["aid"]] = (t + k * v).reshape(-1)


NO_WALKER = "no walking policy: your program drives the legs (joints with 29 targets)"


WALK_S = 0.02                                   # s: the walking policies' step (FALCON, the runner: 50 Hz)


class Walk50:
    """The robot library's walking policy every WALK_S at baseball's control step (RCB_BB_CTRL_MS, simplify.py). The
    library's arbiter runs it on every second control step (its 10 ms step: 50 Hz), so at the 20 ms step it would run
    at 25 Hz; here it runs every round(WALK_S / dt) steps: every step at 20 ms, every second one at 10 ms (the
    library's own case, left to it). The library's count is set to its due parity for the step and put back after;
    the walkers here (FALCON, the runner) read no phase from it (whole_body)."""

    def _walk_targets(self, d):
        every = max(1, int(round(WALK_S / self.dt)))
        if every == 2:
            return super()._walk_targets(d)
        assert self.whole_body, "a phase-reading walker (unitree) at a control step other than 10 ms"
        k = self.k_walk
        self.k_walk = 0 if k % every == 0 else 1          # the library's policy step when its count is even
        try:
            return super()._walk_targets(d)
        finally:
            self.k_walk = k + 1


class Arbiter(Walk50, LibArbiter):
    """The library's plain arbiter (bodies/control/arbiter.py), its walking policy every 20 ms (Walk50)."""


class OpenArbiter(Walk50, LibOpenArbiter):
    """The library's open-control arbiter (bodies/control/opencontrol.py), its walking policy every 20 ms (Walk50);
    /spec gives the walker's rate as it runs."""

    def spec(self) -> dict:
        out = super().spec()
        if isinstance(out.get("walker"), dict):
            out["walker"]["rate_hz"] = 1.0 / (self.dt * max(1, int(round(WALK_S / self.dt))))
        return out


class OwnLegs(OpenArbiter):
    """Open robot control with no walking policy (sport.toml [seat.low] policies = []; UPDATE v0.1: the Engineer seat
    is given nothing): a player's robot's legs are always its own. walk (a command or joints' walk) and the legs'
    release are refused; no walker runs, not even in the shadow (observe's walker shows none). Placed, its legs are
    the player's held where they stand (Players.place: the platform's stance gains and static torques)."""

    def reset(self, d, legs="agent"):
        super().reset(d, legs="agent")

    def walk(self, d, cmd):
        return NO_WALKER

    def command(self, d, q=None, walk=None, **kw):
        return NO_WALKER if walk is not None else super().command(d, q=q, **kw)

    def release(self, d, group):
        return NO_WALKER if group == "legs" else super().release(d, group)

    def _walk_targets(self, d):
        """No walker: the legs' targets are the agent's (begin_step keeps them)."""

    def observe(self, d) -> dict:
        out = super().observe(d)
        out["walker"] = dict(name=None, active=False)
        return out

    def spec(self) -> dict:
        out = super().spec()
        out["walker"] = None
        return out


class Hold:
    """The walker's interface with no policy behind it: the legs held at body.toml [legs] (the vendor's deployment
    stance and PD). Only where the walker's module is missing: the seat's practice sandbox runs this world's code, and
    the seat holds no walking policy ([seat.low] policies = []); the official world walks on FALCON (robots.WALKER).
    A robot that would walk there stands held here (seat/lib/robot_sim.py Stance is the same for the toolkit)."""

    def __init__(self, D, **kw):
        Lg = D["legs"]
        self.default = np.array(Lg["stance"], float)
        self.kp, self.kd = np.array(Lg["kp"], float), np.array(Lg["kd"], float)

    def reset(self):
        pass

    def step(self, *args, **kw):
        return self.default.copy()

    def wrist_torque(self, kp):
        return np.zeros(14)

    def state(self):
        return np.zeros(0)


def rig_of(model, prefix: str):
    """The robot library's rig of a player on FALCON (robots.WALKER); with no walker module (the seat's practice
    sandbox), on Hold (the library's rig builds its walker by body.walker_class: Hold stands in for that class while
    the rig is built; walker "agile": the branch that takes the policy's own kp / kd), its walker "none"."""
    try:
        return R.B.rig(model, prefix, hand=None, walker=R.WALKER)
    except ModuleNotFoundError:
        saved = G1B.walker_class
        G1B.walker_class = lambda walker: Hold
        try:
            rig = R.B.rig(model, prefix, hand=None, walker="agile")
        finally:
            G1B.walker_class = saved
        rig.walker = "none"
        return rig


class Players:
    def __init__(self, model, data, n, walking, low=None, prefixes=None):
        """n players named robots.prefix(i) (or `prefixes`), each on the plain arbiter with FALCON on the legs
        (robots.WALKER) until set_control; walking: the navigator's walking limits of FALCON (navigate.py); low: per
        player, whether a low-level seat drives it."""
        self.m, self.data, self.walking, self.n = model, data, walking, n
        self.pre = pre = list(prefixes) if prefixes is not None else [R.prefix(i) for i in range(n)]
        self.rigs = [rig_of(model, p) for p in pre]
        self.arbs = [Arbiter(r) for r in self.rigs]
        self.walkings = [walking] * n                    # per player: its walker's walking limits (the navigator's)
        self.walkers: list = [None] * n                  # per scripted robot: its legs' walkers ("run": the runner,
        self.walker_on: list = [None] * n                # "stand": FALCON) and the one on the legs (swap)
        self.control = [("plain", None)] * n             # per player: its arbiter and legs (set_control)
        self.open: set = set()                           # the robots under open robot control (set_control)
        self.sense_seed = 0                              # the joint sensing's seed (bodies/sensing.py, #416): the
                                                         # match's (Baseball sets it); stream i: by robot, not side
        self.held_plain: set = set()                     # of those, the ones placed held as the platform's are (a
                                                         # peer level's: set_control plain_hold)
        self.owner_logs: list = [[] for _ in range(n)]   # an open robot's owner log before its placements (the
        self.log_from = [0] * n                          # arbiter's restarts at each), and where its arbiter's
                                                         # own log is still to be taken from (take_log)
        warn = R.B.decl["self_collision"].get("warn_force_n")
        self.tool_col = [SC.Monitor(model, p + R.tool_tag(i), warn) for i, p in enumerate(pre)]   # the implements'
        self.pelvis = [r.base_body for r in self.rigs]
        self.torso = [model.body(f"{p}torso_link").id for p in pre]
        self.feet = [[model.body(f"{p}{s}_ankle_roll_link").id for s in ("left", "right")] for p in pre]
        self.soles = [[g for b in f for g in range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b])
                       if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE] for f in self.feet]   # the soles' spheres
        self.low = list(low) if low is not None else [False] * n
        self.plans: list = [None] * n                    # per player: its walk_plan (walkplan.WalkPlan) or None
        self.pending: list = [None] * n                  # per player: (k0, a plan due) its arbiter takes later
        self.waiting = [Waiting() for _ in range(n)]     # per player: the commands waiting for their step (k0)
        self.refused: list = [None] * n                  # per player: (step, why) of its latest command refused late
        self.handoff: list = [None] * n                  # per gated robot: [step asked, walking command, steady steps]
        self.handoff_log: list = []                      # each gated hand-off: (robot, step asked, steps waited,
                                                         # timed out, tilt and turn rate when asked)
        grav = {r: Gravity(r) for r in {R.role(i) for i in range(n)}}
        self.gravity = [grav[R.role(i)] for i in range(n)]   # one per role (a pure function of the joints)
        self.parked: dict = {}                            # robot -> (qpos indices, qpos, dof indices): parked
        self.route: list = [None] * n                    # per player walking to a goal: [the goal, a detour point,
                                                         # the step of the next check]
        self.k = 0                                        # the control step (the world advances it)
        self._drive = None                                # drive's gathered inputs for this control step
        self._frozen = None                               # freeze's: the parked robots, their indices and poses

    # ------------------------------------------------------------------ open robot control
    def set_control(self, i, on: bool, legs=None, plain_hold: bool = False):
        """Robot i from its next placement (place) on: under open robot control (on: a low-level player's robot; an
        OpenArbiter, the player's gains (any non-negative) and feed-forward torques; with no walking policy, OwnLegs:
        the legs always the player's) or on the plain arbiter (the high level's, an idle robot's: FALCON on the legs; the
        scripted team's: legs = (key, install, walking): install(arb) puts the platform's runner on the legs, walking
        its limits for the navigator). plain_hold (a peer level's robot under open control): placed in a held stance
        as the plain arbiter's are (stance_hold: the legs held at their angles at the stance gains). Its rig is kept (its
        self-collision record), its owner log so far too (take_log)."""
        (self.held_plain.add if on and plain_hold else self.held_plain.discard)(i)
        key = ("open" if on else "plain", None if legs is None else legs[0])
        if key == self.control[i]:
            return
        self.owner_logs[i] += self._new_log(i)
        rig = self.rigs[i]
        if type(rig.policy).__name__ not in ("Falcon", "Hold"):   # FALCON back on the legs (the runner had the slot)
            from bodies.unitree_g1.falcon import Falcon
            rig.policy = Falcon(R.B.decl, arm_actor=False)
            rig.lkp, rig.lkd, rig.residual = rig.policy.kp, rig.policy.kd, False
            rig.leg_targets = rig.policy.default.copy()
        own = on and legs is None and not plain_hold      # a player's robot: no walking policy (OwnLegs)
        arb = (OwnLegs if own else OpenArbiter)(rig, gains="capped", feedforward=True, sensing=(self.sense_seed, i)) \
            if on else Arbiter(rig)                     # capped gains / feed-forward: the joint sensing on (#416)
        self.walkers[i] = self.walker_on[i] = None
        if legs is not None:
            stand = self._walker(arb, self.walking)      # FALCON's, before the runner takes the rig's slot
            legs[1](arb)
            self.walkers[i], self.walker_on[i] = {"run": self._walker(arb, legs[2]), "stand": stand}, "run"
        self.arbs[i], self.walkings[i], self.control[i] = arb, self.walking if legs is None else legs[2], key
        (self.open.add if on else self.open.discard)(i)
        self.log_from[i] = 0

    @staticmethod
    def _walker(arb, walking) -> dict:
        """The legs' walking policy as the rig and the arbiter have it now (to put back: swap)."""
        L, rig = arb.GROUPS["legs"], arb.rig
        return {"policy": rig.policy, "lkp": rig.lkp, "lkd": rig.lkd, "walk_kp": arb.walk_kp, "walk_kd": arb.walk_kd,
                "rest": arb.rest[L].copy(), "cmd_max": arb.cmd_max.copy(), "cmd_step": arb.cmd_step.copy(),
                "walking": walking}

    def swap(self, i, which: str) -> str | None:
        """A scripted robot's legs' walker swapped (which: "run", the runner; "stand", FALCON: it squares the stance
        the runner leaves staggered), its memory reset and its pelvis height input at its nominal (as place: a scoop's
        lower left in force on the runner while FALCON squared and the robot crouched and stood crouched it at once from
        the stand's stance when the runner took the legs back, 2.3-3.0 kW, over the power cap; 11-03); while the legs
        are held (plan), before their release."""
        W = self.walkers[i]
        if W is None or which not in W:
            return "this robot has one walker"
        arb = self.arbs[i]
        if arb.owner["legs"] != "plan":
            return "the legs are held (a plan) when the walker is swapped"
        w, rig, L = W[which], arb.rig, arb.GROUPS["legs"]
        rig.policy, rig.lkp, rig.lkd, rig.residual = w["policy"], w["lkp"], w["lkd"], False
        arb.walk_kp, arb.walk_kd, arb.residual = w["walk_kp"], w["walk_kd"], False
        arb.rest[L], arb.cmd_max, arb.cmd_step = w["rest"], w["cmd_max"], w["cmd_step"]
        arb.cmd[:], arb.cmd_req[:] = 0.0, 0.0
        rig.policy.reset()
        if getattr(rig.policy, "height_nominal", None) is not None:
            rig.policy.set_height(rig.policy.height_nominal)
        self.walkings[i], self.walker_on[i] = w["walking"], which
        return None

    def set_open(self, i, on: bool):
        """Robot i under open robot control or on the plain arbiter with FALCON (set_control)."""
        self.set_control(i, on)

    def _new_log(self, i) -> list:
        """Robot i's arbiter's owner log not yet taken (open robots only)."""
        return self.arbs[i].owner_log[self.log_from[i]:] if i in self.open else []

    def take_log(self, i) -> list:
        """Robot i's owner log (per control step: the legs', waist's and arms' owner codes) since it was last taken,
        across its placements (open robots only: [] for the others); taken."""
        out = self.owner_logs[i] + self._new_log(i)
        self.owner_logs[i], self.log_from[i] = [], len(self.arbs[i].owner_log)
        return out

    def peek_log(self, i) -> list:
        """take_log without taking it."""
        return self.owner_logs[i] + self._new_log(i)

    def log_parts(self, i) -> list:
        """peek_log as its parts, uncopied: (a list, its first row) each (the lists only grow)."""
        return [(self.owner_logs[i], 0)] + ([(self.arbs[i].owner_log, self.log_from[i])] if i in self.open else [])

    def skip_log(self):
        """The control steps so far are none of the match's (frozen time: World.stand_still): left out of the logs."""
        self.log_from = [len(a.owner_log) for a in self.arbs]

    def open_state(self, i) -> dict:
        """Open robot control's own control state (OpenArbiter.observe; nothing for the other robots): who has each
        joint group, the walker (whether it has the legs, its latest 12 leg targets, computed in the shadow while the
        player has them), the PD gains and feed-forward torques in force (29 each: the placed stance's hold, or the
        player's command) and the joints whose targets were saturated this step."""
        if i not in self.open:
            return {}
        a = self.arbs[i]
        r = lambda v, n: [round(x, n) for x in np.asarray(v, float).ravel().tolist()]      # noqa: E731
        return {"owners": dict(a.owner),
                "walker": {"name": None, "active": False} if isinstance(a, OwnLegs) else   # none: a player's
                          {"name": a.rig.walker, "active": a.owner["legs"] == "walk", "targets": r(a.walker_q, 4)},
                "gains": {"kp": r(a.kp, 1), "kd": r(a.kd, 2)}, "tau_ff": r(a.ff, 3),
                "saturated": sorted({j for j, _ in a.saturated})}

    # ------------------------------------------------------------------ placement (frozen time)
    def place(self, i, x, y, yaw, upper=None, stance=None):
        """Player i standing still at (x, y) facing yaw in `stance` (a robots.STANDS entry: its legs, pelvis height and
        tilt, moved as standing moves it) or (None) in its walking policy's own stance, its soles on the ground, its
        waist and arms at `upper` (17: the arbiter's waist and arm joints; default robots.placed_pose), no plan; its
        walkers' memory reset (rig.place) and their pelvis height input at its nominal (a runner's, v2: held until
        changed; a scoop's lower left in force crouched it from the stance on its first step, 2.7 kW at 2 ms physics,
        over the power cap at each pitch's placing: 124 of 134 audits over 2 kW in 8 L2 matches, 11-02)."""
        rig, arb, d = self.rigs[i], self.arbs[i], self.data
        s = stance
        if s is not None:               # where its stance has taken it
            (dx, dy, dyaw), c, sn = s["moved"], math.cos(yaw), math.sin(yaw)
            x, y, yaw = x + c * dx - sn * dy, y + sn * dx + c * dy, yaw + dyaw
        for pol in [rig.policy] + [w["policy"] for w in (self.walkers[i] or {}).values()]:
            if getattr(pol, "height_nominal", None) is not None:
                pol.set_height(pol.height_nominal)
        rig.place(d, rig.rest, pos=(x, y, STAND_Z), yaw=yaw)
        if s is not None:
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, np.array(quat_z(yaw)), np.array(s["tilt"]))
            d.qpos[rig.lqadr], d.qpos[rig.fqadr + 2], d.qpos[rig.fqadr + 3:rig.fqadr + 7] = s["legs"], s["z"], q
            rig.leg_targets = np.array(s["legs"], float)
        d.qpos[arb.qadr[UPPER]] = R.placed_pose(i) if upper is None else upper
        if s is None:                   # the walker's stance: its soles' spheres just on the ground
            mujoco.mj_kinematics(self.m, d)
            d.qpos[rig.fqadr + 2] -= min(d.geom_xpos[g][2] - self.m.geom_size[g][0] for g in self.soles[i])
        self.owner_logs[i] += self._new_log(i)
        arb.reset(d)
        self.log_from[i] = 0
        if isinstance(arb, OwnLegs):    # no walking policy: its legs held where it stands until its own command
            self.own_hold(i)
        self.plans[i] = self.pending[i] = self.refused[i] = self.handoff[i] = None
        self.waiting[i] = Waiting()
        self.parked.pop(i, None)
        self._frozen = None
        mujoco.mj_kinematics(self.m, d)

    def park(self, i, x, y, depth: float):
        """Robot i parked: placed standing at (x, y) `depth` under the ground, its motors' torques zero, frozen there
        (freeze) until it is placed again; its owner log so far kept."""
        self.place(i, x, y, 0.0)
        r, arb, d = self.rigs[i], self.arbs[i], self.data
        d.qpos[r.fqadr + 2] -= depth
        q, v = np.r_[r.fqadr:r.fqadr + 7, arb.qadr], np.r_[r.fvadr:r.fvadr + 6, arb.vadr]
        d.qvel[v] = 0.0
        d.ctrl[arb.aid] = 0.0
        arb.act.tau = np.zeros_like(arb.act.tau)
        self.parked[i] = (q, d.qpos[q].copy(), v)
        self._frozen = None
        mujoco.mj_kinematics(self.m, d)

    def freeze(self):
        """The parked robots back where they were put, still (after each physics step: gravity moved them by a few
        micrometres)."""
        if self.parked:
            d = self.data
            if self._frozen is None:                       # (park and place drop it)
                vals = list(self.parked.values())
                self._frozen = tuple(np.concatenate([x[k] for x in vals]) for k in range(3))
            q, q0, v = self._frozen
            d.qpos[q] = q0
            d.qvel[v] = 0.0

    def active(self, i) -> bool:
        return i not in self.parked

    # ------------------------------------------------------------------ state
    def own(self, i) -> dict:
        """Player i's bodies, geoms, sites and degrees of freedom (model order; the same for every player)."""
        m, a, r = self.m, self.arbs[i], self.rigs[i]
        bodies = sorted(a.robot_bodies)
        return {"body": bodies, "geom": [g for g in range(m.ngeom) if m.geom_bodyid[g] in a.robot_bodies],
                "site": [s for s in range(m.nsite) if m.site_bodyid[s] in a.robot_bodies],
                "dof": np.r_[r.fvadr:r.fvadr + 6, a.vadr]}

    def save(self, i) -> dict:
        """Player i as the world carries it on (copies): its joints' positions, velocities and the solver's warm start,
        the last step's poses and bias (KINEMATICS), its arbiter's and walker's memory, its walk_plan and waiting plan,
        the control step."""
        r, a, d = self.rigs[i], self.arbs[i], self.data
        q, v = np.r_[r.fqadr:r.fqadr + 7, a.qadr], np.r_[r.fvadr:r.fvadr + 6, a.vadr]
        own = self.own(i)
        return {"qpos": d.qpos[q].copy(), "qvel": d.qvel[v].copy(), "warm": d.qacc_warmstart[v].copy(),
                "kinematics": {f: getattr(d, f)[own[kind]].copy() for kind, fs in KINEMATICS.items() for f in fs},
                "arbiter": {k: copy.deepcopy(getattr(a, k)) for k in ARBITER_STATE}, "tau": a.act.tau.copy(),
                "policy": {k: copy.deepcopy(getattr(a.rig.policy, k)) for k in POLICY_STATE[type(a.rig.policy).__name__]},
                "plan": copy.deepcopy(self.plans[i]), "pending": copy.deepcopy(self.pending[i]),
                "waiting": copy.deepcopy(self.waiting[i]), "k": self.k}

    def load(self, i, s: dict):
        """Player i as saved (save; of this world or another with the same robot), the step count with it."""
        r, a, d = self.rigs[i], self.arbs[i], self.data
        q, v = np.r_[r.fqadr:r.fqadr + 7, a.qadr], np.r_[r.fvadr:r.fvadr + 6, a.vadr]
        d.qpos[q], d.qvel[v], d.qacc_warmstart[v] = s["qpos"], s["qvel"], s["warm"]
        own = self.own(i)
        for kind, fs in KINEMATICS.items():
            for f in fs:
                getattr(d, f)[own[kind]] = s["kinematics"][f]
        for k, x in s["arbiter"].items():
            setattr(a, k, copy.deepcopy(x))
        a.act.tau = s["tau"].copy()
        for k, x in s["policy"].items():
            setattr(a.rig.policy, k, copy.deepcopy(x))
        self.plans[i], self.pending[i] = copy.deepcopy(s["plan"]), copy.deepcopy(s["pending"])
        self.waiting[i] = copy.deepcopy(s["waiting"])
        self.refused[i], self.k = None, s["k"]

    def state(self, i) -> dict:
        """Player i's body as it knows it: where it stands and faces (x, y, yaw: its pelvis, the base the walker and the
        IMU ride on), its trunk's height and lean (z, roll, pitch: torso_link; the trunk's own heading is yaw plus the
        waist's yaw joint), the pelvis's velocity in the world (vx, vy, wz); its own sensors (the 29 joints' angles and
        speeds in the arbiter's order, the pelvis's IMU); where its arbiter sends its joints now (targets, the arms':
        arm_targets), the walking command under way; whether it is down; its latest command refused when it was due (a
        plan with k0, a walk_plan's arm part: refused)."""
        d, arb, r = self.data, self.arbs[i], self.rigs[i]
        P, T = d.xmat[self.pelvis[i]].reshape(3, 3), d.xmat[self.torso[i]].reshape(3, 3)
        p, z = d.xpos[self.pelvis[i]], d.xpos[self.torso[i]][2]
        v = d.qvel[r.fvadr:r.fvadr + 6]
        pos, rate = lambda x: round(float(x), 4), lambda x: round(float(x), 3)      # m, rad: 0.1 mm; speeds: 1 mm/s
        tgt = arb.target()
        # the arrays as Python floats in one call each (tolist: the same values as float() of each element), then
        # rounded (speed-up item 7: fewer numpy calls under the world's lock)
        vl, tl = v.tolist(), tgt.tolist()
        return {"x": pos(p[0]), "y": pos(p[1]), "z": pos(z), "yaw": pos(math.atan2(P[1, 0], P[0, 0])),
                "pitch": pos(-math.asin(max(-1.0, min(1.0, T[2, 0])))), "roll": pos(math.atan2(T[2, 1], T[2, 2])),
                "vx": rate(v[0]), "vy": rate(v[1]), "wz": rate(P[:, 2] @ v[3:6]),
                "joints": [round(x, 4) for x in d.qpos[arb.qadr].tolist()],
                "joint_speeds": [round(x, 3) for x in d.qvel[arb.vadr].tolist()],
                "pelvis_quat": [round(x, 5) for x in d.qpos[r.fqadr + 3:r.fqadr + 7].tolist()],
                "pelvis_gyro": [round(x, 4) for x in vl[3:6]],
                "targets": [round(x, 4) for x in tl], "arm_targets": [round(x, 4) for x in tl[ARMS]],
                "walk": [round(x, 3) for x in np.asarray(arb.cmd, float).tolist()], "fallen": self.fallen(i),
                "refused": None if self.refused[i] is None else {"steps_ago": self.k - self.refused[i][0],
                                                                 "why": self.refused[i][1]}, **self.open_state(i)}

    def fallen(self, i) -> bool:
        return i not in self.parked and bool(self.data.xpos[self.pelvis[i]][2] < R.FALL_Z)

    def upright(self, i) -> bool:
        """Standing or walking again (RoboCup's 'standing or walking posture'): the pelvis high, the trunk upright."""
        Rt = self.data.xmat[self.torso[i]].reshape(3, 3)
        return bool(self.data.xpos[self.pelvis[i]][2] > R.UPRIGHT[0] and Rt[2, 2] > math.cos(R.UPRIGHT[1]))

    def feet_xy(self, i):
        """Where player i's feet are on the ground (their midpoint): where it stood, also after a fall."""
        return self.data.xpos[self.feet[i]][:, :2].mean(axis=0)

    def heading(self, i) -> float:
        r = self.rigs[i]
        return yaw_of(self.data.qpos[r.fqadr + 3:r.fqadr + 7])

    def pos(self, i):
        r = self.rigs[i]
        return self.data.qpos[r.fqadr:r.fqadr + 2].copy()

    def vel(self, i):
        r = self.rigs[i]
        return self.data.qvel[r.fvadr:r.fvadr + 2].copy()

    def turn_rate(self, i) -> float:
        """Robot i's yaw rate (rad/s: its free joint's spin about its own z, the pelvis about upright)."""
        return float(self.data.qvel[self.rigs[i].fvadr + 5])

    # ------------------------------------------------------------------ the low level
    def command(self, i, cmd) -> str | None:
        """A low-level command for player i: walk, plan, release (to its arbiter; a plan with k0, the control step of
        its row 0 (the match's step)) or walk_plan (walkplan.py), one with k0 later than now waiting for it (waiting.py:
        the robot going on as it is until then; it replaces the parts it has of the commands waiting for its step or
        a later one): None, or why it was refused (nothing changes then; a later one's refusal when it takes over is
        kept for the observation)."""
        self._drive = None
        return None if self.waiting[i].send(cmd, self.k) else self.take(i, cmd)

    def take(self, i, cmd) -> str | None:
        """Player i's command taking over now (command; its k0 now or past: rows of steps past skipped)."""
        kind, k0 = cmd["type"], cmd.get("k0")
        if kind == "joints":
            return self._joints(i, cmd)
        if kind == "walk_plan":
            return self._walk_plan(i, cmd, k0)
        why = self._plan_at(i, cmd, k0) if kind == "plan" and k0 is not None else self._send(i, cmd)
        if why is None and self.plans[i] is not None:
            self.plans[i].drop(["legs"] if kind == "walk" else cmd["groups"] if kind == "plan" else [cmd["group"]])
        return why

    def _joints(self, i, cmd) -> str | None:
        """Open robot control's command to player i's OpenArbiter as it is (its checks: None or why refused); the
        groups it takes end the robot's walk_plan's parts of them and a plan waiting for its turn."""
        if i not in self.open:
            return "joints is open robot control's command (a low-level player's robot)"
        arb = self.arbs[i]
        why = arb.command(self.data, **{k: cmd.get(k) for k in ("q", "walk", "qd", "tau", "kp", "kd")})
        if why is None:
            legs = "walk" in cmd or np.shape(cmd.get("q"))[-1:] == (arb.n,)
            groups = (["legs"] if legs else []) + (["waist", "arms"] if "q" in cmd else [])
            if self.plans[i] is not None:
                self.plans[i].drop(groups)
            if "q" in cmd:
                self.pending[i] = None
        return why

    def _plan_at(self, i, cmd, k0) -> str | None:
        """A plan whose row 0 is for control step k0."""
        skip = self.k - k0
        if skip >= len(cmd["q"]):
            return f"every row is of a step already past ({skip} steps late, {len(cmd['q'])} rows)"
        if skip > 0:
            cmd = {**cmd, **{f: np.asarray(cmd[f])[skip:] for f in ("q", "qd", "tau") if cmd.get(f) is not None}}
        return self._send(i, cmd)

    def _send(self, i, cmd) -> str | None:
        arb, d = self.arbs[i], self.data
        if cmd["type"] == "walk":
            return self.legs_to_walker(i, cmd["v"])
        if cmd["type"] == "release":
            walker = cmd.get("walker") or ("run" if self.walker_on[i] == "stand" else None)   # FALCON only stands
            if walker is not None and cmd["group"] == "legs" and walker != self.walker_on[i]:  # it square: any other
                why = self.swap(i, walker)                                                    # release, the runner
                if why:
                    return why
            if cmd["group"] == "legs" and i in self.held_plain:
                return self.legs_to_walker(i, (0.0, 0.0, 0.0))
            return arb.release(d, cmd["group"])
        if "legs" in cmd["groups"]:
            self.handoff[i] = None                       # the legs planned again: no hand-off waits
        return arb.plan(d, cmd["groups"], cmd["q"], cmd.get("qd"), cmd.get("tau"), cmd.get("kp"), cmd.get("kd"))

    def legs_to_walker(self, i, v) -> str | None:
        """Robot i's legs to its walking policy with the walking command v. A platform team's robot under open control
        (held_plain: the peers', the BOSS's) uses the open-control arbiter's walk, a player's path (at once: no blend,
        no stability gate; bodies/control/opencontrol.py walk) once it is steady (steady: HANDOFF_STEPS steps
        running; at most HANDOFF_TIMEOUT steps after it asked, unless it is tipping: _handoffs), its legs held
        meanwhile; the plain arbiter's walk (its blend and stability gate) for every other robot, or legs already
        walking."""
        arb = self.arbs[i]
        if i not in self.held_plain or arb.owner["legs"] == "walk":
            self.handoff[i] = None
            return arb.walk(self.data, v)
        if self.handoff[i] is None:
            self.handoff[i] = [self.k, tuple(float(x) for x in v), 0, *self.steadiness(i)]
        else:
            self.handoff[i][1] = tuple(float(x) for x in v)
        return None

    def steadiness(self, i) -> tuple[float, float]:
        """Robot i's pelvis tilt from upright (rad) and its turn rate (rad/s)."""
        r, d = self.rigs[i], self.data
        tilt = math.acos(max(-1.0, min(1.0, float(d.xmat[r.base_body][8]))))
        return tilt, float(np.linalg.norm(d.qvel[r.fvadr + 3:r.fvadr + 6]))

    def _handoffs(self):
        """Each control step: the gated hand-offs waiting (legs_to_walker) whose robot is steady, or waited long
        enough, given to the walker now."""
        for i, h in enumerate(self.handoff):
            if h is None or i in self.parked:
                continue
            # The batter (an offence robot) is steady by its tilt alone: its swing's follow-through turns it on at
            # 3-5 rad/s, so the turn test never passed and it tipped over on its held legs until the timeout. A robot
            # tilted HANDOFF_TILT or more (tipping over, or down) keeps its held legs, also past the timeout: given
            # to the walker then, the walker fought the fall at 2.6-4.9 kW.
            tilt, om = self.steadiness(i)
            steady = tilt < HANDOFF_TILT and (om < HANDOFF_OMEGA or i in R.OFFENCE)
            h[2] = h[2] + 1 if steady else 0
            late = self.k - h[0] >= HANDOFF_TIMEOUT
            if h[2] >= HANDOFF_STEPS or late and tilt < HANDOFF_TILT:
                self.handoff[i] = None
                self.arbs[i].walk(self.data, h[1])
                self.handoff_log.append((i, h[0], self.k - h[0], late, round(h[3], 3), round(h[4], 3)))

    def _walk_plan(self, i, cmd, k0) -> str | None:
        """A walk_plan taking over player i now (its k0 now or past): its arm part to the arbiter now (rows of steps
        past skipped); one that waits (wait) holds its groups at their targets with its gains and its first row's
        torques meanwhile (a plan sent now)."""
        wp, arb = WalkPlan(cmd, self.k, self.walkings[i], k0), self.arbs[i]
        if wp.due(self.k):
            plan = wp.plan(self.k)
            why = "every row is of a step already past" if plan is None else self._send(i, {"type": "plan", **plan})
            wp.sent = True
        elif wp.arm is not None:
            A = wp.arm
            ix = np.concatenate([arb.GROUPS[g] for g in A["groups"]])
            hold = {"type": "plan", "groups": A["groups"], "q": [arb.target()[ix]],
                    **{f: A[f] for f in ("kp", "kd") if f in A}}
            if A.get("tau") is not None:
                hold["tau"] = [A["tau"][0]]
            why = self._send(i, hold)
        else:
            why = None
        if why:
            return why
        self.plans[i] = wp
        self.route[i] = None if wp.nav is None else [wp.nav.goal.copy(), None, self.k]
        return None

    def plan_ready(self, i) -> bool:
        """Does player i's arbiter take a plan now (one per 20 ms: [lowlevel] min_plan_interval_steps)?"""
        arb = self.arbs[i]
        return arb.step_i - arb.last_plan_step >= arb.min_plan

    def _drive_walk(self, i):
        """Player i's walk_plan this control step: its walking command; its arm part to the arbiter once due (as a
        plan with k0: begin_step)."""
        wp, d, r = self.plans[i], self.data, self.rigs[i]
        q, v = d.qpos[r.fqadr:r.fqadr + 7], d.qvel[r.fvadr:r.fvadr + 2]
        self._steer(i, wp, q[:2])
        v = wp.command(self.k, {"x": q[0], "y": q[1], "yaw": yaw_of(q[3:7]), "vx": v[0], "vy": v[1],
                                "walk": self.arbs[i].cmd})
        if wp.walking:
            self.legs_to_walker(i, v)
        if wp.due(self.k):
            plan = wp.plan(self.k)
            why = "every row is of a step already past" if plan is None else self._send(i, {"type": "plan", **plan})
            wp.sent = why is None or not why.startswith("one plan per")
            if why and wp.sent:
                self.refused[i] = (self.k, f"walk_plan's arm part from step {wp.start}: {why}")

    def _steer(self, i, wp, p):
        """Player i's navigation around the others (avoid.py): its goal, or a detour point while one is in the way."""
        route = self.route[i]
        if wp.nav is None or route is None:
            return
        goal, via, check = route
        if via is not None and np.linalg.norm(via - p) < avoid.NEAR:
            route[1] = via = None
        if self.k >= check:
            route[1] = via = avoid.detour(p, goal, [self.pos(j) for j in range(self.n) if j != i])
            route[2] = self.k + avoid.REPLAN
        wp.nav.goal = goal if via is None else via

    # ------------------------------------------------------------------ the high level's walk plans
    def lower(self, i, plan) -> dict:
        """The high level's plan for player i (goal, face, wait, and rows of the 17 waist and arm targets, "hold" or
        None) as one walk_plan (walkplan.py): the goal navigation (standing without a goal); the rows as a plan of the
        waist and the arms joined from where their targets are (rows at JOIN of the speed limits), with their speeds
        and the upper body's gravity with the implement fed forward (Gravity), as a command sends them (rounded within
        the limits); "hold": one row where the targets are; None: the arms go on. From step plan["k0"] if given (the
        rows joined from plan["now"], the targets then, if given), its rows from then on or (wait) once it faces
        `face`. plan["legs"] "hold" or rows of the 12 leg angles (no goal, no face): a plan of every group instead,
        the legs held at their angles now, or along the rows (the last held; the walking policy does not step against
        the arms' motion; release them after: release_legs)."""
        legs = plan.get("legs")
        if legs is not None:
            up = self.lower(i, {**plan, "legs": None})
            n = len(up["q"])
            arb = self.arbs[i]
            rows = np.atleast_2d(self.data.qpos[arb.qadr[:12]] if isinstance(legs, str) else legs)
            rows = np.round(np.vstack([rows, np.repeat(rows[-1:], max(0, n - len(rows)), axis=0)])[:n], 4)
            rows = np.clip(rows, np.ceil(arb.lo[:12] * 1e4) / 1e4, np.floor(arb.hi[:12] * 1e4) / 1e4)   # within the
            # joints' ranges (a walker's stop may leave a joint just past its range: the runner's ankle at -0.894)
            cmd = {"type": "plan", "groups": ["legs", "waist", "arms"], "kp": LEGS_KP + up["kp"],
                   "kd": LEGS_KD + up["kd"], **({"k0": up["k0"]} if "k0" in up else {})}
            for f, first in (("q", rows), ("qd", np.zeros((n, 12))), ("tau", np.zeros((n, 12)))):
                cmd[f] = np.c_[first, up[f]].tolist()
            return cmd
        cmd = {"type": "walk_plan"}
        if plan["goal"] is None:
            cmd["v"] = [0.0, 0.0, 0.0]
        else:
            cmd["goal"] = [round(float(x), 4) for x in plan["goal"]]
        if plan["face"] is not None:
            cmd["face"] = round(float(plan["face"]), 4)
            if plan.get("hold_face"):
                cmd["hold_face"] = True
        if plan.get("k0") is not None:                   # it takes over at k0 (rows of steps then past skipped)
            cmd["k0"] = int(plan["k0"])
        rows = plan["rows"]
        if rows is None:
            return cmd
        arb = self.arbs[i]
        now = arb.target()[UPPER] if plan.get("now") is None else np.asarray(plan["now"], float)
        Q = now[None] if isinstance(rows, str) else self._joined(arb, now, np.asarray(rows, float))
        Q = rounded(Q, now, arb)
        sp, tm = np.floor(arb.speed[UPPER] * 1e3) / 1e3, np.floor(arb.tau_max[UPPER] * 1e3) / 1e3
        QD = np.clip(np.round(np.diff(np.vstack([now, Q]), axis=0) / arb.dt, 3), -sp, sp)
        cmd.update(groups=["waist", "arms"], q=Q.tolist(), qd=QD.tolist(),
                   tau=np.clip(np.round(self.gravity[i](Q, QD), 3), -tm, tm).tolist(), kp=UPPER_KP, kd=UPPER_KD)
        if plan["wait"] and plan["face"] is not None:
            cmd["wait"] = True
        return cmd

    @staticmethod
    def _joined(arb, now, rows) -> np.ndarray:
        """Rows of the 17 waist and arm targets joined from `now` (rows at JOIN of the speed limits first)."""
        Q = np.asarray(rows, float)
        lim = JOIN * arb.speed[UPPER] * arb.dt
        n = int(math.ceil(np.max(np.abs(Q[0] - now) / lim)))
        if n > 0:
            Q = np.vstack([now + (Q[0] - now) * np.arange(1, n + 1)[:, None] / n, Q])
        return Q[:arb.max_rows]

    def hold_legs(self, i):
        """Robot i's legs held at their angles (within their ranges) at the arbiter's caps, its upper body where its
        targets are, until its next command (the plain arbiter: the scripted team's, the high level's)."""
        self.command(i, self.lower(i, {"goal": None, "face": None, "wait": False, "rows": "hold", "legs": "hold"}))

    def stance_hold(self, i, name: str):
        """Robot i, placed in stance robots.STANDS[name] (the batter's, the pitcher's, the catcher's), held there
        until its next command: under open robot control its legs are the player's (owner plan) at the stance's
        joint targets with the platform's stance gains (robots.HOLD_KP / HOLD_KD) and the stance's static leg torques fed forward
        (robots.stance_torques: it stands still; a LowCmd held, the player's own commands replace it), its waist and
        arms held by the body at their placed pose; on the plain arbiter (and a peer level's robot: held_plain) its
        legs held at their angles (hold_legs: the stance the platform's pitches, swings and catches were calibrated
        in)."""
        if i not in self.open or i in self.held_plain:
            return self.hold_legs(i)
        arb = self.arbs[i]
        L = arb.GROUPS["legs"]
        tau = R.stance_torques(name, tuple(float(x) for x in arb.target()[UPPER]))
        why = arb.plan(self.data, ["legs"], [R.STANDS[name]["legs"]], None, [list(tau)], kp=R.HOLD_KP[L].tolist(),
                       kd=R.HOLD_KD[L].tolist())
        assert why is None, why

    def own_hold(self, i):
        """A player's robot without a walking policy (OwnLegs), just placed: its legs the player's (owner plan), held at
        their angles with the platform's stance gains (robots.HOLD_KP / HOLD_KD) and their static torques fed forward
        (robots.held_torques), so it stands still until its own command replaces it (a LowCmd held)."""
        arb = self.arbs[i]
        L = arb.GROUPS["legs"]
        q = tuple(round(float(x), 4) for x in self.data.qpos[arb.qadr])
        last = arb.last_plan_step                         # the platform's hold: not one of the player's plans
        why = arb.plan(self.data, ["legs"], [list(q[:12])], None, [list(R.held_torques(i, q))],
                       kp=R.HOLD_KP[L].tolist(), kd=R.HOLD_KD[L].tolist())
        assert why is None, why
        arb.last_plan_step = last

    def release_legs(self, cmd, k0: int | None = None, walker: str | None = None) -> dict:
        """The legs back to the walking policy at control step k0, or once a plan of every group (lower's legs
        "hold") has run its rows; walker (a scripted robot's: swap): the walker that takes them."""
        out = {"type": "release", "group": "legs", "k0": cmd.get("k0", self.k) + len(cmd["q"]) if k0 is None else k0}
        return out if walker is None else {**out, "walker": walker}

    def staggered(self, i) -> float:
        """How far robot i's left foot is ahead of its right along its heading (m; the runner stops with up to 0.4)."""
        h = self.heading(i)
        a, b = self.data.xpos[self.feet[i][0]][:2], self.data.xpos[self.feet[i][1]][:2]
        return float((a - b) @ np.array([math.cos(h), math.sin(h)]))

    def walk_plan(self, i):
        """Player i's walk_plan (walkplan.WalkPlan) or None."""
        return self.plans[i]

    def memory(self) -> list:
        """The players' control for a state hash: each one's arbiter, walk_plan and waiting plan."""
        return [None if i in self.parked else [[round(float(x), 6) for x in self.arbs[i].memory()], self.walker_on[i],
                 None if self.plans[i] is None else self.plans[i].memory(),
                 None if self.pending[i] is None else self.pending[i][0],
                 self.waiting[i].memory(),
                 None if self.route[i] is None else [None if x is None else [float(c) for c in x]
                                                     for x in self.route[i][:2]] + [self.route[i][2]]]
                + ([[self.handoff[i][0], list(self.handoff[i][1]), self.handoff[i][2]]] if self.handoff[i] else [])
                for i in range(self.n)]

    # ------------------------------------------------------------------ one control step
    def begin_step(self):
        """Before a control step's physics: the plans due now (one the arbiter takes no plan for yet, one plan per
        20 ms, is tried again the next step, its rows of steps past skipped; another refusal is kept for the
        observation), the walk_plans' walking and arm parts, then each arbiter's step."""
        d = self.data
        self._drive = None
        self._handoffs()
        for i in range(self.n):
            if i in self.parked:
                continue
            for cmd in self.waiting[i].due(self.k):     # the commands whose step has come
                why = self.take(i, cmd)
                if why is not None and cmd["type"] == "plan" and why.startswith("one plan per"):
                    self.pending[i] = (cmd["k0"], cmd)
                elif why is not None:
                    self.refused[i] = (self.k, f"{cmd['type']} from step {cmd['k0']}: {why}")
            if self.pending[i] is not None:
                k0, cmd = self.pending[i]
                self.pending[i] = None
                why = self._plan_at(i, cmd, k0)
                if why is not None and why.startswith("one plan per"):
                    self.pending[i] = (k0, cmd)
                elif why is not None:
                    self.refused[i] = (self.k, f"plan from step {k0}: {why}")
            if self.plans[i] is not None:
                self._drive_walk(i)
            self.arbs[i].begin_step(d)

    def drive(self, sub: int):
        """Physics step `sub` (1..substeps) of this control step: every robot's self-collision record of the last
        physics step (its rig's and its implement's Monitor; the arbiter drives the motors without the rig's apply, which
        would feed it) and every arbiter's motor torques. The live robots, their monitors and their arbiters' stacked
        inputs are gathered once a control step (begin_step, command and end_step drop them: nothing else changes an
        arbiter during the step's physics)."""
        d = self.data
        if self._drive is None:
            live = [i for i in range(self.n) if i not in self.parked]
            self._drive = ([m for i in live for m in (self.arbs[i].rig.selfcol, self.tool_col[i])],
                           plan_apply([self.arbs[i] for i in live]))
        mons, plan = self._drive
        update_monitors(mons, d)                         # bit for bit: each one's update / apply, batched
        apply_plan(plan, d, sub)

    def changed(self):
        """An arbiter may have changed (a command): drive gathers its inputs again."""
        self._drive = None

    def self_collisions(self, i) -> dict:
        """Robot i's self-collision record (bodies/selfcollision.py Monitor, recorded only): its body's pairs, its
        implement's."""
        return {"body": self.rigs[i].self_collisions(), "tool": self.tool_col[i].summary()}

    def end_step(self):
        self._drive = None
        self.k += 1
