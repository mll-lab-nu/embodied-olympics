"""Open full-body joint control for the library's legged robots (optional control library, bodies/README.md §5.7;
user decision 2026-10-18): in a sport's Engineer mode the agent commands every actuated joint of the G1 (29) or the
H1-2 (27), legs included, by joint position targets; the pretrained walking policy becomes an optional service the
agent may call for the legs or bypass. Built on the joint-group arbiter (arbiter.py: the same joint order, groups,
PD law, output stage and owner log); a sport that does not construct OpenArbiter is not affected in any way.

    from bodies.control.opencontrol import OpenArbiter
    arb = OpenArbiter(rig)                  # rig: B.rig(model, prefix, hand=..., walker=...) of a G1 / H1-2
    arb = OpenArbiter(rig, gains="capped", feedforward=True, sensing=seed)   # the Engineer track's options (below:
                                            # the agent's own kp / kd, capped only by the simulator's stability bound)
    arb.reset(d)                            # after rig.place: legs to the walker (or reset(d, legs="agent"))
    arb.command(d, q=Q, walk=None, qd=None, tau=None, kp=None, kd=None)   # the agent's command (None or the reason
                                            # it was refused); it stands until the next one
    arb.begin_step(d); for j in 1..substeps: arb.apply(d, j); mj_step   # every 10 ms control step, 1 ms physics
    arb.observe(d)                          # what the agent's program may read (a sport picks the fields it shows)
    arb.spec()                              # the interface's numbers for a sport's /spec (JSON-able)
    arb.walker_usage()                      # whether the walker was used (steps, share, switches): the match record
                                            # (also walker_usage(arb) for a plain Arbiter or a sport's subclass)

The command. q: joint position targets in the arbiter's order (legs left 6, right 6; waist / torso; left arm 7; right
arm 7): one row of all n joints, or one row of the n - 12 upper-body joints (waist and arms; the legs keep their
owner), or up to [lowlevel] max_rows such rows, one per 10 ms control step from the next step (the last row stays the
goal when they run out, with its qd and tau: Unitree's LowCmd is held the same way). walk: (vx, vy, wz), the walking
service's velocity command in the robot's frame. qd: optional velocity targets (q's shape, or one row for every row);
tau: optional feed-forward torques (only when the sport enables feed-forward); kp / kd: optional gains, any non-negative
values as Unitree's LowCmd (only when the sport allows them, gains="capped"; above the simulator's stability bound they
are clipped to it and reported). The command is the robot's until the next one: a sport may call command() at any control
step (its own control rate, e.g. every 20 ms).

Ownership, every control step (the owner log keeps it, arbiter.py OWNERS):
  legs   the walker ("walk") or the agent ("plan"), set by the latest command that names them: a command with walk
         gives the legs to the walker from the next step (no blend, no stability gate: the agent decides when);
         a command with all n targets and no walk gives them to the agent (its leg targets are used, at the platform
         gains); an upper-body command leaves the legs where they are. release(d, "legs") = walk (0, 0, 0).
  waist, arms   the agent ("plan") once it has sent them targets; before that, and after release(d, group), the body
         holds them at their target (arbiter.py "hold": the servo gains with gravity compensation, as today). The
         walker never drives them. One exception, kept from the rig: the G1's walker "falcon" (FALCON with its arm
         actor) adds its wrist residual (at most 0.05 rad x the wrists' kp) to the wrists while it has the legs;
         a sport that wants the arms wholly the agent's uses "falcon_legs", "agile" or Unitree's policy.
No skill (the kick) in open control: kick() is refused.

The walker service. The rig's walking policy (Unitree's for the G1 / H1-2, or the G1's FALCON / AGILE: rig(...,
walker=)) runs every step it would run under the arbiter (50 Hz), whoever has the legs: while the agent has them it
runs in the shadow on the robot's measured state (its memory stays current, its targets are not applied), so a walk
command takes over at once, and observe()["walker"]["targets"] gives the agent its latest leg targets (to copy, blend
or ignore). Its command is clipped to the real joystick range and rate-limited where the body declares a rate
([limits.walk] command_accel; the G1 none), as the arbiter's; it
is zeroed when the agent takes the legs. While the walker has the legs they run on the walker's own PD gains.

Limits kept (B0), never raw torque by default:
  - targets are saturated, not refused: each row clipped to the joint ranges, then to the joint speed limits from
    the previous step's target (|q_k - q_{k-1}| <= speed x 10 ms, whoever produced q_{k-1}; the first row after the
    agent takes the legs from the walker: from where the joints are, as arbiter.plan); qd to the speed limits,
    tau to the URDF effort. Saturations are counted per joint (saturation(), observe()["saturated"]); a group
    starting to saturate is an event (edge-triggered). A malformed command (shape, non-finite numbers, a field the
    sport did not enable) is refused and changes nothing.
  - the PD law is the platform's: tau = kp (q_target - q) + kd (qd_target - qd) + tau_ff, every 1 ms, targets held
    over the 10 ms step (zero-order hold, as Unitree's LowCmd), at the platform gains (gains="fixed", the default):
    Unitree's real walking deployment, the legs at body.toml [walk] kp / kd and the waist and arms at
    [lowlevel.default] (the same deploy file); gains="capped" lets the agent send its own kp / kd, any non-negative
    values as the real LowCmd takes (#417 option 4'; [lowlevel] interface "gains+torque"); the damping term is
    integrated implicitly ([controller] pd_damping, bodies/servo.py Actuators), stable for any kd; the only bound is
    the simulator's numerical-stability bound on kp (bodies/gainbound.py, [lowlevel.stability]: kp_max = 4 I / h^2
    at the 1 ms step, not a realism value), and a kp above it is clipped to it and reported (event gain_clipped,
    gain_clipping()), as targets are saturated. Every torque still goes through the motor curves and
    torque limits, so no gain gives more torque than the motor has. No gravity compensation on the agent's joints
    (the agent may send it as tau when the sport enables feed-forward=True: kinematics.py bias()).
  - q and qd in that law are the joint sensors' reading (bodies/sensing.py, body.toml [sensing]: the encoder's
    quantum, the velocity estimate's noise), the same sample observe() shows: on by default with capped gains or
    feed-forward (sensing="auto": seed 0; a sport passes its match seed, the same for both sides), else off unless
    the sport passes a seed.
  - every torque through bodies/servo.py Actuators (the motor torque-speed curves, the URDF effort): arbiter.apply.
plan() (rows of targets with the arbiter's refusal checks) still works and follows the same ownership and gains.
"""
from __future__ import annotations

import numpy as np

from .arbiter import CODE, Arbiter

GAIN_MODES = ("fixed", "capped")
SAT_KINDS = ("range", "speed", "qd", "tau")


class OpenArbiter(Arbiter):
    """The arbiter with open full-body control (module docstring). gains: "fixed" (the platform's, default) or
    "capped" (the agent's own, capped only by the simulator's stability bound); feedforward: whether tau may be sent
    (default False)."""

    def __init__(self, rig, gains="fixed", feedforward=False, sensing="auto"):
        if gains not in GAIN_MODES:
            raise ValueError(f"gains must be one of {GAIN_MODES}")
        self.gains_mode, self.feedforward = gains, bool(feedforward)
        if sensing == "auto":           # capped gains or feed-forward come with the real joint sensing (#416); a sport
            sensing = 0 if (gains == "capped" or feedforward) else None   # passes its match seed (both sides alike)
        super().__init__(rig, sensing=sensing)
        nl = len(self.GROUPS["legs"])
        W = self.D.get("legs") or self.D["walk"]   # the platform's gains: the legs at the body's deployment PD
                                               # ([legs] where the body declares it, else [walk]: the same values), the
        self.open_kp = np.r_[W["kp"], self.default_kp[nl:]].astype(float)   # waist and arms at [lowlevel.default]
        self.open_kd = np.r_[W["kd"], self.default_kd[nl:]].astype(float)   # (the vendor's walking deployment)

    # ------------------------------------------------------------------ state
    def reset_state(self):
        super().reset_state()
        self.walker_q = self.q_b[self.GROUPS["legs"]].copy()     # the walker's latest leg targets (shadow or not)
        self.sat_counts = np.zeros((len(SAT_KINDS), self.n), dtype=np.int64)
        self.saturated = []                                     # this step's saturations: (joint, kind)
        self.sat_on = {g: False for g in self.GROUPS}

    def reset(self, d, legs="walk"):
        """After rig.place: the walker re-initialised; legs to the walker ("walk") or to the agent ("agent": held
        at where they are, at the platform gains); waist and arms held by the body until the agent commands them."""
        if legs not in ("walk", "agent"):
            raise ValueError('legs must be "walk" or "agent"')
        super().reset(d)
        L = self.GROUPS["legs"]
        self.walker_q = self.q_b[L].copy()
        if legs == "agent":
            q = self.measured(d)[0][L]
            self.plans["legs"] = dict(Q=q[None], QD=None, TAU=None, i=0, kp=self.open_kp[L], kd=self.open_kd[L],
                                      clip=True, take=False)
            self.q_a[L] = self.q_b[L] = q
            self._set_owner("legs", "plan", "reset to the agent")

    # ------------------------------------------------------------------ requests
    def walk(self, d, cmd):
        """The walking service: the legs to the walker from the next step (at once: no blend, no stability gate)."""
        c = np.asarray(cmd, float).reshape(-1)
        if c.shape != (3,) or not np.all(np.isfinite(c)):
            return "the walking command must be 3 finite numbers"
        self.cmd_req = np.clip(c, -self.cmd_max, self.cmd_max)
        if self.owner["legs"] != "walk":
            self.plans.pop("legs", None)
            self.ff[self.GROUPS["legs"]] = 0.0
            self._set_owner("legs", "walk", "walk requested")
        return None

    def release(self, d, group):
        if group == "legs":
            return self.walk(d, (0.0, 0.0, 0.0))
        return super().release(d, group)

    def kick(self, d, **kw):
        return "no skills in open control (the agent drives the legs, or calls the walker)"

    def _gain_rule(self, kp, kd, tau):
        if (kp is not None or kd is not None) and self.gains_mode != "capped":
            return "kp / kd are the platform's (gains fixed): send targets only"
        if tau is not None and not self.feedforward:
            return "feed-forward torques are not enabled for this robot (send position targets)"
        return None

    def plan(self, d, groups, Q, QD=None, TAU=None, kp=None, kd=None):
        """arbiter.plan (its refusal checks) under open control: no handover, the platform gains by default."""
        why = self._gain_rule(kp, kd, TAU)
        if why:
            return why
        why = super().plan(d, groups, Q, QD, TAU, kp, kd)
        if why is None:
            for g in ([groups] if isinstance(groups, str) else groups):
                ix = self.GROUPS[g]
                if kp is None:
                    self.plans[g]["kp"] = self.open_kp[ix]
                if kd is None:
                    self.plans[g]["kd"] = self.open_kd[ix]
        return why

    def command(self, d, q=None, walk=None, qd=None, tau=None, kp=None, kd=None):
        """The agent's command (module docstring). Returns None (taken: from the next control step) or the reason it
        was refused (nothing changes)."""
        why = self._gain_rule(kp, kd, tau)
        if why:
            return why
        if q is None and any(x is not None for x in (qd, tau, kp, kd)):
            return "qd, tau, kp and kd go with q"
        if q is None and walk is None:
            return "a command has q, walk or both"
        c = None
        if walk is not None:
            c = np.asarray(walk, float).reshape(-1)
            if c.shape != (3,) or not np.all(np.isfinite(c)):
                return "walk must be [vx, vy, wz]: 3 finite numbers"
        G, n = self.GROUPS, self.n
        nl = len(G["legs"])
        if q is not None:
            try:
                Q = np.asarray(q, float)
            except (TypeError, ValueError):
                return "q must be numbers"
            Q = Q[None] if Q.ndim == 1 else Q
            if Q.ndim != 2 or Q.shape[1] not in (n, n - nl):
                return f"q must be {n} joint targets (all) or {n - nl} (waist and arms), or rows of them"
            if not 1 <= len(Q) <= self.max_rows:
                return f"q has 1..{self.max_rows} rows"
            if not np.all(np.isfinite(Q)):
                return "q must be finite"
            full = Q.shape[1] == n
            groups = ["legs", "waist", "arms"] if full and c is None else ["waist", "arms"]
            ix = np.concatenate([G[g] for g in groups])
            cols = ix if full else ix - nl                       # q's columns of these joints

            def rows(x, name):
                if x is None:
                    return None, None
                a = np.asarray(x, float)
                a = a[None] if a.ndim == 1 else a
                if a.ndim != 2 or a.shape[1] != Q.shape[1] or len(a) not in (1, len(Q)) or not np.all(np.isfinite(a)):
                    return None, f"{name} must be finite, one row or one per row of q, as wide as q"
                return np.repeat(a, len(Q), axis=0)[:, cols] if len(a) == 1 else a[:, cols], None

            QD, why = rows(qd, "qd")
            if why:
                return why
            TAU, why = rows(tau, "tau")
            if why:
                return why
            width = Q.shape[1]
            gk = []
            for v, name in ((kp, "kp"), (kd, "kd")):
                if v is None:
                    gk.append(None)
                    continue
                a = np.asarray(v, float)
                if a.ndim > 1 or (a.ndim == 1 and len(a) != width) or not np.all(np.isfinite(a)):
                    return f"{name} must be one number or one per joint of q"
                a = np.broadcast_to(a, (width,))[cols]
                if (a < 0).any():
                    return f"{name} must be >= 0"
                gk.append(a)
            Qs = Q[:, cols]
            # taken: gains above the simulator's stability bound are clipped to it and reported (arbiter.clip_gains)
            gk = [None if a is None else self.clip_gains(a, ix, nm) for a, nm in zip(gk, ("kp", "kd"))]
        if c is not None:
            self.walk(d, c)
        if q is not None:
            for g in groups:
                gi = G[g]
                sel = np.isin(ix, gi)
                self.plans[g] = dict(Q=Qs[:, sel], QD=None if QD is None else QD[:, sel],
                                     TAU=None if TAU is None else TAU[:, sel], i=0,
                                     kp=self.open_kp[gi] if gk[0] is None else gk[0][sel],
                                     kd=self.open_kd[gi] if gk[1] is None else gk[1][sel], clip=True,
                                     take=self.owner[g] not in ("plan", "hold"))   # from the walker: from where it is
                self._set_owner(g, "plan", "command")
            if "legs" in groups:
                self.cmd_req = np.zeros(3)                       # the shadow walker stands
        return None

    # ------------------------------------------------------------------ the control step
    def _saturate(self, g, P, ix, prev):
        """This step's row of a command, saturated at the joint ranges and speed limits (and qd, tau)."""
        i = min(P["i"], len(P["Q"]) - 1)
        row = P["Q"][i]
        r1 = np.clip(row, self.lo[ix], self.hi[ix])
        step = self.speed[ix] * self.dt
        r2 = np.clip(r1, prev - step, prev + step)
        hits = [(r1 != row), (r2 != r1)]
        qd = 0.0 if P["QD"] is None else np.clip(P["QD"][i], -self.speed[ix], self.speed[ix])
        tau = 0.0 if P["TAU"] is None else np.clip(P["TAU"][i], -self.tau_max[ix], self.tau_max[ix])
        hits.append(np.zeros(len(ix), bool) if P["QD"] is None else qd != P["QD"][i])
        hits.append(np.zeros(len(ix), bool) if P["TAU"] is None else tau != P["TAU"][i])
        for k, h in enumerate(hits):
            if h.any():
                self.sat_counts[k, ix[h]] += 1
                self.saturated += [(self.JOINTS[j], SAT_KINDS[k]) for j in ix[h]]
        on = any(h.any() for h in hits)
        if on and not self.sat_on[g]:                    # an event when a group starts saturating (edge-triggered)
            self._event(g, "saturated", ", ".join(f"{self.JOINTS[j]} {SAT_KINDS[k]}" for k, h in enumerate(hits)
                                                  for j in ix[h])[:300])
        self.sat_on[g] = on
        return r2, qd, tau

    def begin_step(self, d):
        """The agent's rows (saturated) and holds, then the walker: on the legs if it has them, else in the shadow."""
        self.saturated = []
        prev = self.q_b.copy()                                   # last step's targets (the speed limit's reference)
        for g, ix in self.GROUPS.items():
            if self.owner[g] != "plan":
                if g != "legs":
                    self.q_a[ix] = self.q_b[ix]
                    self.qd_des[ix] = 0.0
                continue
            P = self.plans[g]
            self.kp[ix], self.kd[ix] = P["kp"], P["kd"]
            self.bias_mask[ix] = False
            if P.get("clip"):                # command(): every step, the row due (the last one stays the goal, as a
                ref = self.measured(d)[0][ix] if P["take"] and P["i"] == 0 else prev[ix]   # LowCmd held), saturated
                self.q_b[ix], self.qd_des[ix], self.ff[ix] = self._saturate(g, P, ix, ref)
                self.q_a[ix] = self.q_b[ix]                      # zero-order hold over the step
                P["i"] = min(P["i"] + 1, len(P["Q"]))
            elif P["i"] < len(P["Q"]):                           # plan(): rows already checked (arbiter.plan)
                i = P["i"]
                self.q_b[ix] = P["Q"][i]
                self.qd_des[ix] = P["QD"][i] if P["QD"] is not None else 0.0
                self.ff[ix] = P["TAU"][i] if P["TAU"] is not None else 0.0
                self.q_a[ix] = self.q_b[ix]
                P["i"] += 1
                if P["i"] == len(P["Q"]):
                    self._event(g, "plan_exhausted", f"{len(P['Q'])} rows done; holding the last")
            else:
                self.q_a[ix] = self.q_b[ix]
                self.qd_des[ix] = 0.0
        L = self.GROUPS["legs"]
        if self.owner["legs"] == "walk":
            self.kp[L], self.kd[L], self.ff[L] = self.walk_kp, self.walk_kd, 0.0
            self.q_b[L] = self.walker_q
            self._walk_targets(d)
            self.walker_q = self.q_b[L].copy()
        else:                                                    # the walker in the shadow: its memory stays current
            keep = self.q_a[L].copy(), self.q_b[L].copy(), self.qd_des[L].copy()
            self.q_b[L] = self.walker_q
            self._walk_targets(d)
            self.walker_q = self.q_b[L].copy()
            self.q_a[L], self.q_b[L], self.qd_des[L] = keep
        if self.residual:                       # FALCON's wrist residual while it has the legs (module docstring)
            A = self.GROUPS["arms"]
            self.wrist_ff[A] = self.rig.policy.wrist_torque(self.kp[A]) if self.owner["legs"] == "walk" else 0.0
        self.owner_log.append((CODE[self.owner["legs"]], CODE[self.owner["waist"]], CODE[self.owner["arms"]]))
        self.step_i += 1

    # ------------------------------------------------------------------ what the agent reads
    def observe(self, d) -> dict:
        """The robot's own state as its sensors give it (joint encoders, motor torques, the pelvis IMU) plus the
        control state; base (the pelvis's world position and velocity) is not a sensor of the real robot: a sport
        decides whether to show it. Arrays in the arbiter's joint order."""
        rig = self.rig
        j, v = rig.fqadr, rig.fvadr
        R = d.xmat[rig.base_body].reshape(3, 3)
        q, qd = self.measured(d)                         # the encoders' reading (bodies/sensing.py when on)
        return dict(step=self.step_i, joints=list(self.JOINTS),
                    q=q, qd=qd, tau=self.act.applied(d),
                    target=self.q_b.copy(), owners=dict(self.owner),
                    walker=dict(name=getattr(rig, "walker", "unitree"), active=self.owner["legs"] == "walk",
                                cmd=self.cmd.copy(), cmd_request=self.cmd_req.copy(), targets=self.walker_q.copy()),
                    imu=dict(quat=d.qpos[j + 3:j + 7].copy(), gyro=d.qvel[v + 3:v + 6].copy(),
                             gravity=R.T @ np.array([0.0, 0.0, -1.0])),
                    base=dict(pos=d.qpos[j:j + 3].copy(), linvel=d.qvel[v:v + 3].copy()),
                    saturated=list(self.saturated))

    def saturation(self) -> dict:
        """Per joint, how many control steps had a target saturated, by kind (range, speed, qd, tau)."""
        return {k: {self.JOINTS[j]: int(c[j]) for j in np.flatnonzero(c)} for k, c in zip(SAT_KINDS, self.sat_counts)}

    def walker_usage(self) -> dict:
        """walker_usage(self): see the module function."""
        return walker_usage(self)

    def spec(self) -> dict:
        """The interface's numbers for a sport's /spec: joints and groups, limits, the platform's PD, the walker."""
        L = self.D["limits"]["walk"]
        env = self._env
        r = lambda a: [round(float(x), 6) for x in a]
        out = dict(
            joints=list(self.JOINTS), groups={g: [int(i) for i in ix] for g, ix in self.GROUPS.items()},
            control_dt_s=self.dt, physics_dt_s=self.dt / self.substeps, max_rows=self.max_rows,
            range_rad=[r(x) for x in zip(self.lo, self.hi)], speed_rad_s=r(self.speed), effort_nm=r(self.tau_max),
            pd=dict(law="tau = kp (q_target - q) + kd (qd_target - qd) + tau_ff, 1 kHz, targets held over the 10 ms "
                        "step", gains=self.gains_mode, kp=r(self.open_kp), kd=r(self.open_kd),
                    kp_max=r(self.kp_max), kd_max=None if np.isinf(self.kd_max).all() else r(self.kd_max),
                    feedforward=self.feedforward, damping="implicit" if self.act.implicit else "explicit",
                    bound="kp_max: the simulator's numerical-stability bound, not a realism value (the PD's damping "
                          "is integrated implicitly, stable for any kd: kd_max null, no bound; the stiffness is "
                          "explicit at the 1 ms step, stable while h^2 kp < 4 I; kp_max = 4 I / h^2, I the joint's "
                          "lowest effective inertia; bodies/gainbound.py); any non-negative gain below it is taken "
                          "as the real LowCmd takes it, a kp above it is clipped to it and reported (event "
                          "gain_clipped)",
                    gravity_compensation="none on the agent's joints",
                    default_source=(self.D["lowlevel"].get("source") or {}).get("default"),
                    measured_state="the joint sensors' reading (bodies/sensing.py)" if self.sense is not None
                    else "exact"),
            sensing=_sensing_spec(self.D) if self.sense is not None else None,
            walker=dict(name=getattr(self.rig, "walker", "unitree"),
                        rate_hz=1.0 / (self.dt * max(1, int(round(0.02 / self.dt)))),   # 50 Hz (arbiter.py)
                        command_max=r(L["command_max"]),
                        command_accel=r(L["command_accel"]) if "command_accel" in L else None,
                        kp=r(self.walk_kp), kd=r(self.walk_kd)),
            limits_rule="targets saturated at the ranges and speed limits (from the previous step's target), qd at the "
                        "speed limits, tau at the effort; malformed commands refused")
        if env is not None:
            out["motor_curves"] = dict(zip(("X1", "X2", "Y1", "Y2"), (r(a) for a in env)))
        return out

    def memory(self):
        return np.r_[super().memory(), self.walker_q]


def _sensing_spec(decl):
    from .. import sensing as SN             # imported only when used (bodies/sensing.py)
    return SN.spec(decl)


def walker_usage(arb) -> dict:
    """Whether the agent used the walking policy, for the match record and final.json (not the score; 2026-10-18 P2,
    ENGPRINC S3). Works on any arbiter (arbiter.Arbiter, a sport's subclass, OpenArbiter): control steps with the legs
    per owner (walk: the policy; plan: the agent; handover: the arbiter's blend back to the policy; skill; hold),
    the policy's share (walk + handover), used, and the legs' owner switches."""
    from .arbiter import OWNERS
    legs = [OWNERS[o[0]] for o in arb.owner_log]
    by = {o: legs.count(o) for o in OWNERS}
    w = by["walk"] + by["handover"]
    return dict(steps=len(legs), legs_steps=by, walker_steps=w, agent_steps=by["plan"],
                walker_share=round(w / len(legs), 6) if legs else 0.0, used=by["walk"] > 0, switches=arb.switches())
